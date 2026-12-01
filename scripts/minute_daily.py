#!/usr/bin/env python3
"""minute_daily.py — daily bars for every NSE stock, built from the private 1-minute archive (Feb 2015 on).

Why: the Cycles tab's daily history starts in Sep 2020 (the public bhavcopy collection; NSE's older bhavcopy
format could not be fetched). The 1-minute archive goes back to Feb 2015, so its daily bars give the cycle
analysis about 11 seasons instead of 6. They are kept for deep analysis; the Cycles grades are not changed.

Output (PRIVATE repo, release "daily-history"; never committed, never printed):
  daily-from-minute.parquet  symbol, date, open, high, low, close, nbars, turnover, spikes, src
  daily-calendar.parquet     date, n_ok, med_first, med_last, regular
Each daily bar is exactly intraday_study.grid()'s day for that stock within one source file (a date present in two
files is taken whole from the later file that has 60+ candles for it; grid() on a combined cache would mix their
minutes, possibly at two price scales): candles 09:15-15:29, corrupt candles
dropped, single-minute bad prints (> 10% from the 11-minute median) dropped and wicks clipped, days with fewer
than 60 candles skipped; open = the day's first good open, close = its last good close. Prices are as stored:
history files are adjusted to their fetch date, daily files are not (re-adjust before use, as the studies do).
A session is 'regular' as intraday_study.market_moves() decides: >= 10 stocks with >= 60 candles, median first
candle by 09:45 and median last candle at or after 15:15 (drops Muhurat / halted days).

Incremental: the asset's metadata lists the source files already read; each run reads only new ones, within
a time budget (DAILY_BUILD_MIN, default 300 minutes), and saves its progress. The output never shrinks: a run
that would end with fewer bars or symbols than it started with writes nothing and exits 1.
Logs print counts only.

Env: SECRETS_REPO_PAT, SECRETS_REPO (as intraday_study.yml). DAILY_WORK (default /tmp/daily).
Local test: python scripts/minute_daily.py --local <dir of minute-*.parquet> <out dir>
"""
import json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402  (grid's constants and the private release helper)

WORK = os.environ.get("DAILY_WORK", "/tmp/daily")
TAG, TITLE = "daily-history", "Daily bars from the 1-minute archive"
BODY = "Daily OHLC for every NSE stock, built from the private 1-minute archive by minute_daily.py (private)."
BARS, CAL = "daily-from-minute.parquet", "daily-calendar.parquet"
CHUNK = int(os.environ.get("DAILY_CHUNK_SYMBOLS", "250"))     # symbols per vectorised block (memory)
CAL_MIN_STOCKS = 10
FILE_BLOCK = int(os.environ.get("DAILY_FILE_BLOCK", "400"))   # stocks per block read from one file


def daily_from_table(table, src=""):
    """All stocks' days in one minute table -> (bars DataFrame, stock-day stats DataFrame [d, first, last]).
    The per-day arithmetic is intraday_study.grid(), applied to every (symbol, day) at once."""
    import pandas as pd
    df = table.to_pandas()
    if df.empty:
        return None, None
    df["symbol"] = df["symbol"].astype(str)
    t = df["time"].dt.tz_convert("Asia/Kolkata")
    df["d"] = t.dt.tz_localize(None).dt.normalize()
    df["m"] = (t.dt.hour * 60 + t.dt.minute) - (9 * 60 + 15)
    df = df[(df["m"] >= 0) & (df["m"] < isd.NMIN)]
    px = df[["open", "high", "low", "close"]]
    df = df[np.isfinite(px).all(axis=1) & (px > 0).all(axis=1)].copy()
    if df.empty:
        return None, None
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df = df.drop_duplicates(["symbol", "d", "m"], keep="last")
    # day stats for the calendar (market_moves: candles >= 60, first / last candle minute)
    g = df.groupby(["symbol", "d"])["m"]
    sd = pd.DataFrame({"n": g.size(), "first": g.min(), "last": g.max()}).reset_index()
    ok = sd[sd["n"] >= 60]
    stats = ok[["d", "first", "last"]]
    keep = ok[["symbol", "d", "n"]]
    df = df.merge(keep, on=["symbol", "d"], how="inner")
    if df.empty:
        return None, stats
    out = []
    syms = sorted(df["symbol"].unique())
    for c0 in range(0, len(syms), CHUNK):
        part = df[df["symbol"].isin(syms[c0:c0 + CHUNK])]
        keys = part[["symbol", "d"]].drop_duplicates().sort_values(["symbol", "d"]).reset_index(drop=True)
        keys["k"] = np.arange(len(keys))
        part = part.merge(keys, on=["symbol", "d"])
        K = len(keys)
        ki, mi = part["k"].values, part["m"].values.astype(int)
        G = {}
        for f in ("open", "high", "low", "close"):
            a = np.full((K, isd.NMIN), np.nan)
            a[ki, mi] = part[f].values
            G[f] = a
        med = pd.DataFrame(G["close"].T).rolling(11, center=True, min_periods=3).median().values.T
        with np.errstate(invalid="ignore"):
            bad = np.abs(G["close"] / med - 1) > isd.SPIKE
            for f in ("open", "high", "low", "close"):
                G[f][bad] = np.nan
            hi_cap, lo_cap = med * (1 + isd.SPIKE), med * (1 - isd.SPIKE)
            oc_hi, oc_lo = np.fmax(G["open"], G["close"]), np.fmin(G["open"], G["close"])
            G["high"] = np.where(G["high"] > np.fmax(hi_cap, oc_hi), np.fmax(hi_cap, oc_hi), G["high"])
            G["low"] = np.where(G["low"] < np.fmin(lo_cap, oc_lo), np.fmin(lo_cap, oc_lo), G["low"])
        C = G["close"]
        Cf = pd.DataFrame(C).ffill(axis=1).values
        o = G["open"]
        fi = (~np.isnan(o)).argmax(axis=1)
        first_open = o[np.arange(K), fi]
        Cf = np.where(np.isnan(Cf), first_open[:, None], Cf)
        miss = np.isnan(C)
        O = np.where(miss, Cf, G["open"])
        H = np.where(miss, Cf, G["high"])
        L = np.where(miss, Cf, G["low"])
        turn = part.assign(v=part["volume"].fillna(0) * part["close"]).groupby("k")["v"].sum().reindex(keys["k"]).fillna(0).values
        nb = part.groupby("k")["n"].first().reindex(keys["k"]).values
        with np.errstate(invalid="ignore"):
            res = pd.DataFrame({
                "symbol": keys["symbol"].values, "date": keys["d"].values.astype("datetime64[D]"),
                "open": O[:, 0], "high": np.nanmax(H, axis=1), "low": np.nanmin(L, axis=1), "close": Cf[:, -1],
                "nbars": nb.astype(np.int16), "turnover": turn, "spikes": bad.sum(axis=1).astype(np.int16), "src": src,
            })
        out.append(res[np.isfinite(res[["open", "high", "low", "close"]]).all(axis=1)])
    return pd.concat(out, ignore_index=True), stats


def merge_bars(old, new):
    """Union by (symbol, date); a later source (sorted after) replaces an earlier one for the same day."""
    import pandas as pd
    if old is None or old.empty:
        return new.sort_values(["symbol", "date"]).reset_index(drop=True)
    if new is None or new.empty:
        return old
    allb = pd.concat([old, new], ignore_index=True)
    allb["_o"] = np.arange(len(allb))
    allb = allb.sort_values(["symbol", "date", "_o"]).drop_duplicates(["symbol", "date"], keep="last")
    return allb.drop(columns="_o").reset_index(drop=True)


def merge_stats(old, new):
    import pandas as pd
    if old is None or old.empty:
        allc = new.copy()
    else:
        allc = pd.concat([old[["d", "n_ok", "med_first", "med_last"]], new], ignore_index=True)
        allc = allc.sort_values("n_ok").drop_duplicates("d", keep="last")      # a day seen twice: the fuller file
    allc = allc.sort_values("d").reset_index(drop=True)
    allc["regular"] = (allc["n_ok"] >= CAL_MIN_STOCKS) & (allc["med_first"] <= 30) & (allc["med_last"] >= 360)
    return allc


def write_parquet(df, path, sources):
    import pyarrow as pa, pyarrow.parquet as pq
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({b"sources": json.dumps(sorted(sources)).encode(),
                                   b"built_by": b"minute_daily.py"})
    pq.write_table(t, path, compression="zstd", compression_level=6)


def read_parquet(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    srcs = set(json.loads((t.schema.metadata or {}).get(b"sources", b"[]")))
    return t.to_pandas(), srcs


def build(sources, fetch, old_bars, old_cal, have, budget_min):
    """sources: [(name, handle)] in archive order; fetch(handle, path) downloads one file."""
    import pyarrow.parquet as pq
    os.makedirs(WORK, exist_ok=True)
    bars, cal = old_bars, old_cal
    todo = [(n, h) for n, h in sources if n not in have]
    deadline = time.monotonic() + 60 * budget_min
    done, bad, partial = 0, 0, False
    tmp = os.path.join(WORK, "src.parquet")
    for name, h in todo:
        if time.monotonic() > deadline:
            partial = True
            break
        import pandas as pd, pyarrow as pa, pyarrow.compute as pc
        try:                         # any failure on one file (download, schema, corrupt row group) skips that file only
            fetch(h, tmp)
            pf = pq.ParquetFile(tmp)
            # the whole file, then blocks of stocks: a stock's day may sit in more than one row group
            t = pf.read(columns=["symbol", "time", "open", "high", "low", "close", "volume"])
            t = t.set_column(0, "symbol", pc.cast(t.column("symbol"), pa.string()))
            syms = sorted(x for x in pc.unique(t.column("symbol")).to_pylist() if x)
            nb_parts, st_parts = [], []
            for c0 in range(0, len(syms), FILE_BLOCK):
                sub = t.filter(pc.is_in(t.column("symbol"), value_set=pa.array(syms[c0:c0 + FILE_BLOCK], type=pa.string())))
                b, s = daily_from_table(sub, name)
                if b is not None and len(b):
                    nb_parts.append(b)
                if s is not None and len(s):
                    st_parts.append(s)
            del t
        except Exception as e:
            bad += 1
            print(f"::warning::a source file could not be read ({type(e).__name__}); it is retried next run")
            continue
        if nb_parts:
            bars = merge_bars(bars, pd.concat(nb_parts, ignore_index=True))
        if st_parts:
            s = pd.concat(st_parts, ignore_index=True)    # market_moves: per date, stocks with >= 60 candles
            s = s.groupby("d").agg(n_ok=("first", "size"), med_first=("first", "median"), med_last=("last", "median")).reset_index()
            cal = merge_stats(cal, s)
        os.remove(tmp)
        have.add(name)
        done += 1
        if done % 20 == 0:
            print(f"  read {done}/{len(todo)} files")
    return bars, cal, have, done, bad, partial, len(todo)


def run(rel=None, local=None):
    os.makedirs(WORK, exist_ok=True)
    bars_p, cal_p = os.path.join(WORK, BARS), os.path.join(WORK, CAL)
    old_bars = old_cal = None
    have = set()
    if local:
        src_dir, out_dir = local
        if os.path.exists(os.path.join(out_dir, BARS)):
            old_bars, have = read_parquet(os.path.join(out_dir, BARS))
            old_cal, _ = read_parquet(os.path.join(out_dir, CAL))
        names = sorted(n for n in os.listdir(src_dir) if n.startswith("minute-") and n.endswith(".parquet"))
        hist = [n for n in names if n.startswith("minute-hist-")]
        sources = [(n, os.path.join(src_dir, n)) for n in hist + [n for n in names if n not in hist]]
        fetch = lambda h, p: __import__("shutil").copyfile(h, p)
    else:
        rel_obj = rel.release_or_create()
        assets = {a["name"]: a for a in rel.assets(rel_obj)}
        if BARS in assets:
            rel.download(assets[BARS], bars_p)
            old_bars, have = read_parquet(bars_p)
            cal_have = None
            if CAL in assets:
                rel.download(assets[CAL], cal_p)
                old_cal, cal_have = read_parquet(cal_p)
            if cal_have != have:       # calendar lost or out of step (an upload failed between the two): read every file again, bars kept
                print("::warning::the calendar does not match the daily bars; every source file is read again (bars kept)")
                old_cal, have = None, set()
        sources = [(a["name"], a) for a in isd.source_assets(rel)]
        fetch = rel.download
    n0 = 0 if old_bars is None else len(old_bars)
    s0 = 0 if old_bars is None else old_bars["symbol"].nunique()
    print(f"Daily bars so far: {n0:,} ({s0} stocks, {len(have)} source files). Source files: {len(sources)}.")
    budget = float(os.environ.get("DAILY_BUILD_MIN", "300"))
    bars, cal, have, done, bad, partial, todo = build(sources, fetch, old_bars, old_cal, have, budget)
    n1 = 0 if bars is None else len(bars)
    s1 = 0 if bars is None else bars["symbol"].nunique()
    if n1 < n0 or s1 < s0:
        print(f"::error::the daily set would shrink ({n0:,} -> {n1:,} bars, {s0} -> {s1} stocks); nothing written")
        return 1
    if done:
        out = local[1] if local else WORK
        os.makedirs(out, exist_ok=True)
        write_parquet(bars, os.path.join(out, BARS), have)
        write_parquet(cal, os.path.join(out, CAL), have)
        if not local:
            rel_obj = rel.release_or_create()
            rel.upload(rel_obj, BARS, os.path.join(out, BARS))   # bars first: a calendar never outruns its bars
            rel.upload(rel_obj, CAL, os.path.join(out, CAL))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"complete={'0' if (partial or bad) else '1'}\nbad={bad}\n")
    print(f"Read {done} of {todo} new source files ({bad} unreadable). Daily bars now {n1:,} ({s1} stocks), "
          f"{int(cal['regular'].sum()) if cal is not None else 0} regular sessions"
          f"{'; time budget reached, run again to continue' if partial else ''}.")
    return 0


class DailyRel(isd.Rel):
    def release_or_create(self):
        import urllib.error
        try:
            return self._json(f"https://api.github.com/repos/{self.repo}/releases/tags/{TAG}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        body = json.dumps({"tag_name": TAG, "name": TITLE, "body": BODY, "draft": False, "prerelease": True}).encode()
        return self._json(f"https://api.github.com/repos/{self.repo}/releases", "POST", body, {"Content-Type": "application/json"})


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--local":
        return run(local=(sys.argv[2], sys.argv[3]))
    try:
        rel = DailyRel()
    except Exception as e:
        print(f"::error::private repo not reachable ({type(e).__name__}); nothing written")
        return 1
    try:
        return run(rel=rel)
    except Exception as e:
        print(f"::error::{type(e).__name__}; message withheld from the public log; nothing more written")
        return 1


if __name__ == "__main__":
    sys.exit(main())
