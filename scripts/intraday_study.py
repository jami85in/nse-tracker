#!/usr/bin/env python3
"""
intraday_study.py — can the cycle stocks give 1–2% a day? A backtest on the
private 1-minute archive (scripts/minute_bars.py) of simple intraday and BTST
(buy any time today; sell later today if the target comes, else any time on the
next session) rules, after Zerodha charges and slippage.

Stocks: data/cycles/summary.json, grade STRONG whose walk-forward test held
("✓ held in latest test"), plus ABB and SCHAEFFLER (env STUDY_SYMBOLS overrides).

Method (fixed before looking at results; every variant is reported):
  * 1-minute bars 09:15–15:29 IST put on a day x minute grid; missing minutes
    carry the last close (no trade = no price change).
  * Entries: market orders at a bar's close; limit / stop entries fill at the
    level, or at the bar's open if the bar opens through it. Exits: target is a
    limit (fills at the target, or at the open if the bar/next day opens beyond
    it), stop is a stop order (fills at the stop, or at the open if it opens
    through it). The entry minute itself is never used for an exit, and when a
    target and a stop fall in the same minute the stop is assumed first.
  * Costs: Zerodha's charges for a ₹1 lakh trade (intraday MIS or delivery)
    plus slippage on every fill: 0.05% a side ("net"), stress 0.15% a side.
  * Rules are ranked on 2015–2022 (in-sample) only; 2023 onward is reported as
    out-of-sample. Per-symbol "best rule" picked in-sample is also shown OOS.
  * Splits: history months are price-adjusted to their fetch date and daily
    files are not, so an overnight move beyond ±20% (a split, or a rare real
    crash) is left out of the overnight tests and counted.
Output (PRIVATE repo): analysis/intraday_btst/results.json, headline.json,
summary.md. Logs print counts only. Data cache: private release
"study-cache" (the extracted subset, so a re-run downloads only new files).
"""
import datetime as dt, hashlib, io, json, math, os, sys, time, urllib.error, urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OUT_DIR = "analysis/intraday_btst"
WORK = os.environ.get("STUDY_WORK", "/tmp/study")
NMIN = 375                       # 09:15 .. 15:29
M0930, M1100, M1300, M1520, M1525 = 14, 105, 225, 365, 370
IS_END = 2022                    # in-sample through this year
TRADE_VALUE = 100000.0
SLIP, SLIP_STRESS = 0.0005, 0.0015
OVERNIGHT_MAX = 0.20


# ── charges (Zerodha, from Apr 2025; per side on ₹ value) ─────────────────────
def charges_pct(kind, value=TRADE_VALUE):
    """Round-trip charges as a fraction of the trade value (buy and sell of equal value)."""
    exch, sebi = 0.0000307, 0.000001
    if kind == "intraday":
        brk = min(20.0, 0.0003 * value) / value
        stt, stamp, dp = 0.00025, 0.00003, 0.0
        brokerage = 2 * brk
    else:
        stt, stamp, dp, brokerage = 0.002, 0.00015, 15.34 / value, 0.0   # STT 0.1% each side
    gst = 0.18 * (brokerage + 2 * exch + 2 * sebi)
    return brokerage + stt + stamp + 2 * exch + 2 * sebi + gst + dp


COST = {"intraday": charges_pct("intraday"), "btst": charges_pct("delivery")}


# ── symbols ──────────────────────────────────────────────────────────────────
def study_symbols():
    env = os.environ.get("STUDY_SYMBOLS", "").strip()
    if env:
        return sorted({s.strip().upper() for s in env.replace(",", " ").split() if s.strip()})
    s = json.load(open("data/cycles/summary.json"))
    syms = {x["symbol"] for x in s["stocks"] if x.get("grade") == "STRONG" and x.get("wf_worked")}
    return sorted(syms | {"ABB", "SCHAEFFLER"})


def seasons():
    """symbol -> set of months inside its cycle season (entry month .. exit month)."""
    out = {}
    try:
        for x in json.load(open("data/cycles/summary.json"))["stocks"]:
            e, xm = x.get("entry"), x.get("exit")
            if e and xm:
                ms, m = set(), e
                for _ in range(12):
                    ms.add(m)
                    if m == xm:
                        break
                    m = m % 12 + 1
                out[x["symbol"]] = ms
    except Exception:
        pass
    return out


# ── private releases (download without sending the token to the file host) ──
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Rel:
    def __init__(self):
        from private_repo import PrivateRepo
        self.priv = PrivateRepo()
        self.repo, self.hdr = self.priv.repo, dict(self.priv.hdr)

    def _json(self, url, method="GET", data=None, headers=None):
        req = urllib.request.Request(url, data=data, headers=dict(self.hdr, **(headers or {})), method=method)
        with urllib.request.urlopen(req, timeout=900) as r:
            b = r.read()
            return json.loads(b) if b else None

    def releases(self):
        out, page = [], 1
        while True:
            got = self._json(f"https://api.github.com/repos/{self.repo}/releases?per_page=100&page={page}") or []
            out += got
            if len(got) < 100:
                return out
            page += 1

    def assets(self, rel):
        out, page = [], 1
        while True:
            got = self._json(f"https://api.github.com/repos/{self.repo}/releases/{rel['id']}/assets?per_page=100&page={page}") or []
            out += got
            if len(got) < 100:
                return out
            page += 1

    def download(self, asset, path):
        url = asset.get("_api_url") or f"https://api.github.com/repos/{self.repo}/releases/assets/{asset['id']}"
        opener = urllib.request.build_opener(NoRedirect)
        h = dict(self.hdr, Accept="application/octet-stream")
        for attempt in range(4):
            try:
                try:
                    with opener.open(urllib.request.Request(url, headers=h), timeout=900) as r:
                        src = r                      # served directly (no redirect)
                        with open(path, "wb") as f:
                            while True:
                                b = src.read(1 << 22)
                                if not b:
                                    break
                                f.write(b)
                        return
                except urllib.error.HTTPError as e:
                    if e.code not in (301, 302, 303, 307, 308):
                        raise
                    loc = e.headers["Location"]
                with urllib.request.urlopen(urllib.request.Request(loc, headers={"User-Agent": "nse-tracker"}), timeout=900) as r, \
                        open(path, "wb") as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    def release(self, tag, title):
        try:
            return self._json(f"https://api.github.com/repos/{self.repo}/releases/tags/{tag}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        body = json.dumps({"tag_name": tag, "name": title, "body": "Extracted minute-candle subset for studies (private).",
                           "draft": False, "prerelease": True}).encode()
        return self._json(f"https://api.github.com/repos/{self.repo}/releases", "POST", body, {"Content-Type": "application/json"})

    def upload(self, rel, name, path):
        for a in self.assets(rel):
            if a["name"] == name:
                self._json(f"https://api.github.com/repos/{self.repo}/releases/assets/{a['id']}", "DELETE")
        with open(path, "rb") as f:
            data = f.read()
        url = f"https://uploads.github.com/repos/{self.repo}/releases/{rel['id']}/assets?name={name}"
        return self._json(url, "POST", data, {"Content-Type": "application/octet-stream"})


# ── extraction: the study stocks' candles, one row group per symbol ──────────
def source_assets(rel_api):
    """Minute files in date order: history months, then daily files."""
    hist, daily = [], []
    for r in rel_api.releases():
        tag = r.get("tag_name", "")
        if tag == "minute-history":
            hist += [a for a in rel_api.assets(r) if a["name"].startswith("minute-hist-") and a["name"].endswith(".parquet")]
        elif tag.startswith("minute-") and tag[7:11].isdigit():
            daily += [a for a in rel_api.assets(r) if a["name"].startswith("minute-") and a["name"].endswith(".parquet")]
    return sorted(hist, key=lambda a: a["name"]) + sorted(daily, key=lambda a: a["name"])


def extract(syms, rel_api, refresh=False):
    """Returns the path of a parquet file holding the study stocks' candles (one row group per
    symbol, sorted by time), built from the cache plus any source files not in it yet."""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    os.makedirs(WORK, exist_ok=True)
    key = hashlib.sha256(",".join(syms).encode()).hexdigest()[:10]
    cache_name = f"subset-{key}.parquet"
    cache_rel = rel_api.release("study-cache", "Study data cache")
    cache_path = os.path.join(WORK, cache_name)
    have, parts = set(), {s: [] for s in syms}
    ca = next((a for a in rel_api.assets(cache_rel) if a["name"] == cache_name), None)
    if ca and not refresh:
        rel_api.download(ca, cache_path)
        pf = pq.ParquetFile(cache_path)
        md = pf.schema_arrow.metadata or {}
        have = set(json.loads(md.get(b"sources", b"[]")))
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            if t.num_rows:
                parts[t.column("symbol")[0].as_py()].append(t)
        print(f"Cache: {len(have)} source files, {pf.metadata.num_rows:,} candles.")
    srcs = source_assets(rel_api)
    todo = [a for a in srcs if a["name"] not in have]
    print(f"Source files: {len(srcs)}; to read now: {len(todo)}.")
    want = pa.array(syms, type=pa.string())
    tmp = os.path.join(WORK, "src.parquet")
    budget = time.monotonic() + 60 * float(os.environ.get("STUDY_EXTRACT_MIN", "200"))
    bad, partial = 0, False
    for n, a in enumerate(todo, 1):
        if time.monotonic() > budget:
            partial = True
            print(f"Time budget reached after {n - 1} files: saving the cache; run again to continue.")
            break
        try:
            rel_api.download(a, tmp)
            pf = pq.ParquetFile(tmp)
        except Exception as e:
            bad += 1
            print(f"::warning::a source file could not be read ({type(e).__name__}); it is retried next run")
            continue
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["symbol", "time", "open", "high", "low", "close", "volume"])
            sym = pc.cast(t.column("symbol"), pa.string())
            t = t.set_column(0, "symbol", sym)
            t = t.filter(pc.is_in(sym, value_set=want))
            if not t.num_rows:
                continue
            for s in pc.unique(t.column("symbol")).to_pylist():
                parts[s].append(t.filter(pc.equal(t.column("symbol"), s)))
        os.remove(tmp)
        have.add(a["name"])
        if n % 20 == 0:
            print(f"  read {n}/{len(todo)} files")
    if todo or not os.path.exists(cache_path):
        schema = pa.schema([("symbol", pa.string()), ("time", pa.timestamp("ms", tz="Asia/Kolkata")),
                            ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
                            ("close", pa.float64()), ("volume", pa.int64())],
                           metadata={b"sources": json.dumps(sorted(have)).encode(),
                                     b"symbols": ",".join(syms).encode()})
        out = cache_path + ".new"
        w = pq.ParquetWriter(out, schema, compression="zstd", compression_level=6)
        for s in syms:
            if parts[s]:
                t = pa.concat_tables([p.cast(schema) for p in parts[s]])
                t = t.take(pc.sort_indices(t, [("time", "ascending")]))
                w.write_table(t, row_group_size=max(1, t.num_rows))
            parts[s] = None
        w.close()
        os.replace(out, cache_path)
        try:
            rel_api.upload(cache_rel, cache_name, cache_path)
            print(f"Cache saved ({os.path.getsize(cache_path) / 1e6:.0f} MB).")
        except Exception as e:
            print(f"::warning::cache upload failed ({type(e).__name__}); the next run reads the source files again")
    if bad:
        print(f"{bad} source file(s) skipped this run.")
    return None if partial else cache_path


# ── day x minute grid for one symbol ─────────────────────────────────────────
def grid(table):
    """dates (np.datetime64[D]), O,H,L,C grids [days x 375] (NaN-free after filling),
    nbars per day, turnover (₹) per day."""
    import pandas as pd
    df = table.to_pandas()
    t = df["time"].dt.tz_convert("Asia/Kolkata")
    df["d"] = t.dt.tz_localize(None).dt.normalize()
    df["m"] = (t.dt.hour * 60 + t.dt.minute) - (9 * 60 + 15)
    df = df[(df["m"] >= 0) & (df["m"] < NMIN)]
    df = df.drop_duplicates(["d", "m"], keep="last")
    nb = df.groupby("d").size()
    keep = nb[nb >= 60].index                      # skip special sessions / near-empty days
    df = df[df["d"].isin(keep)]
    days = np.array(sorted(df["d"].unique()), dtype="datetime64[D]")
    if not len(days):
        return None
    di = np.searchsorted(days, df["d"].values.astype("datetime64[D]"))
    mi = df["m"].values.astype(int)
    G = {}
    for f in ("open", "high", "low", "close"):
        a = np.full((len(days), NMIN), np.nan)
        a[di, mi] = df[f].values
        G[f] = a
    C = G["close"]
    # carry the last close forward; before the first trade of the day use that trade's open
    Cf = pd.DataFrame(C).ffill(axis=1).values
    o = G["open"]
    has = ~np.isnan(o)
    fi = has.argmax(axis=1)
    first_open = o[np.arange(len(days)), fi]
    Cf = np.where(np.isnan(Cf), first_open[:, None], Cf)
    miss = np.isnan(C)
    O = np.where(miss, Cf, G["open"]); H = np.where(miss, Cf, G["high"]); L = np.where(miss, Cf, G["low"])
    vol = df.assign(v=df["volume"].fillna(0) * df["close"]).groupby("d")["v"].sum()
    turnover = vol.reindex(pd.DatetimeIndex(days.astype("datetime64[ns]"))).fillna(0).values
    return {"days": days, "O": O, "H": H, "L": L, "C": Cf, "nbars": nb.reindex(pd.DatetimeIndex(days.astype("datetime64[ns]"))).values,
            "turnover": turnover}


# ── trade engine (vectorised over days) ──────────────────────────────────────
def first_hit(H, L, O, start, T, S):
    """For each row, scan minutes >= start[row]: target level T[row] (high >= T) and stop S[row]
    (low <= S). Returns (exit_price, kind) with kind 1 = target, -1 = stop, 0 = neither.
    A bar opening beyond a level fills at its open. Same minute: stop first."""
    n, m = H.shape
    idx = np.arange(m)[None, :]
    live = idx >= start[:, None]
    tgt = live & (H >= T[:, None]) if T is not None else np.zeros_like(live)
    stp = live & (L <= S[:, None]) if S is not None else np.zeros_like(live)
    big = m + 1
    ti = np.where(tgt.any(1), tgt.argmax(1), big)
    si = np.where(stp.any(1), stp.argmax(1), big)
    px = np.full(n, np.nan); kind = np.zeros(n, int)
    r = np.arange(n)
    s_first = (si <= ti) & (si < big)
    t_first = (ti < si) & (ti < big)
    if S is not None:
        o_at = O[r, np.minimum(si, m - 1)]
        px = np.where(s_first, np.minimum(S, o_at), px)
        kind = np.where(s_first, -1, kind)
    if T is not None:
        o_at = O[r, np.minimum(ti, m - 1)]
        px = np.where(t_first, np.maximum(T, o_at), px)
        kind = np.where(t_first, 1, kind)
    return px, kind


def run_intraday(g, rows, entry_px, entry_min, T, S):
    """Trades on day rows `rows` entered at entry_px after minute entry_min; exit at target, stop
    or the 15:20 close. Returns gross return per trade and exit kind."""
    H, L, O, C = g["H"][rows], g["L"][rows], g["O"][rows], g["C"][rows]
    Hc, Lc = H[:, :M1520 + 1], L[:, :M1520 + 1]
    tl = entry_px * (1 + T) if T else None
    sl = entry_px * (1 - S) if S else None
    px, kind = first_hit(Hc, Lc, O[:, :M1520 + 1], entry_min + 1, tl, sl)
    px = np.where(kind == 0, C[:, M1520], px)
    return px / entry_px - 1, kind


def run_btst(g, rows, entry_px, entry_min, T, S, exit_min):
    """The owner's BTST: buy at any time on day t; if the target (or stop) is reached later the same
    day, sell then (an intraday trade, intraday charges); otherwise carry to the next session and sell
    at the target/stop from its open (a gap beyond either fills at the open), else at the close of
    exit_min (delivery charges). Returns gross return, exit kind (1 target, -1 stop, 0 time) and
    whether the sale was the same day."""
    H, L, O = g["H"][rows], g["L"][rows], g["O"][rows]
    tl = entry_px * (1 + T) if T else None
    sl = entry_px * (1 - S) if S else None
    px0, k0 = first_hit(H, L, O, entry_min + 1, tl, sl)          # rest of day t (to 15:29)
    same = k0 != 0
    nx = rows + 1
    H1, L1, O1, C1 = g["H"][nx], g["L"][nx], g["O"][nx], g["C"][nx]
    px1, k1 = first_hit(H1[:, :exit_min + 1], L1[:, :exit_min + 1], O1[:, :exit_min + 1],
                        np.zeros(len(rows), int), tl, sl)
    px1 = np.where(k1 == 0, C1[:, exit_min], px1)
    px = np.where(same, px0, px1)
    kind = np.where(same, k0, k1)
    return px / entry_px - 1, kind, same


# ── rules ────────────────────────────────────────────────────────────────────
TARGETS = [0.01, 0.015, 0.02]
I_STOPS = [0.005, 0.01, 0.015, None]
B_TARGETS = [0.01, 0.015, 0.02]
B_STOPS = [0.01, 0.02, None]
B_EXITS = [(M1100, "11:00"), (M1520, "15:20")]          # next-day time exit if neither target nor stop came


def intraday_entries(g, prevC):
    """name -> (rows mask, entry price, entry minute, description)."""
    O0 = g["O"][:, 0]
    n = len(O0)
    out = {}
    out["I-0930"] = (np.ones(n, bool), g["C"][:, M0930], np.full(n, M0930), "Buy at 09:30")
    gap = O0 / prevC - 1
    out["I-gapdown-0930"] = (gap <= -0.01, g["C"][:, M0930], np.full(n, M0930), "Opens ≥1% below yesterday's close: buy at 09:30")
    out["I-gapup-0930"] = (gap >= 0.01, g["C"][:, M0930], np.full(n, M0930), "Opens ≥1% above yesterday's close: buy at 09:30")
    for d in (0.005, 0.01, 0.015, 0.02):
        lvl = O0 * (1 - d)
        hit = g["L"][:, 1:M1300 + 1] <= lvl[:, None]           # from 09:16 (the open bar itself is the reference)
        any_ = hit.any(1)
        k = hit.argmax(1) + 1
        fill = np.minimum(lvl, g["O"][np.arange(n), k])
        out[f"I-dip{d*100:g}"] = (any_, fill, k, f"Limit buy {d*100:g}% below the open (until 13:00)")
    rh = g["H"][:, :30].max(1)
    lvl = rh * 1.0005
    hit = g["H"][:, 30:M1300 + 1] >= lvl[:, None]
    any_ = hit.any(1)
    k = hit.argmax(1) + 30
    fill = np.maximum(lvl, g["O"][np.arange(n), k])
    out["I-orb30"] = (any_, fill, k, "Buy a break above the 09:15–09:45 high (until 13:00)")
    return out


def btst_filters(g, prevC, sym, season_months):
    """name -> (rows mask, description); computed from information known at 15:25."""
    P = g["C"][:, M1525]
    hs = g["H"][:, :M1525 + 1].max(1); ls = g["L"][:, :M1525 + 1].min(1)
    r = P / prevC - 1
    loc = np.where(hs > ls, (P - ls) / np.where(hs > ls, hs - ls, 1), 0.5)
    wd = g["days"].astype("datetime64[D]").view("int64")
    wd = (wd + 3) % 7                                          # 0 = Monday
    mon = g["days"].astype("datetime64[M]").astype(int) % 12 + 1
    n = len(P)
    f = {"all": (np.ones(n, bool), "Every day")}
    for lo, hi, nm in ((-9, -0.02, "day ≤ −2%"), (-0.02, -0.01, "day −2% to −1%"), (-0.01, 0, "day −1% to 0"),
                       (0, 0.01, "day 0 to +1%"), (0.01, 0.02, "day +1% to +2%"), (0.02, 9, "day ≥ +2%")):
        f[f"ret {nm}"] = ((r > lo) & (r <= hi), f"Day's move to 15:25 {nm}")
    f["close near high"] = (loc >= 0.8, "15:25 price in the top 20% of the day's range")
    f["close near low"] = (loc <= 0.2, "15:25 price in the bottom 20% of the day's range")
    f["strong close, up day"] = ((loc >= 0.8) & (r > 0.01), "Up >1% and in the top 20% of the range")
    f["weak close, down day"] = ((loc <= 0.2) & (r < -0.01), "Down >1% and in the bottom 20% of the range")
    f["not Friday"] = (wd != 4, "Skip Friday buys (weekend gap)")
    if season_months:
        f["in season"] = (np.isin(mon, list(season_months)), "Month inside the stock's cycle season (uses the full-history cycle fit: look-ahead)")
    return f


# ── stats ────────────────────────────────────────────────────────────────────
def stats(ret, years, kind=None):
    if not len(ret):
        return None
    ret = np.asarray(ret, float)
    w, l = ret[ret > 0], ret[ret <= 0]
    s = {"n": int(len(ret)), "mean": round(float(ret.mean()) * 100, 4), "median": round(float(np.median(ret)) * 100, 4),
         "win": round(float((ret > 0).mean()), 4),
         "avg_win": round(float(w.mean()) * 100, 3) if len(w) else None,
         "avg_loss": round(float(l.mean()) * 100, 3) if len(l) else None,
         "pf": round(float(w.sum() / -l.sum()), 3) if len(l) and l.sum() < 0 else None,
         "t": round(float(ret.mean() / (ret.std(ddof=1) / math.sqrt(len(ret)))), 2) if len(ret) > 2 and ret.std() > 0 else None}
    if kind is not None:
        kind = np.asarray(kind)
        s["target_rate"] = round(float((kind == 1).mean()), 4)
        s["stop_rate"] = round(float((kind == -1).mean()), 4)
    by = {}
    for y in np.unique(years):
        m = years == y
        by[int(y)] = [int(m.sum()), round(float(ret[m].mean()) * 100, 3)]
    s["by_year"] = by
    return s


def split_stats(ret, years, kind):
    ins, oos = years <= IS_END, years > IS_END
    return {"all": stats(ret, years, kind), "is": stats(ret[ins], years[ins], kind[ins]) if ins.any() else None,
            "oos": stats(ret[oos], years[oos], kind[oos]) if oos.any() else None}


# ── main study ───────────────────────────────────────────────────────────────
def study(cache_path, syms):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(cache_path)
    seas = seasons()
    trades = {}          # variant -> list of (sym, year, date_ordinal, gross, kind)
    meta = {}
    base = {}
    excluded_overnight = 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        if not t.num_rows:
            continue
        sym = t.column("symbol")[0].as_py()
        g = grid(t)
        del t
        if g is None or len(g["days"]) < 120:
            continue
        days = g["days"]
        years = days.astype("datetime64[Y]").astype(int) + 1970
        dord = days.astype("int64")
        C, O, H, L = g["C"], g["O"], g["H"], g["L"]
        close = C[:, -1]
        prevC = np.r_[np.nan, close[:-1]]
        gapd = (dord - np.r_[dord[0], dord[:-1]])
        prev_ok = (gapd >= 1) & (gapd <= 5)                   # previous row is the previous session (≤ 5 days, holidays)
        prev_ok[0] = False
        ok_gap = np.abs(O[:, 0] / prevC - 1) <= OVERNIGHT_MAX
        prev_ok &= ok_gap
        excluded_overnight += int(((~ok_gap) & ~np.isnan(prevC)).sum())
        prevC = np.where(prev_ok, prevC, np.nan)
        # liquidity: median daily traded value, last 250 sessions
        tv = g["turnover"][-250:]
        meta[sym] = {"days": int(len(days)), "from": str(days[0]), "to": str(days[-1]),
                     "median_turnover_cr": round(float(np.median(tv)) / 1e7, 2),
                     "median_bars": int(np.median(g["nbars"][-250:])),
                     "avg_range_pct": round(float(np.nanmean((H.max(1) - L.min(1)) / O[:, 0])) * 100, 2)}
        # ---- base rates ----
        O0 = O[:, 0]
        b = {}
        for lab, yrs in (("is", years <= IS_END), ("oos", years > IS_END)):
            if not yrs.any():
                continue
            hi = H[yrs].max(1) / O0[yrs] - 1
            px1, k1 = first_hit(H[yrs], L[yrs], O[yrs], np.ones(int(yrs.sum()), int), O0[yrs] * 1.01, O0[yrs] * 0.99)
            px2, k2 = first_hit(H[yrs], L[yrs], O[yrs], np.ones(int(yrs.sum()), int), O0[yrs] * 1.02, O0[yrs] * 0.98)
            b[lab] = {"days": int(yrs.sum()), "hi_ge_1": round(float((hi >= 0.01).mean()), 3), "hi_ge_2": round(float((hi >= 0.02).mean()), 3),
                      "up1_before_dn1": round(float((k1 == 1).mean()), 3), "dn1_before_up1": round(float((k1 == -1).mean()), 3),
                      "up2_before_dn2": round(float((k2 == 1).mean()), 3), "dn2_before_up2": round(float((k2 == -1).mean()), 3),
                      "open_to_close_mean": round(float(np.mean(close[yrs] / O0[yrs] - 1)) * 100, 3)}
        # overnight base rates (15:25 -> next session)
        nxt_ok = np.r_[prev_ok[1:], False]                    # row i has a valid next session i+1
        rows = np.where(nxt_ok)[0]
        P = C[rows, M1525]
        nx = rows + 1
        for lab, yrs in (("is", years[rows] <= IS_END), ("oos", years[rows] > IS_END)):
            if not yrs.any():
                continue
            r_, n_ = rows[yrs], nx[yrs]
            P_ = C[r_, M1525]
            nh = H[n_].max(1) / P_ - 1
            px1, k1 = first_hit(H[n_], L[n_], O[n_], np.zeros(len(n_), int), P_ * 1.01, P_ * 0.99)
            b.setdefault(lab, {})
            b[lab].update({"next_hi_ge_1": round(float((nh >= 0.01).mean()), 3), "next_hi_ge_2": round(float((nh >= 0.02).mean()), 3),
                           "next_up1_before_dn1": round(float((k1 == 1).mean()), 3),
                           "next_dn1_before_up1": round(float((k1 == -1).mean()), 3),
                           "gap_mean": round(float(np.mean(O[n_, 0] / P_ - 1)) * 100, 3),
                           "gap_up_share": round(float((O[n_, 0] > P_).mean()), 3)})
        base[sym] = b
        # ---- intraday rules ----
        ient = intraday_entries(g, prevC)
        for en, (mask, epx, emin, desc) in ient.items():
            mask = mask & ~np.isnan(epx) & (emin < M1520)
            if en.startswith("I-gap"):
                mask &= ~np.isnan(prevC)
            rows_ = np.where(mask)[0]
            if not len(rows_):
                continue
            for T in TARGETS:
                for S in I_STOPS:
                    ret, kind = run_intraday(g, rows_, epx[rows_], emin[rows_], T, S)
                    v = f"{en} | +{T*100:g}% / {('−%g%%' % (S*100)) if S else 'no stop'}"
                    trades.setdefault(v, {"desc": desc, "kind": "intraday", "T": T, "S": S, "rows": []})["rows"].append(
                        (sym, years[rows_], dord[rows_], ret, kind, np.full(len(rows_), COST["intraday"]), np.ones(len(rows_), bool)))
        # ---- BTST (owner's definition): buy any time today; sell later today if the target/stop comes,
        # else any time on the next session (target/stop from its open, else a fixed time) ----
        ok_next = nxt_ok & np.r_[np.abs(O[1:, 0] / C[:-1, -1] - 1) <= OVERNIGHT_MAX, False]
        entries = {k: v for k, v in ient.items()}
        entries["I-1525"] = (np.ones(len(days), bool), C[:, M1525], np.full(len(days), M1525), "Buy at 15:25")
        filt = btst_filters(g, prevC, sym, seas.get(sym))
        for fn, (fmask, fdesc) in filt.items():
            if fn != "all":
                entries[f"I-1525 {fn}"] = (fmask & ~np.isnan(prevC), C[:, M1525], np.full(len(days), M1525), f"Buy at 15:25 — {fdesc}")
        for en, (mask, epx, emin, desc) in entries.items():
            m_ = mask & ok_next & ~np.isnan(epx) & (emin <= M1525)
            if en.startswith("I-gap"):
                m_ &= ~np.isnan(prevC)
            rows_ = np.where(m_)[0]
            if len(rows_) < 20:
                continue
            for xm, xl in B_EXITS:
                for T in B_TARGETS:
                    for S in B_STOPS:
                        ret, kind, same = run_btst(g, rows_, epx[rows_], emin[rows_], T, S, xm)
                        cost = np.where(same, COST["intraday"], COST["btst"])
                        v = f"B{en[1:]} | +{T*100:g}% / {('−%g%%' % (S*100)) if S else 'no stop'} | else next day {xl}"
                        trades.setdefault(v, {"desc": f"BTST: {desc}; sell the same day if the target/stop comes, else next day",
                                              "kind": "btst", "T": T, "S": S, "exit": xl, "rows": []})["rows"].append(
                            (sym, years[rows_], dord[rows_], ret, kind, cost, same))
        print(f"  {i + 1}/{pf.num_row_groups} stocks done")
    return trades, meta, base, excluded_overnight


def summarise(trades, meta, base, excluded, syms):
    res = {"generated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "symbols": syms,
           "in_sample_to": IS_END, "costs_pct": {k: round(v * 100, 4) for k, v in COST.items()},
           "slippage_pct_side": SLIP * 100, "stress_slippage_pct_side": SLIP_STRESS * 100,
           "trade_value": TRADE_VALUE, "overnight_excluded": excluded, "stocks": meta, "base_rates": base, "variants": {}}
    per_sym_variant = {}
    for v, d in trades.items():
        syms_, yrs, dords, rets, kinds, costs, sames = [], [], [], [], [], [], []
        for sym, y, do, r, k, c, sm in d["rows"]:
            syms_.append(np.full(len(r), sym)); yrs.append(y); dords.append(do); rets.append(r); kinds.append(k)
            costs.append(c); sames.append(sm)
        sym_a = np.concatenate(syms_); y = np.concatenate(yrs); do = np.concatenate(dords)
        g_ = np.concatenate(rets); k = np.concatenate(kinds); cost = np.concatenate(costs); same = np.concatenate(sames)
        net = g_ - cost - 2 * SLIP
        stress = g_ - cost - 2 * SLIP_STRESS
        e = {kk: d[kk] for kk in ("desc", "kind", "T", "S", "filter", "exit") if kk in d}
        e["gross"] = split_stats(g_, y, k)
        if d["kind"] == "btst":
            e["same_day_share"] = {"is": round(float(same[y <= IS_END].mean()), 3) if (y <= IS_END).any() else None,
                                   "oos": round(float(same[y > IS_END].mean()), 3) if (y > IS_END).any() else None}
        e["net"] = split_stats(net, y, k)
        e["stress"] = {"all": stats(stress, y), "oos": stats(stress[y > IS_END], y[y > IS_END]) if (y > IS_END).any() else None}
        # breadth: share of stocks with a positive net mean, in-sample and out-of-sample
        pos_is = pos_oos = cnt_is = cnt_oos = 0
        for s in np.unique(sym_a):
            ms = sym_a == s
            for lab, mm in (("is", ms & (y <= IS_END)), ("oos", ms & (y > IS_END))):
                if mm.sum() >= 20:
                    mean_ = float(net[mm].mean())
                    per_sym_variant.setdefault(s, {}).setdefault(v, {})[lab] = (int(mm.sum()), mean_, float((net[mm] > 0).mean()))
                    if lab == "is":
                        cnt_is += 1; pos_is += mean_ > 0
                    else:
                        cnt_oos += 1; pos_oos += mean_ > 0
        e["breadth"] = {"is": [pos_is, cnt_is], "oos": [pos_oos, cnt_oos]}
        # daily portfolio: each day, every signal gets an equal share of capital (max 5 at once);
        # return per day on the capital = mean trade return x (signals used / 5)
        oo = y > IS_END
        if oo.any():
            dd = do[oo]; nn = net[oo]
            cap_days = 1.0 + float((~same[oo]).mean()) if d["kind"] == "btst" else 1.0
            order = np.argsort(dd, kind="stable")
            dd, nn = dd[order], nn[order]
            ud, start = np.unique(dd, return_index=True)
            daily = []
            for j, s0 in enumerate(start):
                s1 = start[j + 1] if j + 1 < len(start) else len(dd)
                xs = nn[s0:s1][:5]
                daily.append(xs.mean() * len(xs) / 5)
            daily = np.array(daily)
            eq = np.cumprod(1 + daily)
            dd_ = 1 - eq / np.maximum.accumulate(eq)
            e["oos_portfolio"] = {"trade_days": int(len(daily)), "mean_daily_pct": round(float(daily.mean()) * 100, 4),
                                  "pos_days": round(float((daily > 0).mean()), 3),
                                  "total_pct": round(float(eq[-1] - 1) * 100, 2), "max_drawdown_pct": round(float(dd_.max()) * 100, 2),
                                  "days_ge_1pct": round(float((daily >= 0.01).mean()), 3),
                                  # carried BTST trades tie the money up for two sessions: return per session of capital
                                  "capital_days_per_trade": round(cap_days, 3),
                                  "mean_daily_per_capital_pct": round(float(daily.mean()) / cap_days * 100, 4)}
        res["variants"][v] = e
    # rankings: chosen on in-sample net mean (min 300 trades), shown out-of-sample
    def isv(e):
        s = e["net"]["is"]
        return s["mean"] if s and s["n"] >= 300 else -1e9
    ranked = sorted(res["variants"], key=lambda v: isv(res["variants"][v]), reverse=True)
    res["ranking_is"] = {"intraday": [v for v in ranked if res["variants"][v]["kind"] == "intraday"][:15],
                         "btst": [v for v in ranked if res["variants"][v]["kind"] == "btst"][:15]}
    # per-stock: best variant in-sample (min 40 IS trades) and how it did out-of-sample
    best = {}
    for s, vv in per_sym_variant.items():
        for kind in ("intraday", "btst"):
            cands = [(x["is"][1], v) for v, x in vv.items() if "is" in x and x["is"][0] >= 40 and res["variants"][v]["kind"] == kind]
            if not cands:
                continue
            m, v = max(cands)
            o = vv[v].get("oos")
            best.setdefault(s, {})[kind] = {"variant": v, "is_n": vv[v]["is"][0], "is_mean": round(m * 100, 3),
                                            "is_win": round(vv[v]["is"][2], 3),
                                            "oos_n": o[0] if o else 0, "oos_mean": round(o[1] * 100, 3) if o else None,
                                            "oos_win": round(o[2], 3) if o else None}
    res["per_stock_best"] = best
    # selection-decay summary: how per-stock in-sample winners did out-of-sample
    dec = {}
    for kind in ("intraday", "btst"):
        xs = [b[kind] for b in best.values() if kind in b and b[kind]["oos_mean"] is not None]
        if xs:
            dec[kind] = {"stocks": len(xs), "is_mean_avg": round(float(np.mean([x["is_mean"] for x in xs])), 3),
                         "oos_mean_avg": round(float(np.mean([x["oos_mean"] for x in xs])), 3),
                         "oos_positive": sum(1 for x in xs if x["oos_mean"] > 0)}
    res["selection_decay"] = dec
    return res


def headline(res):
    """A compact view (tens of KB) for reading in a browser."""
    V = res["variants"]
    def slim(v):
        e = V[v]
        return {"v": v, "desc": e["desc"], "is": {k: e["net"]["is"][k] for k in ("n", "mean", "win")} if e["net"]["is"] else None,
                "oos": {k: e["net"]["oos"][k] for k in ("n", "mean", "win", "target_rate", "stop_rate", "t", "by_year")} if e["net"]["oos"] else None,
                "gross_oos": e["gross"]["oos"]["mean"] if e["gross"]["oos"] else None,
                "stress_oos": e["stress"]["oos"]["mean"] if e["stress"]["oos"] else None,
                "breadth": e["breadth"], "portfolio": e.get("oos_portfolio"), "same_day": e.get("same_day_share")}
    h = {k: res[k] for k in ("generated_at", "in_sample_to", "costs_pct", "slippage_pct_side", "stress_slippage_pct_side",
                             "trade_value", "overnight_excluded", "selection_decay")}
    h["n_symbols"] = len(res["stocks"])
    h["n_variants"] = len(V)
    h["top_is"] = {k: [slim(v) for v in vs] for k, vs in res["ranking_is"].items()}
    # top by out-of-sample too (for reference only: picking on OOS is hindsight)
    oos_rank = sorted([v for v in V if V[v]["net"]["oos"] and V[v]["net"]["oos"]["n"] >= 150],
                      key=lambda v: V[v]["net"]["oos"]["mean"], reverse=True)
    h["top_oos_hindsight"] = [slim(v) for v in oos_rank[:10]]
    h["share_variants_positive_oos"] = round(sum(1 for v in V if V[v]["net"]["oos"] and V[v]["net"]["oos"]["mean"] > 0) /
                                             max(1, sum(1 for v in V if V[v]["net"]["oos"])), 3)
    base_keys = ("hi_ge_1", "hi_ge_2", "up1_before_dn1", "dn1_before_up1", "next_hi_ge_1", "next_up1_before_dn1",
                 "next_dn1_before_up1", "gap_mean")
    h["stocks"] = {s: {**{k: m[k] for k in ("median_turnover_cr", "avg_range_pct", "from")},
                       "oos": {k: res["base_rates"].get(s, {}).get("oos", {}).get(k) for k in base_keys},
                       "best": res["per_stock_best"].get(s)}
                   for s, m in res["stocks"].items()}
    for s in ("ABB", "SCHAEFFLER"):
        if s in res["base_rates"]:
            h.setdefault("focus", {})[s] = {"base": res["base_rates"][s], "meta": res["stocks"].get(s), "best": res["per_stock_best"].get(s)}
    return h


def markdown(res, h):
    L = [f"# Intraday / BTST study — {res['generated_at']}", "",
         f"{h['n_symbols']} stocks, {h['n_variants']} rule variants. In-sample to {IS_END}, out-of-sample after. "
         f"Round-trip charges: intraday {res['costs_pct']['intraday']:.3f}%, BTST {res['costs_pct']['btst']:.3f}% "
         f"(₹{int(TRADE_VALUE):,} trade) + {SLIP*100:.2f}% slippage a side. Overnight moves beyond ±20% excluded: {res['overnight_excluded']}.", "",
         f"Share of variants with a positive out-of-sample net mean: {h['share_variants_positive_oos']:.0%}.", ""]
    for k in ("intraday", "btst"):
        L += [f"## Top {k} rules chosen in-sample → out-of-sample", "", "| Rule | IS n | IS net % | OOS n | OOS net % | OOS win | stress OOS % | stocks + (OOS) |", "|---|---|---|---|---|---|---|---|"]
        for x in h["top_is"][k]:
            i, o = x["is"] or {}, x["oos"] or {}
            L.append(f"| {x['v']} | {i.get('n','')} | {i.get('mean','')} | {o.get('n','')} | {o.get('mean','')} | {o.get('win','')} | "
                     f"{x['stress_oos']} | {x['breadth']['oos'][0]}/{x['breadth']['oos'][1]} |")
        L.append("")
    L += ["## Per-stock best rule (picked in-sample) — average in-sample vs out-of-sample", "", json.dumps(res["selection_decay"]), ""]
    return "\n".join(L)


def main():
    syms = study_symbols()
    print(f"Study stocks: {len(syms)}")
    local = os.environ.get("STUDY_LOCAL_PARQUET")              # tests: a local subset file
    if local:
        cache = local; rel = None
    else:
        rel = Rel()
        if not rel.priv.ok:
            print("No private-repo access: nothing to do."); return 0
        cache = extract(syms, rel, refresh=os.environ.get("STUDY_REFRESH") == "1")
        if cache is None:
            return 0
    trades, meta, base, excluded = study(cache, syms)
    res = summarise(trades, meta, base, excluded, syms)
    h = headline(res)
    md = markdown(res, h)
    out_local = os.environ.get("STUDY_OUT")
    if out_local:
        os.makedirs(out_local, exist_ok=True)
        json.dump(res, open(os.path.join(out_local, "results.json"), "w"), separators=(",", ":"))
        json.dump(h, open(os.path.join(out_local, "headline.json"), "w"), separators=(",", ":"))
        open(os.path.join(out_local, "summary.md"), "w").write(md)
    if rel is not None:
        rel.priv.put_bytes(f"{OUT_DIR}/results.json", json.dumps(res, separators=(",", ":")).encode(), "intraday study: results")
        rel.priv.put_bytes(f"{OUT_DIR}/headline.json", json.dumps(h, separators=(",", ":")).encode(), "intraday study: headline")
        rel.priv.put_bytes(f"{OUT_DIR}/summary.md", md.encode(), "intraday study: summary")
    print(f"Done: {len(res['stocks'])} stocks, {len(res['variants'])} variants, results written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
