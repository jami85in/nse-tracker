#!/usr/bin/env python3
"""
intraday_study.py — can the cycle stocks give 1–2% a day? A backtest on the
private 1-minute archive (scripts/minute_bars.py) of simple intraday and BTST
(buy any time today; sell later today if the target comes, else any time on the
next session) rules, after Zerodha charges and slippage.

Stocks: data/cycles/summary.json, grade STRONG whose walk-forward test held
("✓ held in latest test"), plus ABB and SCHAEFFLER (env STUDY_SYMBOLS overrides). Env STUDY_UNIVERSE=control:
each of those stocks' nearest-market-cap non-STRONG stock instead (output analysis/intraday_btst_control/).
Env STUDY_UNIVERSE=broad (selection-bias check, L16): a seeded random sample of NSE equities regardless of market
cap, not in the cycle or control lists (output analysis/intraday_btst_broad/; see broad_symbols()).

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
  * Corporate actions: history months are price-adjusted (splits/bonuses) to
    their fetch date and daily files are not; demergers are never adjusted. NSE
    price bands cap a real open at ±20% of the previous close, so an opening
    jump beyond that (1.5% slack for the 15:29-minute close) is a corporate
    action / demerger / relisting; so is a 1:4, 1:5 or 1:10 bonus ratio inside
    the unadjusted daily files. Earlier prices are scaled by its factor (so the
    200-day average and prevC stay right) and that night is left out (counted).
    Real circuit gaps (exactly ±20%) are kept.
  * Sessions: the market calendar is the union of the stocks' trading days;
    "next session" means the next calendar session (a stock missing a day is
    not linked across it). Short/irregular sessions (Muhurat trading inside
    09:15-15:29, exchange halts) are dropped. Single-minute bad prints (close
    >10% from the 11-minute median) are removed and wicks clipped there.
Output (PRIVATE repo): analysis/intraday_btst/results.json, headline.json,
summary.md. Logs print counts only. Data cache: private release
"study-cache" (the extracted subset, so a re-run downloads only new files).
"""
import datetime as dt, hashlib, io, json, math, os, sys, time, urllib.error, urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
# Universe: "cycle" (default: STRONG cycle stocks that held + ABB, SCHAEFFLER) or "control" (each cycle stock's
# nearest-market-cap non-STRONG stock from the same screen) -> separate output folder, for a like-for-like comparison.
UNIVERSE = (os.environ.get("STUDY_UNIVERSE") or "cycle").strip().lower()
if UNIVERSE not in ("cycle", "control", "broad"):
    sys.exit(f"STUDY_UNIVERSE must be 'cycle', 'control' or 'broad', not {UNIVERSE!r}")
OUT_DIR = {"control": "analysis/intraday_btst_control", "broad": "analysis/intraday_btst_broad"}.get(UNIVERSE, "analysis/intraday_btst")
if os.environ.get("STUDY_THROUGH") and os.environ.get("STUDY_THROUGH") != "0.0005":
    # sensitivity runs with a different limit-fill threshold go to their own folder
    OUT_DIR += "_through" + os.environ["STUDY_THROUGH"].replace(".", "")
CONTROL_PAIRS = {}               # cycle stock -> [control stock, mcap cr, control mcap cr] (control universe only)
WORK = os.environ.get("STUDY_WORK", "/tmp/study")
NMIN = 375                       # 09:15 .. 15:29
M0930, M1100, M1300, M1520, M1525 = 14, 105, 225, 365, 370
IS_END = 2022                    # in-sample through this year
# Statistics (L06): the OOS 95% CI comes from a circular moving-block bootstrap over market days (trades on one day
# move together; 5-session blocks also cover overlapping holds of up to 5 sessions). Seeded, so re-runs agree.
BOOT_REPS, BOOT_BLOCK, BOOT_SEED = 1000, 5, 20261128
# Walk-forward folds (train_end, test_from, test_to): rank on years <= train_end, test on the later years.
# The last fold is the main IS/OOS split.
WF_FOLDS = ((2020, 2021, 2022), (IS_END, IS_END + 1, 9999))
# Portfolio (L07): capital split into PORT_K equal slots; a trade holds its slot from the entry session through its
# exit session (free again the next session); that day's signals beyond the free slots are skipped, in a neutral
# seeded order (not alphabetical). P&L is booked on the exit session (no mark-to-market of carried trades).
PORT_K = int(os.environ.get("STUDY_SLOTS", "5"))
PORT_SEED = 20261128
FD_RATE = 0.07                   # the owner's benchmark: a 7% bank deposit
PORT_CAL = {}                    # "days": market-session ordinals (int64 days since 1970), filled by study()
TRADE_VALUE = 100000.0
SLIP, SLIP_STRESS = 0.0005, 0.0015
# Liquidity-scaled slippage (a third, reported column "net_liq"; rankings stay on the flat 0.05%):
# per side = SLIP * sqrt(₹100 cr / trailing median daily turnover), clipped to [0.02%, 0.30%].
# Turnover = median of the 60 sessions BEFORE the entry day (known at entry; needs >= 20, else the cap).
# ₹300 cr -> 0.029%, ₹100 cr -> 0.05%, ₹25 cr -> 0.10%, ₹9 cr -> 0.17%, ≤ ₹2.8 cr -> 0.30%.
LIQ_REF, LIQ_MIN, LIQ_MAX, LIQ_WIN, LIQ_MINN = 100e7, 0.0002, 0.003, 60, 20
SLIP_LIQ = {}                    # symbol -> (date ordinals, slippage per side), filled by study()
# Robustness (L08): a stock whose processing raises is left out (its partial trades rolled back) and counted; more
# failures than MAX_FAIL_SHARE of the stocks (min 2) means a systematic bug: stop before writing any results.
RUN_INFO = {"stocks_failed": 0}
MAX_FAIL_SHARE = 0.10


def liq_slip(turnover):
    """Per-day slippage per side from daily turnover (₹), using only the sessions before each day."""
    tv = np.asarray(turnover, float)
    out = np.full(len(tv), LIQ_MAX)
    for i in range(len(tv)):
        w = tv[max(0, i - LIQ_WIN):i]
        if len(w) >= LIQ_MINN:
            med = float(np.median(w))
            out[i] = LIQ_MAX if med <= 0 else min(LIQ_MAX, max(LIQ_MIN, SLIP * math.sqrt(LIQ_REF / med)))
    return out


def row_slip(sym, dord):
    """Liquidity slippage for trades of `sym` entered on date ordinals `dord` (flat SLIP if unknown)."""
    if sym not in SLIP_LIQ:
        return np.full(len(dord), SLIP)
    d_, s_ = SLIP_LIQ[sym]
    j = np.clip(np.searchsorted(d_, dord), 0, len(d_) - 1)
    return np.where(d_[j] == dord, s_[j], SLIP)
# Corporate actions. NSE price bands cap a real open at ±20% of the previous official close (VWAP of the last
# 30 min); our prevC is the 15:29 minute close, hence 1.5% slack. Beyond the band = not a market move.
BAND_LO, BAND_HI = 0.785, 1.215
CA_FACTORS = (1/2, 1/3, 2/3, 1/4, 1/5, 2/5, 1/10, 1/6, 1/8, 3/4, 4/5, 5/6, 10/11, 2.0, 5.0, 10.0)
KNOWN_CA = {"VEDL": ("2026-04-30",)}   # in-band demerger opens (Kite never adjusts demergers): forced corporate-action nights
CA_TOL = 0.04                    # snap an out-of-band ratio to a standard factor within 4%, else use the ratio itself
BONUS_INBAND, BONUS_TOL = (4/5, 5/6, 10/11), 0.015   # 1:4 / 1:5 / 1:10 bonus: only in the unadjusted daily files
SPIKE = 0.10                     # a minute whose close is >10% from its 11-minute median is a bad print


def ca_events(days, O0, close, consec, unadj_from=None):
    """Opening jumps that cannot be market moves. Returns (factor per row, event mask): rows before an event
    are multiplied by its factor. Out of band (consecutive sessions, or a standard factor across a data hole),
    or a 1:4/1:5/1:10 bonus ratio on/after `unadj_from` (first unadjusted daily file)."""
    n = len(days)
    f, ev = np.ones(n), np.zeros(n, bool)
    if n < 2:
        return f, ev
    r = np.r_[np.nan, O0[1:] / close[:-1]]
    fin = np.isfinite(r) & (r > 0)
    rr = np.where(fin, r, 1.0)
    cf = np.array(CA_FACTORS)
    err = np.abs(rr[:, None] / cf[None, :] - 1)
    j = err.argmin(1)
    snap = np.where(err[np.arange(n), j] <= CA_TOL, cf[j], np.nan)
    out = fin & ((rr < BAND_LO) | (rr > BAND_HI))
    ev = out & (consec | np.isfinite(snap))
    if unadj_from is not None:
        late = days >= np.datetime64(unadj_from, "D")
        bon = np.zeros(n, bool)
        for b in BONUS_INBAND:
            bon |= np.abs(rr / b - 1) <= BONUS_TOL
        ev |= fin & ~out & late & bon & consec
    f = np.where(ev, np.where(np.isfinite(snap), snap, rr), 1.0)
    return f, ev
# A buy limit (dip / fall entry) or a limit target counts as filled only if a print goes THROUGH the level by
# this fraction (a print exactly at the level may leave a queued order unfilled). Stops and the ORB stop-buy
# trigger on touch. 0 = fill on touch (sensitivity check).
THROUGH = float(os.environ.get("STUDY_THROUGH", "0.0005"))


# ── charges (Zerodha's current schedule, checked 28 Nov 2026; applied to all years, as the decision-relevant
# cost today). Same-day sale (MIS, or CNC squared off the same session) = intraday; carried = delivery, incl. the
# DP charge (₹13 + GST per scrip per sell day; Zerodha also charges it on BTST sells). STT/stamp use the buy value. ──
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
def control_symbols(stocks, cycle):
    """Control universe: for each cycle stock (largest first), the not-yet-used stock of the same screened list
    (data/cycles: market cap >= Rs 3,000 cr today) whose grade is not STRONG and whose market cap is nearest on a
    log scale. Same screen = same survivorship, so cycle - control isolates what the cycle grade adds."""
    cap = {x["symbol"]: float(x["mcap_cr"]) for x in stocks if x.get("mcap_cr")}
    pool = sorted(x["symbol"] for x in stocks if x.get("grade") != "STRONG" and x["symbol"] in cap and x["symbol"] not in cycle)
    CONTROL_PAIRS.clear()
    for c in sorted((c for c in cycle if c in cap), key=lambda c: (-cap[c], c)):
        if not pool:
            break
        j = min(range(len(pool)), key=lambda k: (abs(math.log(cap[pool[k]] / cap[c])), pool[k]))
        CONTROL_PAIRS[c] = [pool[j], round(cap[c]), round(cap[pool[j]])]
        pool.pop(j)
    return sorted(v[0] for v in CONTROL_PAIRS.values())


BROAD_N = int(os.environ.get("STUDY_BROAD_N") or 150)
BROAD_SEED = "20261129"
BROAD_MIN_TURNOVER_CR = float(os.environ.get("STUDY_BROAD_MIN_TURNOVER_CR") or 0.5)


def broad_symbols(exclude):
    """Broad universe (L16 selection-bias check): NSE equities regardless of market cap, from the public daily-candle
    list (data/backtest/raw_ohlc = stocks listed when it was fetched in 2026, so stocks delisted before then are still
    missing), listed by Sep 2020 (first daily candle <= 2020-09-30), not ETFs, average turnover today >= Rs 0.5 cr a day
    (so the minute grid is not mostly empty days), and not in the cycle or control lists. The sample takes the
    BROAD_N symbols with the smallest seeded hash: reproducible, and a symbol joining or leaving the pool changes at
    most one pick (the cache key is the symbol list)."""
    import glob
    meta = json.load(open("data/symbols_meta.json"))
    pool = []
    for f in sorted(glob.glob("data/backtest/raw_ohlc/*.json")):
        s = os.path.basename(f)[:-5]
        m = meta.get(s) or {}
        if s in exclude or m.get("is_etf") or m.get("is_etf_nse"):
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not d or d[0].get("date", "9999") > "2020-09-30":
            continue
        if (m.get("avg_volume") or 0) * float(d[-1].get("close") or 0) / 1e7 < BROAD_MIN_TURNOVER_CR:
            continue
        pool.append(s)
    pick = sorted(pool, key=lambda s: hashlib.sha256(f"{BROAD_SEED}:{s}".encode()).hexdigest())[:BROAD_N]
    print(f"Broad pool: {len(pool)} stocks; sampled {len(pick)}.")
    return sorted(pick)


def study_symbols():
    env = os.environ.get("STUDY_SYMBOLS", "").strip()
    if env:
        return sorted({s.strip().upper() for s in env.replace(",", " ").split() if s.strip()})
    s = json.load(open("data/cycles/summary.json"))
    syms = sorted({x["symbol"] for x in s["stocks"] if x.get("grade") == "STRONG" and x.get("wf_worked")} | {"ABB", "SCHAEFFLER"})
    if UNIVERSE == "broad":
        ctl = control_symbols(s["stocks"], set(syms))
        CONTROL_PAIRS.clear()
        return broad_symbols(set(syms) | set(ctl))
    return control_symbols(s["stocks"], set(syms)) if UNIVERSE == "control" else syms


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
        # _req: the key never follows a redirect
        req = self.priv._req(url, dict(self.hdr, **(headers or {})), data=data, method=method)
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
    have, parts, cached = set(), {s: [] for s in syms}, {}
    ca = next((a for a in rel_api.assets(cache_rel) if a["name"] == cache_name), None)
    if ca and not refresh:
        rel_api.download(ca, cache_path)
        pf = pq.ParquetFile(cache_path)
        md = pf.schema_arrow.metadata or {}
        have = set(json.loads(md.get(b"sources", b"[]")))
        # symbol -> row group; the cached candles are read one stock at a time, and only if the cache is rewritten
        # (holding all ~90M cached rows in memory took ~5 GB, even on runs with no new source file)
        for i in range(pf.num_row_groups):
            if pf.metadata.row_group(i).num_rows:
                cached[pf.read_row_group(i, columns=["symbol"]).column(0)[0].as_py()] = i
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
        cpf = pq.ParquetFile(cache_path) if cached else None
        for s in syms:
            if s in cached:
                parts[s].insert(0, cpf.read_row_group(cached[s]))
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
    # corrupt old candles (zero / missing prices) are dropped; high/low made consistent with open/close
    px = df[["open", "high", "low", "close"]]
    df = df[np.isfinite(px).all(axis=1) & (px > 0).all(axis=1)].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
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
    # single-minute bad prints: close > SPIKE from the 11-minute median -> dropped (carried); wicks clipped there
    med = pd.DataFrame(G["close"].T).rolling(11, center=True, min_periods=3).median().values.T
    with np.errstate(invalid="ignore"):
        bad = np.abs(G["close"] / med - 1) > SPIKE
        for f in ("open", "high", "low", "close"):
            G[f][bad] = np.nan
        hi_cap, lo_cap = med * (1 + SPIKE), med * (1 - SPIKE)
        oc_hi, oc_lo = np.fmax(G["open"], G["close"]), np.fmin(G["open"], G["close"])
        G["high"] = np.where(G["high"] > np.fmax(hi_cap, oc_hi), np.fmax(hi_cap, oc_hi), G["high"])
        G["low"] = np.where(G["low"] < np.fmin(lo_cap, oc_lo), np.fmin(lo_cap, oc_lo), G["low"])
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
            "turnover": turnover, "spikes": int(bad.sum())}


# ── trade engine (vectorised over days) ──────────────────────────────────────
def first_hit(H, L, O, start, T, S):
    """For each row, scan minutes >= start[row]: target level T[row] (high >= T) and stop S[row]
    (low <= S). Returns (exit_price, kind) with kind 1 = target, -1 = stop, 0 = neither.
    A target needs a print THROUGH it (H >= T*(1+THROUGH)) and fills at T - a resting limit gets its own
    price - except at the first scanned bar or a session's first bar (order placed then / opening auction),
    where a bar opening beyond it fills at its open. A stop fills at S, or at the open of a bar opening below
    it. Same minute: stop first, unless the bar opened at/above the target."""
    n, m = H.shape
    idx = np.arange(m)[None, :]
    live = idx >= start[:, None]
    tgt = live & (H >= T[:, None] * (1 + THROUGH)) if T is not None else np.zeros_like(live)
    stp = live & (L <= S[:, None]) if S is not None else np.zeros_like(live)
    big = m + 1
    ti = np.where(tgt.any(1), tgt.argmax(1), big)
    si = np.where(stp.any(1), stp.argmax(1), big)
    px = np.full(n, np.nan); kind = np.zeros(n, int)
    r = np.arange(n)
    gap_t = np.zeros(n, bool)
    if T is not None:            # a bar that opened at/above the target traded there before any low
        gap_t = (ti == si) & (ti < big) & (O[r, np.minimum(ti, m - 1)] >= T)
    s_first = (si <= ti) & (si < big) & ~gap_t
    t_first = ((ti < si) & (ti < big)) | gap_t
    if S is not None:
        o_at = O[r, np.minimum(si, m - 1)]
        px = np.where(s_first, np.minimum(S, o_at), px)
        kind = np.where(s_first, -1, kind)
    if T is not None:
        o_at = O[r, np.minimum(ti, m - 1)]
        gap_ok = (ti == start) | (ti == 0)          # order just placed, or the session's opening price
        px = np.where(t_first, np.where(gap_ok, np.maximum(T, o_at), T), px)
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
    if exit_min < 0:                                             # sell at the next session's opening price
        px1 = O1[:, 0].copy()
        k1 = np.zeros(len(rows), int)
        if T:
            k1 = np.where(px1 >= tl, 1, k1)
        if S:
            k1 = np.where(px1 <= sl, -1, k1)
    else:
        px1, k1 = first_hit(H1[:, :exit_min + 1], L1[:, :exit_min + 1], O1[:, :exit_min + 1],
                            np.zeros(len(rows), int), tl, sl)
        px1 = np.where(k1 == 0, C1[:, exit_min], px1)
    px = np.where(same, px0, px1)
    kind = np.where(same, k0, k1)
    return px / entry_px - 1, kind, same


def run_hold(g, rows, entry_px, entry_min, T, S, H):
    """Big-fall rules: bought on day t at entry_px (after minute entry_min); sell when the target or
    stop comes - later that day (intraday charges) or on any of the next H sessions (delivery
    charges; a gap beyond either level fills at the open) - else at 15:20 on the H-th session."""
    n = len(rows)
    px = np.full(n, np.nan); kind = np.zeros(n, int); day = np.full(n, -1)
    tl = entry_px * (1 + T) if T else None
    sl = entry_px * (1 - S) if S else None
    for d in range(H + 1):
        open_ = day < 0
        if not open_.any():
            break
        rr = rows + d
        last = d == H
        hi = M1520 + 1 if last else NMIN
        start = entry_min + 1 if d == 0 else np.zeros(n, int)
        p_, k_ = first_hit(g["H"][rr, :hi], g["L"][rr, :hi], g["O"][rr, :hi], start, tl, sl)
        hit = open_ & (k_ != 0)
        px = np.where(hit, p_, px); kind = np.where(hit, k_, kind); day = np.where(hit, d, day)
        if last:
            rest = day < 0
            px = np.where(rest, g["C"][rr, M1520], px); day = np.where(rest, d, day)
    return px / entry_px - 1, kind, day == 0, day


# ── rules ────────────────────────────────────────────────────────────────────
TARGETS = [0.01, 0.015, 0.02]
DROP_LEVELS = [0.03, 0.04, 0.05]          # the owner's "falls 3–5% in a day"
D_TARGETS = [0.02, 0.03]
D_STOPS = [0.03, 0.05, None]
D_HOLDS = [1, 3, 5]                       # sessions after the buy day
I_STOPS = [0.005, 0.01, 0.015, None]
B_TARGETS = [0.01, 0.015, 0.02]
B_STOPS = [0.01, 0.02, None]
# next-day time exit if neither target nor stop came; -1 = sell at the next session's opening price (pre-open
# auction / market order at 09:15: the classic BTST that takes only the overnight gap; no-stop variants only)
B_EXITS = [(-1, "09:15 open"), (M1100, "11:00"), (M1520, "15:20")]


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
        hit = g["L"][:, 1:M1300 + 1] <= lvl[:, None] * (1 - THROUGH)   # from 09:16 (the open bar itself is the reference)
        any_ = hit.any(1)
        k = hit.argmax(1) + 1
        fill = lvl                                              # resting limit (placed at 09:15) fills at its price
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
        f["in season (look-ahead)"] = (np.isin(mon, list(season_months)), "Month inside the stock's cycle season (uses the full-history cycle fit: look-ahead)")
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
def market_moves(pf, cal=None):
    """date -> median move (to 15:25, vs the previous close) across the study stocks: tells a
    market-wide fall from a stock-specific one (only used for 15:25 buys, when it is known).
    If `cal` (a dict) is given it is filled with date -> True for a regular session: enough stocks with
    >= 60 bars, median first bar <= 09:45 and median last bar >= 15:15 (drops Muhurat / halted days)."""
    per, fl, nsym = {}, {}, 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["time", "close"])
        if not t.num_rows:
            continue
        df = t.to_pandas()
        tt = df["time"].dt.tz_convert("Asia/Kolkata")
        df["d"] = tt.dt.tz_localize(None).dt.normalize()
        df["m"] = tt.dt.hour * 60 + tt.dt.minute - (9 * 60 + 15)
        df = df[(df["m"] >= 0) & (df["m"] < NMIN) & np.isfinite(df["close"]) & (df["close"] > 0)]
        n = df.groupby("d").size()
        dc = df.groupby("d")["close"].last()
        c25 = df[df["m"] <= M1525].groupby("d")["close"].last().reindex(dc.index)
        ok = n[n >= 60].index
        nsym += 1
        if cal is not None:
            mm = df.groupby("d")["m"].agg(["min", "max"]).reindex(ok)
            for d, a, b in zip(mm.index, mm["min"].values, mm["max"].values):
                fl.setdefault(np.datetime64(d, "D"), []).append((a, b))
        dc, c25 = dc.reindex(ok), c25.reindex(ok)
        r = c25 / dc.shift(1)
        r = r[np.isfinite(r) & (r >= BAND_LO) & (r <= BAND_HI)] - 1
        for d, v in r.items():
            per.setdefault(np.datetime64(d, "D"), []).append(float(v))
    if cal is not None:
        need = max(1, min(10, math.ceil(0.2 * nsym)))
        for d, v in fl.items():
            a = np.array(v, float)
            cal[d] = bool(len(v) >= need and np.median(a[:, 0]) <= 30 and np.median(a[:, 1]) >= 360)
    return {d: float(np.median(v)) for d, v in per.items() if len(v) >= 10}


def _compact(years, dord, ret, kind):
    """Trade arrays held until summarise: int16 year, int32 date, float64 return (exact), int8 exit kind."""
    return years.astype(np.int16), dord.astype(np.int32), ret, kind.astype(np.int8)


def study(cache_path, syms):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(cache_path)
    cal = {}
    mkt = market_moves(pf, cal)
    calendar = np.array(sorted(d for d, ok in cal.items() if ok), dtype="datetime64[D]")
    PORT_CAL["days"] = calendar.astype("int64")
    # first unadjusted (daily) file: bonus-like in-band jumps from then on are corporate actions
    unadj_from = os.environ.get("STUDY_UNADJ_FROM") or None
    if not unadj_from:
        import re
        srcs = json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]"))
        dl = sorted(s[7:17] for s in srcs if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
        unadj_from = dl[0] if dl else None
    seas = seasons()
    trades = {}          # variant -> list of (sym, year, date_ordinal, gross, kind)
    meta = {}
    base = {}
    excluded_overnight = 0
    failed = 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        if not t.num_rows:
            continue
        sym, ex0 = None, excluded_overnight
        mark = {v_: (len(d_["rows"]), len(d_.get("held", []))) for v_, d_ in trades.items()}
        try:
            sym = t.column("symbol")[0].as_py()
            g = grid(t)
            del t
            if g is not None:                                     # regular market sessions only (no Muhurat / halted days)
                kd = np.isin(g["days"], calendar)
                g = {k: (v[kd] if isinstance(v, np.ndarray) else v) for k, v in g.items()} if kd.any() else None
            if g is None or len(g["days"]) < 120:
                continue
            days = g["days"]
            years = days.astype("datetime64[Y]").astype(int) + 1970
            dord = days.astype("int64")
            ci = np.searchsorted(calendar, days)
            prev_ok = np.r_[False, np.diff(ci) == 1]             # previous row is the previous market session
            # corporate actions: scale earlier prices by the factor; that night is not a tradeable move
            fct, ev = ca_events(days, g["O"][:, 0], g["C"][:, -1], prev_ok, unadj_from)
            for d_ in KNOWN_CA.get(sym, ()):                    # known demerger inside the +-21.5% band
                j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
                if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
                    ev[j_] = True; fct[j_] = float(g["O"][j_, 0] / g["C"][j_ - 1, -1])
            if ev.any():
                mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
                for k_ in ("O", "H", "L", "C"):
                    g[k_] = g[k_] * mult[:, None]
            prev_ok &= ~ev
            excluded_overnight += int(ev.sum())
            C, O, H, L = g["C"], g["O"], g["H"], g["L"]
            close = C[:, -1]
            prevC = np.r_[np.nan, close[:-1]]
            prevC = np.where(prev_ok, prevC, np.nan)
            # liquidity: median daily traded value, last 250 sessions
            tv = g["turnover"][-250:]
            meta[sym] = {"days": int(len(days)), "from": str(days[0]), "to": str(days[-1]),
                         "median_turnover_cr": round(float(np.median(tv)) / 1e7, 2),
                         "median_bars": int(np.median(g["nbars"][-250:])),
                         "avg_range_pct": round(float(np.nanmean((H.max(1) - L.min(1)) / O[:, 0])) * 100, 2),
                         "ca_events": [[str(days[j]), round(float(fct[j]), 4)] for j in np.where(ev)[0]],
                         # real-looking gaps beyond 15% that were KEPT (circuits; also an in-band demerger would show here)
                         "big_gaps_kept": [[str(days[j]), round(float(O[j, 0] / prevC[j]), 4)] for j in np.where(np.abs(O[:, 0] / prevC - 1) > 0.15)[0]],
                         "spike_bars": g["spikes"], "unlinked_days": int((~np.r_[True, np.diff(ci) == 1]).sum())}
            sl_ = liq_slip(g["turnover"])
            SLIP_LIQ[sym] = (dord, sl_)
            meta[sym]["liq_slip_pct_side_now"] = round(float(sl_[-1]) * 100, 3)
            meta[sym]["liq_slip_pct_side_median"] = round(float(np.median(sl_)) * 100, 3)
            ccr = close / prevC - 1                                # close-to-close day (NaN when not linked)
            meta[sym]["cc_by_year"] = {int(yy): [int(np.isfinite(ccr[years == yy]).sum()), round(float(np.nansum(ccr[years == yy])), 6)]
                                       for yy in np.unique(years)}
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
                          "open_to_close_mean": round(float(np.mean(close[yrs] / O0[yrs] - 1)) * 100, 3),
                          # buy-and-hold drift: mean close-to-close day (linked previous session, no corporate action)
                          "cc_mean": round(float(np.nanmean(close[yrs] / prevC[yrs] - 1)) * 100, 4) if np.isfinite(prevC[yrs]).any() else None,
                          "cc_n": int(np.isfinite(prevC[yrs]).sum())}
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
                            (sym, *_compact(years[rows_], dord[rows_], ret, kind), np.full(len(rows_), COST["intraday"]), np.ones(len(rows_), bool)))
            # ---- BTST (owner's definition): buy any time today; sell later today if the target/stop comes,
            # else any time on the next session (target/stop from its open, else a fixed time) ----
            ok_next = nxt_ok                                       # next row is the next session, no corporate action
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
                if not len(rows_):          # no whole-history count gate: it would use future signals
                    continue
                for xm, xl in B_EXITS:
                    for T in B_TARGETS:
                        for S in B_STOPS:
                            if xm < 0 and S is not None:   # open exit: only the no-stop variants (keeps the count down)
                                continue
                            ret, kind, same = run_btst(g, rows_, epx[rows_], emin[rows_], T, S, xm)
                            cost = np.where(same, COST["intraday"], COST["btst"])
                            v = f"B{en[1:]} | +{T*100:g}% / {('−%g%%' % (S*100)) if S else 'no stop'} | else next day {xl}"
                            tb_ = trades.setdefault(v, {"desc": f"BTST: {desc}; sell the same day if the target/stop comes, else next day",
                                                        "kind": "btst", "T": T, "S": S, "exit": xl, "rows": [], "held": []})
                            tb_["rows"].append((sym, *_compact(years[rows_], dord[rows_], ret, kind), cost, same))
                            tb_["held"].append((~same).astype(np.int8))   # sessions carried: 0 = sold the buy day, 1 = next session
            # ---- big falls (owner: "when the stock falls 3–5% in a day"): buy the fall, sell at +2/3% ----
            Cd = C[:, -1]
            ma200 = np.full(len(days), np.nan)
            if len(days) > 201:
                cs = np.cumsum(np.r_[0.0, Cd])
                idx = np.arange(200, len(days))
                ma200[idx] = (cs[idx] - cs[idx - 200]) / 200.0          # average of the 200 sessions before today
            up = prevC > ma200
            dn = prevC < ma200
            mon = days.astype("datetime64[M]").astype(int) % 12 + 1
            smon = seas.get(sym)
            insea = np.isin(mon, list(smon)) if smon else np.zeros(len(days), bool)
            mk = np.array([mkt.get(d_, np.nan) for d_ in days])
            P25 = C[:, M1525]
            r25 = P25 / prevC - 1
            dentries = {}
            flt = (("", None, ""), (" up200", up, ", stock above its 200-day average"),
                   (" dn200", dn, ", stock below its 200-day average"),
                   (" season (look-ahead)", insea, ", inside its cycle season (look-ahead)"))
            for X in DROP_LEVELS:
                lvl = prevC * (1 - X)
                hit = L[:, :M1525 + 1] <= lvl[:, None] * (1 - THROUGH)
                any_ = hit.any(1) & ~np.isnan(prevC)
                kk = hit.argmax(1)
                fill = np.where(kk == 0, np.minimum(lvl, O[:, 0]), lvl)   # opening auction below it: the open; later: resting limit
                base_desc = f"Limit buy {X*100:g}% below yesterday's close (any time to 15:25; opens below = buy at the open)"
                for fn, fm, fd in flt:
                    dentries[f"D-fall{X*100:g}{fn}"] = (any_ if fm is None else any_ & fm, fill, kk, base_desc + fd)
            for X in (0.03, 0.05):
                m_ = r25 <= -X
                d0 = f"Down ≥{X*100:g}% at 15:25: buy at 15:25"
                for fn, fm, fd in flt + ((" market", mk <= -0.015, ", market-wide fall (median study stock ≤ −1.5%)"),
                                         (" own", mk > -0.005, ", the stock fell on its own (median study stock > −0.5%)")):
                    dentries[f"D-close{X*100:g}{fn}"] = (m_ if fm is None else m_ & fm, P25, np.full(len(days), M1525), d0 + fd)
            # second day: the stock CLOSED >= X% down (15:29 vs the close before, known overnight); buy the next session
            # at 09:30 - at any price, or only if it then trades above the fall day's close ("the fall has stopped")
            dret = Cd / prevC - 1
            P30 = C[:, M0930]
            for X in (0.03, 0.05):
                fell = np.r_[False, dret[:-1] <= -X] & prev_ok
                d0 = f"Closed ≥{X*100:g}% down on the previous session: buy at 09:30"
                dentries[f"D-next{X*100:g}"] = (fell, P30, np.full(len(days), M0930), d0)
                dentries[f"D-next{X*100:g} confirmed"] = (fell & (P30 > prevC), P30, np.full(len(days), M0930),
                                                          d0 + " only if above the fall day's close by then")
            for H in D_HOLDS:
                okH = np.ones(len(days), bool)
                for k_ in range(H):
                    okH &= np.r_[nxt_ok[k_:], np.zeros(k_, bool)]
                for en, (mask, epx, emin, desc) in dentries.items():
                    m_ = mask & okH & ~np.isnan(epx) & ~np.isnan(prevC)
                    rows_ = np.where(m_)[0]
                    if not len(rows_):
                        continue
                    for T in D_TARGETS:
                        for S in D_STOPS:
                            ret, kind, same, dheld = run_hold(g, rows_, epx[rows_], emin[rows_], T, S, H)
                            cost = np.where(same, COST["intraday"], COST["btst"])
                            v = f"{en} | +{T*100:g}% / {('−%g%%' % (S*100)) if S else 'no stop'} | hold ≤{H} day{'s' if H > 1 else ''}"
                            tv_ = trades.setdefault(v, {"desc": f"{desc}; sell at the target/stop, else at 15:20 on session {H}",
                                                        "kind": "fall", "T": T, "S": S, "hold": H, "rows": [], "held": []})
                            tv_["rows"].append((sym, *_compact(years[rows_], dord[rows_], ret, kind), cost, same))
                            tv_["held"].append(dheld.astype(np.int8))                 # sessions carried (0 = sold on the buy day)
        except Exception as e:                                # one bad stock must not kill the run: roll it back
            failed += 1
            import traceback
            ln_ = traceback.extract_tb(e.__traceback__)[-1].lineno
            print(f"::warning::a stock could not be processed ({type(e).__name__} at line {ln_}); left out ({failed} so far)")
            for v_ in list(trades):
                if v_ not in mark:
                    del trades[v_]
                    continue
                del trades[v_]["rows"][mark[v_][0]:]
                if "held" in trades[v_]:
                    del trades[v_]["held"][mark[v_][1]:]
            for dct in (meta, base, SLIP_LIQ):
                dct.pop(sym, None)
            excluded_overnight = ex0
            if failed > max(2, MAX_FAIL_SHARE * pf.num_row_groups):
                raise RuntimeError(f"{failed} stocks failed: stopping before any results are written") from e
            continue
        print(f"  {i + 1}/{pf.num_row_groups} stocks done", flush=True)
    RUN_INFO["stocks_failed"] = failed
    if failed:
        print(f"{failed} stock(s) left out after errors.")
    return trades, meta, base, excluded_overnight


def _fin(x, d):
    return round(float(x), d) if x is not None and np.isfinite(x) else None


def drift(meta, base):
    """Buy-and-hold benchmark of the study stocks (pooled stock-days): mean close-to-close day by year and IS/OOS,
    plus open->close (intraday) and 15:25->next open (overnight). Long-only rules should beat these, not just 0."""
    yr = {}
    for m in meta.values():
        for yy, (n_, s_) in (m.get("cc_by_year") or {}).items():
            a = yr.setdefault(int(yy), [0, 0.0]); a[0] += n_; a[1] += s_
    def pool(sel):
        n_ = sum(v[0] for y_, v in yr.items() if sel(y_)); s_ = sum(v[1] for y_, v in yr.items() if sel(y_))
        return round(s_ / n_ * 100, 4) if n_ else None
    out = {"cc_by_year_pct": {y_: [v[0], round(v[1] / v[0] * 100, 4) if v[0] else None] for y_, v in sorted(yr.items())},
           "cc_is_pct": pool(lambda y_: y_ <= IS_END), "cc_oos_pct": pool(lambda y_: y_ > IS_END)}
    for lab in ("is", "oos"):
        for k, kk in (("open_to_close_mean", "o2c"), ("gap_mean", "gap1525")):
            xs = [(b[lab]["days"], b[lab][k]) for b in base.values() if lab in b and b[lab].get(k) is not None and b[lab].get("days")]
            out[f"{kk}_{lab}_pct"] = round(sum(n_ * v for n_, v in xs) / sum(n_ for n_, _ in xs), 4) if xs else None
    return out


def block_weights(D, reps=None, block=None, seed=None):
    """reps x D day counts of a circular moving-block bootstrap over D market days (seeded)."""
    reps, block, seed = reps or BOOT_REPS, block or BOOT_BLOCK, BOOT_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    nb = -(-D // block)
    idx = (rng.integers(0, D, size=(reps, nb))[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :D] % D
    W = np.zeros((reps, D))
    for r in range(reps):
        W[r] = np.bincount(idx[r], minlength=D)
    return W


def oos_inference(boot_in):
    """variant -> {ci95: block-bootstrap 95% CI of the OOS net mean (%), t_cl: date-clustered t, days}.
    boot_in: variant -> (date ordinals, net sum per date, trades per date). All variants share one set of resampled
    days, so the whole grid costs two matrix products."""
    if not boot_in:
        return {}
    cal = np.unique(np.concatenate([x[0] for x in boot_in.values()]))
    vs = list(boot_in)
    Sm = np.zeros((len(vs), len(cal))); Nm = np.zeros((len(vs), len(cal)))
    for j, v in enumerate(vs):
        ud, s, c = boot_in[v]
        ix = np.searchsorted(cal, ud)
        Sm[j, ix] = s; Nm[j, ix] = c
    W = block_weights(len(cal))
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (W @ Sm.T) / (W @ Nm.T)                         # reps x variants: resampled OOS means
    out = {}
    for j, v in enumerate(vs):
        n_ = Nm[j].sum(); m = Sm[j].sum() / n_
        dd = Nm[j] > 0; k = int(dd.sum())
        r_ = Sm[j][dd] - m * Nm[j][dd]
        se = math.sqrt(k / (k - 1) * float((r_ ** 2).sum())) / n_ if k > 1 else float("nan")
        b = B[:, j]; b = b[np.isfinite(b)]
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
        out[v] = {"ci95": [_fin(lo * 100, 4), _fin(hi * 100, 4)], "t_cl": _fin(m / se, 2) if se > 0 else None, "days": k}
    return out


def multiple_testing(res):
    """How many 'significant' OOS winners chance alone would give. Tested = variants without look-ahead and with
    >= 50 OOS trades. With no real edge about 2.5% would still show a 95% CI above 0 (the realised count swings
    more, as variants are strongly correlated). Bonferroni z = one-sided 5% split over the family."""
    from statistics import NormalDist
    V = res["variants"]
    tested = [v for v in V if "look-ahead" not in v and V[v]["net"]["oos"] and V[v]["net"]["oos"]["n"] >= 50 and "oos_boot" in V[v]]
    def lo(v): return V[v]["oos_boot"]["ci95"][0]
    def hi(v): return V[v]["oos_boot"]["ci95"][1]
    def tcl(v): return V[v]["oos_boot"]["t_cl"] if V[v]["oos_boot"]["t_cl"] is not None else -99
    n = len(tested)
    zb = NormalDist().inv_cdf(1 - 0.05 / max(1, n))
    top = [v for vs in res.get("ranking_is", {}).values() for v in vs if v in V and "oos_boot" in V[v]]
    zt = NormalDist().inv_cdf(1 - 0.05 / max(1, len(top)))
    above = [v for v in tested if tcl(v) > zb]
    return {"tested": n, "ci_above_0": sum(1 for v in tested if lo(v) is not None and lo(v) > 0),
            "ci_below_0": sum(1 for v in tested if hi(v) is not None and hi(v) < 0),
            "expected_by_chance": round(0.025 * n, 1),
            "naive_t_above_2": sum(1 for v in tested if (V[v]["net"]["oos"].get("t") or 0) > 2),
            "clustered_t_above_2": sum(1 for v in tested if tcl(v) > 2),
            "bonferroni_z": round(zb, 2), "above_bonferroni_n": len(above), "above_bonferroni": above[:20],
            "is_chosen": len(top), "is_chosen_ci_above_0": [v for v in top if lo(v) is not None and lo(v) > 0],
            "is_chosen_bonferroni_z": round(zt, 2), "is_chosen_above_bonferroni": [v for v in top if tcl(v) > zt]}


def walk_forward(res, top=5):
    """Rank on the net mean of years <= train_end, test on test_from..test_to (pooled from each variant's by-year
    net means). Per kind: the top picks, the share of all variants positive in the test years, and the rank
    correlation of train vs test means (near 0: rankings do not carry over, i.e. mostly noise)."""
    V = res["variants"]
    out = []
    for tr_end, te_from, te_to in WF_FOLDS:
        f = {"train": f"..{tr_end}", "test": f"{te_from}..{te_to if te_to < 9999 else ''}", "kinds": {}}
        for kind in ("intraday", "btst", "fall"):
            rows = []
            for v, e in V.items():
                if e["kind"] != kind or "look-ahead" in v or not e["net"]["all"]:
                    continue
                byy = e["net"]["all"]["by_year"]
                def pool(a, b):
                    n_ = sum(x[0] for y_, x in byy.items() if a <= int(y_) <= b)
                    return n_, (sum(x[0] * x[1] for y_, x in byy.items() if a <= int(y_) <= b) / n_ if n_ else None)
                ntr, mtr = pool(0, tr_end); nte, mte = pool(te_from, te_to)
                if ntr >= (100 if kind == "fall" else 300) and nte >= (30 if kind == "fall" else 50):
                    rows.append((mtr, mte, ntr, nte, v))
            if not rows:
                continue
            rows.sort(key=lambda r: r[0], reverse=True)
            a = np.array([r[0] for r in rows]); b = np.array([r[1] for r in rows])
            rho = float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]) if len(rows) > 2 else None
            f["kinds"][kind] = {"variants": len(rows), "spearman_train_test": _fin(rho, 3) if rho is not None else None,
                                "share_test_positive": round(float((b > 0).mean()), 3),
                                "top_cols": ["variant", "train_n", "train_mean", "test_n", "test_mean"],
                                "top": [[r[4], r[2], round(r[0], 3), r[3], round(r[1], 3)] for r in rows[:top]],
                                "top_test_mean_avg": round(float(np.mean([r[1] for r in rows[:top]])), 3)}
        out.append(f)
    return out


def stats_lines(h):
    mt, dr, L = h.get("multiple_testing") or {}, h.get("drift") or {}, []
    if mt:
        L += [f"Multiple testing: {mt['ci_above_0']} of {mt['tested']} variants (no look-ahead, >= 50 OOS trades) have an OOS 95% CI "
              f"above 0 (5-day block bootstrap over market days); about {mt['expected_by_chance']} would by chance alone. "
              f"{len(mt['is_chosen_ci_above_0'])} of the {mt['is_chosen']} rules chosen in-sample do. Date-clustered t above the "
              f"Bonferroni level ({mt['bonferroni_z']} for all variants / {mt['is_chosen_bonferroni_z']} for the in-sample picks): "
              f"{mt['above_bonferroni_n']} / {len(mt['is_chosen_above_bonferroni'])}. Plain t > 2: {mt['naive_t_above_2']}; clustered "
              f"t > 2: {mt['clustered_t_above_2']} (the plain t treats same-day trades as independent and overstates significance).", ""]
    if dr:
        L += [f"Buy-and-hold drift of the study stocks (mean close-to-close day): in-sample {dr.get('cc_is_pct')}%, out-of-sample "
              f"{dr.get('cc_oos_pct')}% (open->close {dr.get('o2c_is_pct')}% / {dr.get('o2c_oos_pct')}%; 15:25->next open "
              f"{dr.get('gap1525_is_pct')}% / {dr.get('gap1525_oos_pct')}%). Rules that carry overnight earn part of this just by "
              f"holding: compare a rule's gross OOS mean with its drift_bench_oos (overnights held x OOS drift).", ""]
    for f in h.get("walk_forward") or []:
        L += [f"Walk-forward, rank on {f['train']} -> test {f['test']}: " + ("; ".join(
            f"{k}: rank corr {x['spearman_train_test']}, top-5 test avg {x['top_test_mean_avg']}%, "
            f"{x['share_test_positive']:.0%} of {x['variants']} positive" for k, x in f["kinds"].items())
            or "too few trades in these years"), ""]
    return L


def _mix64(x):
    """splitmix64 on a uint64 array: a deterministic, order-free pseudo-random key."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def slot_priority(sym_a, dords, seed=PORT_SEED):
    """Neutral per-day selection order: a seeded hash of (date, symbol) - the same order for every variant on a
    day, unrelated to the name (the old cut took the first 5 in alphabetical/file order)."""
    import zlib
    us, inv = np.unique(np.asarray(sym_a).astype(str), return_inverse=True)
    code = np.array([zlib.crc32(s.encode()) for s in us], np.uint64)[inv]
    return _mix64(np.asarray(dords).astype(np.uint64) * np.uint64(1000003) + code + np.uint64(seed))


def slot_portfolio(dords, held, net, pri, cal, K=None):
    """K-slot capital pool over the market sessions `cal` (sorted day ordinals). Trade i enters on session dords[i],
    exits held[i] sessions later; each takes 1/K of capital and keeps its slot through the exit session. Signals of a
    day are taken in `pri` order while slots are free; the rest are skipped. Returns (daily return on total capital
    per session of cal, taken mask, slots in use per session). P&L lands on the exit session."""
    K = K or PORT_K
    m, n = len(cal), len(dords)
    ei = np.searchsorted(cal, dords)
    ok = (ei < m) & (cal[np.minimum(ei, m - 1)] == dords) & np.isfinite(net)
    xi = ei + np.asarray(held, int)
    taken = np.zeros(n, bool)
    idx = np.where(ok)[0]
    if len(idx):
        o = idx[np.lexsort((pri[idx], ei[idx]))]
        es = ei[o]
        us, st = np.unique(es, return_index=True)
        en = np.r_[st[1:], len(o)]
        rel = [0] * (int(xi[o].max()) + 3)               # rel[s]: slots that come free at session s
        busy, last = 0, -1
        for s, a, b in zip(us.tolist(), st.tolist(), en.tolist()):
            busy -= sum(rel[last + 1:s + 1]); last = s
            k = min(K - busy, b - a)
            if k > 0:
                tk = o[a:a + k]
                taken[tk] = True; busy += k
                for x in xi[tk].tolist():
                    rel[x + 1] += 1
    t = np.where(taken)[0]
    L = max(m, int(xi[t].max()) + 2 if len(t) else m)
    ret = np.bincount(xi[t], weights=net[t] / K, minlength=L)[:m]
    occ = np.cumsum(np.bincount(ei[t], minlength=L + 1) - np.bincount(xi[t] + 1, minlength=L + 1))[:m]
    return ret, taken, occ


def port_bench(dr, cal):
    """Benchmarks over the OOS sessions: a 7% deposit and buy-and-hold of the study stocks (equal weight, rebalanced
    daily: the pooled mean close-to-close day of each OOS year compounded over that year's sessions; rough)."""
    if cal is None or len(cal) < 2:
        return None
    yrs = (cal[-1] - cal[0] + 1) / 365.25
    spy = len(cal) / yrs
    sy = (cal.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970)
    g = 1.0; ok = True
    for y_ in np.unique(sy):
        m_ = (dr.get("cc_by_year_pct") or {}).get(int(y_)) or (dr.get("cc_by_year_pct") or {}).get(str(int(y_)))
        if not m_ or m_[1] is None:
            ok = False; continue
        g *= (1 + m_[1] / 100) ** int((sy == y_).sum())
    return {"from": str(cal[0].astype("datetime64[D]")), "to": str(cal[-1].astype("datetime64[D]")), "sessions": int(len(cal)),
            "years": round(float(yrs), 2), "slots": PORT_K,
            "fd_ann_pct": round(FD_RATE * 100, 2), "fd_total_pct": round(((1 + FD_RATE) ** yrs - 1) * 100, 2),
            "bh_total_pct": round((g - 1) * 100, 2) if ok else None,
            "bh_ann_pct": round((g ** (1 / yrs) - 1) * 100, 2) if ok else None,
            # what the owner's goal compounds to: +1% / +2% on capital every session
            "goal_1pct_day_ann_pct": round((1.01 ** spy - 1) * 100), "goal_2pct_day_ann_pct": round((1.02 ** spy - 1) * 100)}


def port_stats(r, taken, occ, cal, K, bench):
    """Daily P&L on total capital over every OOS session (days with no trade count as 0)."""
    eq = np.cumprod(1 + r)
    ddn = 1 - eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]
    yrs = (cal[-1] - cal[0] + 1) / 365.25
    ann = (eq[-1] ** (1 / yrs) - 1) * 100 if eq[-1] > 0 else -100.0
    out = {"slots": K, "sessions": int(len(r)), "signals": int(len(taken)), "taken": int(taken.sum()),
           "skipped_share": round(float(1 - taken.mean()), 3) if len(taken) else None,
           "busy_sessions_share": round(float((occ > 0).mean()), 3), "slot_use": round(float(occ.mean() / K), 3),
           "mean_daily_pct": round(float(r.mean()) * 100, 4), "median_daily_pct": round(float(np.median(r)) * 100, 4),
           "days_ge_1pct": round(float((r >= 0.01).mean()), 4), "days_ge_2pct": round(float((r >= 0.02).mean()), 4),
           "days_neg": round(float((r < 0).mean()), 3), "days_pos": round(float((r > 0).mean()), 3),
           "worst_day_pct": round(float(r.min()) * 100, 3), "best_day_pct": round(float(r.max()) * 100, 3),
           "max_drawdown_pct": round(float(ddn.max()) * 100, 2), "total_pct": round(float(eq[-1] - 1) * 100, 2),
           "ann_pct": round(float(ann), 2)}
    if bench:
        out["vs_fd_ann_pct"] = round(out["ann_pct"] - bench["fd_ann_pct"], 2)
        out["beats_fd"] = bool(out["ann_pct"] > bench["fd_ann_pct"])
        if bench.get("bh_ann_pct") is not None:
            out["vs_bh_ann_pct"] = round(out["ann_pct"] - bench["bh_ann_pct"], 2)
    return out


def summarise(trades, meta, base, excluded, syms):
    res = {"generated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "symbols": syms, "symbols_no_data": sorted(set(syms) - set(meta)),
           "universe": UNIVERSE, "control_pairs": dict(CONTROL_PAIRS),
           "in_sample_to": IS_END, "costs_pct": {k: round(v * 100, 4) for k, v in COST.items()},
           "slippage_pct_side": SLIP * 100, "limit_through_pct": THROUGH * 100, "stress_slippage_pct_side": SLIP_STRESS * 100,
           "trade_value": TRADE_VALUE, "overnight_excluded": excluded, "stocks_failed": RUN_INFO["stocks_failed"],
           "liq_slippage": f"per side = {SLIP*100:g}% x sqrt(Rs {LIQ_REF/1e7:g} cr / median daily turnover of the {LIQ_WIN} sessions before entry), "
                           f"clipped {LIQ_MIN*100:g}%-{LIQ_MAX*100:g}%", "stocks": meta, "base_rates": base, "variants": {}}
    per_sym_variant = {}
    res["drift"] = drift(meta, base)
    # OOS market sessions for the slot portfolio (fallback: every date any rule traded)
    pc = PORT_CAL.get("days")
    if pc is None or not len(pc):
        pc = np.unique(np.concatenate([np.asarray(r_[2]) for d_ in trades.values() for r_ in d_["rows"]] or [np.zeros(0, np.int64)]))
    pc = np.asarray(pc, np.int64)
    pc = pc[pc >= (np.datetime64(f"{IS_END + 1}-01-01", "D").astype("int64"))]
    res["portfolio_bench"] = port_bench(res["drift"], pc)
    boot_in = {}                         # variant -> OOS (dates, net sum per date, trades per date) for the bootstrap
    t0_ = time.monotonic()
    for nv_, (v, d) in enumerate(trades.items(), 1):
        if nv_ % 200 == 0:
            print(f"  summarised {nv_}/{len(trades)} variants ({time.monotonic() - t0_:.0f}s)", flush=True)
        syms_, yrs, dords, rets, kinds, costs, sames = [], [], [], [], [], [], []
        for sym, y, do, r, k, c, sm in d["rows"]:
            syms_.append(np.full(len(r), sym)); yrs.append(y); dords.append(do); rets.append(r); kinds.append(k)
            costs.append(c); sames.append(sm)
        sym_a = np.concatenate(syms_); y = np.concatenate(yrs).astype(np.int64); do = np.concatenate(dords).astype(np.int64)
        g_ = np.concatenate(rets).astype(float); k = np.concatenate(kinds).astype(np.int64)
        cost = np.concatenate(costs); same = np.concatenate(sames).astype(bool)
        fin = np.isfinite(g_)
        if not fin.all():
            sym_a, y, do, g_, k, cost, same = sym_a[fin], y[fin], do[fin], g_[fin], k[fin], cost[fin], same[fin]
        if not len(g_):
            continue
        sl = np.concatenate([row_slip(sym, do_) for sym, _, do_, *_ in d["rows"]])
        if not fin.all():
            sl = sl[fin]
        net = g_ - cost - 2 * SLIP
        net_liq = g_ - cost - 2 * sl
        stress = g_ - cost - 2 * SLIP_STRESS
        e = {kk: d[kk] for kk in ("desc", "kind", "T", "S", "filter", "exit", "hold") if kk in d}
        e["gross"] = split_stats(g_, y, k)
        if d["kind"] in ("btst", "fall"):
            e["same_day_share"] = {"is": round(float(same[y <= IS_END].mean()), 3) if (y <= IS_END).any() else None,
                                   "oos": round(float(same[y > IS_END].mean()), 3) if (y > IS_END).any() else None}
        e["net"] = split_stats(net, y, k)
        # consistency: years with a positive net mean / years with enough trades, in-sample and out-of-sample
        mny = 10 if d["kind"] == "fall" else 20
        byy = e["net"]["all"]["by_year"]
        e["years_pos"] = {lab: [sum(1 for y_, (n_, m_) in byy.items() if f_(y_) and n_ >= mny and m_ > 0),
                                sum(1 for y_, (n_, m_) in byy.items() if f_(y_) and n_ >= mny)]
                          for lab, f_ in (("is", lambda q: q <= IS_END), ("oos", lambda q: q > IS_END))}
        oo_ = y > IS_END
        hd = (np.concatenate(d["held"]).astype(float)[fin] if d.get("held") else
              (~same).astype(float) if d["kind"] == "btst" else None)
        if oo_.any():
            ud_, inv_ = np.unique(do[oo_], return_inverse=True)
            boot_in[v] = (ud_, np.bincount(inv_, weights=net[oo_]), np.bincount(inv_).astype(float))
            if hd is not None and res["drift"]["cc_oos_pct"] is not None:
                e["overnights_oos"] = round(float(hd[oo_].mean()), 3)
                # rough buy-and-hold benchmark for the same time in the market (gross: compare with gross OOS mean)
                e["drift_bench_oos_pct"] = round(e["overnights_oos"] * res["drift"]["cc_oos_pct"], 4)
        e["net_liq"] = split_stats(net_liq, y, k)
        e["liq_slip_pct_side_mean"] = round(float(sl.mean()) * 100, 4)
        e["stress"] = {"all": stats(stress, y), "oos": stats(stress[y > IS_END], y[y > IS_END]) if (y > IS_END).any() else None}
        # breadth: share of stocks with a positive net mean, in-sample and out-of-sample
        pos_is = pos_oos = cnt_is = cnt_oos = 0
        us_, sc_ = np.unique(sym_a, return_inverse=True)       # integer codes: one string sort, not a string scan per stock
        for si_, s in enumerate(us_.tolist()):
            ms = sc_ == si_
            for lab, mm in (("is", ms & (y <= IS_END)), ("oos", ms & (y > IS_END))):
                if mm.sum() >= (10 if d["kind"] == "fall" else 20):
                    mean_ = float(net[mm].mean())
                    per_sym_variant.setdefault(s, {}).setdefault(v, {})[lab] = (int(mm.sum()), mean_, float((net[mm] > 0).mean()))
                    if lab == "is":
                        cnt_is += 1; pos_is += mean_ > 0
                    else:
                        cnt_oos += 1; pos_oos += mean_ > 0
        e["breadth"] = {"is": [pos_is, cnt_is], "oos": [pos_oos, cnt_oos]}
        # OOS portfolio on total capital (same machinery for intraday, BTST and falls): PORT_K slots, a slot busy from
        # entry through exit session, extra signals skipped in a neutral seeded order; every OOS session counts
        oo = y > IS_END
        if oo.any() and len(pc) > 1:
            hoff = hd[oo].astype(int) if hd is not None else np.zeros(int(oo.sum()), int)
            pri = slot_priority(sym_a[oo], do[oo])
            for kk_, key_ in ((PORT_K, "oos_portfolio"), (1, "oos_portfolio_k1")):
                r_, tk_, oc_ = slot_portfolio(do[oo], hoff, net[oo], pri, pc, kk_)
                e[key_] = port_stats(r_, tk_, oc_, pc, kk_, res["portfolio_bench"])
        res["variants"][v] = e
    # rankings: chosen on in-sample net mean (min 300 trades), shown out-of-sample
    def isv(e):
        s = e["net"]["is"]
        return s["mean"] if s and s["n"] >= (300 if e["kind"] != "fall" else 100) else -1e9
    ranked = sorted(res["variants"], key=lambda v: -1e9 if "look-ahead" in v else isv(res["variants"][v]), reverse=True)
    res["ranking_is"] = {kd: [v for v in ranked if res["variants"][v]["kind"] == kd][:15] for kd in ("intraday", "btst", "fall")}
    # per-stock: best variant in-sample (min 40 IS trades) and how it did out-of-sample
    best = {}
    for s, vv in per_sym_variant.items():
        for kind in ("intraday", "btst", "fall"):
            cands = [(x["is"][1], v) for v, x in vv.items() if "is" in x and x["is"][0] >= 40 and res["variants"][v]["kind"] == kind and "look-ahead" not in v]
            if not cands:
                continue
            m, v = max(cands)
            o = vv[v].get("oos")
            best.setdefault(s, {})[kind] = {"variant": v, "is_n": vv[v]["is"][0], "is_mean": round(m * 100, 3),
                                            "is_win": round(vv[v]["is"][2], 3),
                                            "oos_n": o[0] if o else 0, "oos_mean": round(o[1] * 100, 3) if o else None,
                                            "oos_win": round(o[2], 3) if o else None}
    res["per_stock_best"] = best
    # big-fall rules: every variant's in-sample / out-of-sample line, and per stock for the main ones
    def line(e):
        i, o = e["net"]["is"], e["net"]["oos"]
        return [i and i["n"], i and i["mean"], i and i["win"], o and o["n"], o and o["mean"], o and o["win"],
                o and o.get("target_rate"), o and o.get("stop_rate"), e.get("same_day_share", {}).get("oos")]
    res["fall_table"] = {v: line(e) for v, e in res["variants"].items() if e["kind"] == "fall"}
    keyv = [v for v in res["fall_table"] if v.split(" | ")[0] in ("D-fall3", "D-fall5", "D-close3", "D-close5", "D-next3 confirmed", "D-next5 confirmed")]
    def prow(x):                         # ROW_COLS: n, net mean %, win fraction (in-sample, out-of-sample)
        return [x.get("is", (0, None, None))[0], round(x["is"][1] * 100, 3) if "is" in x else None,
                round(x["is"][2], 3) if "is" in x else None,
                x.get("oos", (0, None, None))[0], round(x["oos"][1] * 100, 3) if "oos" in x else None,
                round(x["oos"][2], 3) if "oos" in x else None]
    res["row_cols"] = ROW_COLS
    res["fall_by_stock"] = {v: {s_: prow(x) for s_, vv in per_sym_variant.items() for x in [vv.get(v)] if x} for v in keyv}
    # focus stocks: every in-sample top rule and key fall rule on that stock alone (>= 20 / 10 trades a period)
    fv = sorted({v for vs in res["ranking_is"].values() for v in vs} | set(keyv))
    res["focus_by_rule"] = {s_: {v: prow(per_sym_variant[s_][v]) for v in fv if v in per_sym_variant.get(s_, {})}
                            for s_ in focus_symbols()}
    # selection-decay summary: how per-stock in-sample winners did out-of-sample
    dec = {}
    for kind in ("intraday", "btst", "fall"):
        xs = [b[kind] for b in best.values() if kind in b and b[kind]["oos_mean"] is not None]
        if xs:
            dec[kind] = {"stocks": len(xs), "is_mean_avg": round(float(np.mean([x["is_mean"] for x in xs])), 3),
                         "oos_mean_avg": round(float(np.mean([x["oos_mean"] for x in xs])), 3),
                         "oos_positive": sum(1 for x in xs if x["oos_mean"] > 0)}
    res["selection_decay"] = dec
    for v, x in oos_inference(boot_in).items():
        res["variants"][v]["oos_boot"] = x
    res["multiple_testing"] = multiple_testing(res)
    res["walk_forward"] = walk_forward(res)
    return res


CAVEAT = ("The stock list (cycle grade STRONG + walk-forward 'held', market cap >= Rs 3,000 cr today) was chosen with "
          "2020-2026 data, so out-of-sample is clean for the choice of rule, not of stock: OOS gains are biased upward. "
          "Opening jumps that cannot be market moves (beyond NSE's 20% band, or a 1:4/1:5/1:10 bonus ratio in the "
          "unadjusted daily files) are treated as corporate actions: earlier prices adjusted, that night left out. "
          "Delisted stocks are absent (survivorship). '(look-ahead)' rules are not ranked.")
if UNIVERSE == "control":
    CAVEAT = ("CONTROL universe: for each cycle stock, the non-STRONG stock of the same screen (market cap >= Rs 3,000 cr "
              "today) with the nearest market cap (control_pairs). Not picked by the cycle grade, but the same "
              "survivorship as the cycle list (today's market cap; delisted stocks absent), so compare it with "
              "analysis/intraday_btst rule by rule: the difference is what the cycle grade adds. "
              + CAVEAT.split("OOS gains are biased upward. ", 1)[1])
elif UNIVERSE == "broad":
    CAVEAT = ("BROAD universe (selection-bias check): a seeded random sample of NSE equities listed by Sep 2020, "
              "regardless of market cap (turnover today >= Rs 0.5 cr a day; not ETFs; not in the cycle or control lists). "
              "No market-cap screen, but still only stocks listed today (delisted stocks absent). Small, illiquid stocks "
              "flatter the flat-slippage net figures (wider bid-ask bounce): judge rules on the liq (liquidity-scaled "
              "slippage) figures and per-stock median_turnover_cr. "
              + CAVEAT.split("OOS gains are biased upward. ", 1)[1])


K1_KEYS = ("ann_pct", "mean_daily_pct", "days_ge_1pct", "days_ge_2pct", "worst_day_pct", "max_drawdown_pct", "skipped_share")
FOCUS = ("ABB", "SCHAEFFLER")           # the owner's two stocks: reported first
ROW_COLS = ["is_n", "is_mean", "is_win", "oos_n", "oos_mean", "oos_win"]   # per-stock rule rows: n, net mean %, win fraction


def focus_symbols():
    """The owner's focus stocks; in the control universe their nearest-market-cap twins (control_pairs)."""
    if UNIVERSE == "control":
        return [CONTROL_PAIRS[s][0] for s in FOCUS if s in CONTROL_PAIRS]
    if UNIVERSE == "broad":
        return []
    return list(FOCUS)


def caveats():
    """Method caveats the report must carry (headline.json 'caveats')."""
    return [CAVEAT,
            f"Fills: a limit buy or limit target counts only if a print goes {THROUGH * 100:.2f}% through the level "
            f"(STUDY_THROUGH; 0 = fill on touch); stops and the ORB stop-buy trigger on touch; a target and a stop in the "
            f"same minute = stop first; the entry minute is never used for an exit.",
            f"Slippage {SLIP * 100:.2f}% a side is charged on every fill, limit legs included (conservative for limit "
            f"entries/targets); stress {SLIP_STRESS * 100:.2f}% a side; net_liq scales it by turnover ({LIQ_MIN * 100:g}-{LIQ_MAX * 100:g}%).",
            f"Costs: Zerodha's charges as of 28 Nov 2026 for a Rs {TRADE_VALUE:,.0f} trade, applied to every year; same-day "
            f"exits pay intraday rates, carried trades delivery rates (STT 0.1% a side, DP charge). Other trade sizes change "
            f"the brokerage/DP share.",
            "Previous close = the 15:29 minute close (not NSE's official closing price); 'falls' are measured from it.",
            "Sessions: market calendar from the study stocks; Muhurat/halted sessions dropped; single-minute bad prints "
            "(>10% from the 11-minute median) removed. Trade P&L uses 1-minute bars only (no order book, no impact model).",
            "'D-fall... | hold ≤1 day' = the owner's BTST on a 3-5% fall: limit buy at the fall level, sell the same day "
            "if the target/stop comes, else at 15:20 on the next session."]


UNITS = ("Percent (0.27 = 0.27%): stats mean/median/avg_win/avg_loss, by_year[1], gross_oos, stress_oos, liq_is/liq_oos, "
         "ci95_oos, drift_bench_oos, costs_pct, *_pct_side, limit_through_pct, break_even_pct, walk_forward train/test "
         "means, selection_decay *_mean_avg, best is_mean/oos_mean, fall_table/focus rule rows *_mean, base_rates gap_mean/"
         "open_to_close_mean/cc_mean, drift *_pct, avg_range_pct, every portfolio key ending _pct except days_ge_1pct/"
         "days_ge_2pct. Fractions (0.69 = 69%): win, *_win, target_rate, stop_rate, same_day, base_rates hi_ge_*/*_before_*/"
         "next_hi_ge_*/gap_up_share, share_*, skipped_share, busy_sessions_share, slot_use, days_ge_1pct/days_ge_2pct/"
         "days_neg/days_pos (share of OOS sessions), fall_table oos_target/oos_stop/oos_same_day. Counts: n, *_n, breadth "
         "[stocks positive, stocks], years_pos [years positive, years], overnights_oos (mean sessions carried per trade). "
         "Unitless: t, t_cl_oos, spearman_train_test, bonferroni_z. median_turnover_cr in Rs crore; trade_value in Rs.")


def headline(res):
    """A compact view (tens of KB) for reading in a browser."""
    V = res["variants"]
    zt = (res.get("multiple_testing") or {}).get("is_chosen_bonferroni_z")
    def edge(e):                         # report rule: OOS 95% CI above 0 AND clustered t above the IS-picks Bonferroni z
        b = e.get("oos_boot") or {}
        lo, t = (b.get("ci95") or [None])[0], b.get("t_cl")
        lq = ((e.get("net_liq") or {}).get("oos") or {}).get("mean")
        # also positive after liquidity-scaled slippage (thin stocks cost more to trade; review L11)
        return bool(lo is not None and lo > 0 and t is not None and zt is not None and t > zt and lq is not None and lq > 0)
    def slim(v):
        e = V[v]
        return {"v": v, "desc": e["desc"], "is": {k: e["net"]["is"][k] for k in ("n", "mean", "win")} if e["net"]["is"] else None,
                "oos": {k: e["net"]["oos"][k] for k in ("n", "mean", "win", "target_rate", "stop_rate", "t", "by_year")} if e["net"]["oos"] else None,
                "is_by_year": e["net"]["is"]["by_year"] if e["net"]["is"] else None,
                "gross_oos": e["gross"]["oos"]["mean"] if e["gross"]["oos"] else None,
                "stress_oos": e["stress"]["oos"]["mean"] if e["stress"]["oos"] else None,
                "liq_is": e["net_liq"]["is"]["mean"] if e["net_liq"]["is"] else None,
                "liq_oos": e["net_liq"]["oos"]["mean"] if e["net_liq"]["oos"] else None,
                "breadth": e["breadth"], "portfolio": e.get("oos_portfolio"), "same_day": e.get("same_day_share"),
                "ci95_oos": (e.get("oos_boot") or {}).get("ci95"), "t_cl_oos": (e.get("oos_boot") or {}).get("t_cl"),
                "years_pos": e.get("years_pos"), "overnights_oos": e.get("overnights_oos"),
                "drift_bench_oos": e.get("drift_bench_oos_pct"), "portfolio_k1": {k: e["oos_portfolio_k1"][k] for k in K1_KEYS} if e.get("oos_portfolio_k1") else None,
                "edge": edge(e) and "look-ahead" not in v}      # a look-ahead rule is never an edge
    h = {k: res[k] for k in ("generated_at", "in_sample_to", "costs_pct", "slippage_pct_side", "stress_slippage_pct_side",
                             "trade_value", "overnight_excluded", "selection_decay", "liq_slippage")}
    h["n_symbols"] = len(res["stocks"])
    h["symbols_no_data"] = res.get("symbols_no_data", [])
    h["stocks_failed"] = res.get("stocks_failed", 0)
    h["universe"] = res.get("universe", "cycle")
    h["caveat"] = CAVEAT
    h["caveats"] = caveats()
    h["units"] = UNITS
    h["edge_rule"] = ("edge = OOS 95% CI (ci95_oos) above 0 AND date-clustered t (t_cl_oos) above multiple_testing."
                      "is_chosen_bonferroni_z AND OOS net after liquidity-scaled slippage (liq_oos) above 0; otherwise report "
                      "it as not distinguishable from luck.")
    h["limit_through_pct"] = res.get("limit_through_pct")
    h["control_pairs"] = res.get("control_pairs")
    # gross move a trade needs just to cover costs + 0.05% slippage a side: same-day vs carried overnight
    h["break_even_pct"] = {"intraday": round(res["costs_pct"]["intraday"] + 2 * res["slippage_pct_side"], 4),
                           "carried": round(res["costs_pct"]["btst"] + 2 * res["slippage_pct_side"], 4)}
    h["fall_table_cols"] = ["is_n", "is_mean", "is_win", "oos_n", "oos_mean", "oos_win", "oos_target", "oos_stop", "oos_same_day"]
    h["fall_table"] = res.get("fall_table")
    h["n_variants"] = len(V)
    h["multiple_testing"] = res.get("multiple_testing")
    h["walk_forward"] = res.get("walk_forward")
    h["drift"] = res.get("drift")
    h["portfolio_bench"] = res.get("portfolio_bench")
    h["portfolio_note"] = ("portfolio = OOS daily P&L on total capital: PORT_K equal slots, a slot busy from entry through the exit "
                           "session, extra signals skipped in a seeded neutral order, P&L booked on the exit day, idle cash earns 0, "
                           "no leverage; every OOS session counts (no-trade days = 0). portfolio_k1 = all capital in one trade at a time.")
    h["stats_note"] = ("oos.t treats trades as independent (overstated: same-day trades move together); use t_cl_oos "
                       "(date-clustered) and ci95_oos (5-day block bootstrap, 1,000 reps, seeded).")
    h["top_is"] = {k: [slim(v) for v in vs] for k, vs in res["ranking_is"].items()}
    # top by out-of-sample too (for reference only: picking on OOS is hindsight)
    oos_rank = sorted([v for v in V if V[v]["net"]["oos"] and V[v]["net"]["oos"]["n"] >= 150 and "look-ahead" not in v],
                      key=lambda v: V[v]["net"]["oos"]["mean"], reverse=True)
    h["top_oos_hindsight"] = [slim(v) for v in oos_rank[:10]]
    nl = [v for v in V if V[v]["net"]["oos"] and "look-ahead" not in v]
    h["share_variants_positive_oos"] = round(sum(1 for v in nl if V[v]["net"]["oos"]["mean"] > 0) / max(1, len(nl)), 3)
    # the same on variants with >= 50 OOS trades (= multiple_testing.tested): tiny-sample fall rules are coin flips
    n50 = [v for v in nl if V[v]["net"]["oos"]["n"] >= 50]
    h["share_variants_positive_oos_n50"] = [round(sum(1 for v in n50 if V[v]["net"]["oos"]["mean"] > 0) / max(1, len(n50)), 3), len(n50)]
    base_keys = ("hi_ge_1", "hi_ge_2", "up1_before_dn1", "dn1_before_up1", "next_hi_ge_1", "next_up1_before_dn1",
                 "next_dn1_before_up1", "gap_mean")
    h["stocks"] = {s: {**{k: m[k] for k in ("median_turnover_cr", "avg_range_pct", "from")},
                       "oos": {k: res["base_rates"].get(s, {}).get("oos", {}).get(k) for k in base_keys},
                       "best": res["per_stock_best"].get(s)}
                   for s, m in res["stocks"].items()}
    h["focus_rule_cols"] = ROW_COLS
    tw = {c[0]: s for s, c in (res.get("control_pairs") or {}).items()}
    for s in focus_symbols():
        if s in res["base_rates"]:
            m_ = dict(res["stocks"].get(s) or {})
            cy = m_.pop("cc_by_year", None) or {}            # [n, SUM of daily returns as a fraction] -> mean % a day
            m_["cc_mean_by_year_pct"] = {y_: [n_, round(s_ / n_ * 100, 4) if n_ else None] for y_, (n_, s_) in cy.items()}
            h.setdefault("focus", {})[s] = {"twin_of": tw.get(s), "base": res["base_rates"][s], "meta": m_,
                                            "best": res["per_stock_best"].get(s), "rules": (res.get("focus_by_rule") or {}).get(s)}
    return h


def port_lines(h):
    """The owner's goal (+1-2% a day) in his terms: daily P&L on total capital for the in-sample picks, vs a 7% deposit."""
    b = h.get("portfolio_bench")
    if not b:
        return []
    L = [f"## Daily P&L on total capital, out-of-sample ({b['from']} to {b['to']}, {b['sessions']} sessions)", "",
         f"Capital in {b['slots']} equal slots (a carried trade keeps its slot until it is sold; extra signals that day are "
         f"skipped in a neutral order); every session counts. Benchmarks: 7% bank deposit = {b['fd_total_pct']}% over the period; "
         f"buy-and-hold of the study stocks ≈ {b['bh_ann_pct']}% a year ({b['bh_total_pct']}% total, daily-rebalanced, rough). "
         f"The goal of +1% a day compounds to about {b['goal_1pct_day_ann_pct']:,}% a year (+2%: {b['goal_2pct_day_ann_pct']:,}%).", "",
         "| Rule (top 5 in-sample per kind) | avg day % | days ≥ +1% | days ≥ +2% | days < 0 | worst day % | max DD % | a year % | vs 7% FD | 1 slot: a year % · days ≥ +1% |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("intraday", "btst", "fall"):
        for x in (h.get("top_is") or {}).get(k, [])[:5]:
            p, q = x.get("portfolio"), x.get("portfolio_k1") or {}
            if not p:
                continue
            L.append(f"| {x['v'].replace('|', '·')} | {p['mean_daily_pct']} | {p['days_ge_1pct']:.1%} | {p['days_ge_2pct']:.1%} | {p['days_neg']:.0%} | "
                     f"{p['worst_day_pct']} | {p['max_drawdown_pct']} | {p['ann_pct']} | {p.get('vs_fd_ann_pct')} | "
                     f"{q.get('ann_pct')} · {q.get('days_ge_1pct', 0):.1%} |")
    return L + [""]


def markdown(res, h):
    L = [f"# Intraday / BTST study ({res.get('universe', 'cycle')} universe) — {res['generated_at']}", "",
         f"{h['n_symbols']} stocks, {h['n_variants']} rule variants. In-sample to {IS_END}, out-of-sample after. "
         f"Round-trip charges: intraday {res['costs_pct']['intraday']:.3f}%, BTST {res['costs_pct']['btst']:.3f}% "
         f"(₹{int(TRADE_VALUE):,} trade) + {SLIP*100:.2f}% slippage a side (liq-slip column: {res['liq_slippage']}). Limit entries/targets need a print {THROUGH*100:.2f}% through the level. Corporate-action nights adjusted and excluded: {res['overnight_excluded']}."
         + (f" Stocks left out after a processing error: {res['stocks_failed']}." if res.get("stocks_failed") else ""), "",
         f"Share of variants with a positive out-of-sample net mean: {h['share_variants_positive_oos']:.0%} "
         f"({h['share_variants_positive_oos_n50'][0]:.0%} of the {h['share_variants_positive_oos_n50'][1]} with >= 50 OOS trades).", "",
         *stats_lines(h), *port_lines(h), f"Caveat: {CAVEAT}", ""]
    for k in ("intraday", "btst", "fall"):
        L += [f"## Top {k} rules chosen in-sample → out-of-sample", "", "| Rule | IS n | IS net % | OOS n | OOS net % | OOS win | liq-slip OOS % | stress OOS % | stocks + (OOS) | OOS 95% CI | years + IS · OOS |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in h["top_is"][k]:
            i, o = x["is"] or {}, x["oos"] or {}
            ci, yp = x.get("ci95_oos") or [None, None], x.get("years_pos") or {"is": ["", ""], "oos": ["", ""]}
            L.append(f"| {x['v'].replace('|', '·')} | {i.get('n','')} | {i.get('mean','')} | {o.get('n','')} | {o.get('mean','')} | {o.get('win','')} | "
                     f"{x['liq_oos']} | {x['stress_oos']} | {x['breadth']['oos'][0]}/{x['breadth']['oos'][1]} | "
                     f"{ci[0]} to {ci[1]} | {yp['is'][0]}/{yp['is'][1]} · {yp['oos'][0]}/{yp['oos'][1]} |")
        L.append("")
    L += ["## Per-stock best rule (picked in-sample) — average in-sample vs out-of-sample", "", json.dumps(res["selection_decay"]), ""]
    return "\n".join(L)


def _clean(o, cnt):
    """NaN/inf -> None (browsers reject NaN in JSON), numpy scalars/arrays -> Python."""
    if isinstance(o, float):
        if math.isfinite(o):
            return float(o)
        cnt[0] += 1
        return None
    if isinstance(o, dict):
        return {(k.item() if isinstance(k, np.generic) else k): _clean(x, cnt) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(x, cnt) for x in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist(), cnt)
    if isinstance(o, np.generic):
        return _clean(o.item(), cnt)
    return o


def to_json(obj):
    """Strict JSON bytes (allow_nan=False, UTF-8: "−"/"≤" in rule names stay 3 bytes, not 6-byte escapes);
    non-finite numbers become null (counted in the log)."""
    try:
        return json.dumps(obj, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, TypeError):
        cnt = [0]
        b = json.dumps(_clean(obj, cnt), separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
        if cnt[0]:
            print(f"::warning::{cnt[0]} non-finite value(s) written as null")
        return b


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
    out_local = os.environ.get("STUDY_OUT")
    def put(name, data, msg):
        if out_local:
            os.makedirs(out_local, exist_ok=True)
            with open(os.path.join(out_local, name), "wb") as f:
                f.write(data)
        if rel is not None:
            rel.priv.put_bytes(f"{OUT_DIR}/{name}", data, msg)
    rj = to_json(res)                                          # strict JSON: NaN/inf -> null
    try:
        h = headline(res)
        hj = to_json(h)
        md = markdown(res, h)
    except Exception:
        put("results.json", rj, "intraday study: results")    # keep the long run's numbers; the job still fails
        raise
    put("results.json", rj, "intraday study: results")
    put("headline.json", hj, "intraday study: headline")
    put("summary.md", md.encode(), "intraday study: summary")
    print(f"results.json {len(rj) / 1e6:.1f} MB, headline.json {len(hj) / 1e3:.0f} KB")
    print(f"Done: {len(res['stocks'])} stocks, {len(res['variants'])} variants, results written.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages (they can carry data or URLs)
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        cause = f" (caused by {type(e.__cause__).__name__})" if e.__cause__ is not None else ""
        print(f"::error::{type(e).__name__}{cause}; message withheld from the public log")
        sys.exit(1)
