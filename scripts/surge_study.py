#!/usr/bin/env python3
"""
surge_study.py — research-04: price/volume surge signals inside each cycle stock's season.

Question (owner, 1 Dec 2026): inside a STRONG cycle stock's buy window / up-season, which price and volume
conditions were followed by +5% within 5 sessions (before a -3% stop), after costs? How many conditions to
combine? Does a stock's own best pattern (picked on 2015-2022) keep working in 2023-2026, better than one shared
pattern and better than a random in-season day?

Data (all PRIVATE, read the way intraday_study.py / cycles_long.py / minute_daily.py read it; never printed):
  * 1-minute candles since Feb 2015 (releases "minute-history" + "minute-YYYY-MM"), extracted for the universe
    (+ NIFTYBEES, the Nifty proxy before the public index file starts) into a sharded private cache
    (release "study-cache", assets surge-<key>.parquet, the intraday_study cache format: one row group per
    symbol, metadata "sources"/"symbols"); re-runs download the cache and read only new source files.
  * daily-history (daily-from-minute.parquet + daily-calendar.parquet) for the season refit, adjusted exactly as
    cycles_long.adjusted_bars does; regular sessions from daily-calendar.parquet.
  * public data/cycles/summary.json (universe, the tab's season = fitted on the full history: look-ahead,
    reported as "tab" = optimistic) and data/backtest/raw_indices/Nifty_50.json (from Sep 2020; NIFTYBEES
    spliced before it).
Season refit ("refit" = honest): each stock's window re-picked on daily bars to 2022-12-31 with cycles.py's
analyse_windows, peak_trough_timing, select_best (rule A) and grade, benchmark = cycles.build_benchmark over the
tab's stocks truncated the same way (as season_study.fit_cycle / cycles_long do).

Method (fixed before any real data is seen; every variant is reported):
  * Minute grid, bad-print cleaning and corporate actions: intraday_study.grid / ca_events / KNOWN_CA on the
    regular-session calendar (volume scaled by 1/factor across split/bonus nights). A day whose last real candle
    is before 15:15 is a "partial close" day - EXCEPT an F&O stock's closing-auction day (2026-08-03..2026-12-04,
    last candle exactly 15:14, >= 355 candles), which is complete (r4; see CAS_FROM) - flagged and counted; it is never an
    end-of-day signal day (its close/VWAP/volume are incomplete), the stock is kept.
  * Decision time: E = end of day (entry next session at its first minute's open); I = 15:00 (candles to the
    14:59 one; entry at the 15:01 candle's open). All conditions use information available at that time only.
  * Conditions: CONDS below (22 booleans, thresholds fixed). Patterns = every conjunction of 1, 2 or 3 of them
    (22 + 231 + 1540 = 1793) plus "ALL" (every candidate day, the all-in-season baseline).
  * Windows (per season source): W = buy window (month before the buy month, the buy month, calendar days 1-10
    of the month after); S = whole up-season (buy month .. sell month, inclusive). Buy month = cycles.py "entry".
  * Trades: one at a time per stock (next entry session after the previous exit session). Exit at the target
    (limit; needs a print 0.05% through, as intraday_study.first_hit) or the stop (stop order; gap fills at the
    open), scanned minute by minute from the entry candle (an entry at a candle's open: its range comes after),
    same minute = stop first unless the candle opened at/above the target; else the 15:29 close of the 5th
    session after the signal day. Exit rules: T5S3 (+5%/-3%, primary), T3S3, T7S3, H5 (plain 5-session hold).
  * Costs: intraday_study.charges_pct (Zerodha, checked 28 Nov 2026: delivery ~0.24% round trip, a same-day
    exit charged as intraday ~0.08%) + slippage 0.05%/side (net) or 0.15%/side (stress; 0.25%/side when the
    stock's median daily turnover over the 250 sessions before the signal is below Rs 5 cr).
  * In-sample = signal dates 2015..2022; out-of-sample = 2023 on. Per stock: best pattern by IS net mean among
    patterns with >= MIN_TRADES IS trades (ties: more trades); also 5 and 12. Shared pattern: best pooled IS net
    mean among patterns with >= POOLED_MIN pooled IS trades. Frozen, then OOS: per-stock picks, shared pattern,
    ALL, random in-window entry (same signal count, 200 draws, one at a time), permutation test of the pooled
    OOS results (signal days shuffled within each season instance, 200x), every pattern's OOS distribution,
    a Bonferroni note for the number of patterns tried.

Output (PRIVATE repo, analysis/research-04/): results.json (strict JSON), headline.json, per_stock.csv.gz,
patterns_pooled.csv.gz, breakouts.csv, summary.md. Public log: counts and timings only.
Env: SECRETS_REPO_PAT, SECRETS_REPO; SURGE_UNIVERSE (strong | held), SURGE_MIN_TRADES (8), SURGE_PROBE (1 = build
and validate the cache, print counts, stop), SURGE_REFRESH (1 = rebuild the cache), SURGE_EXTRACT_MIN (200),
SURGE_SHARDS (5). Tests: SURGE_LOCAL_ROOT (a folder standing in for the private releases: <root>/<tag>/<file>),
SURGE_OUT (local output folder), SURGE_SUMMARY, SURGE_NIFTY, SURGE_FAST (fewer random/permutation draws).
r3 (1 Dec 2026): level breakouts (owner addition). Levels (LEVEL_DESC) from sessions before the day; decision B per
level = buy at the open of the candle after the first cross (causal bad-print filter, no later candle read) or at the
opening price on a gap above the level; 9 more conditions (4 levels, Nifty up, 4 B-only break descriptors) join the
pattern library (31 conditions: 4,991 patterns; 3,303 can be on for E/I); a per-level / per-break-style report with
the surge right after (breakouts.csv, results.json "breakouts"). The universe file is pinned to a public commit
(SURGE_SUMMARY_COMMIT). Outputs: results.json, headline.json, per_stock.csv.gz, patterns_pooled.csv.gz,
breakouts.csv, summary.md.
r5 (2 Dec 2026, post-run reviews L12/L16; no r4 number changes): trades.csv.gz (every IS/OOS trade of DUMP_VARIANTS'
own picks, shared pattern and ALL, and of the breakout styles with n >= 20 in refitS|W and refit|W), robustness.json
(OOS by year, Nifty regime, turnover tier; without the best 3 trades / best stock; top stock and month shares) and a
date-matched random test of the pooled own picks (p_dateblock in results.json perm_own_picks; summary.md section
"Date-matched random").
Not financial advice; nothing here trades.
"""
import csv, datetime as dt, hashlib, io, json, math, os, shutil, sys, time, warnings
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402  (grid, ca_events, first_hit, charges, private releases)
import cycles as cy                   # noqa: E402  (season refit)
import cycles_long as cl              # noqa: E402  (adjusted_bars, unadj_from_sources)
import minute_daily as md             # noqa: E402  (daily-history names and parquet reader)

OUT_DIR = "analysis/research-04"
N_OUT = 8                            # results.json, headline.json, per_stock.csv.gz, patterns_pooled.csv.gz, breakouts.csv, summary.md,
                                     # trades.csv.gz, robustness.json (r5)
SUMMARY_FILE = os.environ.get("SURGE_SUMMARY") or None     # tests / manual override of the pinned universe file
SUMMARY_PATH = "data/cycles/summary.json"
# The STRONG list (and the tab's seasons) change weekly; any change re-keys the cache shards (a full archive re-read).
# The study reads summary.json as of this public-repo commit (git show), so every run of r3 sees the same universe.
DEFAULT_SUMMARY_COMMIT = "d84ca297f1f303cc6745781cdde7fd3d330abf13"   # public main when r3 was built (1 Dec 2026)
SUMMARY_COMMIT = (os.environ.get("SURGE_SUMMARY_COMMIT") or DEFAULT_SUMMARY_COMMIT).strip()
NIFTY_FILE = os.environ.get("SURGE_NIFTY", "data/backtest/raw_indices/Nifty_50.json")
UNIVERSE = (os.environ.get("SURGE_UNIVERSE") or "strong").strip().lower()
def _int_env(name, default):
    try:
        v = int(str(os.environ.get(name) or default).strip())
        return v if v > 0 else default
    except ValueError:
        print(f"::warning::{name} is not a whole number; using {default}")
        return default


MIN_TRADES = _int_env("SURGE_MIN_TRADES", 8)
MIN_SENS = tuple(sorted({5, 8, 12, MIN_TRADES}))
PROBE = os.environ.get("SURGE_PROBE", "0").strip().lower() in ("1", "true")
REFRESH = os.environ.get("SURGE_REFRESH", "0").strip().lower() in ("1", "true")
FAST = os.environ.get("SURGE_FAST", "0") == "1"
NSHARDS = _int_env("SURGE_SHARDS", 5)
EXTRACT_MIN = float(os.environ.get("SURGE_EXTRACT_MIN") or 200)
MAX_UNREADABLE = 2                   # source files still unreadable after 4 tries: analyse without them (labelled)
WORK = os.environ.get("SURGE_WORK", "/tmp/surge")
NIFTY_PROXY = "NIFTYBEES"            # Nifty 50 ETF in the minute archive: the index before the public file starts
IS_END = 2022
CUTOFF_YM = f"{IS_END}-12"           # season refit: months to Dec 2022
NMIN = isd.NMIN                      # 375 candles 09:15..15:29
M_DEC = 344                          # 14:59 candle: the last one complete at 15:00
M_ENT_I = 346                        # 15:01 candle: intraday-decision entry at its open
M_LATE = NMIN - 60                   # 14:30: last 60 candles of the day
M_PARTIAL = 360                      # 15:15: a day whose last real candle is before this is a partial close
# NSE Closing Auction Session (CAS): from 3 Aug 2026 to 4 Dec 2026 continuous trading in F&O stocks ended at 15:15 and
# the official close came from an auction the minute candles do not contain (last candle 15:14). Such a day is COMPLETE,
# not partial: detected as a day in the window whose last candle is exactly 15:14 with >= 355 candles. Its last
# continuous price is the 15:14 close; the end-of-day close used by the conditions is the official close from the
# public daily bars (data/backtest/raw_ohlc) when available and on the same price scale (within 3%).
CAS_FROM, CAS_TO = np.datetime64("2026-08-03"), np.datetime64("2026-12-04")
M_CAS_END, CAS_MIN_CANDLES, CAS_OFFICIAL_TOL = 359, 355, 0.03
OHLC_DIR = os.environ.get("SURGE_OHLC_DIR", "data/backtest/raw_ohlc")
HOLD = 5                             # exit at the close of the 5th session after the signal day
WARMUP = 150                         # sessions of history before a day can be a signal (EMA50, 126-day width rank)
EXITS = {"T5S3": (0.05, 0.03), "T3S3": (0.03, 0.03), "T7S3": (0.07, 0.03), "H5": (None, None)}
PRIMARY_EXIT = "T5S3"
PRIMARY_VARIANTS = ("refit|W|E|T5S3", "refit|S|E|T5S3", "refitS|W|E|T5S3", "refitS|S|E|T5S3",
                    "refitS|W|B-H20|T5S3")   # fixed before any real-data run (r4, 2 Dec 2026); the others are sensitivity
PRIMARY_LABEL = "(primary, fixed before the run)"
BRK_PRIMARY = ("refitS|W", "H20", "all")   # the one pre-registered breakout rule (fixed rule, no pick): every first break of the
                                           # prior 20-session high in the buy window, B entry, +5%/-3%; judged OOS by beats_random
BRK_MIN_N, BRK_T = 20, 1.645         # breakout style "beats random": OOS n >= 20, net > 0, stress > 0, month-clustered t vs
                                     # random >= 1.645 (5% one-sided: 0.05 of the styles tested expected by chance). The pctile
                                     # is descriptive: pooled stocks break on the same dates, so it over-rejects (L09 simulations)
# Level breakouts (owner addition 1 Dec 22:05): levels known before the session; decision B = enter at the open of
# the candle after the first cross of the level (or at the opening price when the session opens above it).
LEVELS = ("PDH", "H20", "H55", "52W", "RES", "BASE")
LEVEL_DESC = {"PDH": "prior-day high", "H20": "prior 20-session high", "H55": "prior 55-session high",
              "52W": "prior 52-week (250-session) high",
              "RES": "tested resistance: lowest prior-60-session high touched (high within 1%) on >= 2 sessions at least "
                     "5 sessions apart, never closed above in the 60 sessions, above the previous close",
              "BASE": "range top after a tight base: prior 10-session high, when that 10-session range <= 1.5x ATR14 "
                      "(Wilder, as of the previous session)"}
BDECS = tuple(f"B-{lv}" for lv in LEVELS)
DECISIONS = ("E", "I") + BDECS
RES_WIN, RES_TOL, RES_SEP = 60, 0.01, 5
BASE_WIN, BASE_ATR_X = 10, 1.5
FT_MIN, FT_GAIN = 60, 0.01           # follow-through: +1% above the level within 60 min, no 5-min close back below
EARLY_MIN, MID_MIN = 60, 240         # first cross before 10:15 = early; before 13:15 = mid; else late
VOL15 = 15                           # candles up to and including the cross candle
LOCK_BANDS = (0.02, 0.05, 0.10, 0.20)   # NSE price bands: a B fill locked at one of them is not a real fill
SOURCES = ("refit", "refitS", "tab")          # refitS = refit, only stocks graded STRONG on data to 2022
WINDOWS = ("W", "S")
SLIP, SLIP_STRESS, SLIP_STRESS_ILLIQ, ILLIQ_TURNOVER = 0.0005, 0.0015, 0.0025, 5e7   # Rs 5 cr
COST_DELIV, COST_INTRA = isd.COST["btst"], isd.COST["intraday"]
POOLED_MIN = 100                     # shared pattern: pooled in-sample trades needed
OOS_MIN_HELD = 5                     # "held out-of-sample": OOS n >= this, net > 0, stress > 0, >= 90th pct of random
N_RAND = 40 if FAST else 200
N_PERM = 40 if FAST else 200
SEED = 20261201
ROOM_MIN = 0.12
DROPPED = {}                         # symbols left out of the analysis and why (private results.json only)
# r5 (2 Dec 2026, post-run reviews L12/L16): robustness outputs only; every r4 number is unchanged.
# trades.csv.gz = every IS and OOS trade of these rules; robustness.json = OOS splits of each rule (robustness()).
DUMP_VARIANTS = PRIMARY_VARIANTS + tuple(f"refit|S|{d}|{e}" for d in ("I", "B-H55", "B-H20") for e in EXITS) + ("refit|W|E|H5",)
DUMP_BRK_KEYS, DUMP_BRK_MIN_N = ("refitS|W", "refit|W"), 20   # breakout styles with n >= 20 in the IS or OOS row
TRADES_MAX_BYTES = 45e6     # r5 review: trades.csv.gz above this is not uploaded (est. 8-10 MB; contents API limit 100 MB)
TIERS = ("<5", "5-20", "20-100", ">100", "unknown")          # median daily turnover (Rs cr) of the 250 sessions before
OOS_YEARS = (2023, 2024, 2025, 2026)
OUTCOMES = ("target", "stop", "time")
TRADE_COLS = ["rule_kind", "variant_or_row", "symbol", "entry_date", "entry_time", "exit_date", "period", "net_pct",
              "stress_pct", "outcome", "nifty_above_ema50", "turnover_tier", "window"]

# Conditions: (key, description). Thresholds fixed in advance (brief research-04). "today" = the decision-time
# values (E: the whole day; I: candles to 14:59, volume compared with the prior sessions' volume to 14:59).
CONDS = [
    ("rvol>=1.5", "volume >= 1.5x the mean of the prior 20 sessions"),
    ("rvol>=2", "volume >= 2x the mean of the prior 20 sessions"),
    ("rvol>=3", "volume >= 3x the mean of the prior 20 sessions"),
    ("rvol>=5", "volume >= 5x the mean of the prior 20 sessions"),
    ("flat", "|day return| < 1% (price vs the previous close)"),
    ("up1-3", "day return +1% to +3%"),
    ("up>3", "day return > +3%"),
    ("closepos>=0.7", "price in the top 30% of the day's range so far ((P-L)/(H-L) >= 0.7)"),
    (">vwap", "price above the day's VWAP (volume x (H+L+C)/3, as stock_snapshot)"),
    ("gap>prevhigh", "opened above the previous session's high"),
    (">20dhigh", "price above the highest high of the prior 20 sessions"),
    ("rsi<40", "RSI14 (Wilder) < 40"),
    ("rsi40-60", "40 <= RSI14 < 60"),
    ("rsi60-70", "60 <= RSI14 < 70"),
    ("squeeze", "Bollinger width (20, 2 sd) below the 20th percentile of the prior 126 sessions' widths"),
    (">ema20", "price above EMA20"),
    ("ema20>ema50", "EMA20 above EMA50"),
    ("accum3", "a day in the last 3 (incl. today) with volume >= 3x, |return| < 1% and price above VWAP"),
    ("late60>=30%", "last 60 minutes' volume >= 30% of the day's (15:00 decision: 14:00-14:59 of 09:15-14:59)"),
    ("rs5>nifty", "5-session return above Nifty 50's"),
    ("nifty>ema50", "Nifty 50 above its EMA50"),
    (">55dhigh", "price above the highest high of the prior 55 sessions"),
    (">52whigh", "price above the highest high of the prior 250 sessions (52 weeks)"),
    (">resistance", "price above the tested resistance level (LEVEL_DESC['RES'])"),
    (">basetop", "price above the top of a tight base (LEVEL_DESC['BASE'])"),
    ("nifty_up", "Nifty 50 above its previous close at the decision time"),
    ("gap_break", "B only: the session opened above the level (entry at the opening price; that day's volume, VWAP "
                  "and range are not known yet, so those conditions are False)"),
    ("vol15>=2x", "B only: volume of the 15 candles up to and including the cross candle >= 2x the median of the same "
                  "15 candles over the prior 20 sessions"),
    ("vol15>=4x", "B only: as vol15>=2x, >= 4x"),
    ("early_break", "B only: first cross before 10:15 (or a gap open)"),
    ("room>=12%", "seasonal target (entry-month close x (1 + median seasonal gain); before the entry month ends, "
                  "the price stands in, as the cycle-dip alert) >= 12% above the price"),
]
NC = len(CONDS)
CI = {k: i for i, (k, _) in enumerate(CONDS)}
PATS = [()] + [(i,) for i in range(NC)] + list(combinations(range(NC), 2)) + list(combinations(range(NC), 3))
NP = len(PATS)
PAT_K = np.array([len(p) for p in PATS])
_GROUPS = [{CI[k] for k in g} for g in (("rvol>=1.5", "rvol>=2", "rvol>=3", "rvol>=5"), ("flat", "up1-3", "up>3"),
                                        ("rsi<40", "rsi40-60", "rsi60-70"), (">20dhigh", ">55dhigh", ">52whigh"),
                                        ("vol15>=2x", "vol15>=4x"), ("gap_break", "early_break"),
                                        ("gap_break", "vol15>=2x"), ("gap_break", "vol15>=4x"),
                                        ("gap_break", "rvol>=1.5"), ("gap_break", "rvol>=2"), ("gap_break", "rvol>=3"),
                                        ("gap_break", "rvol>=5"), ("gap_break", ">vwap"), ("gap_break", "closepos>=0.7"),
                                        ("gap_break", "late60>=30%"))]   # nested / exclusive / empty together
NONRED = np.array([all(len(set(p) & g) <= 1 for g in _GROUPS) for p in PATS])   # False: same as a lower k, or empty
PIDX = np.array([list(p) + [NC] * (3 - len(p)) for p in PATS])      # column NC = all True
B_ONLY = {CI[k] for k in ("gap_break", "vol15>=2x", "vol15>=4x", "early_break")}
APPLIC_EI = np.array([not (set(p) & B_ONLY) for p in PATS])       # E/I: B-only conditions are never on
F_N, F_NET, F_NET2, F_STR, F_WIN, F_STOP, F_POS = range(7)
NF = 7


def pat_name(p):
    return "ALL" if not PATS[p] else " & ".join(CONDS[i][0] for i in PATS[p])


def log(msg):
    print(msg, flush=True)


# ── private releases: the intraday_study helper, or a local folder standing in for it (tests) ────────────────
class LocalRel:
    """<root>/<tag>/<file> stands in for the private repo's releases (tests only)."""
    def __init__(self, root):
        self.root = root
        self.priv = None

    def releases(self):
        return [{"tag_name": t, "id": t} for t in sorted(os.listdir(self.root)) if os.path.isdir(os.path.join(self.root, t))]

    def assets(self, rel):
        d = os.path.join(self.root, rel["id"])
        return [{"name": n, "id": os.path.join(d, n), "_path": os.path.join(d, n)} for n in sorted(os.listdir(d))]

    def download(self, asset, path):
        _link_or_copy(asset["_path"], path)

    def release(self, tag, title):
        os.makedirs(os.path.join(self.root, tag), exist_ok=True)
        return {"tag_name": tag, "id": tag}

    def upload(self, rel, name, path):
        _link_or_copy(path, os.path.join(self.root, rel["id"], name))


def _link_or_copy(src, dst):
    """Tests only: a hard link saves disk (files are replaced, never edited in place); a copy across devices."""
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)


def release_assets(rel, tag):
    for r in rel.releases():
        if r.get("tag_name") == tag:
            return {a["name"]: a for a in rel.assets(r)}
    return {}


# ── universe and seasons ──────────────────────────────────────────────────────────────────────────────────
def universe_symbols(summary):
    st = summary.get("stocks", [])
    if UNIVERSE == "held":
        return sorted(x["symbol"] for x in st if x.get("grade") == "STRONG" and x.get("wf_worked"))
    return sorted(x["symbol"] for x in st if x.get("grade") == "STRONG")


def tab_seasons(summary, syms):
    out = {}
    for x in summary.get("stocks", []):
        if x["symbol"] in syms and x.get("entry") and x.get("hold") and isinstance(x.get("median"), (int, float)):
            out[x["symbol"]] = {"entry": int(x["entry"]), "exit": int(x["exit"]), "hold": int(x["hold"]),
                                "median": float(x["median"]), "grade": x.get("grade")}
    return out


def fit_season(months, bench, cutoff_ym):
    """cycles.py's window choice on monthly data to the end of cutoff_ym (as season_study.fit_cycle)."""
    months = {ym: m for ym, m in months.items() if ym <= cutoff_ym}
    complete = set(months)
    best, table = cy.analyse_windows(months, complete, bench)
    if not best:
        return None
    _, timing = cy.peak_trough_timing(months, complete)
    best, _ = cy.select_best(table, timing, "A")
    return {"entry": int(best["entry"]), "exit": int(best["exit"]), "hold": int(best["hold"]),
            "median": float(best["median"]), "grade": cy.grade(best), "n": best["n"], "hit": best["hit"],
            "edge": best["edge"], "fit_to": cutoff_ym}


def refit_seasons(summary, syms, bars_df, cal_df, sources, cutoff_ym=CUTOFF_YM, fallback=None):
    """Each stock's season refit on daily bars to cutoff_ym. Benchmark: the tab's stocks, truncated the same way.
    bars_df/cal_df = daily-history (cycles_long.adjusted_bars on the regular calendar). fallback = {sym: bars}
    from the minute cache when daily-history is unavailable (benchmark = the universe only; flagged)."""
    cut_date = f"{cutoff_ym}-31"
    prepared, src = {}, "daily-history"
    if bars_df is not None and len(bars_df):
        cal = cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]")
        calendar = np.array(sorted(set(cal.tolist())), dtype="datetime64[D]")
        unadj = cl.unadj_from_sources(sources)
        want = {x["symbol"] for x in summary.get("stocks", [])} | set(syms)
        sub = bars_df[bars_df["symbol"].isin(want)]            # adjusted on the whole history (cycles_long), then cut
        for s, g in sub.groupby("symbol"):
            try:
                bars, _ = cl.adjusted_bars(g.sort_values("date"), calendar, unadj, s)
            except Exception:
                continue
            if not bars:
                continue
            bars = [b for b in bars if b["date"] <= cut_date]
            if len(bars) >= 250 * cy.MIN_YEARS:
                prepared[s] = {"months": cy.build_months(bars)}
    elif fallback:
        src = "minute-cache (daily-history unavailable; benchmark = universe only)"
        for s, bars in fallback.items():
            bars = [b for b in bars if b["date"] <= cut_date]
            if len(bars) >= 250 * cy.MIN_YEARS:
                prepared[s] = {"months": cy.build_months(bars)}
    bench = cy.build_benchmark(prepared)
    out = {}
    for s in syms:
        if s in prepared:
            try:
                f = fit_season(prepared[s]["months"], bench, cutoff_ym)
            except Exception:
                f = None
            if f:
                out[s] = f
    return out, src, len(prepared), len(bench)


# ── cache: the universe's minute candles, sharded (one row group per symbol, intraday_study's format) ─────────
def shard_lists(syms, n):
    syms = sorted(syms)
    n = max(1, min(n, len(syms)))
    return [syms[i::n] for i in range(n)]


COLS = ["symbol", "time", "open", "high", "low", "close", "volume"]


def cache_schema():
    import pyarrow as pa
    return pa.schema([("symbol", pa.string()), ("time", pa.timestamp("ms", tz="Asia/Kolkata")),
                      ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
                      ("close", pa.float64()), ("volume", pa.int64())])


def extract_shards(syms, rel, refresh=False, budget_min=EXTRACT_MIN):
    """Returns (paths, info). paths = local shard files when every source file is in every shard, else None
    (time budget reached: progress saved, run again). Each source file is downloaded once for all shards; its
    rows go to per-shard temporary files on disk (memory stays at one shard at a time)."""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    os.makedirs(WORK, exist_ok=True)
    schema = cache_schema()
    shards = shard_lists(syms, NSHARDS)
    cache_rel = rel.release("study-cache", "Study data cache")
    have_assets = {a["name"]: a for a in rel.assets(cache_rel)}
    sh = []
    for chunk in shards:
        key = hashlib.sha256(("surge:" + ",".join(chunk)).encode()).hexdigest()[:10]
        name = f"surge-{key}.parquet"
        path = os.path.join(WORK, name)
        have, cached = set(), {}
        if os.path.exists(path):
            os.remove(path)
        if name in have_assets and not refresh:
            rel.download(have_assets[name], path)
            pf = pq.ParquetFile(path)
            have = set(json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]")))
            for i in range(pf.num_row_groups):
                if pf.metadata.row_group(i).num_rows:
                    cached[pf.read_row_group(i, columns=["symbol"]).column(0)[0].as_py()] = i
        tmpk = os.path.join(WORK, f"new-{key}.parquet")
        if os.path.exists(tmpk):
            os.remove(tmpk)                                  # left over from an interrupted run
        sh.append({"syms": chunk, "name": name, "path": path, "have": have, "cached": cached, "new": 0,
                   "tmp": tmpk, "writer": None})
    srcs = isd.source_assets(rel)
    todo = [a for a in srcs if any(a["name"] not in s["have"] for s in sh)]
    log(f"Cache: {len(sh)} shards, {sum(len(s['have']) for s in sh)} shard-files cached; source files {len(srcs)}, to read {len(todo)}.")
    want = pa.array(sorted(syms), type=pa.string())
    sets = [pa.array(s["syms"], type=pa.string()) for s in sh]
    tmp = os.path.join(WORK, "src.parquet")
    deadline = time.monotonic() + 60 * budget_min
    bad, partial, done = 0, False, 0
    for n, a in enumerate(todo, 1):
        if time.monotonic() > deadline:
            partial = True
            log(f"Time budget reached after {n - 1} files: saving the cache; run again to continue.")
            break
        need = [k for k, s in enumerate(sh) if a["name"] not in s["have"]]
        try:
            rel.download(a, tmp)
            pf = pq.ParquetFile(tmp)
            parts = {k: [] for k in need}
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i, columns=COLS).select(COLS)
                sym = pc.cast(t.column("symbol"), pa.string())
                t = t.set_column(0, "symbol", sym)
                if t.schema.field("time").type.tz is None:
                    raise ValueError("time column without a time zone")   # minute_daily fails on it too
                t = t.filter(pc.is_in(sym, value_set=want))
                if not t.num_rows:
                    continue
                for k in need:
                    u = t.filter(pc.is_in(t.column("symbol"), value_set=sets[k]))
                    if u.num_rows:
                        parts[k].append(u.cast(schema))
        except Exception as e:
            bad += 1
            log(f"::warning::a source file could not be read ({type(e).__name__}); it is retried next run")
            continue
        for k in need:
            s = sh[k]
            if parts[k]:
                if s["writer"] is None:
                    s["writer"] = pq.ParquetWriter(s["tmp"], schema, compression="zstd", compression_level=1)
                s["writer"].write_table(pa.concat_tables(parts[k]))
            s["have"].add(a["name"])
            s["new"] += 1
        os.remove(tmp)
        done += 1
        if done % 20 == 0:
            log(f"  read {done}/{len(todo)} files")
    for s in sh:
        if s["writer"] is not None:
            s["writer"].close()
            s["writer"] = None
        if not s["new"] and os.path.exists(s["path"]):
            continue
        new_t = pq.read_table(s["tmp"]) if os.path.exists(s["tmp"]) else None
        if new_t is not None and new_t.num_rows:
            new_t = new_t.take(pc.sort_indices(new_t, [("symbol", "ascending"), ("time", "ascending")]))
            vc = {r["values"]: r["counts"] for r in pc.value_counts(new_t.column("symbol")).to_pylist()}
        else:
            vc = {}
        offs, o = {}, 0
        for sy in sorted(vc):
            offs[sy] = (o, vc[sy]); o += vc[sy]
        meta_schema = schema.with_metadata({b"sources": json.dumps(sorted(s["have"])).encode(),
                                            b"symbols": ",".join(s["syms"]).encode(), b"built_by": b"surge_study.py"})
        out = s["path"] + ".new"
        w = pq.ParquetWriter(out, meta_schema, compression="zstd", compression_level=6)
        cpf = pq.ParquetFile(s["path"]) if (s["cached"] and os.path.exists(s["path"])) else None
        for sy in s["syms"]:
            ps = []
            if cpf is not None and sy in s["cached"]:
                ps.append(cpf.read_row_group(s["cached"][sy]).cast(schema))
            if sy in offs:
                ps.append(new_t.slice(*offs[sy]))
            if ps:
                t = pa.concat_tables(ps)
                t = t.take(pc.sort_indices(t, [("time", "ascending")]))
                w.write_table(t.cast(meta_schema), row_group_size=max(1, t.num_rows))
        w.close()
        del new_t
        os.replace(out, s["path"])
        if os.path.exists(s["tmp"]):
            os.remove(s["tmp"])
        mb = os.path.getsize(s["path"]) / 1e6
        log(f"  shard saved: {mb:.0f} MB" + ("  ::warning::near the 2 GiB release-asset limit" if mb > 1800 else ""))
        for att in range(3):                             # upload() deletes the old asset first: a failed upload = no cache
            try:
                rel.upload(cache_rel, s["name"], s["path"])
                break
            except Exception as e:
                if att == 2:
                    log(f"::warning::cache upload failed ({type(e).__name__}); the next run reads the source files again")
                else:
                    time.sleep(30 * (att + 1))
    info = {"shards": len(sh), "source_files": len(srcs), "read_now": done, "unreadable": bad, "partial": partial,
            "complete_shards": sum(1 for s in sh if all(a["name"] in s["have"] for a in srcs))}
    if partial or bad > MAX_UNREADABLE:
        return None, info
    if bad:                                              # as intraday_study.extract: a bad month must not block forever
        log(f"::warning::{bad} source file(s) unreadable: analysed without them (extraction.unreadable in results.json); "
            f"retried next run")
    return [s["path"] for s in sh], info


def cache_report(paths, syms):
    """Counts only: stocks present, candles, first/last day spread."""
    import pyarrow.parquet as pq
    present, rows, firsts, lasts, srcs = set(), 0, [], [], set()
    for p in paths:
        pf = pq.ParquetFile(p)
        srcs |= set(json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]")))
        for i in range(pf.num_row_groups):
            m = pf.metadata.row_group(i)
            if not m.num_rows:
                continue
            t = pf.read_row_group(i, columns=["symbol", "time"])
            present.add(t.column(0)[0].as_py())
            rows += m.num_rows
            tt = t.column(1)
            firsts.append(tt[0].as_py().date()); lasts.append(tt[-1].as_py().date())
    rep = {"stocks_present": len(present & set(syms)), "stocks_missing": len(set(syms) - present),
           "nifty_proxy_present": NIFTY_PROXY in present, "candles": rows, "source_files": len(srcs)}
    if firsts:
        f = sorted(firsts)
        rep["first_day_by_2015_03"] = sum(1 for x in f if x <= dt.date(2015, 3, 31))
        rep["first_day_after_2018"] = sum(1 for x in f if x > dt.date(2018, 12, 31))   # no 4-year refit to 2022
        rep["last_day_max"] = str(max(lasts))
        rep["last_day_min"] = str(min(lasts))
    return rep, present


# ── one stock: minute grid (+ volume), corporate actions, daily summary, trade outcomes ───────────────────────
def volume_grid(table, days):
    """Minute volume [days x 375] (0 where no candle), each day's last real candle minute, and the raw (uncleaned)
    open/high/low/close grids (NaN where no candle), with grid()'s filters."""
    df = table.select(["time", "open", "high", "low", "close", "volume"]).to_pandas()
    t = df["time"].dt.tz_convert("Asia/Kolkata")
    df["d"] = t.dt.tz_localize(None).dt.normalize()
    df["m"] = (t.dt.hour * 60 + t.dt.minute) - (9 * 60 + 15)
    df = df[(df["m"] >= 0) & (df["m"] < NMIN)]
    px = df[["open", "high", "low", "close"]]
    df = df[np.isfinite(px).all(axis=1) & (px > 0).all(axis=1)].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df = df.drop_duplicates(["d", "m"], keep="last")
    dd = df["d"].values.astype("datetime64[D]")
    di = np.searchsorted(days, dd)
    ok = (di < len(days)) & (days[np.minimum(di, len(days) - 1)] == dd)
    V = np.zeros((len(days), NMIN))
    V[di[ok], df["m"].values[ok].astype(int)] = np.nan_to_num(df["volume"].values[ok].astype(float))
    last = np.full(len(days), -1)
    np.maximum.at(last, di[ok], df["m"].values[ok].astype(int))
    raw = {}
    for f, k in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C")):
        a = np.full((len(days), NMIN), np.nan)
        a[di[ok], df["m"].values[ok].astype(int)] = df[f].values[ok]
        raw[k] = a
    return V, last, raw


def causal_clean(raw, prev_tail=None):
    """Bad-print filter that reads only the past (decision B acts on the minute of a cross): a candle whose close is
    > SPIKE from the median of the trailing 11 closes of the session (this candle and up to 10 before it; needs 3)
    is dropped and wicks are clipped there, as isd.grid does with its CENTRED median (which reads up to 5 candles
    ahead). The session's first two candles are never dropped, and the previous session is not used (a genuine
    gap open > 10% would otherwise be dropped). Candles without a trade stay NaN (no carried prices).
    prev_tail [D x k] (optional) seeds the window with earlier closes."""
    import pandas as pd
    C = raw["C"]
    if prev_tail is None:
        prev_tail = np.zeros((C.shape[0], 0))
    ext = np.concatenate([prev_tail, C], axis=1)
    med = pd.DataFrame(ext.T).rolling(11, min_periods=3).median().values.T[:, prev_tail.shape[1]:]
    out = {k: v.copy() for k, v in raw.items()}
    with np.errstate(invalid="ignore"):
        bad = np.abs(C / med - 1) > isd.SPIKE
        for k in ("O", "H", "L", "C"):
            out[k][bad] = np.nan
        oc_hi, oc_lo = np.fmax(out["O"], out["C"]), np.fmin(out["O"], out["C"])
        mk = np.isfinite(med)                    # no trailing median yet (candles 0-1, sparse minutes): cap at the body +-SPIKE
        hi_cap = np.fmax(np.where(mk, med, oc_hi) * (1 + isd.SPIKE), oc_hi)
        lo_cap = np.fmin(np.where(mk, med, oc_lo) * (1 - isd.SPIKE), oc_lo)
        out["H"] = np.where(out["H"] > hi_cap, hi_cap, out["H"])
        out["L"] = np.where(out["L"] < lo_cap, lo_cap, out["L"])
    return out, int(np.nansum(bad))


def grid_upto(raw, m):
    """Decision I: intraday_study.grid's bad-print filter (CENTRED 11-candle median) and price carry, run on the
    candles 09:15..m only = the grid as it stood when candle m closed. isd.grid on the whole day reads up to 5
    candles after m near m (L01 N1); identical to it wherever no candle near m is flagged. Returns H, L, C [D x m+1]."""
    import pandas as pd
    G = {k: raw[k][:, :m + 1].copy() for k in ("O", "H", "L", "C")}
    med = pd.DataFrame(G["C"].T).rolling(11, center=True, min_periods=3).median().values.T
    with np.errstate(invalid="ignore"):
        bad = np.abs(G["C"] / med - 1) > isd.SPIKE
        for k in G:
            G[k][bad] = np.nan
        hi_cap, lo_cap = med * (1 + isd.SPIKE), med * (1 - isd.SPIKE)
        oc_hi, oc_lo = np.fmax(G["O"], G["C"]), np.fmin(G["O"], G["C"])
        G["H"] = np.where(G["H"] > np.fmax(hi_cap, oc_hi), np.fmax(hi_cap, oc_hi), G["H"])
        G["L"] = np.where(G["L"] < np.fmin(lo_cap, oc_lo), np.fmin(lo_cap, oc_lo), G["L"])
    Cf = pd.DataFrame(G["C"]).ffill(axis=1).values
    has = ~np.isnan(G["O"])
    fo = G["O"][np.arange(len(Cf)), has.argmax(1)] if len(Cf) else np.zeros(0)
    Cf = np.where(np.isnan(Cf), fo[:, None], Cf)
    miss = np.isnan(G["C"])
    return {"H": np.where(miss, Cf, G["H"]), "L": np.where(miss, Cf, G["L"]), "C": Cf}


def load_stock(table, calendar, unadj_from, sym):
    """Adjusted minute grids and the per-day decision-time summary for one stock, or None."""
    g = isd.grid(table)
    if g is None:
        return None
    kd = np.isin(g["days"], calendar)
    if not kd.any():
        return None
    g = {k: (v[kd] if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    days = g["days"]
    V, last, raw = volume_grid(table, days)
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, g["O"][:, 0], g["C"][:, -1], prev_ok, unadj_from)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
            ev[j_] = True
            fct[j_] = float(g["O"][j_, 0] / g["C"][j_ - 1, -1])
    cz, cbad = causal_clean(raw)                          # trailing-only bad-print filter for decision B
    tI = np.isfinite(raw["O"][:, M_ENT_I:])               # decision I: first traded candle at/after 15:01 (review-1202 L07)
    entI = np.where(tI.any(1), M_ENT_I + tI.argmax(1), -1)
    i15 = grid_upto(raw, M_DEC)                           # decision I: candles to 14:59 only (L01 N1, L07)
    del raw
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        for k in ("O", "H", "L", "C"):
            cz[k] = cz[k] * mult[:, None]
        for k in ("H", "L", "C"):
            i15[k] = i15[k] * mult[:, None]
        std = np.array([any(abs(f / c - 1) < 1e-9 for c in isd.CA_FACTORS) for f in fct])   # split/bonus: volume too
        vf = np.where(std & ev, fct, 1.0)
        vmult = np.r_[np.cumprod(vf[::-1])[::-1][1:], 1.0]
        for k in ("O", "H", "L", "C"):
            g[k] = g[k] * mult[:, None]
        V = V / vmult[:, None]
    prev_ok &= ~ev
    nb_ = np.asarray(g["nbars"], float)
    cas = (days >= CAS_FROM) & (days <= CAS_TO) & (last == M_CAS_END) & (np.nan_to_num(nb_) >= CAS_MIN_CANDLES)
    return {"sym": sym, "days": days, "O": g["O"], "H": g["H"], "L": g["L"], "C": g["C"], "V": V, "last": last, "cas": cas,
            "prev_ok": prev_ok, "ca_events": int(ev.sum()), "spikes": int(g["spikes"]),
            "Oc": cz["O"], "Hc": cz["H"], "Lc": cz["L"], "Cc": cz["C"], "causal_bad": cbad, "I15": i15, "entI": entI}


def daily_summary(s):
    O, H, L, C, V = s["O"], s["H"], s["L"], s["C"], s["V"]
    cas = np.asarray(s.get("cas", np.zeros(len(O), bool)), bool)   # complete days ending 15:14 (closing auction)
    typ = (H + L + C) / 3.0
    with np.errstate(invalid="ignore", divide="ignore"):
        v = V.sum(1)
        vw = (V * typ).sum(1) / np.where(v > 0, v, np.nan)
        # last 60 candles of continuous trading: 14:30-15:29, or 14:15-15:14 on a closing-auction day
        late = np.where(cas, V[:, M_CAS_END - 59:M_CAS_END + 1].sum(1), V[:, M_LATE:].sum(1)) / np.where(v > 0, v, np.nan)
        k = M_DEC + 1
        G15 = s.get("I15") or {"H": H[:, :k], "L": L[:, :k], "C": C[:, :k]}
        v15 = V[:, :k].sum(1)
        vw15 = (V[:, :k] * ((G15["H"] + G15["L"] + G15["C"]) / 3.0)).sum(1) / np.where(v15 > 0, v15, np.nan)
        late15 = V[:, k - 60:k].sum(1) / np.where(v15 > 0, v15, np.nan)
    return {"o": O[:, 0].copy(), "h": H.max(1), "l": L.min(1), "c": C[:, -1].copy(), "v": v, "vwap": vw, "late": late,
            "p15": G15["C"][:, M_DEC].copy(), "h15": G15["H"].max(1), "l15": G15["L"].min(1), "v15": v15, "vwap15": vw15,
            "late15": late15, "turnover": (V * C).sum(1), "partial": (s["last"] < M_PARTIAL) & ~cas,
            "early": s["last"] < M_ENT_I, "cas": cas, "c_cont": C[:, -1].copy()}


_OFFICIAL = {}


def official_bars(sym):
    """date -> (high, low, close) from the public daily bars (bhavcopy-based; official close), or {}."""
    if sym not in _OFFICIAL:
        out = {}
        try:
            for r in json.load(open(os.path.join(OHLC_DIR, f"{sym}.json"))):
                if r.get("close") and float(r["close"]) > 0:
                    out[r["date"]] = (float(r.get("high") or 0), float(r.get("low") or 0), float(r["close"]))
        except Exception:
            pass
        _OFFICIAL[sym] = out
    return _OFFICIAL[sym]


def apply_official(ds, days, sym):
    """Closing-auction days: the end-of-day close = the official close (when on the same price scale as the minute
    data: within CAS_OFFICIAL_TOL of the 15:14 price), the day's high/low widened to include it. The last continuous
    price stays in ds['c_cont'] (time exits use the minute candles). Returns (used, missing, scale_mismatch)."""
    idx = np.where(ds["cas"])[0]
    if not len(idx):
        return 0, 0, 0
    off = official_bars(sym)
    used = miss = bad = 0
    for i in idx:
        r = off.get(str(days[i]))
        if not r:
            miss += 1
            continue
        oc = r[2]
        if abs(oc / ds["c"][i] - 1) > CAS_OFFICIAL_TOL:
            bad += 1
            continue
        ds["c"][i] = oc
        ds["h"][i] = max(ds["h"][i], oc)
        ds["l"][i] = min(ds["l"][i], oc)
        used += 1
    return used, miss, bad


def outcomes(s, decision, T, S, ent_min=None):
    """For every possible signal day d: (valid, gross return, exit kind 1/-1/0, same-day exit, exit day index).
    E: buy at day d+1's first candle open; I: buy at day d's 15:01 candle open. Target/stop scanned per session
    with intraday_study.first_hit from the entry candle; else the 15:29 close of day d+HOLD. Valid only if days
    d..d+HOLD are consecutive regular sessions with no corporate-action night."""
    O, H, L, C, prev_ok = s["O"], s["H"], s["L"], s["C"], s["prev_ok"]
    D = len(O)
    d = np.arange(D)
    lk = np.zeros(D, bool)
    if D > HOLD:
        ok = np.ones(D - HOLD, bool)
        for k in range(1, HOLD + 1):
            ok &= prev_ok[k:D - HOLD + k]
        lk[:D - HOLD] = ok
    if decision == "E":
        e = np.minimum(d + 1, D - 1)
        epx = O[e, 0]
        k0, m0 = 1, np.zeros(D, int)
    elif ent_min is not None:                              # B (or a random minute): day d, the candle ent_min[d]
        e = d
        m0 = np.where(ent_min >= 0, ent_min, 0).astype(int)
        epx = np.where(ent_min >= 0, O[d, m0], np.nan)
        k0 = 0
    else:
        e = d
        epx = O[d, M_ENT_I]
        k0, m0 = 0, np.full(D, M_ENT_I)
    valid = lk & np.isfinite(epx) & (epx > 0)
    px = np.full(D, np.nan); kind = np.zeros(D, np.int8); xday = np.full(D, -1)
    tl = epx * (1 + T) if T else None
    sl = epx * (1 - S) if S else None
    for k in range(k0, HOLD + 1):
        open_ = valid & (xday < 0)
        if not open_.any():
            break
        rows = d[open_]
        rr = rows + k
        if T or S:
            st = m0[rows] if k == k0 else np.zeros(len(rows), int)
            p_, k_ = isd.first_hit(H[rr], L[rr], O[rr], st, tl[open_] if T else None, sl[open_] if S else None)
            hit = k_ != 0
            px[rows[hit]] = p_[hit]; kind[rows[hit]] = k_[hit]; xday[rows[hit]] = rr[hit]
        if k == HOLD:
            rest = valid & (xday < 0)
            px[rest] = C[d[rest] + HOLD, -1]; xday[rest] = d[rest] + HOLD
    with np.errstate(invalid="ignore", divide="ignore"):
        gross = px / epx - 1
    same = valid & (xday == e)
    return valid, np.where(valid, gross, np.nan), kind, same, xday


def levels(ds, prev_ok):
    """Breakout levels per day, from sessions before the day only (full days)."""
    import pandas as pd
    h, l, c = ds["h"], ds["l"], ds["c"]
    pp = np.r_[False, np.asarray(ds.get("partial", np.zeros(len(h), bool)))[:-1]]   # prior day partial: its high is incomplete
    lv = {"PDH": np.where(prev_ok & ~pp, _lag(h, 1), np.nan)}
    for k, w in (("H20", 20), ("H55", 55), ("52W", 250)):
        t = _trail(h, w)
        lv[k] = np.where(np.isfinite(t).all(1), np.max(np.where(np.isfinite(t), t, -np.inf), axis=1), np.nan)
    Hw, Cw = _trail(h, RES_WIN), _trail(c, RES_WIN)
    okr = np.isfinite(Hw).all(1) & np.isfinite(Cw).all(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        near = np.abs(Hw[:, None, :] / Hw[:, :, None] - 1) <= RES_TOL          # [day, candidate level j, session k]
        cnt = near.sum(2)
        first = near.argmax(2)
        last = RES_WIN - 1 - near[:, :, ::-1].argmax(2)
        cmax = np.max(np.where(np.isfinite(Cw), Cw, -np.inf), axis=1)
        qual = okr[:, None] & (cnt >= 2) & (last - first >= RES_SEP) & (Hw >= cmax[:, None]) & (Hw > _lag(c, 1)[:, None])
        res = np.where(qual, Hw, np.inf).min(1)
    lv["RES"] = np.where(np.isfinite(res), res, np.nan)
    Hb, Lb = _trail(h, BASE_WIN), _trail(l, BASE_WIN)
    with np.errstate(invalid="ignore"):
        top = np.max(np.where(np.isfinite(Hb), Hb, -np.inf), axis=1)
        rng10 = top - np.min(np.where(np.isfinite(Lb), Lb, np.inf), axis=1)
        pc = _lag(c, 1)
        tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
        okb = np.isfinite(Hb).all(1) & (np.arange(len(c)) > 14)
        lv["BASE"] = np.where(okb & (rng10 <= BASE_ATR_X * _lag(atr, 1)), top, np.nan)
    return lv


def breakout_frame(s, ds, lv):
    """Per level: the first break of the day (gap open above it, or the first candle whose causal-cleaned high is
    above it), B's entry candle, B's decision-time values (causal candles up to the cross candle only; at a gap open
    only the opening price), and descriptors known only later (follow-through, failed break, close above, surge)."""
    Oc, Hc, Lc, Cc, V = s["Oc"], s["Hc"], s["Lc"], s["Cc"], s["V"]
    O, H, C = s["O"], s["H"], s["C"]
    D = len(Oc)
    d = np.arange(D)
    CV = np.cumsum(V, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        typ = (Hc + Lc + Cc) / 3
        vt = np.where(np.isfinite(typ), V, 0.0)
        CVV, CVT = np.cumsum(vt, axis=1), np.cumsum(np.nan_to_num(typ) * vt, axis=1)
        Hmax, Lmin = np.fmax.accumulate(Hc, axis=1), np.fmin.accumulate(Lc, axis=1)
        W15 = CV - np.concatenate([np.zeros((D, VOL15)), CV[:, :-VOL15]], axis=1)
    hasO = np.isfinite(Oc)
    fo = Oc[d, hasO.argmax(1)]
    rows = d[:, None] - np.arange(1, 21)[None, :]
    okrow = rows >= 0
    rows = np.clip(rows, 0, None)
    tt = np.arange(NMIN)[None, :]
    five = ((tt + 1) % 5 == 0)
    brk, bt = {}, {}
    for lvl in LEVELS:
        L_ = lv[lvl]
        fin = np.isfinite(L_) & s["prev_ok"]
        o0 = fo                                                         # first real candle's open
        with np.errstate(invalid="ignore"):
            gap = fin & (o0 > L_)
            hit = Hc > L_[:, None]
        ms = hit.argmax(1)
        aft = hasO & (tt > ms[:, None])                                  # first real (traded) candle after the cross
        nx = np.where(aft.any(1), aft.argmax(1), -1)
        cross = fin & ~gap & hit.any(1) & (nx >= 0)
        mstar = np.where(gap, 0, np.where(cross, ms, -1))
        ent = np.where(gap, 0, np.where(cross, nx, -1))
        ent = np.where((ent >= 0) & (s["last"] >= ent), ent, -1)          # a real candle at/after the entry candle
        e0 = np.clip(ent, 0, None)                 # fill candle one price, at the day's high, closed there, at a band
        with np.errstate(invalid="ignore", divide="ignore"):
            rpc = O[d, e0] / np.where(s["prev_ok"], np.r_[np.nan, ds["c"][:-1]], np.nan) - 1
            locked = ((ent >= 0) & (s["H"][d, e0] <= s["L"][d, e0]) & (O[d, e0] >= ds["h"] * (1 - 1e-6))
                      & (ds["c"] >= ds["h"] * (1 - 1e-6)) & (np.abs(rpc[:, None] - np.array(LOCK_BANDS)).min(1) <= 0.0025))
        ent = np.where(locked, -1, ent)                                   # upper-circuit lock: no real fill, skipped
        ok = ent >= 0
        gap, cross = gap & ok, cross & ok
        m_ = np.clip(mstar, 0, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(gap, o0, Cc[d, m_])
            Vd = np.where(gap, np.nan, CV[d, m_])
            prior = np.where(okrow, CV[rows, m_[:, None]], np.nan)
            npr = np.isfinite(prior).sum(1)
            avg = np.where(np.isfinite(prior), prior, 0).sum(1) / np.maximum(npr, 1)
            avg = np.where((npr >= 15) & (avg > 0), avg, np.nan)
            pw = np.where(okrow, W15[rows, m_[:, None]], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # days without 20 prior sessions: NaN
                ref = np.nanmedian(pw, axis=1) if D else np.zeros(0)
            ref = np.where((npr >= 15) & (ref > 0), ref, np.nan)
            b = {"P": np.where(ok, P, np.nan), "Od": np.where(gap, o0, fo), "Hd": np.where(gap, o0, Hmax[d, m_]),
                 "Ld": np.where(gap, o0, Lmin[d, m_]), "Vd": Vd,
                 "VWd": np.where(gap, np.nan, CVT[d, m_] / CVV[d, m_]),
                 "LT": np.where(gap, np.nan, (CV[d, m_] - np.where(m_ >= 60, CV[d, np.maximum(m_ - 60, 0)], 0)) / CV[d, m_]),
                 "rvol": Vd / avg, "vol15x": np.where(gap, np.nan, W15[d, m_] / ref), "gap": gap,
                 "early": gap | (cross & (ms < EARLY_MIN)), "mstar": np.where(ok, mstar, -1)}
            # descriptors (after the entry: never decision inputs)
            e_ = np.clip(ent, 0, None)
            epx = O[d, e_]
            start = np.where(gap, 0, m_ + 1)
            inwin = (tt >= start[:, None]) & (tt < (start + FT_MIN)[:, None])
            ftm = inwin & (H >= (L_ * (1 + FT_GAIN))[:, None])
            b5 = inwin & five & (C < L_[:, None])
            t_ft = np.where(ftm.any(1), ftm.argmax(1), 10 ** 6)
            t_b5 = np.where(b5.any(1), b5.argmax(1), 10 ** 6)
            aft = tt >= e_[:, None]
            f60 = np.where(aft & (tt < (e_ + 60)[:, None]), H, -np.inf).max(1) / epx - 1
            restm = aft & (tt >= (e_ + 60)[:, None])
            rest = np.where(restm.any(1), np.where(restm, H, -np.inf).max(1) / epx - 1, np.nan)
            n2 = np.full(D, np.nan)
            if D > 2:
                lk2 = np.r_[s["prev_ok"][1:-1] & s["prev_ok"][2:], False, False]
                n2[:-2] = np.where(lk2[:-2], np.fmax(ds["h"][1:-1], ds["h"][2:]) / epx[:-2] - 1, np.nan)
            rng_ = ds["h"] - ds["l"]
            brk[lvl] = {"level": L_, "ent": ent, "gap": gap, "cross": cross, "mstar": b["mstar"], "vol15x": b["vol15x"],
                        "locked": locked,
                        "ft": ok & (t_ft < 10 ** 6) & (t_ft < t_b5), "failed": ok & (inwin & (C < L_[:, None])).any(1),
                        "close_above": ok & (ds["c"] > L_),
                        "top20": ok & (np.where(rng_ > 0, (ds["c"] - ds["l"]) / np.where(rng_ > 0, rng_, 1), 0) >= 0.8),
                        "surge_60": np.where(ok, f60, np.nan), "surge_rest": np.where(ok, rest, np.nan),
                        "surge_next2": np.where(ok, n2, np.nan)}
        bt[lvl] = b
    return brk, bt


def trailing_median(x, win=250, minn=20):
    import pandas as pd
    return pd.Series(x).rolling(win, min_periods=minn).median().shift(1).values


def prepare_stock(s):
    """Everything the study needs from one stock; minute grids dropped afterwards."""
    ds = daily_summary(s)
    cas_used, cas_miss, cas_bad = apply_official(ds, s["days"], s["sym"])
    c_, pc_ = ds["c"], np.where(s["prev_ok"], np.r_[np.nan, ds["c"][:-1]], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):   # last print at the day's high/low after a >=4.9% move
        lock = ((c_ >= ds["h"] * (1 - 1e-6)) | (c_ <= ds["l"] * (1 + 1e-6))) & (np.abs(c_ / pc_ - 1) >= 0.049)
    lock_tail = ds["partial"] & lock
    eI = s.get("entI")                                     # review-1202 L07: an I fill candle locked at a price band (one
    if eI is not None:                                     # price, at the day's high so far, 2/5/10/20% above the previous
        e_, ar = np.clip(eI, 0, None), np.arange(len(c_))  # close) is no real fill: not an I candidate (as B's locked rule)
        with np.errstate(invalid="ignore", divide="ignore"):
            pI = s["O"][ar, e_]
            ds["lockI"] = ((eI >= 0) & (s["H"][ar, e_] <= s["L"][ar, e_]) & (pI >= ds["h15"] * (1 - 1e-6))
                           & (np.abs((pI / pc_ - 1)[:, None] - np.array(LOCK_BANDS)).min(1) <= 0.0025))
    ds["partial"] = ds["partial"] & ~lock
    tm = trailing_median(ds["turnover"])
    slip_st = np.where(np.isfinite(tm) & (tm >= ILLIQ_TURNOVER), SLIP_STRESS, SLIP_STRESS_ILLIQ)
    lv = levels(ds, s["prev_ok"])
    brk, bt = breakout_frame(s, ds, lv)
    out = {}
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{s['sym']}".encode()).hexdigest()[:8], 16))
    rmin = rng.integers(1, NMIN - 1, len(s["days"]))                        # random in-session entry candle
    cas_ = np.asarray(s.get("cas", np.zeros(len(rmin), bool)), bool)
    rmin = np.where(cas_, 1 + (rmin - 1) % M_CAS_END, rmin)            # closing-auction day: candles to 15:14 only
    rmin = np.where(s["last"] >= rmin, rmin, -1)
    for dec in DECISIONS + ("RAND",):
        for ex, (T, S) in EXITS.items():
            if dec == "RAND" and ex != PRIMARY_EXIT:
                continue
            em = brk[dec[2:]]["ent"] if dec.startswith("B-") else (rmin if dec == "RAND" else (s.get("entI") if dec == "I" else None))
            valid, gross, kind, same, xday = outcomes(s, dec, T, S, ent_min=em)
            cost = np.where(same, COST_INTRA, COST_DELIV)
            net = gross - cost - 2 * SLIP
            stress = gross - cost - 2 * slip_st
            win = (kind == 1) if T else (net > 0)
            jump = np.where(valid, xday if dec == "E" else xday + 1, np.arange(len(valid)) + 1)
            out[(dec, ex)] = {"valid": valid, "net": net, "stress": stress, "win": win, "stop": kind == -1,
                              "jump": np.maximum(jump, np.arange(len(valid)) + 1).astype(np.int64),
                              "same": same, "time": valid & (kind == 0)}
    days = s["days"]
    rec = {"sym": s["sym"], "days": days, "ds": ds, "prev_ok": s["prev_ok"], "out": out,
           "ca_events": s["ca_events"], "spikes": s["spikes"], "partial_days": int(ds["partial"].sum()),
           "early_close_days": int(ds["early"].sum()), "link_breaks": int((~s["prev_ok"][1:]).sum()),
           "single_price_days": int((s["H"].max(1) <= s["L"].min(1)).sum()),
           "median_turnover_cr_250": round(float(np.median(ds["turnover"][-250:])) / 1e7, 2),
           "lock_tail_days": int(lock_tail.sum()), "lv": lv, "brk": brk, "bt": bt, "entI": s.get("entI"),
           "locked_I_days": int(np.asarray(ds.get("lockI", np.zeros(0, bool))).sum()),
           "causal_bad_candles": s["causal_bad"], "cas_days": int(ds["cas"].sum()),
           "cas_official_close": [cas_used, cas_miss, cas_bad],
           "break_days": {lvl: int((brk[lvl]["ent"] >= 0).sum()) for lvl in LEVELS},
           "gap_breaks": {lvl: int(brk[lvl]["gap"].sum()) for lvl in LEVELS},
           "locked_breaks": {lvl: int(brk[lvl]["locked"].sum()) for lvl in LEVELS}}
    if s["sym"] == NIFTY_PROXY:                            # the index at any minute, for decision B's Nifty conditions
        rec["nbg"] = {"days": days, "c": ds["c"], "prev_ok": s["prev_ok"], "Cc": s["Cc"].astype(np.float32),
                      "O0": s["Oc"][:, 0].copy()}
    return rec


# ── Nifty ───────────────────────────────────────────────────────────────────────────────────────────────────
def ema(x, span):
    import pandas as pd
    return pd.Series(x).ewm(span=span, adjust=False).mean().values


def build_nifty(nifty_rows, nb, recs):
    """Daily Nifty 50 level (public file from its first date; before it NIFTYBEES scaled to it at the first common
    date, or failing that a universe-median proxy) and the 15:00 level (previous close x NIFTYBEES 15:00 / its
    previous close, or the universe median of the same ratio). Returns dict + info."""
    import pandas as pd
    js = sorted((r["date"], float(r["close"])) for r in (nifty_rows or []) if r.get("close") and float(r["close"]) > 0)
    jd = np.array([d for d, _ in js], dtype="datetime64[D]")
    jc = np.array([c for _, c in js], float)
    info = {"public_from": str(jd[0]) if len(jd) else None, "public_rows": int(len(jd))}
    # universe-median daily and 15:00 returns (fallback proxy)
    frames = []
    for r in recs.values():
        ds, po = r["ds"], r["prev_ok"]
        pc = np.r_[np.nan, ds["c"][:-1]]
        with np.errstate(invalid="ignore", divide="ignore"):
            rr = np.where(po, ds["c"] / pc - 1, np.nan)
            r15 = np.where(po, ds["p15"] / pc - 1, np.nan)
        frames.append(pd.DataFrame({"d": r["days"], "r": rr, "r15": r15}))
    med = None
    if frames:
        allf = pd.concat(frames, ignore_index=True)
        allf = allf[np.isfinite(allf["r"]) & (allf["r"].abs() < 0.2)]
        g = allf.groupby("d")
        med = pd.DataFrame({"r": g["r"].median(), "r15": g["r15"].median(), "n": g["r"].size()})
        med = med[med["n"] >= 10]
    if nb is not None:
        nd, nc = nb["days"], nb["ds"]["c"]
        npc = np.where(nb["prev_ok"], np.r_[np.nan, nc[:-1]], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            n15r = nb["ds"]["p15"] / npc
        info["pre_public_source"] = NIFTY_PROXY
    else:
        nd = np.array([], dtype="datetime64[D]"); nc = np.array([]); n15r = np.array([])
        info["pre_public_source"] = "universe-median proxy" if med is not None else None
    j0 = jd[0] if len(jd) else np.datetime64("2100-01-01")
    if nb is not None and len(nd):
        pre = nd < j0
        common = np.intersect1d(nd, jd)
        if len(common):
            c0 = common[0]
            scale = jc[np.searchsorted(jd, c0)] / nc[np.searchsorted(nd, c0)]
            a = nc[np.searchsorted(nd, common)]; b = jc[np.searchsorted(jd, common)]
            ra, rb = np.diff(a) / a[:-1], np.diff(b) / b[:-1]
            if len(ra) > 20:
                info["proxy_vs_public_daily_return_corr"] = round(float(np.corrcoef(ra, rb)[0, 1]), 4)
                info["proxy_vs_public_median_abs_diff_pct"] = round(float(np.median(np.abs(ra - rb))) * 100, 4)
                info["overlap_days"] = int(len(common))
        else:
            scale = 1.0
        dates = np.r_[nd[pre], jd]
        close = np.r_[nc[pre] * scale, jc]
    elif med is not None and len(med):
        md_ = med.index.values.astype("datetime64[D]")
        pre = md_ < j0
        lvl = np.cumprod(1 + med["r"].values[pre])
        if len(jd) and len(lvl):
            lvl = lvl / lvl[-1] * jc[0]                         # only ratios matter; joined at the public start
        dates = np.r_[md_[pre], jd]
        close = np.r_[lvl, jc]
    else:
        dates, close = jd, jc
    order = np.argsort(dates)
    dates, close = dates[order], close[order]
    e50 = ema(close, 50) if len(close) else close
    # 15:00 level
    r15 = np.full(len(dates), np.nan)
    if nb is not None and len(nd):
        j = np.searchsorted(nd, dates)
        okj = (j < len(nd)) & (nd[np.minimum(j, len(nd) - 1)] == dates)
        r15[okj] = n15r[j[okj]]
    if med is not None and len(med):
        md_ = med.index.values.astype("datetime64[D]")
        j = np.searchsorted(md_, dates)
        okj = (j < len(md_)) & (md_[np.minimum(j, len(md_) - 1)] == dates) & ~np.isfinite(r15)
        r15[okj] = 1 + med["r15"].values[j[okj]]
        info["p15_from_universe_median_days"] = int(okj.sum())
    prevc = np.r_[np.nan, close[:-1]]
    p15 = prevc * r15
    e50_15 = (2 / 51) * p15 + (1 - 2 / 51) * np.r_[np.nan, e50[:-1]]
    info["rows"] = int(len(dates)); info["from"] = str(dates[0]) if len(dates) else None
    return {"dates": dates, "close": close, "ema50": e50, "p15": p15, "ema50_15": e50_15, "prevc": prevc,
            "prev_e50": np.r_[np.nan, e50[:-1]]}, info


def nifty_at(nifty, nbg, days, mstar, gap):
    """Nifty at decision B's candle: previous Nifty close x NIFTYBEES (causal) close at that candle / its previous
    close (the opening price for a gap); EMA50 updated with it. NaN without NIFTYBEES minutes."""
    Nt = np.full(len(days), np.nan)
    if nbg is None or not len(days):
        return Nt, Nt.copy(), align(nifty, days, "prevc")
    nd = nbg["days"]
    j = np.searchsorted(nd, days)
    okj = (j < len(nd)) & (nd[np.minimum(j, len(nd) - 1)] == days) & (mstar >= 0)
    jj = np.minimum(j, len(nd) - 1)
    npc = np.where(nbg["prev_ok"], np.r_[np.nan, nbg["c"][:-1]], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lvl = np.where(gap, nbg["O0"][jj], nbg["Cc"][jj, np.clip(mstar, 0, None)].astype(float))
        ratio = np.where(okj, lvl / npc[jj], np.nan)
        prev = align(nifty, days, "prevc")
        Nt = prev * ratio
        Ne = (2 / 51) * Nt + (1 - 2 / 51) * align(nifty, days, "prev_e50")
    return Nt, Ne, prev


def align(nifty, days, key):
    d = nifty["dates"]
    if not len(d):
        return np.full(len(days), np.nan)
    j = np.searchsorted(d, days)
    ok = (j < len(d)) & (d[np.minimum(j, len(d) - 1)] == days)
    out = np.full(len(days), np.nan)
    out[ok] = nifty[key][j[ok]]
    return out


# ── features (decision-time conditions) ─────────────────────────────────────────────────────────────────────
def _lag(x, k):
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def _trail(x, w):
    """[D x w] windows of x over rows d-w..d-1 (NaN where not available)."""
    from numpy.lib.stride_tricks import sliding_window_view
    D = len(x)
    out = np.full((D, w), np.nan)
    if D > w:
        out[w:] = sliding_window_view(x.astype(float), w)[:D - w]
    return out


def _trail_mean(x, w, minn):
    """Mean of x over rows d-w..d-1 (needs >= minn finite values; NaN if the mean is not > 0)."""
    t = _trail(x, w)
    ok = np.isfinite(t)
    cnt = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(ok, t, 0.0).sum(1) / np.where(cnt > 0, cnt, 1)
    return np.where((cnt >= minn) & (m > 0), m, np.nan)


def features(rec, nifty, decision, nbg=None):
    """Condition matrix [D x (NC-1)] (all but room) and the decision price P. Uses rows <= d only; for I only
    candles to 14:59 of day d; for B only the causal-cleaned candles up to the cross candle of day d (at a gap open,
    the opening price only); plus the earlier full days."""
    import pandas as pd
    ds, po, days = rec["ds"], rec["prev_ok"], rec["days"]
    c, h, v, vw = ds["c"], ds["h"], ds["v"], ds["vwap"]
    D = len(c)
    bx = None
    if decision == "E":
        P, Od, Hd, Ld, Vd, VWd, LT, Vref = c, ds["o"], h, ds["l"], v, vw, ds["late"], v
        Nt, Ne = align(nifty, days, "close"), align(nifty, days, "ema50")
        Nprev = align(nifty, days, "prevc")
    elif decision == "I":
        P, Od, Hd, Ld, Vd, VWd, LT, Vref = ds["p15"], ds["o"], ds["h15"], ds["l15"], ds["v15"], ds["vwap15"], ds["late15"], ds["v15"]
        Nt, Ne = align(nifty, days, "p15"), align(nifty, days, "ema50_15")
        Nprev = align(nifty, days, "prevc")
    else:
        bx = rec["bt"][decision[2:]]
        P, Od, Hd, Ld, Vd, VWd, LT, Vref = bx["P"], bx["Od"], bx["Hd"], bx["Ld"], bx["Vd"], bx["VWd"], bx["LT"], None
        Nt, Ne, Nprev = nifty_at(nifty, nbg, days, bx["mstar"], bx["gap"])
    with np.errstate(invalid="ignore", divide="ignore"):
        prevC = np.where(po, _lag(c, 1), np.nan)
        prevH = np.where(po, _lag(h, 1), np.nan)
        r = P / prevC - 1
        rvol = Vd / _trail_mean(Vref, 20, 15) if bx is None else bx["rvol"]
        rng = Hd - Ld
        pos = np.where(rng > 0, (P - Ld) / np.where(rng > 0, rng, 1), 0.5)
        th = _trail(h, 20)
        hi20 = np.where(np.isfinite(th).all(1), np.max(np.where(np.isfinite(th), th, -np.inf), axis=1), np.nan)
        e20f, e50f = ema(c, 20), ema(c, 50)
        a20, a50 = 2 / 21, 2 / 51
        e20 = a20 * P + (1 - a20) * _lag(e20f, 1)
        e50 = a50 * P + (1 - a50) * _lag(e50f, 1)
        ch = np.diff(c, prepend=np.nan)
        gain = pd.Series(np.where(np.isfinite(ch), np.maximum(ch, 0), 0.0)).ewm(alpha=1 / 14, adjust=False).mean().values
        loss = pd.Series(np.where(np.isfinite(ch), np.maximum(-ch, 0), 0.0)).ewm(alpha=1 / 14, adjust=False).mean().values
        cht = P - _lag(c, 1)
        ag = (1 - 1 / 14) * _lag(gain, 1) + (1 / 14) * np.maximum(cht, 0)
        al = (1 - 1 / 14) * _lag(loss, 1) + (1 / 14) * np.maximum(-cht, 0)
        rsi = np.where(al > 0, 100 - 100 / (1 + ag / np.where(al > 0, al, 1)), np.where(ag > 0, 100.0, 50.0))
        rsi = np.where(np.arange(D) >= 15, rsi, np.nan)
        w19 = _trail(c, 19)
        win20 = np.concatenate([w19, P[:, None]], axis=1)
        m20 = win20.mean(1); sd20 = win20.std(1)
        width = 4 * sd20 / m20
        cw = pd.Series(c).rolling(20).std(ddof=0).values * 4 / pd.Series(c).rolling(20).mean().values
        pw = _trail(cw, 126)
        okw = np.isfinite(pw)
        rank = (np.where(okw, pw < width[:, None], False)).sum(1) / np.maximum(okw.sum(1), 1)
        squeeze = (okw.sum(1) >= 100) & (rank < 0.20)
        # accumulation: full-day flags of the two previous days + today's decision-time flag
        rvf = v / _trail_mean(v, 20, 15)
        accf = (rvf >= 3) & (np.abs(c / prevC - 1) < 0.01) & (c > vw)
        acct = (rvol >= 3) & (np.abs(r) < 0.01) & (P > VWd)
        acc3 = acct | (_lag(accf.astype(float), 1) == 1) | (_lag(accf.astype(float), 2) == 1)
        n5 = align(nifty, _lag_dates(days, 5), "close")
        rs5 = (P / _lag(c, 5)) - (Nt / n5)
    cond = np.zeros((D, NC - 1), bool)
    cond[:, CI["rvol>=1.5"]] = rvol >= 1.5
    cond[:, CI["rvol>=2"]] = rvol >= 2
    cond[:, CI["rvol>=3"]] = rvol >= 3
    cond[:, CI["rvol>=5"]] = rvol >= 5
    cond[:, CI["flat"]] = np.abs(r) < 0.01
    cond[:, CI["up1-3"]] = (r >= 0.01) & (r <= 0.03)
    cond[:, CI["up>3"]] = r > 0.03
    cond[:, CI["closepos>=0.7"]] = pos >= 0.7
    cond[:, CI[">vwap"]] = P > VWd
    cond[:, CI["gap>prevhigh"]] = Od > prevH
    cond[:, CI[">20dhigh"]] = P > hi20
    cond[:, CI["rsi<40"]] = rsi < 40
    cond[:, CI["rsi40-60"]] = (rsi >= 40) & (rsi < 60)
    cond[:, CI["rsi60-70"]] = (rsi >= 60) & (rsi < 70)
    cond[:, CI["squeeze"]] = squeeze
    cond[:, CI[">ema20"]] = P > e20
    cond[:, CI["ema20>ema50"]] = e20 > e50
    cond[:, CI["accum3"]] = acc3
    cond[:, CI["late60>=30%"]] = LT >= 0.30
    cond[:, CI["rs5>nifty"]] = rs5 > 0
    cond[:, CI["nifty>ema50"]] = Nt > Ne
    lv = rec["lv"]
    with np.errstate(invalid="ignore"):
        cond[:, CI[">55dhigh"]] = P > lv["H55"]
        cond[:, CI[">52whigh"]] = P > lv["52W"]
        cond[:, CI[">resistance"]] = P > lv["RES"]
        cond[:, CI[">basetop"]] = P > lv["BASE"]
        cond[:, CI["nifty_up"]] = Nt > Nprev
        if bx is not None:
            cond[:, CI["gap_break"]] = bx["gap"]
            cond[:, CI["vol15>=2x"]] = bx["vol15x"] >= 2
            cond[:, CI["vol15>=4x"]] = bx["vol15x"] >= 4
            cond[:, CI["early_break"]] = bx["early"]
    extra = {"rvol": rvol, "r": r, "P": P, "vwap": VWd}
    return cond, P, extra


def _lag_dates(days, k):
    out = np.full(len(days), np.datetime64("NaT", "D"))
    if k < len(days):
        out[k:] = days[:len(days) - k]
    return out


# ── season windows and the room condition ───────────────────────────────────────────────────────────────────
def season_frame(days, season):
    """Per day: in buy window W, in up-season S, season-instance anchor (months since 1970 of the entry month)
    and the month offset from the entry month."""
    ym = days.astype("datetime64[M]").astype(int)
    mon = ym % 12 + 1
    dom = (days - days.astype("datetime64[M]").astype("datetime64[D]")).astype(int) + 1
    E, Lh = season["entry"], season["hold"]
    off = (mon - E) % 12
    W = (off == 11) | (off == 0) | ((off == 1) & (dom <= 10))
    S = off <= Lh
    anchor = np.where(off == 11, ym + 1, ym - off)
    return W, S, anchor, off


def room_ok(rec, season, P, anchor, off):
    """Seasonal target >= 12% above P: before the entry month has ended the price stands in for the entry-month
    close (target = P x (1 + median)); later, entry-month close x (1 + median) (known: that month is over)."""
    med = season["median"] / 100.0
    days, c = rec["days"], rec["ds"]["c"]
    ym = days.astype("datetime64[M]").astype(int)
    last_idx = np.r_[np.where(np.diff(ym) != 0)[0], len(ym) - 1]
    mclose = dict(zip(ym[last_idx].tolist(), c[last_idx].tolist()))
    # the current (possibly incomplete) last month is never an entry month for a day after it: fine
    ec = np.array([mclose.get(int(a), np.nan) for a in anchor])
    with np.errstate(invalid="ignore", divide="ignore"):
        room = np.where((off == 11) | (off == 0), med, ec * (1 + med) / P - 1)
    return room >= ROOM_MIN


# ── patterns and the one-at-a-time trade chain ──────────────────────────────────────────────────────────────
def pattern_masks(cond, sel=None):
    """[NP x D] (or [sel x D]) signal masks for the patterns from a [D x NC] condition matrix."""
    cx = np.concatenate([cond, np.ones((cond.shape[0], 1), bool)], axis=1).T
    pi = PIDX if sel is None else PIDX[sel]
    return cx[pi[:, 0]] & cx[pi[:, 1]] & cx[pi[:, 2]]


# B: a gap open above the level fixes what the level implies (open > level >= previous high; price = open > level), so a
# pattern with gap_break and such a condition has the same mask as the pattern without it (a lower k in disguise)
_GAP_IMPLIES = {"PDH": ("gap>prevhigh",), "H20": ("gap>prevhigh", ">20dhigh"), "H55": ("gap>prevhigh", ">20dhigh", ">55dhigh"),
                "52W": ("gap>prevhigh", ">20dhigh", ">55dhigh", ">52whigh"), "RES": (">resistance",), "BASE": (">basetop",)}
APPLIC_B = {f"B-{lv}": np.array([not (CI["gap_break"] in p and any(CI[k] in p for k in ks)) for p in PATS])
            for lv, ks in _GAP_IMPLIES.items()}


def applicable(dec):
    return APPLIC_B[dec] if dec.startswith("B") else APPLIC_EI


def pattern_row(cond, p):
    m = np.ones(cond.shape[0], bool)
    for i in PATS[p]:
        m &= cond[:, i]
    return m


def chain(M, jump):
    """One trade at a time: for each row of M (signal days), take the first signal, then the first signal at or
    after jump[taken day], and so on. Returns (row ids, day ids) of the trades taken."""
    R, D = M.shape
    if D == 0 or R == 0:
        return np.zeros(0, int), np.zeros(0, int)
    dt_ = np.int16 if D < 32000 else np.int32
    idx = np.where(M, np.arange(D, dtype=dt_)[None, :], dt_(D))
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    nxt = np.concatenate([nxt, np.full((R, 1), D, dt_)], axis=1).astype(np.int64)
    jp = np.r_[np.minimum(jump, D), D].astype(np.int64)
    rows = np.arange(R)
    cur = nxt[:, 0]
    rl, dl = [], []
    while True:
        live = cur < D
        if not live.any():
            break
        rows, cur = rows[live], cur[live]
        rl.append(rows); dl.append(cur)
        cur = nxt[rows, jp[cur]]
    if not rl:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(rl), np.concatenate(dl)


def aggregate(rows, days, R, o, per):
    """[R x 2 x NF] sums by pattern and period (0 IS, 1 OOS)."""
    A = np.zeros((R, 2, NF))
    if not len(rows):
        return A
    key = rows * 2 + per[days]
    net, st = o["net"][days], o["stress"][days]
    for f, w in ((F_N, None), (F_NET, net), (F_NET2, net * net), (F_STR, st), (F_WIN, o["win"][days].astype(float)),
                 (F_STOP, o["stop"][days].astype(float)), (F_POS, (net > 0).astype(float))):
        A[:, :, f] = np.bincount(key, weights=w, minlength=R * 2).reshape(R, 2)
    return A


def shuffled(rng, cand, blocks, sig, jump, o, R, D):
    """R draws: the same number of signal days per block (season instance), placed at random among the block's
    candidate days, then the one-at-a-time chain. Returns per-draw (n, sum net, sum stress)."""
    n = len(cand)
    if n == 0 or not sig.any():
        return np.zeros(R), np.zeros(R), np.zeros(R)
    ub, binv = np.unique(blocks, return_inverse=True)
    sizes = np.bincount(binv)
    kb = np.bincount(binv, weights=sig.astype(float)).astype(int)
    keys = rng.random((R, n)) + 2.0 * binv[None, :]
    srt = np.argsort(keys, axis=1)
    start = np.cumsum(sizes) - sizes
    blk = np.repeat(np.arange(len(ub)), sizes)
    rank = np.arange(n) - start[blk]
    sel = rank < kb[blk]
    chosen = srt[:, sel]
    M = np.zeros((R, n), bool)                             # columns = the candidate days only
    M[np.repeat(np.arange(R), chosen.shape[1]), chosen.ravel()] = True
    rows, pos = chain(M, np.searchsorted(cand, jump[cand]))
    days = cand[pos]
    cnt = np.bincount(rows, minlength=R).astype(float)
    sn = np.bincount(rows, weights=o["net"][days], minlength=R)
    ss = np.bincount(rows, weights=o["stress"][days], minlength=R)
    return cnt, sn, ss


def dateblock_perm(pools, actual_mean, seed, R=None, chunk=50):
    """r5 (L12/L16): date-matched random for the pooled own picks. Each draw keeps the own picks' OOS signal dates:
    every own trade on date t is replaced by a trade of a stock drawn at random (without replacement on that date)
    among all the variant's stocks whose day t is an OOS candidate (in the window, a valid trade; for B a break day of
    that level), the own stock included. Same-date clustering across stocks (market moves) is thus kept in the null,
    which the per-stock shuffle (shuffled) ignores. No one-at-a-time rule across dates in a draw. p = (1 + draws with
    mean >= actual) / (1 + draws). pools = [(dates, net, stress, own flag)] per stock; own seeded stream."""
    R = N_PERM if R is None else R
    if not pools:
        return {"p_dateblock": None}
    dts = np.concatenate([p[0] for p in pools]).astype("datetime64[D]").astype(np.int64)
    net = np.concatenate([p[1] for p in pools]).astype(float)
    sig = np.concatenate([p[3] for p in pools]).astype(bool)
    keep = np.isin(dts, dts[sig])                          # only dates with an own trade matter
    dts, net, sig = dts[keep], net[keep], sig[keep]
    n_own = int(sig.sum())
    if n_own == 0:
        return {"p_dateblock": None}
    ub, binv = np.unique(dts, return_inverse=True)
    sizes = np.bincount(binv)
    kb = np.bincount(binv, weights=sig.astype(float)).astype(int)
    start = np.cumsum(sizes) - sizes
    blk = np.repeat(np.arange(len(ub)), sizes)             # block of each sorted position
    sel = (np.arange(len(dts)) - start[blk]) < kb[blk]
    rng = np.random.default_rng([seed, 2 ** 31 - 1, 5])    # not [seed, si] (those streams feed the r4 draws)
    dm = []
    for c0 in range(0, R, chunk):
        r = min(chunk, R - c0)
        srt = np.argsort(rng.random((r, len(dts))) + 2.0 * binv[None, :], axis=1)
        dm.append(net[srt[:, sel]].mean(1))
    dm = np.concatenate(dm) if dm else np.zeros(0)
    return {"p_dateblock": round(float((1 + (dm >= actual_mean - 1e-12).sum()) / (1 + len(dm))), 4),
            "dateblock_mean_net_pct": round(float(dm.mean()) * 100, 4),
            "dateblock_p95_net_pct": round(float(np.quantile(dm, 0.95)) * 100, 4), "dateblock_draws": int(len(dm)),
            "dateblock_dates": int(len(ub)), "dateblock_mean_eligible_per_date": round(float(sizes.mean()), 2),
            "dateblock_no_alt_share": round(float(kb[kb == sizes].sum()) / n_own, 4)}   # own trades on dates with no other candidate


# ── statistics helpers ──────────────────────────────────────────────────────────────────────────────────────
def sstats(a):
    """dict from one [NF] sum vector (means in %)."""
    n = a[F_N]
    if n <= 0:
        return {"n": 0}
    m = a[F_NET] / n
    out = {"n": int(n), "win": round(a[F_WIN] / n, 4), "net_pct": round(m * 100, 4),
           "stress_pct": round(a[F_STR] / n * 100, 4), "stop_rate": round(a[F_STOP] / n, 4),
           "pos_rate": round(a[F_POS] / n, 4)}
    if n > 2:
        var = (a[F_NET2] - n * m * m) / (n - 1)
        out["t"] = round(m / math.sqrt(var / n), 3) if var > 1e-12 else None   # identical returns: no t
    return out


def cluster_t(dates, net):
    """t of the mean net with standard errors clustered by calendar month of the signal (pooled trades of many
    stocks overlap in time; the per-stock permutation assumes they are independent). (t, months)."""
    net = np.asarray(net, float)
    if len(net) < 3:
        return None, 0
    _, inv = np.unique(np.asarray(dates).astype("datetime64[M]"), return_inverse=True)
    G = int(inv.max()) + 1
    if G < 2:
        return None, G
    sg = np.bincount(inv, weights=net - net.mean())
    var = float((sg ** 2).sum()) / len(net) ** 2 * G / (G - 1)
    return (round(float(net.mean() / math.sqrt(var)), 3) if var > 1e-18 else None), G


def inv_norm_sf(alpha):
    lo, hi = 0.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > alpha:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 3)


def means(A, period, f=F_NET):
    n = A[..., period, F_N]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, A[..., period, f] / np.where(n > 0, n, 1), np.nan)


def pick(A_s, minn, allowed):
    """Index of the best pattern for one stock: IS net mean among allowed patterns with >= minn IS trades;
    ties broken by more trades, then the lower pattern id. -1 if none."""
    n = A_s[:, 0, F_N]
    ok = allowed & NONRED & (n >= minn)
    if not ok.any():
        return -1
    m = np.where(ok, A_s[:, 0, F_NET] / np.where(n > 0, n, 1), -np.inf)
    m = np.round(m, 12)
    cand = np.where(ok)[0]
    order = np.lexsort((cand, -n[cand], -m[cand]))
    return int(cand[order[0]])


def spearman(a, b):
    import pandas as pd
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return None
    return round(float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank())), 4)


def q(x, ps=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return [round(float(np.quantile(x, p)) * 100, 4) for p in ps]


# ── the study ───────────────────────────────────────────────────────────────────────────────────────────────
def cache_calendar(paths):
    """date -> regular session, from the cache: intraday_study.market_moves's rule (enough stocks with >= 60 candles,
    median first candle by 09:45, median last candle at/after 15:15), except that in the closing-auction window a
    median last candle of 15:14 also counts (an F&O-heavy universe ends at 15:14 there; market_moves would drop it)."""
    import pyarrow.parquet as pq
    per, nsym = {}, 0
    for p in paths:
        pf = pq.ParquetFile(p)
        for i in range(pf.num_row_groups):
            if not pf.metadata.row_group(i).num_rows:
                continue
            df = pf.read_row_group(i, columns=["time"]).to_pandas()
            tt = df["time"].dt.tz_convert("Asia/Kolkata")
            df["d"] = tt.dt.tz_localize(None).dt.normalize()
            df["m"] = tt.dt.hour * 60 + tt.dt.minute - (9 * 60 + 15)
            df = df[(df["m"] >= 0) & (df["m"] < NMIN)]
            g = df.groupby("d")["m"].agg(["size", "min", "max"])
            g = g[g["size"] >= 60]
            nsym += 1
            for d_, a, b in zip(g.index.values.astype("datetime64[D]"), g["min"].values, g["max"].values):
                per.setdefault(d_, []).append((a, b))
    need = max(1, min(10, math.ceil(0.2 * nsym)))
    out = {}
    for d_, v in per.items():
        a = np.array(v, float)
        lastreq = M_CAS_END if CAS_FROM <= d_ <= CAS_TO else 360
        out[d_] = bool(len(v) >= need and np.median(a[:, 0]) <= 30 and np.median(a[:, 1]) >= lastreq)
    return out


def load_all(paths, syms, calendar, unadj_from):
    import pyarrow.parquet as pq
    recs, nb, failed, short = {}, None, 0, 0
    want = set(syms) | {NIFTY_PROXY}
    seen = set()
    DROPPED.clear(); DROPPED.update(too_short=[], failed=[])
    for p in paths:
        pf = pq.ParquetFile(p)
        for i in range(pf.num_row_groups):
            if not pf.metadata.row_group(i).num_rows:
                continue
            t = pf.read_row_group(i)
            sym = t.column("symbol")[0].as_py()
            if sym not in want:
                continue
            seen.add(sym)
            try:
                s = load_stock(t, calendar, unadj_from, sym)
                del t
                if s is None or len(s["days"]) < WARMUP + 60:
                    short += 1
                    DROPPED["too_short"].append(sym)
                    continue
                rec = prepare_stock(s)
                del s
            except Exception as e:
                failed += 1
                DROPPED["failed"].append(sym)
                log(f"  a stock was skipped ({type(e).__name__})")
                continue
            if sym == NIFTY_PROXY:
                nb = rec
                if NIFTY_PROXY not in syms:
                    continue
            recs[sym] = rec
            if len(recs) % 20 == 0:
                log(f"  prepared {len(recs)} stocks")
    DROPPED["missing_from_cache"] = sorted(set(syms) - seen)   # e.g. a renamed or delisted symbol
    return recs, nb, failed, short


def stock_frames(recs, nifty, seasons_by_src, nbg=None):
    """Per stock: condition matrices per decision (without room), season frames and room per source."""
    ctx = {}
    for sym, rec in recs.items():
        days = rec["days"]
        years = days.astype("datetime64[Y]").astype(int) + 1970
        per = (years > IS_END).astype(np.int64)
        # in-sample trades must end by 31 Dec IS_END: an IS signal whose 5-session hold reaches the next year would
        # let out-of-sample prices into the pick (calendar rule, no outcome used); such days are neither IS nor OOS
        emb = (per == 0) & (years[np.minimum(np.arange(len(days)) + HOLD, len(days) - 1)] > IS_END)
        c = {"per": per, "cond": {}, "P": {}, "season": {}, "years": years}
        for dec in DECISIONS:
            cond, P, extra = features(rec, nifty, dec, nbg)
            c["cond"][dec], c["P"][dec] = cond, P
            if dec == "E":
                c["extraE"] = extra
        base_ok = {}
        for dec in DECISIONS:
            ok = np.arange(len(days)) >= WARMUP
            ok &= rec["out"][(dec, PRIMARY_EXIT)]["valid"] & np.isfinite(c["P"][dec])
            if dec == "E":
                ok &= ~rec["ds"]["partial"]
            elif dec == "I":                               # no real candle at/after 15:01: no 15:01 fill
                ok &= ~rec["ds"]["early"] & ~np.asarray(rec["ds"].get("lockI", np.zeros(len(days), bool)), bool)
            # B: valid only on a break day with a real candle at/after the entry candle (breakout_frame)
            base_ok[dec] = ok & ~emb
        c["base_ok"] = base_ok
        ro = rec["out"][("RAND", PRIMARY_EXIT)]                # random-candle entries (breakout baseline)
        c["rand_ok"] = (np.arange(len(days)) >= WARMUP) & ro["valid"] & ~emb
        with np.errstate(invalid="ignore"):
            c["nifty_up_day"] = align(nifty, days, "close") > align(nifty, days, "prevc")
            c["nifty_down_day"] = align(nifty, days, "close") < align(nifty, days, "prevc")
        for src in SOURCES:
            # refitS = the refit season, only for stocks graded STRONG on data to 2022: today's STRONG list was graded
            # on data to 2026, a 2022 investor would not have had the others (the tab list's survivorship remains)
            se = seasons_by_src["refit" if src == "refitS" else src].get(sym)
            if src == "refitS" and se and se.get("grade") != "STRONG":
                se = None
            if not se:
                continue
            W, S, anchor, off = season_frame(days, se)
            room = {dec: room_ok(rec, se, c["P"][dec], anchor, off) for dec in DECISIONS}
            c["season"][src] = {"W": W, "S": S, "anchor": anchor, "room": room, "season": se}
        ctx[sym] = c
    return ctx


def full_cond(c, src, dec):
    return np.concatenate([c["cond"][dec], c["season"][src]["room"][dec][:, None]], axis=1)


def run_variant(recs, ctx, syms, src, win, dec, ex, rng_seed):
    """All patterns for every stock in one variant. Returns the [S x NP x 2 x NF] table and stock list."""
    stocks = [s for s in syms if s in ctx and src in ctx[s]["season"]]
    A = np.zeros((len(stocks), NP, 2, NF))
    every = np.zeros((len(stocks), 2, NF))
    for si, s in enumerate(stocks):
        c, rec = ctx[s], recs[s]
        o = rec["out"][(dec, ex)]
        cand = c["base_ok"][dec] & c["season"][src][win]
        ci_ = np.where(cand)[0]
        if len(ci_):                                       # only candidate days, only patterns that can be on
            sidx = np.where(applicable(dec))[0]
            PM = pattern_masks(full_cond(c, src, dec)[ci_], applicable(dec))
            rs_, pos = chain(PM, np.searchsorted(ci_, o["jump"][ci_]))
            A[si] = aggregate(sidx[rs_], ci_[pos], NP, o, c["per"])
        d_all = np.where(cand)[0]                          # every candidate day (overlapping), for reference
        every[si] = aggregate(np.zeros(len(d_all), int), d_all, 1, o, c["per"])[0]
    return stocks, A, every


def analyse_variant(recs, ctx, stocks, A, every, src, win, dec, ex, seed):
    pooled = A.sum(0)                                      # [NP x 2 x NF]
    res = {"stocks": len(stocks)}
    allowed = (PAT_K >= 1) & NONRED & applicable(dec)
    is_n = A[:, :, 0, F_N]
    # per-stock picks
    picks = {}
    for minn in MIN_SENS:
        for kset, al in (("all", allowed), ("k1", PAT_K == 1), ("k2", PAT_K == 2), ("k3", PAT_K == 3)):
            picks[(minn, kset)] = np.array([pick(A[si], minn, al) for si in range(len(stocks))])
    # shared pattern
    pn = pooled[:, 0, F_N]
    with np.errstate(invalid="ignore", divide="ignore"):
        pm_is = np.where(pn > 0, pooled[:, 0, F_NET] / np.where(pn > 0, pn, 1), np.nan)
        pm_oos = means(pooled, 1)
    shared = {}
    for kset, al in (("all", allowed), ("k1", PAT_K == 1), ("k2", PAT_K == 2), ("k3", PAT_K == 3)):
        ok = al & NONRED & (pn >= POOLED_MIN)
        if ok.any():
            cand = np.where(ok)[0]
            m = np.round(pm_is[cand], 12)
            shared[kset] = int(cand[np.lexsort((cand, -pn[cand], -m))[0]])
        else:
            shared[kset] = -1
    sp = shared["all"]
    res["shared"] = {k: ({"pattern": pat_name(v), "id": v, "is": sstats(pooled[v, 0]), "oos": sstats(pooled[v, 1]),
                          "stocks_with_oos_trades": int((A[:, v, 1, F_N] > 0).sum()),
                          "stocks_positive_oos": int(((A[:, v, 1, F_N] > 0) & (A[:, v, 1, F_NET] > 0)).sum())}
                         if v >= 0 else None) for k, v in shared.items()}
    res["all_days_one_at_a_time"] = {"is": sstats(pooled[0, 0]), "oos": sstats(pooled[0, 1])}
    ev = every.sum(0)
    res["every_candidate_day_overlapping"] = {"is": sstats(ev[0]), "oos": sstats(ev[1])}
    # random baseline (primary min, own picks), permutation tests (own picks pooled; shared pattern pooled)
    pk = picks[(MIN_TRADES, "all")]
    rows_out = []
    perm_own = np.zeros((N_PERM, 3)); perm_sh = np.zeros((N_PERM, 3))
    own_tr, sh_tr = [], []                                 # (signal dates, net) of the actual OOS trades
    db_pool = []                                           # r5: (dates, net, stress, own-trade flag) of OOS candidates
    rand_tot = np.zeros((N_RAND, 3))
    for si, s in enumerate(stocks):
        c, rec = ctx[s], recs[s]
        o = rec["out"][(dec, ex)]
        se = c["season"][src]
        cand_m = c["base_ok"][dec] & se[win] & (c["per"] == 1)
        cand = np.where(cand_m)[0]
        fc = None
        rng = np.random.default_rng([seed, si])
        rb = None
        if pk[si] >= 0 or sp >= 0:
            fc = full_cond(c, src, dec)
        if pk[si] >= 0 and len(cand):
            # draws place as many entries as the pick's actual OOS trades (chained as in A), not as many signal days:
            # clustered signal days chain to fewer trades, and a smaller-n pick vs larger-n draws inflates 'held'
            _, td = chain((pattern_row(fc, pk[si]) & c["base_ok"][dec] & se[win])[None, :], o["jump"])
            sig = np.isin(cand, td)
            own_tr.append((rec["days"][cand[sig]], o["net"][cand[sig]]))
            cnt, sn, ss = shuffled(rng, cand, np.zeros(len(cand), int), sig, o["jump"], o, N_RAND, len(cand_m))
            with np.errstate(invalid="ignore", divide="ignore"):
                mr = np.where(cnt > 0, sn / np.where(cnt > 0, cnt, 1), np.nan)
            act = A[si, pk[si], 1]
            am = act[F_NET] / act[F_N] if act[F_N] > 0 else np.nan
            okr = np.isfinite(mr)
            rb = {"mean_pct": round(float(np.nanmean(mr)) * 100, 4) if okr.any() else None,
                  "pctile_of_pick": round(float((mr[okr] < am).mean()), 3) if okr.any() and np.isfinite(am) else None,
                  "mean_trades": round(float(cnt.mean()), 2)}
            if okr.any():                                  # each draw judged by the held rule against the others
                pr = np.searchsorted(np.sort(mr[okr]), np.where(okr, mr, -np.inf), side="left") / okr.sum()
                rb["p_held_null"] = round(float((okr & (cnt >= OOS_MIN_HELD) & (sn > 0) & (ss > 0) & (pr >= 0.9)).mean()), 4)
                rb["p_pos_null"] = round(float((sn[okr] > 0).mean()), 4)
            rand_tot += np.c_[cnt, sn, ss]
            cnt, sn, ss = shuffled(rng, cand, se["anchor"][cand], sig, o["jump"], o, N_PERM, len(cand_m))
            perm_own += np.c_[cnt, sn, ss]
        if len(cand):                                      # r5 review: every stock's OOS candidates are eligible (the
            db_pool.append((rec["days"][cand], o["net"][cand], o["stress"][cand],   # docstring), not only stocks with a pick
                            sig if pk[si] >= 0 else np.zeros(len(cand), bool)))
        if sp >= 0 and len(cand):
            _, td = chain((pattern_row(fc, sp) & c["base_ok"][dec] & se[win])[None, :], o["jump"])
            sig = np.isin(cand, td)
            sh_tr.append((rec["days"][cand[sig]], o["net"][cand[sig]]))
            cnt, sn, ss = shuffled(rng, cand, se["anchor"][cand], sig, o["jump"], o, N_PERM, len(cand_m))
            perm_sh += np.c_[cnt, sn, ss]
        rows_out.append(rb)
    # pooled own-pick OOS
    own = np.zeros(NF)
    for si in range(len(stocks)):
        if pk[si] >= 0:
            own += A[si, pk[si], 1]

    def perm_p(actual, P_):
        if actual[F_N] <= 0:
            return None
        am = actual[F_NET] / actual[F_N]
        with np.errstate(invalid="ignore", divide="ignore"):
            pm = np.where(P_[:, 0] > 0, P_[:, 1] / np.where(P_[:, 0] > 0, P_[:, 0], 1), np.nan)
        ok = np.isfinite(pm)
        return {"actual_net_pct": round(am * 100, 4), "perm_mean_net_pct": round(float(np.nanmean(pm)) * 100, 4) if ok.any() else None,
                "perm_p95_net_pct": round(float(np.nanquantile(pm, 0.95)) * 100, 4) if ok.any() else None,
                "p_value": round(float((1 + (pm[ok] >= am).sum()) / (1 + ok.sum())), 4) if ok.any() else None, "draws": int(ok.sum())}
    def _ct(tr):
        if not tr:
            return {"t_month_clustered": None, "months": 0}
        t_, g_ = cluster_t(np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr]))
        return {"t_month_clustered": t_, "months": g_}
    res["own_picks_pooled_oos"] = {**sstats(own), **_ct(own_tr)}
    res["shared_oos_clustered"] = _ct(sh_tr)
    res["perm_own_picks"] = perm_p(own, perm_own)
    if res["perm_own_picks"] is not None:                  # r5: date-matched random (own stream; the draws above unchanged)
        try:
            res["perm_own_picks"].update(dateblock_perm(db_pool, own[F_NET] / own[F_N], seed))
        except Exception as e:
            res["perm_own_picks"].update({"p_dateblock": None, "dateblock_error": type(e).__name__})
    res["perm_shared"] = perm_p(pooled[sp, 1], perm_sh) if sp >= 0 else None
    with np.errstate(invalid="ignore", divide="ignore"):
        res["random_pooled_oos_net_pct"] = round(float(np.nanmean(np.where(rand_tot[:, 0] > 0, rand_tot[:, 1] / np.where(rand_tot[:, 0] > 0, rand_tot[:, 0], 1), np.nan))) * 100, 4) if (rand_tot[:, 0] > 0).any() else None
    # per-stock summary (primary min)
    per_stock = []
    for si, s in enumerate(stocks):
        p = pk[si]
        r = {"symbol": s, "pick": pat_name(p) if p >= 0 else None, "k": int(PAT_K[p]) if p >= 0 else None,
             "is": sstats(A[si, p, 0]) if p >= 0 else None, "oos": sstats(A[si, p, 1]) if p >= 0 else None,
             "random": rows_out[si], "all_days_oos": sstats(A[si, 0, 1]),
             "shared_oos": sstats(A[si, sp, 1]) if sp >= 0 else None,
             "eligible_patterns": int((allowed & (is_n[si] >= MIN_TRADES)).sum())}
        o_ = r["oos"] or {}
        r["held"] = bool(o_.get("n", 0) >= OOS_MIN_HELD and o_.get("net_pct", -1) > 0 and o_.get("stress_pct", -1) > 0
                         and (rows_out[si] or {}).get("pctile_of_pick") is not None and rows_out[si]["pctile_of_pick"] >= 0.9)
        per_stock.append(r)
    res["per_stock"] = per_stock
    # summaries of the picks
    def pick_summary(pk_):
        is_m, oos_m, oos_n, pos = [], [], [], 0
        for si, p in enumerate(pk_):
            if p < 0:
                continue
            a_i, a_o = A[si, p, 0], A[si, p, 1]
            is_m.append(a_i[F_NET] / a_i[F_N])
            if a_o[F_N] > 0:
                oos_m.append(a_o[F_NET] / a_o[F_N]); oos_n.append(a_o[F_N]); pos += a_o[F_NET] > 0
        tot = np.zeros(NF)
        for si, p in enumerate(pk_):
            if p >= 0:
                tot += A[si, p, 1]
        return {"stocks_with_pick": int((pk_ >= 0).sum()), "stocks_with_oos_trades": len(oos_m),
                "share_positive_oos": round(pos / len(oos_m), 3) if oos_m else None,
                "mean_is_net_pct": round(float(np.mean(is_m)) * 100, 4) if is_m else None,
                "mean_oos_net_pct": round(float(np.mean(oos_m)) * 100, 4) if oos_m else None,
                "pooled_oos": sstats(tot)}
    res["picks"] = {f"min{m}_{k}": pick_summary(v) for (m, k), v in picks.items()}
    res["held_stocks"] = [r["symbol"] for r in per_stock if r["held"]]
    rbs = [x for x in rows_out if x and "p_held_null" in x]
    res["held_expected_by_chance"] = round(sum(x["p_held_null"] for x in rbs), 2)   # if no pick had any skill
    res["random_share_positive_oos"] = round(float(np.mean([x["p_pos_null"] for x in rbs])), 3) if rbs else None
    # every pattern's OOS (pooled, and per stock-pattern with >= MIN_TRADES IS trades)
    okp = (pn >= POOLED_MIN) & allowed
    res["all_patterns_pooled"] = {"patterns_with_min_is": int(okp.sum()),
                                  "oos_net_quantiles_pct": q(pm_oos[okp]),
                                  "share_positive_oos": round(float((pm_oos[okp] > 0).sum() / max(1, np.isfinite(pm_oos[okp]).sum())), 3) if okp.any() else None,
                                  "share_beating_all_oos": round(float((pm_oos[okp] > pm_oos[0]).sum() / max(1, np.isfinite(pm_oos[okp]).sum())), 3) if okp.any() and np.isfinite(pm_oos[0]) else None,
                                  "by_k": {k: {"patterns": int((okp & (PAT_K == k)).sum()), "oos_net_quantiles_pct": q(pm_oos[okp & (PAT_K == k)]),
                                               "share_beating_all_oos": round(float((pm_oos[okp & (PAT_K == k)] > pm_oos[0]).mean()), 3) if (okp & (PAT_K == k)).any() and np.isfinite(pm_oos[0]) else None,
                                               "spearman_is_vs_oos": spearman(pm_is[okp & (PAT_K == k)], pm_oos[okp & (PAT_K == k)])} for k in (1, 2, 3)},
                                  "spearman_is_vs_oos": spearman(pm_is[okp], pm_oos[okp])}
    sp_ok = (is_n >= MIN_TRADES) & allowed[None, :] & (A[:, :, 1, F_N] > 0)
    mi, mo = means(A, 0), means(A, 1)
    res["all_patterns_per_stock"] = {"stock_patterns": int(sp_ok.sum()), "oos_net_quantiles_pct": q(mo[sp_ok]),
                                     "share_positive_oos": round(float((mo[sp_ok] > 0).mean()), 3) if sp_ok.any() else None,
                                     "share_beating_own_all_oos": round(float((mo[sp_ok] > np.broadcast_to(mo[:, :1], mo.shape)[sp_ok]).mean()), 3) if sp_ok.any() else None,
                                     "spearman_is_vs_oos": spearman(mi[sp_ok], mo[sp_ok])}
    # by number of conditions (Q2)
    res["by_k"] = {}
    for k in (1, 2, 3):
        ps = picks[(MIN_TRADES, f"k{k}")]
        res["by_k"][k] = {"own_picks": pick_summary(ps), "shared": res["shared"].get(f"k{k}")}
    # Bonferroni / multiple testing
    elig = np.array([r["eligible_patterns"] for r in per_stock]) if per_stock else np.zeros(0)
    nmax = int(elig.max()) if len(elig) else 0
    res["multiple_testing"] = {
        "patterns_enumerated": int(applicable(dec)[1:].sum()), "patterns_distinct": int((NONRED & applicable(dec))[1:].sum()),
        "max_eligible_per_stock": nmax,
        "median_eligible_per_stock": int(np.median(elig)) if len(elig) else 0,
        "bonferroni_z_for_5pct_at_max": inv_norm_sf(0.05 / max(1, nmax)) if nmax else None,
        "expected_max_z_under_null_at_max": round(math.sqrt(2 * math.log(nmax)), 3) if nmax > 1 else None,
        "picks_with_is_t_above_bonferroni": int(sum(1 for r in per_stock if r["is"] and r["is"].get("t") and nmax
                                                    and r["is"]["t"] >= inv_norm_sf(0.05 / max(1, r["eligible_patterns"])))),
        "shared_pattern_tested_among": int(okp.sum()),
        "bonferroni_z_shared": inv_norm_sf(0.05 / max(1, int(okp.sum()))) if okp.any() else None}
    # top 3 in-sample patterns per stock with their OOS (primary exit, refit seasons only, to keep the file small)
    if ex == PRIMARY_EXIT and src in ("refit", "refitS"):
        top = {}
        for si, s in enumerate(stocks):
            ok = (is_n[si] >= MIN_TRADES) & allowed
            if not ok.any():
                continue
            cand = np.where(ok)[0]
            order = cand[np.lexsort((cand, -is_n[si][cand], -np.round(mi[si][cand], 12)))][:3]
            top[s] = [[pat_name(p), sstats(A[si, p, 0]), sstats(A[si, p, 1])] for p in order]
        res["top3_is_per_stock"] = top
    # pooled pattern table rows (for patterns_pooled.csv)
    prow = []
    for p in range(NP):
        if pooled[p, 0, F_N] + pooled[p, 1, F_N] <= 0:
            continue
        i_, o_ = sstats(pooled[p, 0]), sstats(pooled[p, 1])
        prow.append([p, pat_name(p), int(PAT_K[p]), i_.get("n"), i_.get("win"), i_.get("net_pct"), i_.get("stress_pct"),
                     i_.get("t"), o_.get("n"), o_.get("win"), o_.get("net_pct"), o_.get("stress_pct"), o_.get("t"),
                     int((A[:, p, 0, F_N] > 0).sum()), int(((A[:, p, 1, F_N] > 0) & (A[:, p, 1, F_NET] > 0)).sum())])
    res["patterns_nonempty_pooled_is"] = int((pn > 0).sum())
    res["_pooled_rows"] = prow
    res["_picks_sens"] = {m: picks[(m, "all")] for m in MIN_SENS}
    res["_A"] = A
    res["_stocks"] = stocks
    return res


BRK_GROUPS = [   # (key, description, known only after the entry: descriptive, not a filter for B)
    ("all", "every first break of the level in the window", False), ("gap", "opened above the level", False),
    ("cross", "crossed it during the session", False),
    ("cross_vol2x", "cross with 15-candle volume >= 2x its median", False),
    ("cross_vol4x", "cross with 15-candle volume >= 4x its median", False),
    ("cross_vol_lt2x", "cross without that volume (< 2x or unknown)", False),
    ("early", "first cross before 10:15 (incl. gaps)", False), ("mid", "first cross 10:15-13:14", False),
    ("late", "first cross at/after 13:15", False),
    ("follow_through", "+1% above the level within 60 min without a 5-min close back below", True),
    ("no_follow_through", "no follow-through", True),
    ("failed", "a 1-min close back below the level within 60 min", True), ("not_failed", "no such close", True),
    ("close_above", "day closed above the level", True), ("close_below", "day closed at/below the level", True),
    ("close_top20", "day closed in the top 20% of its range", True),
    ("nifty_up_day", "Nifty 50 closed up that day", True), ("nifty_down_day", "Nifty 50 closed down that day", True)]


def brk_groups(b, c):
    ok = b["ent"] >= 0
    ms, v = b["mstar"], b["vol15x"]
    with np.errstate(invalid="ignore"):
        g = {"all": ok, "gap": b["gap"], "cross": b["cross"], "cross_vol2x": b["cross"] & (v >= 2),
             "cross_vol4x": b["cross"] & (v >= 4), "cross_vol_lt2x": b["cross"] & ~(v >= 2),
             "early": ok & (ms < EARLY_MIN), "mid": ok & (ms >= EARLY_MIN) & (ms < MID_MIN), "late": ok & (ms >= MID_MIN),
             "follow_through": b["ft"], "no_follow_through": ok & ~b["ft"], "failed": b["failed"],
             "not_failed": ok & ~b["failed"], "close_above": b["close_above"], "close_below": ok & ~b["close_above"],
             "close_top20": b["top20"], "nifty_up_day": ok & c["nifty_up_day"], "nifty_down_day": ok & c["nifty_down_day"]}
    return np.array([g[k] for k, _, _ in BRK_GROUPS])


def rand_pack(pool, jump, k, seed):
    """[N_RAND x k] random one-at-a-time entries from the pool days: each draw visits the pool in its own random order and
    takes a day unless it overlaps a trade already taken (a trade on day d blocks days d..jump[d]-1, as chain()), until it
    has k trades (-1 = pool used up). The same seed gives the same first k for any larger k."""
    R, n = N_RAND, len(pool)
    out = np.full((R, max(k, 0)), -1, np.int32)
    if n == 0 or k <= 0:
        return out
    order = np.argsort(np.random.default_rng(seed).random((R, n)), axis=1)
    W = HOLD + 2
    span = np.clip(jump[pool] - pool, 1, W)
    occ = np.zeros((R, int(pool.max()) + W + 1), bool)
    cnt, t, ar = np.zeros(R, np.int64), np.zeros(R, np.int64), np.arange(W)
    while True:
        act = np.where((cnt < k) & (t < n))[0]
        if not len(act):
            return out
        pi = order[act, t[act]]
        t[act] += 1
        cols = pool[pi][:, None] + ar
        m = ar < span[pi][:, None]
        free = ~(occ[act[:, None], cols] & m).any(1)
        a = act[free]
        if len(a):
            mf = m[free]
            occ[np.repeat(a, W)[mf.ravel()], cols[free][mf]] = True
            out[a, cnt[a]] = pool[pi[free]]
            cnt[a] += 1


def breakout_report(recs, ctx, universe, seed):
    """Owner's level-breakout question: per season source x window x level x break style, B's trades (+5%/-3% in
    5 sessions, one at a time, each style a rule of its own), IS vs OOS, vs random-candle entries on random in-window
    days (the same number of one-at-a-time trades per stock and period: rand_pack), and the surge right
    after the break (max gain in the first 60 min / rest of the day / next 2 sessions, from B's entry price)."""
    ng = len(BRK_GROUPS)
    out, rows = {}, []
    rcache, rkey = {}, None                                # random packings, shared by refit and refitS
    for src in SOURCES:
        for win in WINDOWS:
            key = f"{src}|{win}"
            if rkey != ("refit" if src == "refitS" else src):
                rcache, rkey = {}, ("refit" if src == "refitS" else src)
            out[key] = {}
            for lvl in LEVELS:
                dec = f"B-{lvl}"
                pooled = np.zeros((ng, 2, NF))
                nst = np.zeros((ng, 2), int)
                rsum = np.zeros((ng, 2, N_RAND)); rstr = np.zeros((ng, 2, N_RAND)); rn = np.zeros((ng, 2, N_RAND))
                trs = []                                   # (group, signal date, net, period) of every trade
                sv = {k: [] for k in ("s60", "rest", "n2", "gap", "per")}
                for si, sym in enumerate(universe):
                    c = ctx.get(sym)
                    if c is None or src not in c["season"]:
                        continue
                    rec = recs[sym]
                    o = rec["out"][(dec, PRIMARY_EXIT)]
                    inw = c["season"][src][win]
                    cand = c["base_ok"][dec] & inw
                    ci_ = np.where(cand)[0]
                    if not len(ci_):
                        continue
                    b = rec["brk"][lvl]
                    G = brk_groups(b, c)[:, ci_]
                    rs_, pos = chain(G, np.searchsorted(ci_, o["jump"][ci_]))
                    Ag = aggregate(rs_, ci_[pos], ng, o, c["per"])
                    trs.append((rs_, rec["days"][ci_[pos]], o["net"][ci_[pos]], c["per"][ci_[pos]]))
                    pooled += Ag
                    nst += (Ag[:, :, F_N] > 0)
                    for k_, arr in (("s60", b["surge_60"]), ("rest", b["surge_rest"]), ("n2", b["surge_next2"]),
                                    ("gap", b["gap"]), ("per", c["per"])):
                        sv[k_].append(arr[ci_])
                    ro = rec["out"][("RAND", PRIMARY_EXIT)]
                    for per in (0, 1):
                        pool = np.where(c["rand_ok"] & inw & (c["per"] == per))[0]
                        kmax = int(Ag[:, per, F_N].max())
                        if not len(pool) or kmax <= 0:
                            continue
                        ck = (sym, win, per)
                        if ck not in rcache or rcache[ck].shape[1] < kmax:
                            rcache[ck] = rand_pack(pool, ro["jump"], kmax, [seed, si, SOURCES.index(rkey), WINDOWS.index(win), per])
                        for gi in range(ng):
                            k = int(Ag[gi, per, F_N])
                            if k <= 0:
                                continue
                            sel = rcache[ck][:, :k]
                            okm = sel >= 0
                            sel = np.where(okm, sel, 0)
                            rsum[gi, per] += np.where(okm, ro["net"][sel], 0).sum(1)
                            rstr[gi, per] += np.where(okm, ro["stress"][sel], 0).sum(1)
                            rn[gi, per] += okm.sum(1)
                lvl_out = {"groups": {}, "surge": {}}
                trA, tdA, tnA, tpA = ((np.concatenate([x[j] for x in trs]) for j in range(4)) if trs else
                                      (np.zeros(0, int), np.zeros(0, "datetime64[D]"), np.zeros(0), np.zeros(0, int)))
                for gi, (gk, gdesc, post) in enumerate(BRK_GROUPS):
                    gres = {"desc": gdesc, "known_after_entry": post}
                    for per, pname in ((0, "is"), (1, "oos")):
                        st_ = sstats(pooled[gi, per])
                        st_["stocks"] = int(nst[gi, per])
                        if rn[gi, per].min() > 0 and pooled[gi, per, F_N] > 0:
                            rm = rsum[gi, per] / rn[gi, per]
                            rsm = rstr[gi, per] / rn[gi, per]
                            am = pooled[gi, per, F_NET] / pooled[gi, per, F_N]
                            st_["random_net_pct"] = round(float(rm.mean()) * 100, 4)
                            st_["random_stress_pct"] = round(float(rsm.mean()) * 100, 4)
                            st_["random_trades"] = round(float(rn[gi, per].mean()), 1)
                            if not post:                   # a style known only after the entry is not a test: no pctile
                                st_["pctile_vs_random"] = round(float((rm < am).mean()), 3)
                                m_ = (trA == gi) & (tpA == per)   # excess over random, SE clustered by signal month
                                ct, cg = cluster_t(tdA[m_], tnA[m_] - rm.mean())
                                st_["t_vs_random_month_clustered"], st_["months"] = ct, cg
                                st_["beats_random"] = bool(st_["n"] >= BRK_MIN_N and am > 0 and st_["stress_pct"] > 0
                                                           and ct is not None and ct >= BRK_T)
                        gres[pname] = st_
                        rows.append([key, lvl, gk, post, pname, st_.get("n"), st_.get("win"), st_.get("net_pct"),
                                     st_.get("stress_pct"), st_.get("random_net_pct"), st_.get("pctile_vs_random"),
                                     st_.get("stocks"), st_.get("random_trades"), st_.get("t_vs_random_month_clustered"),
                                     st_.get("months"), st_.get("beats_random"), (key, lvl, gk) == BRK_PRIMARY])
                    lvl_out["groups"][gk] = gres
                tested = [g["oos"] for g in lvl_out["groups"].values()
                          if g["oos"].get("t_vs_random_month_clustered") is not None and g["oos"]["n"] >= BRK_MIN_N]
                lvl_out["chance_oos"] = {"styles_tested": len(tested), "beat_random": int(sum(g["beats_random"] for g in tested)),
                                         "expected_by_chance": round(0.05 * len(tested), 2)}
                if sv["s60"]:
                    a = {k_: np.concatenate(v_) for k_, v_ in sv.items()}
                    for style, m in (("all", np.ones(len(a["gap"]), bool)), ("gap", a["gap"]), ("cross", ~a["gap"])):
                        for pname, pm in (("all", np.ones(len(m), bool)), ("oos", a["per"] == 1)):
                            mm = m & pm
                            n2 = a["n2"][mm]
                            lvl_out["surge"][f"{style}|{pname}"] = {
                                "n": int(mm.sum()), "first60_q_pct": q(a["s60"][mm]), "rest_of_day_q_pct": q(a["rest"][mm]),
                                "next2_sessions_q_pct": q(n2),
                                "share_first60_ge2pct": round(float((a["s60"][mm] >= 0.02).mean()), 3) if mm.any() else None,
                                "share_next2_ge5pct": round(float((n2[np.isfinite(n2)] >= 0.05).mean()), 3) if np.isfinite(n2).any() else None}
                out[key][lvl] = lvl_out
    return out, rows


BRK_COLS = ["season_window", "level", "group", "known_after_entry", "period", "n", "win", "net_pct", "stress_pct",
            "random_net_pct", "pctile_vs_random", "stocks", "random_trades", "t_vs_random_month_clustered", "months",
            "beats_random", "primary"]


def trigger_check(recs, ctx):
    """The brief's two examples (30 Nov 2026, end of day): the decision-time numbers the conditions see."""
    out = {}
    d0 = np.datetime64("2026-11-30")
    for s in ("SCHAEFFLER", "ABB"):
        if s not in recs or s not in ctx:
            continue
        days = recs[s]["days"]
        j = int(np.searchsorted(days, d0))
        if j >= len(days) or days[j] != d0:
            out[s] = "no bar on 2026-11-30"
            continue
        ex, cond = ctx[s]["extraE"], ctx[s]["cond"]["E"]
        out[s] = {"rvol": round(float(ex["rvol"][j]), 2) if np.isfinite(ex["rvol"][j]) else None,
                  "day_ret_pct": round(float(ex["r"][j]) * 100, 2) if np.isfinite(ex["r"][j]) else None,
                  "close_vs_vwap_pct": round(float(ex["P"][j] / ex["vwap"][j] - 1) * 100, 2) if np.isfinite(ex["vwap"][j]) else None,
                  "conditions_on": [CONDS[i][0] for i in range(NC - 1) if cond[j, i]],
                  "partial_close_day": bool(recs[s]["ds"]["partial"][j]),
                  "closing_auction_day": bool(recs[s]["ds"]["cas"][j])}
    return out


# ── r5: trade lists and robustness splits (private outputs; the log gets counts only) ───────────────────────────
_TIER_CACHE = {}


def turnover_tier(rec):
    """Per day: index into TIERS of the median daily turnover over the 250 sessions before (as the stress slippage)."""
    k = (rec["sym"], len(rec["days"]))
    if k not in _TIER_CACHE:
        tm = trailing_median(rec["ds"]["turnover"]) / 1e7
        with np.errstate(invalid="ignore"):
            t = np.where(tm < 5, 0, np.where(tm < 20, 1, np.where(tm < 100, 2, 3)))
        _TIER_CACHE[k] = np.where(np.isfinite(tm), t, 4).astype(np.int8)
    return _TIER_CACHE[k]


def trade_block(kind, label, rec, c, o, dec, win, td):
    """The trades whose signal days are td (one rule, one stock) as a column block."""
    td = np.asarray(td, np.int64)
    if not len(td):
        return None
    if dec == "E":
        ed, em, xd = td + 1, np.zeros(len(td), np.int64), o["jump"][td]
    else:
        ed = td
        em = (rec["brk"][dec[2:]]["ent"][td] if dec.startswith("B-") else
              (rec["entI"][td] if rec.get("entI") is not None else np.full(len(td), M_ENT_I))).astype(np.int64)
        xd = o["jump"][td] - 1
    out_ = np.where(o["stop"][td], 1, np.where(o["time"][td], 2, 0)).astype(np.int8)
    return {"kind": kind, "label": label, "sym": rec["sym"], "win": win, "entry": rec["days"][ed], "emin": em,
            "exit": rec["days"][xd], "per": c["per"][td].astype(np.int8), "net": o["net"][td], "stress": o["stress"][td],
            "outcome": out_, "nifty": c["cond"][dec][td, CI["nifty>ema50"]], "tier": turnover_tier(rec)[td]}


def variant_trades(recs, ctx, stocks, pk, sp, src, win, dec, ex, vname):
    """Own picks (MIN_TRADES), the shared pattern and ALL (one at a time), chained exactly as run_variant does."""
    blocks = []
    for si, s in enumerate(stocks):
        c, rec = ctx[s], recs[s]
        o = rec["out"][(dec, ex)]
        base = c["base_ok"][dec] & c["season"][src][win]
        if not base.any():
            continue
        fc = full_cond(c, src, dec)
        for kind, p in (("own", pk[si]), ("shared", sp), ("alldays", 0)):
            if p is None or p < 0:
                continue
            _, td = chain((pattern_row(fc, p) & base)[None, :], o["jump"])
            b = trade_block(kind, vname, rec, c, o, dec, win, td)
            if b is not None:
                blocks.append(b)
    return blocks


def breakout_trades(recs, ctx, universe, breakouts):
    """Breakout styles with n >= DUMP_BRK_MIN_N (IS or OOS row) in DUMP_BRK_KEYS, chained as breakout_report does."""
    blocks = []
    for key in DUMP_BRK_KEYS:
        src, win = key.split("|")
        for lvl in LEVELS:
            groups = (((breakouts or {}).get(key) or {}).get(lvl) or {}).get("groups") or {}
            keep = [gi for gi, (gk, _, _) in enumerate(BRK_GROUPS)
                    if max(((groups.get(gk) or {}).get(p) or {}).get("n") or 0 for p in ("is", "oos")) >= DUMP_BRK_MIN_N]
            if not keep:
                continue
            dec = f"B-{lvl}"
            for sym in universe:
                c = ctx.get(sym)
                if c is None or src not in c["season"]:
                    continue
                rec = recs[sym]
                o = rec["out"][(dec, PRIMARY_EXIT)]
                ci_ = np.where(c["base_ok"][dec] & c["season"][src][win])[0]
                if not len(ci_):
                    continue
                G = brk_groups(rec["brk"][lvl], c)[:, ci_]
                rs_, pos = chain(G, np.searchsorted(ci_, o["jump"][ci_]))
                for gi in keep:
                    b = trade_block("breakout", f"{key}|{lvl}|{BRK_GROUPS[gi][0]}", rec, c, o, dec, win,
                                    np.sort(ci_[pos[rs_ == gi]]))
                    if b is not None:
                        blocks.append(b)
    return blocks


def trades_csv_gz(blocks):
    """trades.csv.gz bytes (TRADE_COLS), streamed block by block."""
    import gzip
    bio = io.BytesIO()
    with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
        gz.write((",".join(TRADE_COLS) + "\n").encode())
        for b in blocks:
            et = [f"{9 + (15 + m) // 60:02d}:{(15 + m) % 60:02d}" for m in b["emin"].tolist()]
            pre = f"{b['kind']},{b['label']},{b['sym']},"
            lines = [f"{pre}{e},{t},{x},{'oos' if p else 'is'},{n * 100:.4f},{st * 100:.4f},{OUTCOMES[k]},{'true' if nf else 'false'},{TIERS[tr]},{b['win']}\n"
                     for e, t, x, p, n, st, k, nf, tr in zip(b["entry"].astype(str).tolist(), et, b["exit"].astype(str).tolist(),
                                                             b["per"].tolist(), b["net"].tolist(), b["stress"].tolist(),
                                                             b["outcome"].tolist(), b["nifty"].tolist(), b["tier"].tolist())]
            gz.write("".join(lines).encode())
    return bio.getvalue()


def _rstats(net, stress):
    n = len(net)
    if not n:
        return {"n": 0}
    return {"n": int(n), "net_pct": round(float(np.mean(net)) * 100, 4), "stress_pct": round(float(np.mean(stress)) * 100, 4),
            "pos_rate": round(float((net > 0).mean()), 4)}


def robustness(blocks):
    """Per rule (rule_kind, variant_or_row): IS and OOS stats; OOS split by entry year, Nifty regime at the decision
    and turnover tier; OOS mean without the best 3 trades and without the best stock (highest summed OOS net); the top
    stock's share of the summed OOS P&L; distinct OOS entry months and the top months' shares. Shares of P&L are None
    when the summed OOS P&L is <= 0 (no positive total to share)."""
    rules = {}
    for b in blocks:
        rules.setdefault((b["kind"], b["label"]), []).append(b)
    out = []
    for (kind, label), bl in rules.items():
        cat = {k: np.concatenate([b[k] for b in bl]) for k in ("entry", "per", "net", "stress", "nifty", "tier")}
        sym = np.concatenate([np.full(len(b["net"]), b["sym"], dtype=object) for b in bl])
        r = {"rule_kind": kind, "variant_or_row": label, "window": bl[0]["win"],
             "is": _rstats(cat["net"][cat["per"] == 0], cat["stress"][cat["per"] == 0])}
        m = cat["per"] == 1
        net, st, ent, nf, tr, sy = cat["net"][m], cat["stress"][m], cat["entry"][m], cat["nifty"][m], cat["tier"][m], sym[m]
        r["oos"] = _rstats(net, st)
        yr = ent.astype("datetime64[Y]").astype(int) + 1970
        r["oos_by_year"] = {str(y): _rstats(net[yr == y], st[yr == y]) for y in sorted(set(OOS_YEARS) | set(yr.tolist()))}
        r["oos_by_nifty_regime"] = {"nifty_above_ema50": _rstats(net[nf], st[nf]), "nifty_below_ema50": _rstats(net[~nf], st[~nf])}
        r["oos_by_turnover_tier"] = {TIERS[i]: _rstats(net[tr == i], st[tr == i]) for i in range(len(TIERS))}
        tot = float(net.sum())
        r["oos_pnl_sum_pct"] = round(tot * 100, 4)
        r["oos_mean_drop_best3_pct"] = round(float(np.sort(net)[:-3].mean()) * 100, 4) if len(net) > 3 else None
        if len(net):
            us, inv = np.unique(sy.astype(str), return_inverse=True)
            ssum = np.bincount(inv, weights=net)
            top = int(np.lexsort((us, -ssum))[0])
            rest = inv != top
            r["oos_top_stock"] = {"symbol": str(us[top]), "trades": int((~rest).sum()), "pnl_sum_pct": round(float(ssum[top]) * 100, 4),
                                  "share_of_pnl": round(float(ssum[top]) / tot, 4) if tot > 0 else None}
            r["oos_drop_best_stock"] = _rstats(net[rest], st[rest])
            r["oos_stocks"] = int(len(us))
            mo = ent.astype("datetime64[M]")
            um, minv = np.unique(mo, return_inverse=True)
            mc, msum = np.bincount(minv), np.bincount(minv, weights=net)
            a, b_ = int(np.argmax(mc)), int(np.argmax(msum))
            r["oos_months"] = int(len(um))
            r["oos_top_month_by_trades"] = {"month": str(um[a]), "trades": int(mc[a]), "share_of_trades": round(float(mc[a]) / len(net), 4)}
            r["oos_top_month_by_pnl"] = {"month": str(um[b_]), "pnl_sum_pct": round(float(msum[b_]) * 100, 4),
                                         "share_of_pnl": round(float(msum[b_]) / tot, 4) if tot > 0 else None}
        else:
            r.update({"oos_top_stock": None, "oos_drop_best_stock": {"n": 0}, "oos_stocks": 0, "oos_months": 0,
                      "oos_top_month_by_trades": None, "oos_top_month_by_pnl": None})
        out.append(r)
    return out


def study(paths, syms, summary, nifty_rows, bars_df, cal_df, daily_sources):
    import pyarrow.parquet as pq
    t0 = time.monotonic()
    timings = {}
    srcs = set()
    for p in paths:
        srcs |= set(json.loads((pq.ParquetFile(p).schema_arrow.metadata or {}).get(b"sources", b"[]")))
    unadj_from = cl.unadj_from_sources(srcs)
    if cal_df is not None and len(cal_df):
        cal = cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]")
        calendar = np.array(sorted(set(cal.tolist())), dtype="datetime64[D]")
        cal_src = "daily-calendar.parquet (regular sessions)"
        cc_ = cache_calendar(paths)        # daily-history is rebuilt weekly: the cache's later sessions are added
        extra = sorted(d_ for d_, ok in cc_.items() if ok and len(calendar) and d_ > calendar[-1])
        if extra:
            calendar = np.r_[calendar, np.array(extra, dtype="datetime64[D]")]
            cal_src += f" + {len(extra)} later sessions from the cache"
            log(f"Calendar: {len(extra)} sessions after daily-history's last day taken from the cache.")
    else:
        cc_ = cache_calendar(paths)
        calendar = np.array(sorted(d_ for d_, ok in cc_.items() if ok), dtype="datetime64[D]")
        cal_src = "intraday_study.market_moves rule over the cache, 15:14 closing-auction days kept (daily-calendar unavailable)"
    log(f"Calendar: {len(calendar)} regular sessions.")
    recs, nb, failed, short = load_all(paths, syms, calendar, unadj_from)
    timings["load_s"] = round(time.monotonic() - t0, 1)
    log(f"Prepared {len(recs)} stocks ({failed} failed, {short} too short); Nifty proxy {'present' if nb is not None else 'absent'}. {timings['load_s']} s")
    if failed > max(2, 0.1 * len(syms)):
        raise RuntimeError("too many stocks failed")
    nifty, ninfo = build_nifty(nifty_rows, nb, recs)
    # seasons
    t1 = time.monotonic()
    tab = tab_seasons(summary, set(recs))
    fb = None
    if bars_df is None:
        fb = {s: [{"date": str(d), "o": float(o), "h": float(h), "l": float(l), "c": float(c)}
                  for d, o, h, l, c in zip(r["days"], r["ds"]["o"], r["ds"]["h"], r["ds"]["l"], r["ds"]["c"])]
              for s, r in recs.items()}
    refit, refit_src, n_prep, n_bench = refit_seasons(summary, sorted(recs), bars_df, cal_df, daily_sources, fallback=fb)
    del fb
    timings["refit_s"] = round(time.monotonic() - t1, 1)
    log(f"Season refit to {CUTOFF_YM}: {len(refit)} of {len(recs)} stocks ({n_prep} prepared, {n_bench} benchmark months). {timings['refit_s']} s")
    seasons_by_src = {"refit": refit, "tab": tab}
    nbg = nb.get("nbg") if nb is not None else None
    ctx = stock_frames(recs, nifty, seasons_by_src, nbg)
    log("Break days per level: " + ", ".join(f"{lv} {sum(r['break_days'][lv] for r in recs.values())}" for lv in LEVELS))
    universe = [s for s in syms if s in recs]
    variants, per_stock_rows, pooled_rows = {}, [], []
    t2 = time.monotonic()
    vi = 0
    dump, dump_err = [], None                              # r5: trade blocks for trades.csv.gz / robustness.json
    for src in SOURCES:
        for win in WINDOWS:
            for dec in DECISIONS:
                for ex in EXITS:
                    vname = f"{src}|{win}|{dec}|{ex}"
                    seed = int(hashlib.sha256(f"{SEED}:{vname}".encode()).hexdigest()[:8], 16)
                    try:
                        stocks, A, every = run_variant(recs, ctx, universe, src, win, dec, ex, seed)
                        res = analyse_variant(recs, ctx, stocks, A, every, src, win, dec, ex, seed)
                    except Exception as e:                 # one failing variant must not cost the other 31
                        variants[vname] = {"stocks": 0, "error": type(e).__name__}
                        vi += 1
                        log(f"::warning::variant {vi} failed ({type(e).__name__}); the others go on")
                        continue
                    for row in res.pop("_pooled_rows"):
                        pooled_rows.append([vname] + row)
                    sens = res.pop("_picks_sens")
                    A_ = res.pop("_A"); st_ = res.pop("_stocks")
                    if vname in DUMP_VARIANTS and dump_err is None:   # r5 trade list (private trades.csv.gz)
                        try:
                            dump += variant_trades(recs, ctx, st_, sens[MIN_TRADES], (res["shared"].get("all") or {}).get("id", -1),
                                                   src, win, dec, ex, vname)
                        except Exception as e:
                            dump_err = type(e).__name__
                    rb = {r["symbol"]: r for r in res["per_stock"]}
                    for m, pk in sens.items():
                        for si, s in enumerate(st_):
                            p = pk[si]
                            i_ = sstats(A_[si, p, 0]) if p >= 0 else {}
                            o_ = sstats(A_[si, p, 1]) if p >= 0 else {}
                            r0 = rb[s]
                            se = ctx[s]["season"][src]["season"]
                            per_stock_rows.append([vname, m, s, se["entry"], se["hold"], se.get("grade"),
                                                   pat_name(p) if p >= 0 else "", int(PAT_K[p]) if p >= 0 else "",
                                                   i_.get("n"), i_.get("win"), i_.get("net_pct"), i_.get("stress_pct"), i_.get("t"),
                                                   o_.get("n"), o_.get("win"), o_.get("net_pct"), o_.get("stress_pct"),
                                                   (r0["random"] or {}).get("mean_pct") if m == MIN_TRADES else "",
                                                   (r0["random"] or {}).get("pctile_of_pick") if m == MIN_TRADES else "",
                                                   (r0["all_days_oos"] or {}).get("net_pct"), (r0["shared_oos"] or {}).get("n"),
                                                   (r0["shared_oos"] or {}).get("net_pct"),
                                                   r0["held"] if m == MIN_TRADES else "", recs[s]["partial_days"]])
                    if ex != PRIMARY_EXIT:                 # per-stock detail of the other exits: per_stock.csv.gz
                        res["held_detail"] = {r["symbol"]: {"pick": r["pick"], "oos": r["oos"]} for r in res["per_stock"] if r["held"]}
                        res.pop("per_stock")
                    variants[vname] = res
                    vi += 1
                    log(f"  variant {vi}/{len(SOURCES) * len(WINDOWS) * len(DECISIONS) * len(EXITS)} done ({res['stocks']} stocks) {round(time.monotonic() - t2)} s")
    timings["variants_s"] = round(time.monotonic() - t2, 1)
    t3 = time.monotonic()
    breakouts, brk_rows = breakout_report(recs, ctx, universe, SEED)
    timings["breakouts_s"] = round(time.monotonic() - t3, 1)
    log(f"Breakout report: {len(brk_rows)} rows. {timings['breakouts_s']} s")
    t4 = time.monotonic()                                  # r5: kept out of results.json's timings (r4 keys unchanged)
    robust = None
    if dump_err is None:
        try:
            dump += breakout_trades(recs, ctx, universe, breakouts)
            robust = {"generated_at": None, "rules": robustness(dump),
                      "fields": {"splits": "OOS trades only; year = entry year; nifty regime = Nifty 50 above its EMA50 at the "
                                           "decision (the nifty>ema50 condition); turnover tier = median daily turnover of the 250 "
                                           "sessions before the signal (Rs cr; unknown = fewer than 20 sessions)",
                                 "stats": "n, net_pct and stress_pct = mean per trade after costs (%), pos_rate = share with net > 0",
                                 "own": f"own picks at min trades {MIN_TRADES}", "shared": "the variant's shared pattern",
                                 "alldays": "every in-window candidate day, one trade at a time",
                                 "breakout": f"breakout styles with n >= {DUMP_BRK_MIN_N} (IS or OOS) in {', '.join(DUMP_BRK_KEYS)}"}}
        except Exception as e:
            dump_err = type(e).__name__
    log(f"Trade list: {sum(len(b['net']) for b in dump) if dump_err is None else 0} trades, "
        f"{len(robust['rules']) if robust else 0} rules{'' if dump_err is None else ' (failed: ' + dump_err + ')'}. "
        f"{round(time.monotonic() - t4, 1)} s")
    stocks_meta = {s: {"days": int(len(r["days"])), "from": str(r["days"][0]), "to": str(r["days"][-1]),
                       "ca_events": r["ca_events"], "spike_bars": r["spikes"], "partial_close_days": r["partial_days"],
                       "early_close_days": r["early_close_days"], "session_link_breaks": r["link_breaks"],
                       "single_price_days": r["single_price_days"],
                       "partial_close_recent": [str(d) for d in r["days"][r["ds"]["partial"]][-10:]],
                       "median_turnover_cr_250": r["median_turnover_cr_250"], "lock_tail_days": r["lock_tail_days"],
                       "season_refit": refit.get(s), "season_tab": tab.get(s), "causal_bad_candles": r["causal_bad_candles"],
                       "break_days": r["break_days"], "gap_breaks": r["gap_breaks"],
                       "cas_days": r["cas_days"], "cas_official_close_used_missing_mismatch": r["cas_official_close"],
                       "locked_breaks_skipped": r["locked_breaks"], "locked_I_days_skipped": r.get("locked_I_days", 0)}
                  for s, r in recs.items()}
    agree = sum(1 for s in refit if s in tab and refit[s]["entry"] == tab[s]["entry"])
    res = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "universe": UNIVERSE, "universe_size": len(syms), "stocks_prepared": len(recs), "stocks_failed": failed,
        "stocks_too_short": short, "dropped_stocks": dict(DROPPED),
        "conditions": [{"key": k, "desc": d} for k, d in CONDS],
        "patterns_enumerated": NP - 1, "patterns_by_k": {1: NC, 2: NC * (NC - 1) // 2, 3: NC * (NC - 1) * (NC - 2) // 6},
        "patterns_enumerated_E_I": int(APPLIC_EI[1:].sum()), "patterns_distinct": int(NONRED[1:].sum()),
        "patterns_distinct_E_I": int((NONRED & APPLIC_EI)[1:].sum()),
        "settings": {"is_end": IS_END, "is_embargo": "in-sample signal days whose 5-session hold ends after the in-sample year are dropped (neither IS nor OOS)",
                     "hold_sessions": HOLD, "exits": {k: list(v) for k, v in EXITS.items()},
                     "min_trades": MIN_TRADES, "min_trades_sensitivity": list(MIN_SENS), "pooled_min": POOLED_MIN,
                     "warmup_sessions": WARMUP, "random_draws": N_RAND, "permutation_draws": N_PERM,
                     "costs_pct": {"delivery_round_trip": round(COST_DELIV * 100, 4), "intraday_round_trip": round(COST_INTRA * 100, 4),
                                   "slippage_side": SLIP * 100, "stress_side": SLIP_STRESS * 100,
                                   "stress_side_illiquid": SLIP_STRESS_ILLIQ * 100, "illiquid_below_turnover_cr": ILLIQ_TURNOVER / 1e7,
                                   "trade_value_rs": isd.TRADE_VALUE, "schedule": "zerodha.com/charges, checked 1 Dec 2026; same-day exit = intraday, carried = delivery incl. DP Rs 15.34 per scrip per sell day",
                                   "illiquid_rule": "median of daily sum(minute volume x close) over the 250 sessions before the signal day (needs 20, else illiquid)",
                                   "win_rule": "target touched (gross); a win nets the target minus costs and slippage"},
                     "decision_I": "candles 09:15-14:59 (bad-print filter run on those candles only: no later candle read), entry at the 15:01 candle's open",
                     "decision_E": "whole day, entry at the next session's first candle open",
                     "decision_B": ("level breakout: levels from sessions before the day; the first candle whose high "
                                    "(after a CAUSAL bad-print filter: trailing 11-candle median, no later candle read) is "
                                    "above the level = the cross; entry at the open of the next candle with a trade (none left = no trade); "
                                    "a session whose first trade opens above the level = gap, entry at that opening price with only that "
                                    "price known. A fill candle locked at a price band (one price, the day's high and close, 2/5/10/20% from the "
                                    "previous close) is no real fill: skipped and counted per stock (locked_breaks_skipped). PDH is "
                                    "not used the day after a partial-close day. B and I hold to the 5th session after the entry day, "
                                    "E to the 4th (5 sessions from the signal day). The surge measures start at the fill candle's open "
                                    "(before slippage) over every first break (not only chained trades); a cross after 14:29 has a "
                                    "shorter first-60-min window and no rest-of-day value. Conditions use candles up to the cross candle. Entry fill and exits use "
                                    "intraday_study.grid's cleaned candles, as E and I. One B decision per level type."),
                     "levels": LEVEL_DESC,
                     "breakout_descriptors": {k: d for k, d, _ in BRK_GROUPS},
                     "breakout_random_baseline": "entries at a random candle (seeded per stock) on random in-window days, "
                                                 "the same number of one-at-a-time trades per stock and period (rand_pack); pctile (descriptive), t vs random "
                                                 "(month-clustered) and beats_random (OOS n >= 20, net and stress > 0, t >= 1.645) "
                                                 "only for styles known at the entry",
                     "fills": ("target = limit at entry open x (1+T), needs a print 0.05% through (a session's first candle opening beyond it fills at that open); stop = stop order, fills at the level or the open of a candle opening through it; same candle = stop first unless it opened at/above the target; 5th-session 15:29 close otherwise (the last real price on a partial day). A trade is scored only if all 5 sessions after the signal are linked regular sessions in the data (no corporate-action night): signals in the last 5 sessions (open trades) and holds across a missing day or a non-regular session are not scored. I decision: entry at the open of the first candle with a trade at/after 15:01 (none = not a candidate); a fill candle locked at a price band (one price, the day's high so far, 2/5/10/20% above the previous close) is not a candidate (locked_I_days_skipped). No other circuit-limit model (single-price days are counted per stock)."),
                     "windows": {"W": "month before the buy month, the buy month, calendar days 1-10 of the month after",
                                 "S": "buy month to sell month inclusive"},
                     "season_sources": {"refit": f"cycles.py rule A refit on daily bars to {CUTOFF_YM} (honest)",
                                        "refitS": f"refit to {CUTOFF_YM}, only stocks graded STRONG on that data (honest universe; the tab list's survivorship remains)",
                                        "tab": "data/cycles/summary.json season (fitted on the full history: look-ahead, optimistic)"},
                     "closing_auction": ("NSE closing auction (F&O stocks, 2026-08-03..2026-12-04): a day in that window whose "
                                         "last candle is 15:14 with >= 355 candles is complete, not partial: it can be an E "
                                         "signal day, its high is the next day's prior-day-high level, B entries need a "
                                         "candle at/after the entry candle (to 15:14), the last-60-minute share uses 14:15-15:14, "
                                         "the end-of-day close is the official close from data/backtest/raw_ohlc when within 3% "
                                         "of the 15:14 price (else the 15:14 price; counts in closing_auction_official_close = "
                                         "[used, missing, scale mismatch]); time exits use the last continuous price (15:14). "
                                         "Volume stays minute volume (the auction volume is not in the data). Genuine partial "
                                         "days (data ending early otherwise) are handled as before."),
                     "primary_variants": list(PRIMARY_VARIANTS),
                     "held_rule": f"OOS n >= {OOS_MIN_HELD}, OOS net mean > 0, OOS stress mean > 0, pick at/above the 90th percentile of random draws"},
        "calendar_source": cal_src, "calendar_sessions": int(len(calendar)), "unadjusted_from": unadj_from,
        "nifty": ninfo, "refit_source": refit_src, "refit_stocks": len(refit), "refit_entry_agrees_with_tab": agree,
        "refit_grades": {g: sum(1 for v in refit.values() if v["grade"] == g) for g in ("STRONG", "MODERATE", "WEAK", "NONE")},
        "partial_close_days_total": int(sum(r["partial_days"] for r in recs.values())),
        "closing_auction_days_total": int(sum(r["cas_days"] for r in recs.values())),
        "closing_auction_official_close": [int(sum(r["cas_official_close"][k] for r in recs.values())) for k in range(3)],
        "trigger_check": trigger_check(recs, ctx),
        "breakouts": breakouts,
        "stocks": stocks_meta, "variants": variants, "timings": timings,
        "caveat": ("Universe = today's STRONG list (selected on 2020-2026 data): survivorship/selection bias that the "
                   "season refit does not remove. Thousands of patterns were tried: read every in-sample number as "
                   "optimistic and judge only the out-of-sample columns. Not financial advice."),
    }
    res["_r5"] = {"trades": dump if dump_err is None else None, "robust": robust, "error": dump_err}   # popped in main
    return res, per_stock_rows, pooled_rows, brk_rows


PER_STOCK_COLS = ["variant", "min_trades", "symbol", "season_entry", "season_hold", "season_grade", "pick", "k",
                  "is_n", "is_win", "is_net_pct", "is_stress_pct", "is_t", "oos_n", "oos_win", "oos_net_pct",
                  "oos_stress_pct", "random_oos_net_pct", "pick_pctile_vs_random", "all_days_oos_net_pct",
                  "shared_oos_n", "shared_oos_net_pct", "held", "partial_close_days"]
POOLED_COLS = ["variant", "pattern_id", "pattern", "k", "is_n", "is_win", "is_net_pct", "is_stress_pct", "is_t",
               "oos_n", "oos_win", "oos_net_pct", "oos_stress_pct", "oos_t", "stocks_with_is_trades", "stocks_positive_oos"]


def to_csv(cols, rows):
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if x is None else x for x in r])
    return b.getvalue().encode()


def headline(res):
    h = {"generated_at": res["generated_at"], "universe": res["universe"], "stocks": res["stocks_prepared"],
         "patterns_enumerated": res["patterns_enumerated"], "refit_stocks": res["refit_stocks"],
         "nifty": res["nifty"], "partial_close_days_total": res["partial_close_days_total"], "variants": {}}
    order = [v for v in PRIMARY_VARIANTS if v in res["variants"]] + [v for v in res["variants"] if v not in PRIMARY_VARIANTS]
    for v in order:
        r = res["variants"][v]
        if "error" in r:                                   # failed variant: listed, not tabulated
            h.setdefault("failed_variants", []).append(v)
            continue
        p = r["picks"].get(f"min{MIN_TRADES}_all", {})
        sh = r["shared"].get("all") or {}
        h["variants"][v] = {
            "primary": PRIMARY_LABEL if v in PRIMARY_VARIANTS else None,
            "stocks": r["stocks"], "own_picks_mean_is_net_pct": p.get("mean_is_net_pct"),
            "own_picks_mean_oos_net_pct": p.get("mean_oos_net_pct"), "own_picks_share_positive_oos": p.get("share_positive_oos"),
            "own_picks_pooled_oos": r["own_picks_pooled_oos"], "random_pooled_oos_net_pct": r["random_pooled_oos_net_pct"],
            "perm_own_p": (r["perm_own_picks"] or {}).get("p_value"),
            "shared_pattern": sh.get("pattern"), "shared_is": sh.get("is"), "shared_oos": sh.get("oos"),
            "perm_shared_p": (r["perm_shared"] or {}).get("p_value"),
            "all_days_oos": r["all_days_one_at_a_time"]["oos"], "held_stocks": r["held_stocks"],
            "held_expected_by_chance": r["held_expected_by_chance"], "random_share_positive_oos": r["random_share_positive_oos"],
            "shared_oos_t_month_clustered": r["shared_oos_clustered"]["t_month_clustered"],
            "all_patterns_pooled_share_positive_oos": r["all_patterns_pooled"]["share_positive_oos"],
            "all_patterns_pooled_spearman_is_oos": r["all_patterns_pooled"]["spearman_is_vs_oos"],
            "by_k_mean_is_oos": {k: [x["own_picks"].get("mean_is_net_pct"), x["own_picks"].get("mean_oos_net_pct"),
                                     (x["own_picks"].get("pooled_oos") or {}).get("net_pct")] for k, x in r["by_k"].items()}}
    h["primary_variants"] = list(PRIMARY_VARIANTS)
    bp = (((res.get("breakouts") or {}).get(BRK_PRIMARY[0]) or {}).get(BRK_PRIMARY[1]) or {}).get("groups") or {}
    h["breakout_primary"] = {"rule": "/".join(BRK_PRIMARY), "label": PRIMARY_LABEL, **(bp.get(BRK_PRIMARY[2]) or {})}
    h["closing_auction_days_total"] = res.get("closing_auction_days_total")
    return h


def fmt(x, nd=2):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def markdown(res, h):
    L = [f"# research-04 surge study — {res['generated_at']}", "",
         f"Universe pinned to public commit {res.get('universe_pin', {}).get('commit', '')[:12]} "
         f"(summary.json as of {res.get('universe_pin', {}).get('as_of')}).", "",
         f"Universe {res['universe']} ({res['universe_size']} stocks, {res['stocks_prepared']} prepared). "
         f"{res['patterns_enumerated']} patterns (1-3 of {NC} conditions). In-sample signals to {IS_END}, out-of-sample after. "
         f"Season refit to {CUTOFF_YM}: {res['refit_stocks']} stocks ({res['refit_source']}). Nifty before "
         f"{res['nifty'].get('public_from')}: {res['nifty'].get('pre_public_source')}. Partial-close days flagged: "
         f"{res['partial_close_days_total']}; closing-auction (15:14, complete) days: {res.get('closing_auction_days_total')} "
         f"(official close used / missing / scale mismatch: {res.get('closing_auction_official_close')}).", "",
         f"**Primary variants {PRIMARY_LABEL}:** {', '.join(PRIMARY_VARIANTS)}; breakout rule {'/'.join(BRK_PRIMARY)}. "
         "They are listed first in every table; everything else is sensitivity.", "", f"Caveat: {res['caveat']}", "",
         f"Costs (Zerodha, Rs {isd.TRADE_VALUE:,.0f} a trade): delivery {COST_DELIV * 100:.3f}%, same-day exit {COST_INTRA * 100:.3f}% round trip; "
         f"slippage {SLIP * 100:.2f}%/side (net), stress {SLIP_STRESS * 100:.2f}%/side ({SLIP_STRESS_ILLIQ * 100:.2f}% when the prior 250-session median "
         f"turnover is below Rs {ILLIQ_TURNOVER / 1e7:.0f} cr). Win = target touched; net and stress columns are after all of it.", "",
         "## Variants (min trades %d): own picks IS -> OOS, shared pattern, baselines" % MIN_TRADES, "",
         "| variant | stocks | own IS % | own OOS % | share + OOS | pooled own OOS n / net % / stress % | random OOS % | perm p (own) | shared pattern | shared IS n / % | shared OOS n / % | perm p (shared) | ALL OOS n / % | held (chance) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, x in h["variants"].items():
        po, si, so, ad = x["own_picks_pooled_oos"] or {}, x["shared_is"] or {}, x["shared_oos"] or {}, x["all_days_oos"] or {}
        L.append(f"| {v}{' ' + PRIMARY_LABEL if v in PRIMARY_VARIANTS else ''} | {x['stocks']} | {fmt(x['own_picks_mean_is_net_pct'])} | {fmt(x['own_picks_mean_oos_net_pct'])} | "
                 f"{fmt(x['own_picks_share_positive_oos'])} | {po.get('n', '')} / {fmt(po.get('net_pct'))} / {fmt(po.get('stress_pct'))} | "
                 f"{fmt(x['random_pooled_oos_net_pct'])} | {fmt(x['perm_own_p'], 3)} | {x['shared_pattern'] or ''} | "
                 f"{si.get('n', '')} / {fmt(si.get('net_pct'))} | {so.get('n', '')} / {fmt(so.get('net_pct'))} | {fmt(x['perm_shared_p'], 3)} | "
                 f"{ad.get('n', '')} / {fmt(ad.get('net_pct'))} | {len(x['held_stocks'])} ({fmt(x['held_expected_by_chance'])}) |")
    L += ["", "## How many conditions (own picks restricted to k conditions; mean IS -> mean OOS net %)", "",
          "| variant | k=1 | k=2 | k=3 |", "|---|---|---|---|"]
    for v, x in h["variants"].items():
        b = x["by_k_mean_is_oos"]
        L.append(f"| {v}{' ' + PRIMARY_LABEL if v in PRIMARY_VARIANTS else ''} | " + " | ".join(f"{fmt(b[k][0])} -> {fmt(b[k][1])} (pooled {fmt(b[k][2])})" for k in (1, 2, 3)) + " |")
    L += ["", "## Stocks whose own pick held out-of-sample (%s)" % res["settings"]["held_rule"], ""]
    for v in h["variants"]:
        r = res["variants"][v]
        if r.get("held_stocks"):
            rows = {x["symbol"]: x for x in r["per_stock"]} if "per_stock" in r else r.get("held_detail", {})
            L.append(f"- {v}: " + "; ".join(f"{s} [{rows[s]['pick']}] OOS n {rows[s]['oos']['n']}, win {rows[s]['oos']['win']}, "
                                            f"net {rows[s]['oos']['net_pct']}%, stress {rows[s]['oos']['stress_pct']}%" for s in r["held_stocks"]))
    hc = {}
    for r in res["variants"].values():
        for s in r["held_stocks"]:
            hc[s] = hc.get(s, 0) + 1
    L += ["", f"Primary variants (fixed in advance): {', '.join(PRIMARY_VARIANTS)}; the rest are sensitivity. 'held (chance)' = "
          "held count expected if no pick had any skill. Perm p shuffles each stock separately: read it with the "
          f"month-clustered t (results.json). Held in how many of the {len(res['variants'])} variants: "
          + (", ".join(f"{s} {n}" for s, n in sorted(hc.items(), key=lambda z: -z[1])) or "none")]
    L += ["", "## Level breakouts (decision B, +5%/-3% in 5 sessions; each style chained as its own rule)", "",
          "Levels: " + "; ".join(f"{k} = {v}" for k, v in LEVEL_DESC.items()) + ". Rows marked * are known only after "
          "the entry (descriptive, no pctile). Random = random-candle entries on random in-window days, the same number of "
          "one-at-a-time trades per stock. t = OOS mean minus the random mean, standard error clustered by month; judge on t "
          "(the pctile over-rejects when stocks break on the same dates). "
          f"Pre-registered breakout rule: {'/'.join(BRK_PRIMARY)} (and variant refitS|W|B-H20|T5S3). Every style is listed; "
          "B variants' own picks are compared with random break days of the same level (a stricter null).", ""]
    for key in ("refitS|W", "refitS|S", "refit|W", "refit|S"):
        bk = (res.get("breakouts") or {}).get(key) or {}
        if not bk:
            continue
        L += [f"### {key}", "", "| level | style | IS n / win / net % | OOS n / win / net % / stress % | OOS random % | OOS pctile vs random | OOS t vs random |",
              "|---|---|---|---|---|---|---|"]
        for lvl in LEVELS:
            for gk, _, post in BRK_GROUPS:
                g = ((bk.get(lvl) or {}).get("groups") or {}).get(gk) or {}
                i_, o_ = g.get("is") or {}, g.get("oos") or {}
                if not i_.get("n") and not o_.get("n"):
                    continue
                L.append(f"| {lvl} | {gk}{' *' if post else ''}{' ' + PRIMARY_LABEL if (key, lvl, gk) == BRK_PRIMARY else ''} | {i_.get('n', 0)} / {fmt(i_.get('win'))} / {fmt(i_.get('net_pct'))} | "
                         f"{o_.get('n', 0)} / {fmt(o_.get('win'))} / {fmt(o_.get('net_pct'))} / {fmt(o_.get('stress_pct'))} | "
                         f"{fmt(o_.get('random_net_pct'))} | {'n/a' if post else fmt(o_.get('pctile_vs_random'))} | "
                         f"{fmt(o_.get('t_vs_random_month_clustered'))} |")
        ch = [((bk.get(lv) or {}).get("chance_oos") or {}) for lv in LEVELS]
        L += ["", f"Styles known at the entry with OOS n >= {BRK_MIN_N}: {sum(x.get('styles_tested', 0) for x in ch)}; beat random "
              f"(t >= {BRK_T}, net and stress > 0): {sum(x.get('beat_random', 0) for x in ch)}; expected by chance with no edge: "
              f"{round(sum(x.get('expected_by_chance', 0) for x in ch), 2)}. Styles overlap (all = gap + cross, ...): compare "
              "the two counts; do not pick single rows."]
        L += ["", "Surge right after the break (all periods; quantiles 5/25/50/75/95 % of the max gain from B's entry):", ""]
        for lvl in LEVELS:
            sg = ((bk.get(lvl) or {}).get("surge") or {})
            for style in ("gap", "cross"):
                x = sg.get(f"{style}|all") or {}
                if x.get("n"):
                    L.append(f"- {lvl} {style} (n {x['n']}): first 60 min {x['first60_q_pct']}; rest of day {x['rest_of_day_q_pct']}; "
                             f"next 2 sessions {x['next2_sessions_q_pct']} (>= +5%: {x['share_next2_ge5pct']})")
        L.append("")
    L += ["", "## Conditions", ""] + [f"- `{k}`: {d}" for k, d in CONDS]
    L += ["", "Trigger check (30 Nov 2026, end of day): " + json.dumps(res["trigger_check"]), ""]
    L += dateblock_section(res, h)
    return "\n".join(L)


def dateblock_section(res, h):
    """r5: appended after the r4 summary (whose text is unchanged)."""
    L = ["", "## Date-matched random", "",
         "Own picks pooled OOS vs random trades on the SAME signal dates: each own trade replaced by a stock drawn at random "
         f"among those that were OOS candidates on that date ({N_PERM} draws; dateblock_perm). It keeps the same-date "
         "clustering across stocks that the per-stock shuffle (perm p) ignores, so p (date-matched) is the fairer test. "
         "Trade lists: trades.csv.gz; splits by year / Nifty regime / turnover / stock / month: robustness.json.", "",
         "Eligible / date = candidates per own-trade date; no-alt = share of own trades on dates where no other stock was a "
         "candidate (those draws equal the own trade, so p tends to 1 there: the test has little power when eligible / date is near 1).", "",
         "| variant | own OOS n / net % | perm p (per-stock shuffle) | date-matched random mean % (p95) | p (date-matched) | eligible / date (no-alt) |",
         "|---|---|---|---|---|---|"]
    for v in h["variants"]:
        pp = res["variants"][v].get("perm_own_picks") or {}
        if not pp:
            continue
        po = res["variants"][v]["own_picks_pooled_oos"]
        L.append(f"| {v}{' ' + PRIMARY_LABEL if v in PRIMARY_VARIANTS else ''} | {po.get('n', '')} / {fmt(po.get('net_pct'))} | "
                 f"{fmt(pp.get('p_value'), 3)} | {fmt(pp.get('dateblock_mean_net_pct'))} ({fmt(pp.get('dateblock_p95_net_pct'))}) | "
                 f"{fmt(pp.get('p_dateblock'), 3)} | {fmt(pp.get('dateblock_mean_eligible_per_date'))} ({fmt(pp.get('dateblock_no_alt_share'))}) |")
    L.append("")
    return L


def load_daily_history(rel):
    """(bars_df, cal_df, sources) from release daily-history, or (None, None, set())."""
    try:
        assets = release_assets(rel, md.TAG)
        if md.BARS not in assets or md.CAL not in assets:
            log("::warning::daily-history assets missing: calendar and season refit fall back to the minute cache")
            return None, None, set()
        os.makedirs(WORK, exist_ok=True)
        bp, cp = os.path.join(WORK, md.BARS), os.path.join(WORK, md.CAL)
        rel.download(assets[md.BARS], bp)
        rel.download(assets[md.CAL], cp)
        bars_df, sources = md.read_parquet(bp)
        cal_df, _ = md.read_parquet(cp)
        return bars_df, cal_df, sources
    except Exception as e:
        log(f"::warning::daily history not available ({type(e).__name__})")
        return None, None, set()


def load_summary():
    """The universe file: SURGE_SUMMARY (tests / override), else data/cycles/summary.json at SUMMARY_COMMIT
    (git show; 'main'/'HEAD'/'' = the checked-out file). Returns (summary, pin info)."""
    import subprocess
    if SUMMARY_FILE:
        b = open(SUMMARY_FILE, "rb").read()
        src = "file (SURGE_SUMMARY override)"
        commit = "override"
    elif SUMMARY_COMMIT.lower() in ("", "main", "head", "working-tree"):
        b = open(SUMMARY_PATH, "rb").read()
        src, commit = "checked-out working tree (not pinned)", "working-tree"
    else:
        import re   # a commit hash only: a value starting with "-" would reach git as an option (--upload-pack=...)
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", SUMMARY_COMMIT):
            raise RuntimeError("summary commit must be main or a commit hash")
        r = subprocess.run(["git", "show", f"{SUMMARY_COMMIT}:{SUMMARY_PATH}"], capture_output=True, timeout=120)
        if r.returncode != 0:
            subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", SUMMARY_COMMIT], capture_output=True, timeout=300)
            r = subprocess.run(["git", "show", f"{SUMMARY_COMMIT}:{SUMMARY_PATH}"], capture_output=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError("pinned summary commit not available")
        b, src, commit = r.stdout, "git show (pinned commit)", SUMMARY_COMMIT
    summary = json.loads(b)
    return summary, {"commit": commit, "source": src, "as_of": summary.get("as_of"),
                     "sha256_8": hashlib.sha256(b).hexdigest()[:8]}


def main():
    t0 = time.monotonic()
    if UNIVERSE not in ("strong", "held"):
        log(f"::error::SURGE_UNIVERSE must be strong or held")
        return 1
    try:
        summary, pin = load_summary()
    except RuntimeError:
        log("::error::the pinned universe commit's data/cycles/summary.json could not be read (fetch it or set summary_commit)")
        return 1
    syms = universe_symbols(summary)
    log(f"Universe file: {pin['source']}, commit {pin['commit'][:12]}, as of {pin['as_of']}.")
    log(f"Universe: {len(syms)} stocks ({UNIVERSE}); min trades {MIN_TRADES}; probe {PROBE}.")
    local = os.environ.get("SURGE_LOCAL_ROOT")
    if local:
        rel = LocalRel(local)
    else:
        rel = isd.Rel()
        if not rel.priv.ok:
            log("No private-repo access: nothing to do.")
            return 0
    cache_syms = sorted(set(syms) | {NIFTY_PROXY})
    paths, info = extract_shards(cache_syms, rel, refresh=REFRESH)
    log(f"Extraction: {info['read_now']} files read, {info['unreadable']} unreadable, {info['complete_shards']}/{info['shards']} shards complete. {round(time.monotonic() - t0)} s")
    if paths is None:
        log("::warning::the cache is not complete yet (time budget or unreadable files); run again to continue. No results written.")
        return 0 if not info["unreadable"] else 1
    rep, present = cache_report(paths, cache_syms)
    log("Cache: " + ", ".join(f"{k} {v}" for k, v in rep.items() if not isinstance(v, str)))
    bars_df, cal_df, dsrc = load_daily_history(rel)
    log(f"Daily history: {0 if bars_df is None else len(bars_df):,} bars, {0 if bars_df is None else bars_df['symbol'].nunique()} stocks, "
        f"{0 if cal_df is None else int(cal_df['regular'].sum())} regular sessions.")
    if cal_df is not None and len(cal_df) and rep.get("last_day_max"):
        cal_last = str(cal_df[cal_df["regular"]]["d"].max())[:10]
        log(f"Cache days to {rep['last_day_max']}; daily-history sessions to {cal_last}.")
        if cal_last < rep["last_day_max"]:
            log("::warning::daily-history is older than the minute cache; the later sessions come from the cache")
    if PROBE:
        log(f"Probe done: cache built and validated, nothing analysed. {round(time.monotonic() - t0)} s")
        return 0
    if rep["stocks_present"] < 0.5 * len(syms):
        log("::error::fewer than half the universe is in the cache; nothing written")
        return 1
    try:
        nifty_rows = json.load(open(NIFTY_FILE))
    except Exception:
        nifty_rows = []
    res, ps_rows, pool_rows, brk_rows = study(paths, syms, summary, nifty_rows, bars_df, cal_df, dsrc)
    res["universe_pin"] = pin
    res["cache"] = rep
    res["extraction"] = info                                # counts only (files read / unreadable / shards)
    r5 = res.pop("_r5", None) or {}
    bad_v = sum(1 for r in res["variants"].values() if "error" in r)
    out_local = os.environ.get("SURGE_OUT")
    priv = None if local else rel.priv
    failed = []

    def put(name, data, msg):
        if out_local:
            os.makedirs(out_local, exist_ok=True)
            with open(os.path.join(out_local, name), "wb") as f:
                f.write(data)
        if priv is None:
            return
        for att in range(4):                                # put_bytes retries 409/422 only: also 5xx, resets, timeouts
            try:
                priv.put_bytes(f"{OUT_DIR}/{name}", data, msg)
                return
            except Exception as e:
                if att == 3:
                    failed.append(name)
                    log(f"::error::writing {name} failed ({type(e).__name__}); the other files are still written")
                else:
                    time.sleep(20 * (att + 1))
    rj = isd.to_json(res)
    try:
        h = headline(res)
        hj = isd.to_json(h)
        mdb = markdown(res, h).encode()
    except Exception:
        put("results.json", rj, "research-04 surge study: results")   # keep the long run's numbers; the job still fails
        raise
    put("results.json", rj, "research-04 surge study: results")
    put("headline.json", hj, "research-04 surge study: headline")
    import gzip                                             # 192 variants: the two big tables are gzipped CSV
    put("per_stock.csv.gz", gzip.compress(to_csv(PER_STOCK_COLS, ps_rows), mtime=0), "research-04 surge study: per stock")
    put("patterns_pooled.csv.gz", gzip.compress(to_csv(POOLED_COLS, pool_rows), mtime=0), "research-04 surge study: pooled patterns")
    put("breakouts.csv", to_csv(BRK_COLS, brk_rows), "research-04 surge study: level breakouts")
    put("summary.md", mdb, "research-04 surge study: summary")
    if r5.get("trades") is not None and r5.get("robust") is not None:   # r5 robustness outputs
        r5["robust"]["generated_at"] = res["generated_at"]
        put("robustness.json", isd.to_json(r5["robust"]), "research-04 surge study: robustness splits")
        try:                                               # r5 review: a gzip/memory failure or an oversized file costs this file only
            tz = trades_csv_gz(r5["trades"])
        except Exception as e:
            tz = None
            log(f"::error::trades.csv.gz not built ({type(e).__name__}); the other files are written")
        if tz is not None and len(tz) > TRADES_MAX_BYTES:
            log(f"::error::trades.csv.gz is {len(tz) / 1e6:.1f} MB (cap {TRADES_MAX_BYTES / 1e6:.0f} MB): not written")
            tz = None
        if tz is None:
            failed.append("trades.csv.gz")
        else:
            put("trades.csv.gz", tz, "research-04 surge study: trade list")
            log(f"Trade list file {len(tz) / 1e6:.1f} MB.")
    else:
        failed += ["trades.csv.gz", "robustness.json"]
        log(f"::error::trade list / robustness not written ({r5.get('error')}); the other files are written")
    log(f"Done: {res['stocks_prepared']} stocks, {len(res['variants'])} variants ({bad_v} failed), {len(pool_rows)} pooled rows, "
        f"{len(ps_rows)} per-stock rows; results.json {len(rj) / 1e6:.1f} MB; {N_OUT - len(failed)}/{N_OUT} files written. "
        f"Total {round(time.monotonic() - t0)} s")
    return 1 if (failed or bad_v) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages (they can carry data or URLs)
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        print(f"::error::{type(e).__name__}; message withheld from the public log")
        sys.exit(1)
