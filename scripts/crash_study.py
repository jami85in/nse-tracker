#!/usr/bin/env python3
"""
crash_study.py — research-03: what came before every >=10% fall in the Indian market?

Answers Q1-Q7 (+ Q3b) of handoff/research-03-crash/00-brief.md:
  Q1  every >=10% fall of the Sensex (1997+) and Nifty 50 (2007+), two trough conventions, fast/slow tags
  Q2  state of every pre-registered indicator 60/40/20/10/5/1 sessions before each peak and at the -5% mark
  Q3  indicators / combinations "present before every episode" (with a circular-shift chance null)
  Q3b common-sign map (coverage, episode x indicator heat map), FAMILY WARNING COUNT k=2..12, slow/fast type split
  Q4  precision / lift / recall / false alarms per year / lead / fall-already-happened, N = 20/60/120 sessions
  Q5  the owner's exit-and-rebuy trade measured in QUANTITY, after Zerodha charges, slippage and Indian
      capital-gains tax (default: short-term case; LTCG and pre-tax as sensitivities); explicit rebuy gain
  Q6  event study of the shock list in events.csv (historian agent's file; columns date,name,category,
      india_specific,source)
  Q7  walk-forward (choose on <= 2015, test after) and leave-one-episode-out

Timing (no look-ahead): a signal on India session t uses data known at the close of t. Series that close
after India (US, Europe, commodities, FX, US rates) are usable from the NEXT India session (obs date < t);
FRED series carry an extra publication lag (SERIES table). Trades execute at the next India session's open
(the "close" column executes at the next session's close).

Data: Yahoo (yfinance) + FRED CSV, fetched on GitHub Actions with retries; a missing series is recorded and
every indicator built on it is "undefined" (never "off"). Raw downloads are cached gzip-compressed in the
PRIVATE repo (analysis/crash_study/raw/raw_series.csv.gz) and used when a fetch fails. Breadth comes from the
public daily archive data/backtest/raw_ohlc (+ raw_ohlc_hist if present): survivorship-biased (only stocks
listed in 2026), flagged in the output.

ADDING INDICATORS: see the REGISTRY section. One function per family, decorated with @family("name"); it adds
numeric features to ctx.F and returns indicator variants  ind(name, feature, op, threshold, description).
Every variant is reported; the family name is the warning-count vote group. Nothing else needs changing.

Output (PRIVATE repo analysis/crash_study/): results.json, headline.json, summary.md, episodes.csv, events.csv,
episode_states.csv, signal_state_latest.json. Public logs print counts only. Not financial advice.

Env: CRASH_EVENTS (events csv path, default data/crash_study/events.csv), CRASH_LOCAL_DATA (directory of
<key>.csv files: offline/test mode, no network, no private repo), CRASH_OUT (also write outputs locally),
CRASH_BREADTH_DIRS (comma list), CRASH_CACHE_ONLY=1 (skip downloads, use the private cache),
CRASH_BASES (default "sensex,nifty"), CRASH_FAST=1 (fewer bootstrap/permutation reps, for tests),
CRASH_PROBE=1 (fetch-only probe: per-series counts and dates, refresh the cache, no analysis),
CRASH_FETCH_BUDGET_S (download budget in seconds, default 1500), CRASH_ALLOW_PARTIAL=1 (analyse the bases that
loaded when a requested base is missing or shorter than 2,000 sessions; default: exit 1 and write nothing).
"""
import copy, datetime as dt, gzip, io, json, math, os, sys, time, urllib.error, urllib.request
from itertools import combinations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ───────────────────────────── configuration (pre-registered) ─────────────────────────────
OUT_DIR = "analysis/crash_study"
RAW_CACHE = f"{OUT_DIR}/raw/raw_series.csv.gz"
FALL = 0.10                      # episode = close >= 10% below its running peak
RALLY = 0.10                     # split rule: a >= 10% rally off the low ends a leg
FAST_SESSIONS = 20               # "fast" = the -10% mark within 20 sessions of the peak
CHECKPOINTS = (-60, -40, -20, -10, -5, -1)   # sessions relative to the peak (+ the -5% mark)
PRE_WIN = 60                     # recall / coverage window starts 60 sessions before the peak
HORIZONS = (20, 60, 120)         # forward windows for precision
H_MAIN = 60                      # horizon used for selection / headline
DEBOUNCE = 5                     # a "fire" = on after >= 5 sessions not on
SPLIT_DATE = "2015-12-31"        # walk-forward: fit <= this date, test after
FAST_MODE = os.environ.get("CRASH_FAST") == "1"
BOOT_REPS = 200 if FAST_MODE else 1000
BOOT_BLOCK = 250                 # circular block bootstrap over sessions (~1 year; longer than any horizon)
PERM_SHIFTS = 60 if FAST_MODE else 200
TRADE_NULL_REPS = 30 if FAST_MODE else 100   # after-split trade at random timing (L25)
OTHER_NULL_REPS = 10 if FAST_MODE else 40     # the same on the other indices (integrator r3; first N of the base's rolled paths)
DASH_REPS = 20 if FAST_MODE else 40           # L31: random-timing rolls per indicator for the dashboard's after-split chance level
SEED = 20261129
PROBE = os.environ.get("CRASH_PROBE") == "1"    # fetch-only: per-series counts and first/last dates, no analysis (L08)
# Total download time; after it the cache is used, else the series is missing (L08/L11: without a bound a hung source
# makes the fetch 95-115 min, past the 90-min job, and nothing at all is written).
FETCH_BUDGET_S = float(os.environ.get("CRASH_FETCH_BUDGET_S", os.environ.get("CRASH_FETCH_BUDGET", "1500")))
SLOW_FETCH_S = 25                # failed series whose NETWORK time (back-off sleeps excluded) exceeds this is "slow";
                                 # 2 slow failures on one host -> skip its remaining series (fast 404s never trip it: L08)
MIN_BASE_SESSIONS = 2000         # a base index with fewer sessions (e.g. a truncated download) stops the run (L08/L09)
FETCH_INFO = {"seconds": {}, "skipped": [], "spliced": [], "short_vs_cache": [], "filled_rows": {}, "behind_cache": [],
              "cache_mismatch": []}   # L28: rows filled from the cache, downloads ending before the cache, copies that disagree
FETCHED_AT = {}                  # key -> UTC time its download STARTED: a bar's liveness is judged then, not at check time (L32)
SERIES_SPIKES = {}               # non-base Yahoo series: one-day >= 40% spikes undone next day, dropped before alignment (L28)
EQ_SPIKE = {k: (0.10, 0.15) for k in ("HSI", "N225", "SSE", "GSPC", "IXIC")}   # equity indices: up / down one-day bad print (L39)
EQ_SPIKE.update({k: (0.10, 0.10) for k in ("NSEBANK", "CRSLDX", "MIDCAP50")})   # as base_arrays' spike rule on their trade path
SERIES_SUSPECT = {}              # equity indices: 5-10% one-day moves undone to within 1.5% next day, kept and named (L39)
MAX_BASE_AGE_D = 10             # a downloaded base whose last session is older than this stops the run (L28)
DQ = {}                          # per base key: bad prints dropped, flat OHLC bars, opens equal to the previous close
BAD_PRINTS = {}                  # per base key: days dropped because the other base index did not move with it (L09)
_SLEPT = [0.0]                   # seconds slept in fetch back-offs (excluded from the slow-host test)
COMBO_POOL = 50                  # combos are built from at most 50 variants chosen WITHOUT labels (see pool())
COMBO_ONFRAC = (0.01, 0.25)      # eligibility: on 1%-25% of defined days (an always-on rule is not a signal)
COMBO_MIN_RECALL = 0.6
WARN_K = tuple(range(2, 13))     # warning count thresholds (brief: 2..8; extended to 12 because there are 17 families)
WARN_SHARE = (0.4, 0.5, 0.6, 0.7, 0.8)   # share-of-families rules: same meaning whatever the number of families with data (L12)

# Trade model (Q5)
PORTFOLIO_INR = float(os.environ.get("CRASH_PORTFOLIO_INR", "2500000"))   # value at backtest start
N_SCRIPS = int(os.environ.get("CRASH_SCRIPS", "50"))                     # DP charge is per scrip per sell day
SLIP = 0.0005                    # per side (stress 0.0015 reported for the headline signals)
SLIP_STRESS = 0.0015
CASH_RATE = 0.0                  # interest on cash while out (sensitivity 6% for headline signals)
CASH_RATE_ALT = 0.06
CASH_TAX = float(os.environ.get("CRASH_CASH_TAX", "0.312"))   # interest on cash (FD / liquid fund) is slab-taxed: 30% + 4% cess (L17/L20)
STT, EXCH, SEBI, STAMP, GST, DP = 0.001, 0.0000307, 0.000001, 0.00015, 0.18, 15.34   # Zerodha delivery, 2026
GF_DATE = "2018-01-31"           # LTCG grandfathering FMV date

# Capital-gains tax schedules: (from-date, rate) — rate applies to sales on/after the date.
TAX_SHORT_CASE = {"S": [("1900-01-01", 0.15), ("2024-07-23", 0.20)]}     # owner's default: all gains STCG
TAX_ACTUAL = {"S": [("1900-01-01", 0.30), ("2004-10-01", 0.10), ("2008-04-01", 0.15), ("2024-07-23", 0.20)],
              "L": [("1900-01-01", 0.10), ("2004-10-01", 0.00), ("2018-04-01", 0.10), ("2024-07-23", 0.125)]}
# Today's law on every year (forward-looking view: what the same trades would cost if done now): STCG 20%, LTCG 12.5%.
TAX_CURLAW = {"S": [("1900-01-01", 0.20)], "L": [("1900-01-01", 0.125)]}
# Cess on the tax, by FY of the sale: education cess 2% from FY2004-05, 3% (with SHEC) from FY2007-08, health and
# education cess 4% from FY2018-19 (unverified history before 2018; 4% is current law). Surcharge depends on the owner's
# total income (10% above Rs 50 lakh, 15% above Rs 1 crore; capped at 15% on STT-paid equity gains): one flat rate for
# all years from CRASH_SURCHARGE (default 0 = income up to Rs 50 lakh).
CESS = [("1900-01-01", 0.0), ("2004-04-01", 0.02), ("2007-04-01", 0.03), ("2018-04-01", 0.04)]
TAX_SURCHARGE = min(0.15, float(os.environ.get("CRASH_SURCHARGE", os.environ.get("CRASH_TAX_SURCHARGE", "0")) or 0))
TAX_ADDONS = os.environ.get("CRASH_TAX_ADDONS", "1") != "0"     # 0 = statutory base rates only (unit tests) (L20)
SURCHARGE_STRESS = 0.15          # high-income stress case: 15% surcharge (the cap on STT-paid equity gains) (L21)
# Exempt LTCG (s.10(38), sales 1 Oct 2004 - 31 Mar 2018) is outside the set-off by default (the owner's default: short-term
# losses are NOT set off against exempt long-term gains, and exempt-period long-term losses are not carried forward;
# L15/L16). CRASH_EXEMPT_SETOFF=1 restores the other reading (exempt gains as a 0% item inside the set-off).
EXEMPT_SETOFF = os.environ.get("CRASH_EXEMPT_SETOFF") == "1"


def ltcg_exemption(fy):
    """LTCG exemption per financial year (FY = starting year): Rs 1 lakh FY2018-19..FY2023-24, Rs 1.25 lakh from
    FY2024-25 (the whole year), none before 2018 (pre-2004 10% without exemption; 2004-2018 LTCG was 0%)."""
    return 0.0 if fy < 2018 else (100000.0 if fy <= 2023 else 125000.0)


# ───────────────────────────── series list ─────────────────────────────
# key: (source, id, timing, lag_days, stale_days). timing "same" = known at India close of the same date
# (India and Asian markets close before 15:30 IST); "after" = closes after India -> usable from the next
# India session (obs date + lag_days < session date).
SERIES = {
    "BSESN": ("yahoo", "^BSESN", "same", 0, 7), "NSEI": ("yahoo", "^NSEI", "same", 0, 7),
    "INDIAVIX": ("yahoo", "^INDIAVIX", "same", 0, 7), "CRSLDX": ("yahoo", "^CRSLDX", "same", 0, 7),
    "NSEBANK": ("yahoo", "^NSEBANK", "same", 0, 7), "MIDCAP50": ("yahoo", "^NSEMDCP50", "same", 0, 7),
    "HSI": ("yahoo", "^HSI", "same", 0, 10), "N225": ("yahoo", "^N225", "same", 0, 10),
    "SSE": ("yahoo", "000001.SS", "same", 0, 12),
    "GSPC": ("yahoo", "^GSPC", "after", 0, 10), "VIX": ("yahoo", "^VIX", "after", 0, 10),
    "IXIC": ("yahoo", "^IXIC", "after", 0, 10), "DXY": ("yahoo", "DX-Y.NYB", "after", 0, 10),
    "USDINR": ("yahoo", "INR=X", "after", 0, 10), "WTI": ("yahoo", "CL=F", "after", 0, 10),
    "BRENT_F": ("yahoo", "BZ=F", "after", 0, 10), "GOLD": ("yahoo", "GC=F", "after", 0, 10),
    "TNX": ("yahoo", "^TNX", "after", 0, 10), "IRX": ("yahoo", "^IRX", "after", 0, 10),
    # FRED: daily series appear the next US morning (= India evening) -> lag 1 day; Brent (EIA) weekly-ish -> 7;
    # broad dollar (H.10, weekly on Mondays) -> 10; NFCI (Friday obs, Wednesday release) -> 5;
    # STLFSI4 (Friday obs, Thursday release) -> 6. Latest vintage (revisions not modelled: a limit).
    "T10Y2Y": ("fred", "T10Y2Y", "after", 1, 10), "T10Y3M": ("fred", "T10Y3M", "after", 1, 10),
    "HY": ("fred", "BAMLH0A0HYM2", "after", 1, 10), "VIXCLS": ("fred", "VIXCLS", "after", 1, 10),
    # ICE BofA series on FRED (HY, EM_OAS) keep only 3 years since Apr 2026 (start ~2023-11): the Moody's Baa minus
    # 10y spread (daily since 1986) carries the credit-spread signal for the episodes before 2024.
    "BAA": ("fred", "BAA10Y", "after", 1, 10),
    "BRENT_FRED": ("fred", "DCOILBRENTEU", "after", 10, 21), "USD_BROAD": ("fred", "DTWEXBGS", "after", 10, 21),
    "NFCI": ("fred", "NFCI", "after", 5, 21), "STLFSI": ("fred", "STLFSI4", "after", 6, 21),
    # Added from results/indicator_ideas.md (literature review). Monthly OECD/IMF series are dated the first of
    # the month and appear ~1 month after it ends -> lag 61 days; Sahm rule (jobs report, first Friday) -> 40;
    # excess bond premium: posted after 10:00 ET on the 4th business day of the month (whole history re-estimated
    # each month: latest vintage) -> 40; GPR daily: file "updated every Monday" (next business day if a holiday) ->
    # lag 8 (a Monday obs appears the following Monday/Tuesday, India sees it the session after);
    # Sahm: jobs report up to the ~10th, plus RELEASE_OVERRIDES for shutdown-delayed reports -> 42.
    "VXVCLS": ("fred", "VXVCLS", "after", 1, 10), "VXEEMCLS": ("fred", "VXEEMCLS", "after", 1, 10),
    "OVXCLS": ("fred", "OVXCLS", "after", 1, 10), "EM_OAS": ("fred", "BAMLEMCBPIOAS", "after", 1, 10),
    "DFF": ("fred", "DFF", "after", 1, 10), "DGS2": ("fred", "DGS2", "after", 1, 10), "DGS10": ("fred", "DGS10", "after", 1, 10),
    "USD_EM": ("fred", "DTWEXEMEGS", "after", 10, 21),
    "RBI_RATE": ("fred", "IRSTCB01INM156N", "after", 61, 45), "RBI_RATE2": ("fred", "INTDSRINM193N", "after", 61, 45),
    "IN10Y": ("fred", "INDIRLTLT01STM", "after", 61, 45),
    "US_EPU": ("fred", "USEPUINDXD", "after", 1, 10), "IN_EPU": ("fred", "INDEPUINDXM", "after", 61, 45),
    "SAHM": ("fred", "SAHMREALTIME", "after", 42, 45),
    "EBP": ("csv", "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv|ebp", "after", 40, 45),
    "GPRD": ("xls", "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls|GPRD", "after", 8, 14),
    "GPRC_IND": ("xls", "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls|GPRC_IND", "after", 40, 45),
}
# Observations whose release was delayed beyond the normal lag: obs date -> first India session that may use it.
# BLS (2025 lapse page): Sep-2025 report 20 Nov 2025, Oct-2025 cancelled (published with Nov), Nov-2025 16 Dec 2025;
# 2013 shutdown: Sep-2013 report 22 Oct 2013. All at 08:30 ET = after the India close -> next session.
# FRED daily series (lag 1-3) are published the next US BUSINESS day: a value due on a US federal holiday (MLK,
# Thanksgiving, Christmas, ...) appears the business day after it, i.e. after that day's India close (L24)
from pandas.tseries.holiday import USFederalHolidayCalendar  # noqa: E402
US_HOLIDAYS = USFederalHolidayCalendar().holidays("1950-01-01", "2100-12-31").values.astype("datetime64[D]")
RELEASE_OVERRIDES = {"SAHM": {"2013-09-01": "2013-10-23", "2025-09-01": "2025-11-21", "2025-10-01": "2025-12-17",
                              "2025-11-01": "2025-12-17"}}
# Variants on series re-estimated over their whole history each release (latest vintage): their past values, and
# for the levels the zero line, use data from after the decision date. Flagged wherever a walk-forward or
# leave-one-out pick uses one (L24).
REVISED_VARIANTS = ("nfci_pos", "nfci_3m_up0.25", "stlfsi_pos", "stlfsi_ge1", "ebp_pos", "ebp_3m_up0.3")
NO_VOTE_FAMILIES = {"context"}   # reported and scored, but no warning-count vote (GPR: "tag events, no vote")
BASES = {"sensex": "BSESN", "nifty": "NSEI"}
EXTRA_TRADE_INDEX = {"nifty": ["CRSLDX", "NSEBANK", "MIDCAP50"], "sensex": ["CRSLDX", "NSEBANK", "MIDCAP50"]}   # also backtested on each base's signals (L29: the Sensex picks too)
EXTRA_INDEX_NAME = {"CRSLDX": "Nifty 500", "NSEBANK": "Bank Nifty", "MIDCAP50": "Nifty Midcap 50"}
GAPS = ["FII/DII flows (NSE, bot-protected)", "Nifty P/E, P/B, dividend yield (niftyindices, bot-protected)",
        "Advance/decline from NSE (bot-protected; breadth here = public daily archive, 2020-09+ only)",
        "Real-time vintages of revised series (NFCI/STLFSI/EBP use the latest vintage; NFCI and EBP levels are "
        "re-estimated over the full history, so 'above 0' is judged against a mean that includes later years)",
        "ICE BofA US high-yield and EM corporate spreads on FRED keep only the last 3 years (since Apr 2026): hy_* and "
        "em_oas_* exist from ~2023-11 only (and are kept older only if the private cache already holds them); Moody's "
        "Baa-10y (BAA10Y, daily from 1986) is the long-history credit proxy",
        "RBI policy-rate series on FRED have stopped (IRSTCB01INM156N last Dec 2023, INTDSRINM193N last Jul 2022): "
        "rbi_6m_hike is undefined from ~Apr 2024; India 10y (INDIRLTLT01STM) starts Dec 2011, so the India-rate "
        "variants are mostly undefined before 2013-2017",
        "Calendar context (Union budget, election and RBI policy dates) not modelled as a series; only the dated rows in events.csv"]


def log(msg):
    print(msg, flush=True)


# ───────────────────────────── fetching ─────────────────────────────
def _nap(s):
    _SLEPT[0] += s
    time.sleep(s)


def fetch_yahoo(ticker, tries=3):
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)     # its messages name tickers/URLs: keep logs to counts
    _nap(1.0)                                                    # pace the Yahoo calls (rate limits on shared runners: L09)
    for k in range(tries):
        try:
            df = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=False)
            if df is not None and isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df is not None and len(df) > 50:
                idx = df.index
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_localize(None)
                out = pd.DataFrame({c.lower(): df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close")},
                                   index=pd.DatetimeIndex(idx).normalize())
                return out
        except Exception:
            pass
        if k < tries - 1:
            _nap(15 * (k + 1))           # Yahoo rate limits on cloud IPs last minutes, not seconds (L07/L09)
    return None


def fetch_fred(sid, tries=3):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
            df = pd.read_csv(io.StringIO(raw), na_values=["."])
            df.columns = ["date", "value"]
            df["date"] = pd.to_datetime(df["date"])
            df = df.dropna()
            if len(df) > 20:
                return pd.DataFrame({"close": df["value"].to_numpy(float)}, index=pd.DatetimeIndex(df["date"]))
        except Exception:
            pass
        if k < tries - 1:
            _nap(3 * (k + 1))
    return None


def fetch_table(spec, tries=3):
    """Plain CSV / XLS download (excess bond premium, geopolitical-risk index): 'url|column'. The date column is
    the first one whose name contains 'date', 'day' or 'month' (YYYYMMDD integers accepted). Needs xlrd for .xls."""
    url, col = spec.split("|")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            d = pd.read_excel(io.BytesIO(raw)) if url.endswith(".xls") else pd.read_csv(io.BytesIO(raw))
            cols = {str(c).strip().lower(): c for c in d.columns}
            vc = cols.get(col.lower())
            dc = next((cols[c] for c in cols if any(w in c for w in ("date", "day", "month"))), None)
            if vc is None or dc is None:
                return None
            dd = d[dc]
            if np.issubdtype(dd.dtype, np.number):
                dd = pd.to_datetime(dd.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
            else:
                dd = pd.to_datetime(dd, errors="coerce")
            v = pd.to_numeric(d[vc], errors="coerce")
            ok = dd.notna() & v.notna()
            if ok.sum() > 20:
                return pd.DataFrame({"close": v[ok].to_numpy(float)}, index=pd.DatetimeIndex(dd[ok]))
        except Exception:
            pass
        if k < tries - 1:
            _nap(3 * (k + 1))
    return None


def clean_frame(df):
    """Sort, drop duplicate dates and non-positive/NaN closes (rates/spreads may be <= 0: kept)."""
    if df is None or not len(df):
        return None
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[np.isfinite(df["close"].to_numpy(float))]
    return df if len(df) else None


def frames_to_csv_gz(frames):
    rows = []
    for k, df in frames.items():
        d = df.reset_index().rename(columns={df.index.name or "index": "date"})
        d.columns = ["date"] + list(df.columns)
        d.insert(0, "key", k)
        rows.append(d)
    big = pd.concat(rows, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"]).dt.strftime("%Y-%m-%d")
    return gzip.compress(big.to_csv(index=False).encode(), mtime=0)


def csv_gz_to_frames(b):
    big = pd.read_csv(io.BytesIO(gzip.decompress(b)))
    out = {}
    for k, d in big.groupby("key"):
        d = d.drop(columns=["key"]).dropna(axis=1, how="all")
        idx = pd.DatetimeIndex(pd.to_datetime(d.pop("date")))
        out[k] = pd.DataFrame({c: d[c].to_numpy(float) for c in d.columns}, index=idx)
    return out


def cache_fill(df, old, check_level):
    """Cached rows where the download has none: before its first date, after its last date, or inside a hole (a gap
    longer than 7 calendar days and 5x the series' usual spacing; single missing days are left alone). For Yahoo prices
    the two copies must agree on common dates (median difference < 1%), else nothing is filled (rescaled or adjusted
    history): returns (rows, mismatch). (L28: a hole or a shorter tail used to replace the cached copy silently.)"""
    di, oi = df.index, old.index
    common = di.intersection(oi)
    if check_level and not len(common) and len(oi) and len(di):
        # no common date (a truncated reply that starts after the cache ends, or lies in a cache hole): compare the closes
        # either side of each join; a step beyond 1.5x is a rescale, not a market move across a few weeks (L35)
        pv, nx = old.loc[oi < di[0], "close"], old.loc[oi > di[-1], "close"]
        js = ([(pv.iloc[-1], df["close"].iloc[0])] if len(pv) else []) + ([(df["close"].iloc[-1], nx.iloc[0])] if len(nx) else [])
        if any(not (a_ > 0 and b_ > 0 and 1 / 1.5 <= b_ / a_ <= 1.5) for a_, b_ in js):
            return old.iloc[:0], True
    if check_level and len(common):
        a, b = df.loc[common, "close"].to_numpy(float), old.loc[common, "close"].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
        dev = np.abs(a[ok] / b[ok] - 1)
        # median > 1% (whole history rescaled), or > 1% of common rows off by > 2% (a rescaled block of years); also
        # checked when the overlap is short (< 20 rows), so a level step at the join is not spliced unchecked (L32)
        if ok.any() and (np.median(dev) > 0.01 or (ok.sum() >= 20 and (dev > 0.02).mean() > 0.01)):
            return old.iloc[:0], True
    sp = float(np.median(np.diff(di.values).astype("timedelta64[D]").astype(float))) if len(di) > 1 else 1.0
    lim = pd.Timedelta(days=max(7.0, 5 * sp))
    pos = di.searchsorted(oi)
    inside = (pos > 0) & (pos < len(di)) & ~oi.isin(di)
    gap = np.zeros(len(oi), bool)
    if inside.any():
        p = pos[inside]
        gap[inside] = (di[p] - di[p - 1]) > lim
    # Yahoo daily prices whose levels agree: every cached session the download lacks is kept, so scattered missing
    # days neither shrink the cache nor silently thin the analysis (named via filled_rows) (L32)
    return old[(oi < di[0]) | (oi > di[-1]) | gap | (inside & bool(check_level))], False


def load_series(priv=None):
    """{key: DataFrame(date -> open/high/low/close or close)}, status {key: ok|cache|missing|local}."""
    local = os.environ.get("CRASH_LOCAL_DATA")
    frames, status = {}, {}
    if local:
        for k in SERIES:
            p = os.path.join(local, f"{k}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p)
                idx = pd.DatetimeIndex(pd.to_datetime(d.pop("date")))
                if "value" in d.columns:
                    d = d.rename(columns={"value": "close"})
                frames[k] = clean_frame(pd.DataFrame({c: d[c].to_numpy(float) for c in d.columns}, index=idx))
                status[k] = "local" if frames[k] is not None else "missing"
            else:
                status[k] = "missing"
        return {k: v for k, v in frames.items() if v is not None}, status
    cache = {}
    if priv is not None and priv.ok:
        try:
            b, _ = priv.get_bytes(RAW_CACHE)
            if b:
                cache = csv_gz_to_frames(b)
        except Exception:
            cache = {}
    cache_only = os.environ.get("CRASH_CACHE_ONLY") == "1"
    for v in FETCH_INFO.values():
        v.clear()
    FETCHED_AT.clear()
    t_start, slow = time.time(), {}
    for k, (src, sid, *_rest) in SERIES.items():
        df = None
        host = src if src in ("yahoo", "fred") else sid.split("/")[2]
        if not cache_only and (slow.get(host, 0) >= 2 or time.time() - t_start > FETCH_BUDGET_S):
            FETCH_INFO["skipped"].append(k)          # host timed out twice, or the download budget is spent (L08/L11)
        elif not cache_only:
            t1, s1 = time.time(), _SLEPT[0]
            FETCHED_AT[k] = dt.datetime.now(dt.timezone.utc)
            try:
                df = clean_frame(fetch_yahoo(sid) if src == "yahoo" else fetch_fred(sid) if src == "fred" else fetch_table(sid))
            except Exception:
                df = None
            took = time.time() - t1
            FETCH_INFO["seconds"][k] = round(took, 1)
            slow[host] = 0 if df is not None else slow.get(host, 0) + int(took - (_SLEPT[0] - s1) > SLOW_FETCH_S)
        if df is not None and k in cache and len(cache[k]):
            old = clean_frame(cache[k])
            if old is not None:
                # the source returned a shorter history (truncated reply; FRED's ICE series since Apr 2026), a hole, or
                # stopped earlier than the cache: keep the cached rows where the download has none (L07/L08/L09/L28)
                add, mism = cache_fill(df, old, src == "yahoo")
                if old.index[-1] > df.index[-1]:
                    FETCH_INFO["behind_cache"].append(k)      # the source stopped earlier than the cache (named)
                if mism:
                    FETCH_INFO["cache_mismatch"].append(k)
                elif len(add):
                    df = pd.concat([add.reindex(columns=df.columns), df]).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                    FETCH_INFO["spliced"].append(k)
                    FETCH_INFO["filled_rows"][k] = int(len(add))
            if old is not None and len(df) < 0.9 * len(old):
                FETCH_INFO["short_vs_cache"].append(k)     # still much shorter than the cache: the cache keeps its copy
        if df is not None:
            frames[k], status[k] = df, ("spliced" if k in FETCH_INFO["spliced"] else "ok")
        elif k in cache and len(cache[k]):
            frames[k], status[k] = clean_frame(cache[k]), "cache"
        else:
            status[k] = "missing"
    if FETCH_INFO["skipped"]:
        log(f"::warning::{len(FETCH_INFO['skipped'])} series not downloaded (budget spent or host timing out; cache used where present)")
    if priv is not None and priv.ok and any(s in ("ok", "spliced") for s in status.values()):
        merged = dict(cache)
        merged.update({k: drop_live_bar(v, k) for k, v in frames.items() if status[k] in ("ok", "spliced")
                       and k not in FETCH_INFO["short_vs_cache"] and k not in FETCH_INFO["cache_mismatch"]})   # L32: never over a disagreeing copy
        for t in range(3):
            try:
                priv.put_bytes(RAW_CACHE, frames_to_csv_gz(merged), "crash study: raw series cache")
                break
            except Exception:
                if t == 2:
                    log("::warning::raw cache upload failed")
                else:
                    time.sleep(10 * (t + 1))
    return {k: v for k, v in frames.items() if v is not None}, status


# ───────────────────────────── alignment & breadth ─────────────────────────────
def align(df, sessions, key, col="close"):
    """Value of series `key` usable at the close of each India session (np.datetime64[D] array): obs date d is
    usable at session t if d + lag (+1 day for series that close after India) <= t; stale values -> NaN."""
    _, _, timing, lag, stale = SERIES.get(key, ("", "", "same", 0, 10))
    if df is None or col not in df.columns:
        return np.full(len(sessions), np.nan)
    s = df[col].dropna()
    if not len(s):
        return np.full(len(sessions), np.nan)
    # FRED daily (lag 1-3) is published the next US business day (~9:00 ET, after the 15:30 IST close): count those
    # lags in business days so a Friday print is first usable at Tuesday's India close, not Monday's (L02)
    # roll='backward' + n business days = pandas BDay(n) (Sat/Sun -> Mon for n=1), with US federal holidays skipped (L24)
    if 0 < lag <= 3:
        eff = pd.DatetimeIndex(np.busday_offset(s.index.values.astype("datetime64[D]"), lag, roll="backward",
                                                holidays=US_HOLIDAYS).astype("datetime64[ns]"))
    else:
        eff = s.index + pd.Timedelta(days=lag)
    eff = eff + pd.Timedelta(days=1 if timing == "after" else 0)
    ov = RELEASE_OVERRIDES.get(key)
    if ov:                                     # releases delayed past the normal lag (shutdown-delayed jobs reports: L01)
        eff = pd.DatetimeIndex([max(e, pd.Timestamp(ov[str(d.date())])) if str(d.date()) in ov else e
                                for d, e in zip(s.index, eff)])
    left = pd.DataFrame({"t": pd.DatetimeIndex(sessions).astype("datetime64[ns]")})
    right = pd.DataFrame({"t": pd.DatetimeIndex(eff).astype("datetime64[ns]"), "v": s.to_numpy(float)}).sort_values("t", kind="stable")
    m = pd.merge_asof(left, right, on="t", direction="backward",
                      tolerance=pd.Timedelta(days=stale))   # stale counts from when the value became usable (L01/L09)
    return m["v"].to_numpy(float)


def load_breadth(dirs, meta_path="data/symbols_meta.json"):
    """Daily % of stocks above their 50/200-day average and share at a 52-week closing low, from the public
    unadjusted daily archive. Corporate actions: a night with open/prevClose outside [0.79, 1.27] is treated as a
    split/bonus and earlier closes are scaled by that ratio. Survivorship: only stocks still listed (flagged)."""
    import glob
    etf = set()
    if os.path.exists(meta_path):
        try:
            etf = {k for k, v in json.load(open(meta_path)).items() if v.get("is_etf") or v.get("is_etf_nse")}
        except Exception:
            pass
    per = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            s = os.path.basename(f)[:-5]
            if s in etf:
                continue
            try:
                rows = json.load(open(f))
            except Exception:
                continue
            rows = [r for r in rows if r.get("close") and r.get("open")]
            if rows:   # compact arrays per file: a list of dicts costs ~0.5 KB per stock-day (3.4 GB with 2014+ history; L11b)
                per.setdefault(s, []).append(pd.DataFrame({"date": [r.get("date") for r in rows],
                                                           "open": np.array([r["open"] for r in rows], float),
                                                           "close": np.array([r["close"] for r in rows], float)}))
            del rows
    per = {s: pd.concat(v, ignore_index=True) for s, v in per.items()}   # one compact frame per stock (L11b)
    cols = {}
    for s, rows in per.items():
        if len(rows) < 2:
            continue
        df = rows.drop_duplicates("date", keep="last").sort_values("date")
        df = df[(df["close"] > 0) & (df["open"] > 0)]
        if len(df) < 2:          # was < 60: inclusion must not depend on a stock's FUTURE length (L02); rolling min_periods guard the averages
            continue
        C, O = df["close"].to_numpy(float), df["open"].to_numpy(float)
        gap = np.r_[1.0, O[1:] / C[:-1]]
        bad = (gap < 0.79) | (gap > 1.27)
        fac = np.ones(len(C))
        acc = 1.0
        for i in range(len(C) - 1, -1, -1):
            fac[i] = acc
            if bad[i]:
                acc *= gap[i]
        cols[s] = pd.Series(C * fac, index=pd.DatetimeIndex(pd.to_datetime(df["date"])))
    if len(cols) < 100:
        return None, {"stocks": len(cols), "note": "too few stocks: breadth not computed"}
    P = pd.DataFrame(cols).sort_index()
    out = pd.DataFrame(index=P.index)
    for w in (50, 200):
        ma = P.rolling(w, min_periods=w).mean()
        n = ma.notna().sum(axis=1)
        out[f"pct{w}"] = ((P > ma) & ma.notna()).sum(axis=1) / n.where(n >= 100)
    lo = P.rolling(252, min_periods=252).min()
    n = lo.notna().sum(axis=1)
    out["newlow"] = ((P <= lo) & lo.notna()).sum(axis=1) / n.where(n >= 100)
    hi = P.rolling(252, min_periods=252).max()
    out["newhigh"] = ((P >= hi) & hi.notna()).sum(axis=1) / n.where(n >= 100)
    r = P.pct_change(fill_method=None)
    adv, dec = (r > 0).sum(axis=1), (r < 0).sum(axis=1)
    out["netadv"] = ((adv - dec) / (adv + dec)).where((adv + dec) >= 100)
    info = {"stocks": int(P.shape[1]), "first_date": str(P.index[0].date()), "last_date": str(P.index[-1].date()),
            "first_pct200_date": str(out["pct200"].first_valid_index().date()) if out["pct200"].notna().any() else None,
            "survivorship": "biased: only stocks present in the 2026 archive (delisted stocks missing); "
                            "unadjusted prices with an out-of-band-gap corporate-action rule"}
    return out, info


# ───────────────────────────── helpers ─────────────────────────────
def sma(x, w):
    return pd.Series(x).rolling(w, min_periods=w).mean().to_numpy()


def rmax(x, w):
    return pd.Series(x).rolling(w, min_periods=w).max().to_numpy()


def rmin(x, w):
    return pd.Series(x).rolling(w, min_periods=w).min().to_numpy()


def chg(x, k):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[k:] / x[:-k] - 1
    return out


def diff(x, k):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[k:] - x[:-k]
    return out


def shift(x, k):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if k > 0 and len(x) > k:
        out[k:] = x[:-k]
    return out


def drawdown(x, w=252):
    return 1 - np.asarray(x, float) / rmax(x, w)


def rsi(x, n=14):
    d = pd.Series(x).diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn)).to_numpy()


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def pct_rank(x, w=252):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(x, w)
        cur = win[:, -1:]
        r = (win <= cur).sum(1) / w
        ok = np.isfinite(win).all(1)
        out[w - 1:] = np.where(ok, r, np.nan)
    return out


def masked(feature, cond, off_value=0.0):
    """feature where cond is true, `off_value` where false, NaN where either is NaN."""
    f, c = np.asarray(feature, float), np.asarray(cond, float)
    out = np.where(c > 0.5, f, off_value)
    out[~(np.isfinite(f) & np.isfinite(c))] = np.nan
    return out


def boolf(cond, *inputs):
    """bool array -> float with NaN wherever any input is NaN."""
    out = np.asarray(cond, float)
    for a in inputs:
        out = np.where(np.isfinite(np.asarray(a, float)), out, np.nan)
    return out


def faber_10m(dates, C):
    """1 if the last COMPLETED calendar month's final close is below the average of the last 10 month-end closes
    (known on the first session of the next month: no use of the calendar ahead)."""
    m = pd.Series(np.asarray(dates).astype("datetime64[M]"))
    last = (m != m.shift(-1)).to_numpy().copy()   # last session of each month in the data
    last[-1] = False                               # the current month is not complete yet
    me_idx = np.flatnonzero(last)
    me_c = C[me_idx]
    flag = np.full(len(me_idx), np.nan)
    for j in range(9, len(me_idx)):
        flag[j] = float(me_c[j] < me_c[j - 9:j + 1].mean())
    out = np.full(len(C), np.nan)
    for j, i in enumerate(me_idx):
        nxt = me_idx[j + 1] + 1 if j + 1 < len(me_idx) else len(C)
        out[i + 1:nxt] = flag[j]
    return out


def splice_change(a, b):
    """Prefer change series a (e.g. Yahoo Brent future), fall back to b (FRED Brent) where a is NaN."""
    return np.where(np.isfinite(a), a, b)


# ───────────────────────────── REGISTRY: one function per indicator family ─────────────────────────────
# A family function gets ctx (ctx.C/O/H/L base index arrays, ctx.S[key] aligned series, ctx.B breadth dict,
# ctx.F shared features) and returns a list of ind(...) variants. The family name is its warning-count vote.
# To add an indicator: add a feature to ctx.F and an ind(...) line (or a new @family function). That's all.
FAMILIES = []


def family(name):
    def deco(fn):
        FAMILIES.append((name, fn))
        return fn
    return deco


def ind(name, feat, op, thr, desc):
    return {"name": name, "feat": feat, "op": op, "thr": thr, "desc": desc}


class Ctx:
    def __init__(self, dates, C, O, H, L, S, B):
        self.dates, self.C, self.O, self.H, self.L, self.S, self.B = dates, C, O, H, L, S, B
        self.F = {}


@family("trend")
def fam_trend(c):
    C, F = c.C, c.F
    for w in (50, 100, 200):
        F[f"c_vs_sma{w}"] = C / sma(C, w) - 1
    s50, s200 = sma(C, 50), sma(C, 200)
    F["sma50_vs_200"] = s50 / s200 - 1
    F["sma200_slope20"] = chg(s200, 20)
    F["dd252"] = drawdown(C, 252)
    h1, h0 = rmax(C, 20), shift(rmax(C, 20), 20)
    l1, l0 = rmin(C, 20), shift(rmin(C, 20), 20)
    F["lhll"] = boolf((h1 < h0) & (l1 < l0), h1, h0, l1, l0)
    F["mom126"], F["mom252"] = chg(C, 126), chg(C, 252)
    F["near_high"] = boolf(F["dd252"] <= 0.03, F["dd252"])
    F["faber"] = faber_10m(c.dates, C)
    return ([ind("faber_10m_below", "faber", ">=", 0.5, "Last completed month-end close below its 10-month average (Faber; on for the next month) [lit]")]
            + [ind(f"below_sma{w}", f"c_vs_sma{w}", "<", 0, f"Close below its {w}-day average") for w in (50, 100, 200)]
            + [ind("sma50_below_sma200", "sma50_vs_200", "<", 0, "50-day average below the 200-day (death cross state)"),
               ind("sma200_falling", "sma200_slope20", "<", 0, "200-day average lower than 20 sessions ago")]
            + [ind(f"dd52w_ge{int(x*100)}", "dd252", ">=", x, f"Already >= {int(x*100)}% below the 52-week closing high")
               for x in (0.03, 0.05, 0.07)]
            + [ind("lower_high_lower_low", "lhll", ">=", 0.5, "Last 20 sessions made a lower high and a lower low"),
               ind("mom6m_neg", "mom126", "<", 0, "6-month return negative"),
               ind("mom12m_neg", "mom252", "<", 0, "12-month return negative")])


@family("overheat")
def fam_overheat(c):
    C, F = c.C, c.F
    F["rsi14"] = rsi(C, 14)
    F["mom504"], F["mom1260"] = chg(C, 504), chg(C, 1260)
    F["runup"] = masked(F["mom504"], boolf(F["mom1260"] > 0.5, F["mom1260"]))
    r = np.r_[np.nan, np.diff(np.log(C))]
    rv252 = pd.Series(r).rolling(252, min_periods=252).std().to_numpy()
    F["runup_accel"] = masked(F["mom126"] / F["mom504"], boolf(F["mom504"] >= 0.5, F["mom504"]))
    F["runup_rvup"] = masked(F["mom504"], boolf(rv252 > shift(rv252, 252), rv252, shift(rv252, 252)))
    return ([ind(f"runup2y_ge{int(x*100)}", "runup", ">=", x, f"2-year return >= {int(x*100)}% and 5-year return > 50% (bubble run-up) [lit]")
             for x in (0.5, 0.75, 1.0)]
            + [ind("runup_accel", "runup_accel", ">", 0.5, "2-year return >= 50% and over half of it in the last 6 months [lit]"),
               ind("runup_rv_rising", "runup_rvup", ">=", 0.5, "2-year return >= 50% while 1-year realised vol is above a year earlier [lit]")]
            + [ind(f"above_sma200_ge{int(x*100)}", "c_vs_sma200", ">=", x, f"Close >= {int(x*100)}% above the 200-day average")
             for x in (0.10, 0.15, 0.20)]
            + [ind("mom12m_ge30", "mom252", ">=", 0.30, "12-month return >= 30%"),
               ind("rsi14_ge75", "rsi14", ">=", 75, "RSI(14) >= 75 (overbought)")])


@family("momentum")
def fam_momentum(c):
    C, F = c.C, c.F
    near60 = C >= 0.98 * rmax(C, 60)
    F["rsi_div"] = masked(rmax(F["rsi14"], 60) - F["rsi14"], boolf(near60, rmax(C, 60)))
    m = ema(C, 12) - ema(C, 26)
    hist = m - ema(m, 9)
    F["macd_hist"] = hist
    xd = np.r_[False, (hist[1:] < 0) & (hist[:-1] >= 0)].astype(float)
    F["macd_xdown5"] = boolf(rmax(xd, 5) > 0.5, hist)
    return [ind("rsi_bear_div_5", "rsi_div", ">=", 5, "Index within 2% of its 60-day high while RSI(14) is >= 5 below its 60-day max"),
            ind("rsi_bear_div_10", "rsi_div", ">=", 10, "Same, RSI >= 10 points below its 60-day max"),
            ind("macd_below_signal", "macd_hist", "<", 0, "MACD(12,26) below its 9-day signal line"),
            ind("macd_cross_down_5d", "macd_xdown5", ">=", 0.5, "MACD crossed below its signal in the last 5 sessions")]


@family("vol_india")
def fam_vol_india(c):
    C, F, S = c.C, c.F, c.S
    v = S["INDIAVIX"]
    F["ivix"], F["ivix_pct252"] = v, pct_rank(v, 252)
    F["ivix_chg5"], F["ivix_chg20"] = chg(v, 5), chg(v, 20)
    F["ivix_vs20"] = v / sma(v, 20)
    F["ivix_rise_near_high"] = masked(F["ivix_chg20"], F["near_high"])
    r = np.r_[np.nan, np.diff(np.log(C))]
    F["rv20"] = pd.Series(r).rolling(20, min_periods=20).std().to_numpy() * math.sqrt(252)
    F["rv_ratio"] = F["rv20"] / (pd.Series(r).rolling(120, min_periods=120).std().to_numpy() * math.sqrt(252))
    return ([ind(f"ivix_ge{x}", "ivix", ">=", x, f"India VIX >= {x}") for x in (20, 25, 30)]
            + [ind(f"ivix_pct_ge{int(p*100)}", "ivix_pct252", ">=", p, f"India VIX in its top {100-int(p*100)}% of the last year") for p in (0.8, 0.9)]
            + [ind(f"ivix_5d_up{int(x*100)}", "ivix_chg5", ">=", x, f"India VIX up >= {int(x*100)}% in 5 sessions") for x in (0.2, 0.3)]
            + [ind(f"ivix_20d_up{int(x*100)}", "ivix_chg20", ">=", x, f"India VIX up >= {int(x*100)}% in 20 sessions") for x in (0.3, 0.5)]
            + [ind("ivix_vs_20d_ge1.2", "ivix_vs20", ">=", 1.2, "India VIX >= 1.2x its 20-day average"),
               ind("ivix_rising_near_high", "ivix_rise_near_high", ">=", 0.2, "India VIX up >= 20% in 20 sessions while the index is within 3% of its 52w high")]
            + [ind(f"rv_jump_{x}", "rv_ratio", ">=", x, f"20-day realised vol >= {x}x the 120-day") for x in (1.5, 2.0)]
            + [ind("rv20_ge25", "rv20", ">=", 0.25, "20-day realised vol >= 25% annualised")])


@family("complacency")
def fam_complacency(c):
    """Prolonged below-trend volatility (Danielsson et al.): the 252-day mean of 20-day realised vol (or of India
    VIX) more than Y% below its 5-year rolling median. [lit]"""
    F = c.F
    out = []
    for src, nm in ((F["rv20"], "rv"), (F["ivix"], "ivix")):
        m252 = sma(src, 252)
        med5 = pd.Series(src).rolling(1260, min_periods=1260).median().to_numpy()
        F[f"lowvol_{nm}"] = 1 - m252 / med5
        out += [ind(f"lowvol_{nm}_{y}", f"lowvol_{nm}", ">=", y / 100, f"1-year mean of {'realised vol' if nm == 'rv' else 'India VIX'} >= {y}% below its 5-year median [lit]")
                for y in (20, 30)]
    return out


@family("vol_global")
def fam_vol_global(c):
    F, S = c.F, c.S
    v = np.where(np.isfinite(S["VIX"]), S["VIX"], S["VIXCLS"])
    F["vix"] = v
    F["vix_vs20"] = v / sma(v, 20)
    F["vix_term"] = S["VIXCLS"] / S["VXVCLS"]
    F["vxeem"], F["vxeem_chg20"] = S["VXEEMCLS"], chg(S["VXEEMCLS"], 20)
    return ([ind(f"usvix_ge{x}", "vix", ">=", x, f"US VIX >= {x} (previous US close)") for x in (20, 25, 30)]
            + [ind(f"usvix_vs_20d_ge{x}", "vix_vs20", ">=", x, f"US VIX >= {x}x its 20-day average") for x in (1.25, 1.5)]
            + [ind(f"vix_term_ge{x}", "vix_term", ">=", x, f"VIX / 3-month VIX >= {x} (inverted term structure) [lit]") for x in (1.0, 1.1)]
            + [ind("em_vix_gt30", "vxeem", ">", 30, "Emerging-markets VIX > 30 [lit]"),
               ind("em_vix_20d_up40", "vxeem_chg20", ">", 0.4, "Emerging-markets VIX up > 40% in 20 sessions [lit]")])


@family("us_equity")
def fam_us_equity(c):
    F, S = c.F, c.S
    F["spx_vs_sma200"] = S["GSPC"] / sma(S["GSPC"], 200) - 1
    F["spx_dd"], F["ndx_dd"] = drawdown(S["GSPC"]), drawdown(S["IXIC"])
    return [ind("spx_below_sma200", "spx_vs_sma200", "<", 0, "S&P 500 below its 200-day average"),
            ind("spx_dd_ge5", "spx_dd", ">=", 0.05, "S&P 500 >= 5% below its 52w high"),
            ind("spx_dd_ge10", "spx_dd", ">=", 0.10, "S&P 500 >= 10% below its 52w high"),
            ind("nasdaq_dd_ge10", "ndx_dd", ">=", 0.10, "Nasdaq >= 10% below its 52w high")]


@family("asia_equity")
def fam_asia(c):
    F, S = c.F, c.S
    out = []
    for k, nm in (("HSI", "hangseng"), ("N225", "nikkei"), ("SSE", "shanghai")):
        F[f"{nm}_dd"] = drawdown(S[k])
        out += [ind(f"{nm}_dd_ge{int(x*100)}", f"{nm}_dd", ">=", x, f"{nm.title()} >= {int(x*100)}% below its 52w high") for x in (0.10, 0.20)]
    return out


@family("rates")
def fam_rates(c):
    F, S = c.F, c.S
    y = S["TNX"]
    y = np.where(y > 20, y / 10, y)     # old Yahoo ^TNX prints in tenths of a percent; point-in-time (US 10y never > 16%)
    F["us10y_chg63_bp"] = diff(y, 63) * 100
    out = [ind(f"us10y_3m_up{x}bp", "us10y_chg63_bp", ">=", x, f"US 10y yield up >= {x}bp in ~3 months") for x in (50, 100)]
    F["dff_chg252_bp"], F["dgs2_chg126_bp"] = diff(S["DFF"], 252) * 100, diff(S["DGS2"], 126) * 100
    out += [ind(f"fed_12m_hike{x}bp", "dff_chg252_bp", ">", x, f"Fed funds rate up > {x}bp in 12 months [lit]") for x in (75, 100, 150)]
    out += [ind("us2y_6m_up100bp", "dgs2_chg126_bp", ">", 100, "US 2y yield up > 100bp in 6 months [lit]")]
    for k in ("T10Y2Y", "T10Y3M"):
        F[k.lower()] = S[k]
        F[f"{k.lower()}_uninv"] = boolf((S[k] > 0) & (rmin(S[k], 252) < 0), S[k], rmin(S[k], 252))
        out += [ind(f"{k.lower()}_inverted", k.lower(), "<", 0, f"US {k[3:]} curve inverted"),
                ind(f"{k.lower()}_uninverted", f"{k.lower()}_uninv", ">=", 0.5, f"US {k[3:]} curve positive after an inversion in the last year")]
    return out


@family("credit_stress")
def fam_credit(c):
    F, S = c.F, c.S
    F["hy"] = S["HY"]
    F["hy_chg21_bp"], F["hy_chg63_bp"] = diff(S["HY"], 21) * 100, diff(S["HY"], 63) * 100
    F["nfci"], F["nfci_chg63"], F["stlfsi"] = S["NFCI"], diff(S["NFCI"], 63), S["STLFSI"]
    F["baa"], F["baa_chg21_bp"], F["baa_chg63_bp"] = S["BAA"], diff(S["BAA"], 21) * 100, diff(S["BAA"], 63) * 100
    return ([ind(f"hy_1m_wider{x}bp", "hy_chg21_bp", ">=", x, f"US high-yield spread >= {x}bp wider in a month") for x in (50, 100)]
            + [ind(f"hy_3m_wider{x}bp", "hy_chg63_bp", ">=", x, f"US high-yield spread >= {x}bp wider in 3 months") for x in (100, 150)]
            + [ind("hy_ge6", "hy", ">=", 6, "US high-yield spread >= 6%"),
               ind("nfci_pos", "nfci", ">", 0, "Chicago Fed NFCI above 0 (tighter than average; latest vintage, average over the full history)"),
               ind("nfci_3m_up0.25", "nfci_chg63", ">=", 0.25, "NFCI up >= 0.25 in ~3 months"),
               ind("stlfsi_pos", "stlfsi", ">", 0, "St Louis Fed stress index above 0"),
               ind("stlfsi_ge1", "stlfsi", ">=", 1, "St Louis Fed stress index >= 1"),
               ind("baa_1m_wider30bp", "baa_chg21_bp", ">=", 30, "Moody's Baa minus 10y Treasury spread >= 30bp wider in a month (long-history credit proxy)"),
               ind("baa_3m_wider50bp", "baa_chg63_bp", ">=", 50, "Moody's Baa minus 10y Treasury spread >= 50bp wider in ~3 months (long-history credit proxy)"),
               ind("baa_ge3", "baa", ">=", 3.0, "Moody's Baa minus 10y Treasury spread >= 3% (long-history credit proxy)")]
            + em_ebp(c))


def em_ebp(c):
    F, S = c.F, c.S
    F["em_oas_chg63_bp"] = diff(S["EM_OAS"], 63) * 100
    F["ebp"], F["ebp_chg63"] = S["EBP"], diff(S["EBP"], 63)
    return ([ind(f"em_oas_3m_wider{x}bp", "em_oas_chg63_bp", ">", x, f"EM corporate spread > {x}bp wider in ~3 months [lit]") for x in (50, 100)]
            + [ind("ebp_pos", "ebp", ">", 0, "Excess bond premium > 0 (monthly; latest vintage, re-estimated over the full history each month) [lit]"),
               ind("ebp_3m_up0.3", "ebp_chg63", ">", 0.3, "Excess bond premium up > 0.3 in ~3 months [lit]")])


@family("fx")
def fam_fx(c):
    F, S = c.F, c.S
    F["dxy_chg63"] = splice_change(chg(S["DXY"], 63), chg(S["USD_BROAD"], 63))
    F["usdinr_chg21"], F["usdinr_chg63"] = chg(S["USDINR"], 21), chg(S["USDINR"], 63)
    return [ind("dxy_3m_up4", "dxy_chg63", ">=", 0.04, "Dollar index up >= 4% in ~3 months"),
            ind("dxy_3m_up7", "dxy_chg63", ">=", 0.07, "Dollar index up >= 7% in ~3 months"),
            ind("inr_1m_weak2", "usdinr_chg21", ">=", 0.02, "Rupee >= 2% weaker vs USD in a month"),
            ind("inr_3m_weak3", "usdinr_chg63", ">=", 0.03, "Rupee >= 3% weaker in ~3 months"),
            ind("inr_3m_weak5", "usdinr_chg63", ">=", 0.05, "Rupee >= 5% weaker in ~3 months")] + em_dollar(c)


def em_dollar(c):
    c.F["usd_em_chg63"] = chg(c.S["USD_EM"], 63)
    return [ind(f"em_dollar_3m_up{x}", "usd_em_chg63", ">", x / 100, f"Dollar vs EM currencies up > {x}% in ~3 months [lit]") for x in (2, 3, 5)]


@family("commodities")
def fam_commod(c):
    F, S = c.F, c.S
    F["brent_chg21"] = splice_change(chg(S["BRENT_F"], 21), chg(S["BRENT_FRED"], 21))
    F["brent_chg63"] = splice_change(chg(S["BRENT_F"], 63), chg(S["BRENT_FRED"], 63))
    F["gold_chg21"] = chg(S["GOLD"], 21)
    return ([ind(f"brent_1m_up{int(x*100)}", "brent_chg21", ">=", x, f"Brent up >= {int(x*100)}% in a month") for x in (0.2, 0.3)]
            + [ind(f"brent_3m_up{int(x*100)}", "brent_chg63", ">=", x, f"Brent up >= {int(x*100)}% in ~3 months") for x in (0.3, 0.5)]
            + [ind(f"gold_1m_up{int(x*100)}", "gold_chg21", ">=", x, f"Gold up >= {int(x*100)}% in a month") for x in (0.06, 0.10)]
            + oil_vol(c))


def oil_vol(c):
    c.F["ovx"], c.F["ovx_chg20"] = c.S["OVXCLS"], chg(c.S["OVXCLS"], 20)
    return [ind("oil_vix_gt50", "ovx", ">", 50, "Oil VIX > 50 [lit]"), ind("oil_vix_20d_up50", "ovx_chg20", ">", 0.5, "Oil VIX up > 50% in 20 sessions [lit]")]


@family("india_internals")
def fam_internals(c):
    C, F, S = c.C, c.F, c.S
    F["bank_rel20"] = (1 + chg(S["NSEBANK"], 20)) / (1 + chg(C, 20)) - 1
    F["broad_rel20"] = (1 + chg(S["CRSLDX"], 20)) / (1 + chg(C, 20)) - 1
    F["narrow63"] = masked(-((1 + chg(S["CRSLDX"], 63)) / (1 + chg(C, 63)) - 1), F["near_high"])
    F["narrow63_mid"] = masked(-((1 + chg(S["MIDCAP50"], 63)) / (1 + chg(C, 63)) - 1), F["near_high"])
    at_high = boolf(C >= rmax(C, 252), rmax(C, 252))
    out = [ind("banknifty_lag3_20d", "bank_rel20", "<=", -0.03, "Bank Nifty >= 3 pts behind the index over 20 sessions"),
           ind("nifty500_lag2_20d", "broad_rel20", "<=", -0.02, "Nifty 500 >= 2 pts behind the index over 20 sessions (broad market weaker)")]
    out += [ind(f"narrow_leadership_{z}", "narrow63", ">", z / 100, f"Index within 3% of 52w high and Nifty 500 > {z} pts behind it over 63 sessions [lit]") for z in (2, 4)]
    out += [ind("narrow_leadership_mid_4", "narrow63_mid", ">", 0.04, "Index within 3% of 52w high and Midcap 50 > 4 pts behind it over 63 sessions [lit]")]
    for k, nm, ws in (("NSEBANK", "bank", (3, 5)), ("CRSLDX", "n500", (3,))):
        ddk = drawdown(S[k])
        for w in ws:
            trig = boolf((at_high == 1) & (ddk > w / 100), at_high, ddk)
            F[f"nonconf_{nm}_{w}"] = boolf(rmax(np.nan_to_num(trig), 20) > 0.5, trig)
            out.append(ind(f"nonconfirm_{nm}_{w}", f"nonconf_{nm}_{w}", ">=", 0.5,
                           f"Index at a 52w closing high while {'Bank Nifty' if nm == 'bank' else 'Nifty 500'} is > {w}% below its own (Dow-style; on 20 sessions) [lit]"))
    return out


@family("breadth")
def fam_breadth(c):
    F, B = c.F, c.B
    p50, p200, nl = B["pct50"], B["pct200"], B["newlow"]
    F["pct50"], F["pct200"], F["newlow"] = p50, p200, nl
    F["breadth_div"] = masked(-diff(p200, 20) * 100, F["near_high"])
    return ([ind(f"breadth_div_{x}", "breadth_div", ">=", x, f"Index within 3% of 52w high while % of stocks above 200-DMA fell >= {x} pts in 20 sessions") for x in (5, 10)]
            + [ind("pct200_lt50", "pct200", "<", 0.5, "Under 50% of stocks above their 200-day average"),
               ind("pct50_lt40", "pct50", "<", 0.4, "Under 40% of stocks above their 50-day average"),
               ind("pct50_lt30", "pct50", "<", 0.3, "Under 30% of stocks above their 50-day average"),
               ind("newlow_ge3", "newlow", ">=", 0.03, ">= 3% of stocks at a 52-week closing low"),
               ind("newlow_ge5", "newlow", ">=", 0.05, ">= 5% of stocks at a 52-week closing low")]
            + hindenburg(c))


def hindenburg(c):
    """India Hindenburg Omen from the breadth archive: Nifty 500 above its 50-DMA, 52w closing highs and lows each
    above X% of issues, McClellan oscillator (19/39 EMA of the net-advance ratio) < 0; on when >= 2 triggers in 30
    sessions. Anecdotal record (see indicator_ideas.md). [lit]"""
    F, B, S = c.F, c.B, c.S
    na = B["netadv"]
    mc = ema(np.nan_to_num(na), 19) - ema(np.nan_to_num(na), 39)
    mc[~np.isfinite(na)] = np.nan
    up = S["CRSLDX"] > sma(S["CRSLDX"], 50)
    out = []
    for x in (2.8, 2.2):
        trig = boolf(up & (B["newhigh"] > x / 100) & (B["newlow"] > x / 100) & (mc < 0), mc, B["newhigh"], B["newlow"], sma(S["CRSLDX"], 50))
        cnt = pd.Series(np.nan_to_num(trig)).rolling(30, min_periods=1).sum().to_numpy()
        F[f"hindenburg_{x}"] = np.where(np.isfinite(trig), cnt, np.nan)
        out.append(ind(f"hindenburg_{x}", f"hindenburg_{x}", ">=", 2, f"India Hindenburg Omen ({x}% highs and lows), >= 2 triggers in 30 sessions [lit]"))
    return out


@family("india_rates")
def fam_india_rates(c):
    """RBI and Indian yields (monthly series, lagged ~1 month after the month). [lit]"""
    F, S = c.F, c.S
    F["rbi_chg126"] = splice_change(diff(S["RBI_RATE"], 126), diff(S["RBI_RATE2"], 126))
    F["in10y_chg126_bp"] = diff(S["IN10Y"], 126) * 100
    sp = S["IN10Y"] - S["DGS10"]
    q20 = pd.Series(sp).rolling(1260, min_periods=1260).quantile(0.2).to_numpy()
    F["in_us_spread_vs_q20"] = sp - q20
    return [ind("rbi_6m_hike", "rbi_chg126", ">", 0, "RBI policy rate higher than 6 months ago [lit]"),
            ind("india10y_6m_up50bp", "in10y_chg126_bp", ">", 50, "India 10y yield up > 50bp in 6 months [lit]"),
            ind("india_us_spread_low", "in_us_spread_vs_q20", "<", 0, "India 10y minus US 10y below its 5-year 20th percentile [lit]")]


@family("uncertainty")
def fam_uncertainty(c):
    F, S = c.F, c.S
    m = sma(S["US_EPU"], 21)
    F["us_epu_pct"] = pct_rank(m, 1260)
    F["in_epu_pct"] = pct_rank(S["IN_EPU"], 1260)
    return [ind("us_epu_ge90pct", "us_epu_pct", ">=", 0.9, "US daily policy-uncertainty index, 30-day mean, in its top 10% of 5 years [lit]"),
            ind("india_epu_ge90pct", "in_epu_pct", ">=", 0.9, "India policy-uncertainty index (monthly) in its top 10% of 5 years [lit]")]


@family("macro")
def fam_macro(c):
    c.F["sahm"] = c.S["SAHM"]
    return [ind(f"sahm_ge{x}", "sahm", ">=", x, f"US Sahm-rule recession indicator (real time) >= {x} [lit]") for x in (0.3, 0.5)]


@family("context")
def fam_context(c):
    """Geopolitical risk (Caldara-Iacoviello): scored and reported, NO warning-count vote. [lit]"""
    F, S = c.F, c.S
    g7 = sma(S["GPRD"], 7)
    F["gpr_z"] = (g7 - sma(S["GPRD"], 252)) / pd.Series(S["GPRD"]).rolling(252, min_periods=252).std().to_numpy()
    F["gpr_in_pct"] = pct_rank(S["GPRC_IND"], 1260)
    return [ind("gpr_spike_2sd", "gpr_z", ">", 2, "Daily geopolitical-risk index, 7-day mean > 1-year mean + 2 SD (context, no vote) [lit]"),
            ind("gpr_india_ge90pct", "gpr_in_pct", ">=", 0.9, "India geopolitical-risk index (monthly) in its top 10% of 5 years (context, no vote) [lit]")]


OPS = {">=": np.greater_equal, "<=": np.less_equal, ">": np.greater, "<": np.less}


def build_indicators(ctx):
    """-> specs (list of dicts with 'family'), rows (K x T float: 1 on, 0 off, NaN undefined)."""
    specs = []
    for fam, fn in FAMILIES:
        for s in fn(ctx):
            s["family"] = fam
            specs.append(s)
    names = [s["name"] for s in specs]
    assert len(names) == len(set(names)), "duplicate indicator names"
    rows = np.full((len(specs), len(ctx.C)), np.nan)
    for i, s in enumerate(specs):
        x = np.asarray(ctx.F[s["feat"]], float)
        with np.errstate(invalid="ignore"):
            r = OPS[s["op"]](x, s["thr"]).astype(float)
        r[~np.isfinite(x)] = np.nan
        rows[i] = r
    return specs, rows


def warning_rows(specs, rows):
    """One vote per family: family on if any defined variant is on. Count = families on; warn_k on when the
    count >= k; undefined where fewer than k families have data."""
    fams = sorted({s["family"] for s in specs} - NO_VOTE_FAMILIES)
    V = np.full((len(fams), rows.shape[1]), np.nan)
    for j, f in enumerate(fams):
        sub = rows[[i for i, s in enumerate(specs) if s["family"] == f]]
        d = np.isfinite(sub).any(0)
        V[j] = np.where(d, np.nanmax(np.where(np.isfinite(sub), sub, -1), axis=0), np.nan)
    count = np.nansum(np.where(V == 1, 1, 0), axis=0).astype(float)
    avail = np.isfinite(V).sum(0)
    wspecs, wrows = [], []
    for k in WARN_K:
        wspecs.append({"name": f"warn_{k}", "family": "warning_count", "feat": "warning_count", "op": ">=", "thr": k,
                       "desc": f">= {k} of {len(fams)} indicator families on (one vote per family)"})
        wrows.append(np.where(avail >= k, (count >= k).astype(float), np.nan))
    # warn_k needs k families ON whatever the number with data, so the same k means a larger share in years with fewer
    # families (walk-forward fits k on 1997/2007-2015 and trades it after 2015 with 2-3 more families). Share rules
    # (families on / families with data) keep one meaning across years; defined where >= 8 families have data (L12).
    with np.errstate(invalid="ignore", divide="ignore"):
        share = count / np.maximum(avail, 1)
    for sh in WARN_SHARE:
        wspecs.append({"name": f"warnshare_{int(round(100 * sh))}", "family": "warning_count", "feat": "warning_share", "op": ">=",
                       "thr": sh, "desc": f">= {100 * sh:.0f}% of the indicator families with data on (one vote per family)"})
        wrows.append(np.where(avail >= 8, (share >= sh - 1e-12).astype(float), np.nan))
    return fams, V, count, avail, wspecs, np.array(wrows)


# ───────────────────────────── Q1: episodes ─────────────────────────────
def detect_episodes(C, split=True):
    """split=False ("full"): peak = running (all-time) high before the -10% breach, trough = lowest close before
    the close regains the peak. split=True ("legs", the primary set): a >= 10% rally off the running low ends the
    leg (trough = that low); the reference peak then restarts from the rally's high, so a second >= 10% fall
    before a new all-time high is its own episode. Indices into C; recover/end None if not yet."""
    C = np.asarray(C, float)
    eps, n = [], len(C)
    pk, inep, br, lo = 0, False, None, None
    for t in range(1, n):
        if not inep:
            if C[t] >= C[pk]:
                pk = t
            elif C[t] <= (1 - FALL) * C[pk]:
                inep, br, lo = True, t, t
        else:
            if C[t] < C[lo]:
                lo = t
            newhigh = C[t] > C[pk]
            rally = split and C[t] >= (1 + RALLY) * C[lo]
            if newhigh or rally:
                eps.append({"peak": pk, "breach": br, "trough": lo, "end": t, "end_reason": "new_high" if newhigh else "rally"})
                inep = False
                pk = lo + int(np.argmax(C[lo:t + 1]))
    if inep:
        eps.append({"peak": pk, "breach": br, "trough": lo, "end": None, "end_reason": "ongoing"})
    for e in eps:
        p, b, tr = e["peak"], e["breach"], e["trough"]
        e["mark5"] = p + 1 + int(np.argmax(C[p + 1:b + 1] <= 0.95 * C[p]))
        e["depth"] = 1 - C[tr] / C[p]
        e["sessions_to_trough"] = tr - p
        e["sessions_to_breach"] = b - p
        e["fast"] = (b - p) <= FAST_SESSIONS
        rec = np.flatnonzero(C[tr:] >= C[p])
        e["recover"] = int(tr + rec[0]) if len(rec) else None
    return eps


def episode_rows(eps, dates, C, base, conv, events):
    out = []
    for i, e in enumerate(eps):
        d = lambda j: str(dates[j]) if j is not None else None
        r = {"base": base, "convention": conv, "id": f"{base}-{conv}-{i+1:02d}", "peak_date": d(e["peak"]),
             "peak_close": round(float(C[e["peak"]]), 2),
             "peak_below_prior_high_pct": round(100 * (1 - float(C[e["peak"]]) / float(np.nanmax(C[:e["peak"] + 1]))), 2),
             "mark5_date": d(e["mark5"]), "breach10_date": d(e["breach"]),
             "trough_date": d(e["trough"]), "trough_close": round(float(C[e["trough"]]), 2),
             "depth_pct": round(100 * e["depth"], 2), "sessions_peak_to_trough": e["sessions_to_trough"],
             "calendar_days_peak_to_trough": int((dates[e["trough"]] - dates[e["peak"]]).astype(int)),
             "sessions_peak_to_breach": e["sessions_to_breach"], "speed": "fast" if e["fast"] else "slow",
             "type": e.get("type"), "event_linked": e.get("event_linked"),
             "recover_date": d(e["recover"]), "recovery_sessions_from_trough": (e["recover"] - e["trough"]) if e["recover"] is not None else None,
             "end_reason": e["end_reason"], "context_events": e.get("context", "")}
        out.append(r)
    return out


def tag_types(eps, dates, events):
    """Simple rule-based types (no clustering with ~15 points): fast (-10% within 20 sessions) = 'fast_shock',
    else 'slow_macro'; event_linked = an events.csv row between 60 calendar days before the peak and the trough."""
    for e in eps:
        lo = dates[e["peak"]] - np.timedelta64(60, "D")
        hi = dates[e["trough"]]
        names = [ev["name"] for ev in events if lo <= ev["d"] <= hi]
        e["context"] = "; ".join(names)
        e["event_linked"] = bool(names)
        e["type"] = "fast_shock" if e["fast"] else "slow_macro"


# ───────────────────────────── labels & evaluation ─────────────────────────────
def fwd_label(C, N):
    """1 if the close falls >= 10% below today's close within the next N sessions (t+1..t+N), NaN if unknown."""
    C = np.asarray(C, float)
    n = len(C)
    fm = pd.Series(C[::-1]).rolling(N, min_periods=N).min().to_numpy()[::-1]   # min of C[t..t+N-1]
    fwdmin = np.full(n, np.nan)
    fwdmin[:n - 1] = fm[1:]                                                    # min of C[t+1..t+N]
    y = (fwdmin <= (1 - FALL) * C).astype(float)
    y[~np.isfinite(fwdmin)] = np.nan
    return y


def ahead_label(eps, n, N):
    """Brief's definition: 1 if a >= 10% fall starts (episode peak) within N sessions, or t is between the peak
    and the -10% breach of an episode. NaN for the last N sessions."""
    y = np.zeros(n)
    for e in eps:
        y[max(0, e["peak"] - N):e["breach"]] = 1
    y[n - N:] = np.nan
    return y


def fires(x, gap=DEBOUNCE):
    idx = np.flatnonzero(np.asarray(x) == 1)
    if not len(idx):
        return idx
    prev = np.r_[-10 ** 9, idx[:-1]]
    return idx[(idx - prev) > gap]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


class Evaluator:
    """Precomputes labels, windows and bootstrap weights for one base; .row(x) scores any 1/0/NaN row."""

    def __init__(self, C, dates, eps):
        self.C, self.dates, self.eps, self.n = np.asarray(C, float), dates, eps, len(C)
        # L14: precision, lift, false alarms, the bootstrap, by-year counts and the selection rule all use the brief's label
        # ("a >= 10% fall STARTS within N sessions", i.e. ahead_label: peak within N, or the fall has begun and not yet hit
        # -10%). The forward-drop label (close falls 10% below today's close within N) also scores days deep inside a fall
        # that is already under way: on real Nifty 2020-26 63% of its positive days come after the peak, and a purely
        # coincident indicator (on only once the index is >= 10% down) ranked 5th of 50 by lift with 0 lift on the brief's
        # label. The forward-drop numbers stay as precision_fwd10 / base_fwd10 / lift_fwd10.
        self.Yfwd = {N: fwd_label(C, N) for N in HORIZONS}
        self.runmax = np.fmax.accumulate(self.C)
        self.A = {N: ahead_label(eps, self.n, N) for N in HORIZONS}
        self.Y = self.A
        bl = []
        for e in eps:
            end = e["end"] if e["end"] is not None else min(self.n, e["trough"] + 60)
            bl.append((max(0, e["peak"] - PRE_WIN - H_MAIN), min(self.n, end + 1)))
        self.clusters = loo_folds(bl)          # for the drop-one-fall robustness check (same blocks as leave-one-out)
        nb = int(math.ceil(self.n / BOOT_BLOCK))
        rng = np.random.default_rng(SEED)
        starts = rng.integers(0, self.n, size=(BOOT_REPS, nb))
        # circular blocks: weight of each session = how many times it is drawn
        W = np.zeros((BOOT_REPS, self.n), np.float32)
        for r in range(BOOT_REPS):
            idx = (starts[r][:, None] + np.arange(BOOT_BLOCK)[None, :]).ravel() % self.n
            W[r] = np.bincount(idx[:self.n], minlength=self.n)
        self.W = W
        self.years = np.array([int(str(d)[:4]) for d in dates])

    def windows(self, ep_mask=None):
        out = []
        for i, e in enumerate(self.eps):
            if ep_mask is not None and not ep_mask[i]:
                continue
            out.append((i, max(0, e["peak"] - PRE_WIN), e["breach"]))
        return out

    def recall(self, x, ep_mask=None):
        rec = []
        on = np.asarray(x) == 1
        dfd = np.isfinite(x)
        for i, s, b in self.windows(ep_mask):
            e = self.eps[i]
            if dfd[s:b].mean() < 0.5 if b > s else True:
                rec.append({"ep": i, "defined": False})
                continue
            hit = np.flatnonzero(on[s:b])
            if not len(hit):
                rec.append({"ep": i, "defined": True, "caught": False})
                continue
            f = s + int(hit[0])
            p = e["peak"]
            fallen = max(0.0, 1 - self.C[f] / self.C[p]) if f > p else 0.0
            tot = self.C[p] - self.C[e["trough"]]
            rec.append({"ep": i, "defined": True, "caught": True, "first": f, "lead_vs_breach": e["breach"] - f,
                        "lead_vs_peak": p - f, "fallen_at_fire": fallen, "dd_from_high_at_fire": float(1 - self.C[f] / self.runmax[f]),
                        "share_of_fall_done": max(0.0, (self.C[p] - self.C[f]) / tot) if f > p and tot > 0 else 0.0})
        return rec

    def row(self, x, day_mask=None, ep_mask=None, boot=True, by_year=False, robust=True):
        x = np.asarray(x, float)
        dm = np.ones(self.n, bool) if day_mask is None else day_mask
        out = {"defined_days": int((np.isfinite(x) & dm).sum())}
        dfd = np.isfinite(x) & dm
        out["on_frac"] = float((x[dfd] == 1).mean()) if dfd.any() else None
        fi = fires(np.where(dm, x, np.nan))
        out["fires"] = int(len(fi))
        yrs = dfd.sum() / 252.0
        out["defined_years"] = round(float(yrs), 2)
        for N in HORIZONS:
            y = self.Y[N]
            m = dfd & np.isfinite(y)
            on = m & (x == 1)
            k_on, k_hit, k_m, k_y = on.sum(), (on & (y == 1)).sum(), m.sum(), (m & (y == 1)).sum()
            prec = k_hit / k_on if k_on else None
            base = k_y / k_m if k_m else None
            r = {"precision_days": prec, "base_rate": base,
                 "lift": (prec / base) if (prec is not None and base) else None}
            fy = fi[np.isfinite(y[fi])] if len(fi) else fi
            fh = int((y[fy] == 1).sum()) if len(fy) else 0
            r["fire_precision"] = fh / len(fy) if len(fy) else None
            r["false_alarms_per_year"] = (len(fy) - fh) / yrs if yrs > 0 else None
            ya = self.Yfwd[N]
            ma = dfd & np.isfinite(ya)
            ona = ma & (x == 1)
            r["precision_fwd10"] = (ona & (ya == 1)).sum() / ona.sum() if ona.sum() else None
            r["base_fwd10"] = (ma & (ya == 1)).sum() / ma.sum() if ma.sum() else None
            r["lift_fwd10"] = (r["precision_fwd10"] / r["base_fwd10"]) if (r["precision_fwd10"] is not None and r["base_fwd10"]) else None
            if boot and k_on and k_y:
                w = self.W
                bo, bh = w @ on.astype(np.float32), w @ (on & (y == 1)).astype(np.float32)
                bm, by = w @ m.astype(np.float32), w @ (m & (y == 1)).astype(np.float32)
                with np.errstate(invalid="ignore", divide="ignore"):
                    lift = (bh / bo) / (by / bm)
                lift = lift[np.isfinite(lift)]
                r["lift_ci95"] = [float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))] if len(lift) else None
            out[f"N{N}"] = r
        # L14 robustness: lift (N=60) with each fall's cluster block removed from the days (worst case reported, and
        # which fall it was), and with calendar 2008 and 2020 removed. A lift that collapses without one fall is one
        # episode's story, not a precursor.
        y60 = self.Y[H_MAIN]
        m60 = dfd & np.isfinite(y60) & (robust or np.zeros(self.n, bool))   # robust=False (chance rolls): skip, all None

        def _lift(keep):   # no 'on' day left once the fall is removed = no evidence left = 0
            mm = m60 & keep
            on, yy = mm & (x == 1), mm & (y60 == 1)
            return None if not yy.sum() else (float((on & yy).sum() / on.sum() / (yy.sum() / mm.sum())) if on.sum() else 0.0)
        drops = []
        for i, (mem, (bs, be)) in enumerate(self.clusters):
            if (ep_mask is not None and not ep_mask[i]) or not (m60 & (x == 1)).any():
                continue
            keep = np.ones(self.n, bool)
            keep[bs:be] = False
            drops.append((_lift(keep), i))
        drops = [z for z in drops if z[0] is not None]
        w = min(drops) if drops else None
        out["lift_N60_drop_one_fall_min"] = w[0] if w else None
        out["lift_N60_drop_one_fall_which"] = str(self.dates[self.eps[w[1]]["peak"]]) if w else None
        out["lift_N60_ex_2008_2020"] = _lift(~np.isin(self.years, (2008, 2020)))
        rec = self.recall(x, ep_mask)
        d = [z for z in rec if z["defined"]]
        c = [z for z in d if z["caught"]]
        out["recall"] = len(c) / len(d) if d else None
        out["recall_ci95"] = wilson(len(c), len(d))
        # Owner's question is "on BEFORE the fall began": share of defined episodes whose first 'on' in the
        # window came on/before the peak close (exit at the next open), and strictly before the -5% mark.
        # 'recall' above also counts variants that switch on during the first 10% of the fall (e.g. drawdown >= 7%).
        pk = [z for z in c if z["first"] <= self.eps[z["ep"]]["peak"]]
        out["recall_pre_peak"] = len(pk) / len(d) if d else None
        out["recall_pre_peak_ci95"] = wilson(len(pk), len(d))
        out["recall_before_mark5"] = (sum(1 for z in c if z["first"] < self.eps[z["ep"]]["mark5"]) / len(d)) if d else None
        out["episodes_defined"], out["episodes_caught"] = len(d), len(c)
        out["median_lead_vs_breach"] = float(np.median([z["lead_vs_breach"] for z in c])) if c else None
        out["median_lead_vs_peak"] = float(np.median([z["lead_vs_peak"] for z in c])) if c else None
        out["median_fallen_at_fire"] = float(np.median([z["fallen_at_fire"] for z in c])) if c else None
        out["median_dd_from_high_at_fire"] = float(np.median([z["dd_from_high_at_fire"] for z in c])) if c else None
        out["median_share_of_fall_done"] = float(np.median([z["share_of_fall_done"] for z in c])) if c else None
        out["per_episode"] = [[z["ep"], (1 if z["caught"] else 0) if z["defined"] else None,
                               z.get("lead_vs_breach"), z.get("lead_vs_peak"), round(z.get("fallen_at_fire", 0) or 0, 4)] for z in rec]
        if by_year:
            y = self.Y[H_MAIN]
            tab = {}
            for f in fi:
                yr = int(self.years[f])
                t = tab.setdefault(yr, [0, 0, 0])
                t[0] += 1
                if y[f] == 0:
                    t[1] += 1
            for yr in np.unique(self.years[dfd]):
                tab.setdefault(int(yr), [0, 0, 0])[2] = int(((x == 1) & dfd & (self.years == yr)).sum())
            out["by_year"] = {str(k): {"fires": v[0], "false_fires_N60": v[1], "on_days": v[2]} for k, v in sorted(tab.items())}
        return out


# ───────────────────────────── Q2 / Q3 / Q3b ─────────────────────────────
def checkpoint_states(eps, rows):
    """[episode][indicator] -> list of states at CHECKPOINTS (relative to peak) + the -5% mark."""
    T = rows.shape[1]
    out = []
    for e in eps:
        idx = [e["peak"] + o for o in CHECKPOINTS] + [e["mark5"]]
        st = np.full((rows.shape[0], len(idx)), np.nan)
        for j, t in enumerate(idx):
            if 0 <= t < T:
                st[:, j] = rows[:, t]
        out.append(st)
    return out


def coverage(rows, eps, until="peak", win=None):
    """Per indicator: on at least once in [peak-60, peak] (until='peak') or [peak-60, -5% mark] ('mark5').
    Returns (cells E x K: 1/0/NaN where <50% of the window has data)."""
    on = np.cumsum(np.c_[np.zeros(rows.shape[0]), rows == 1], axis=1)
    df = np.cumsum(np.c_[np.zeros(rows.shape[0]), np.isfinite(rows)], axis=1)
    cells = np.full((len(eps), rows.shape[0]), np.nan)
    for i, e in enumerate(eps):
        s = max(0, e["peak"] - (win or PRE_WIN))
        b = e["peak"] + 1 if until == "peak" else e["mark5"]          # 'before the -5% mark' excludes that day
        k = on[:, b] - on[:, s]
        d = df[:, b] - df[:, s]
        cells[i] = np.where(d >= 0.5 * (b - s), (k > 0).astype(float), np.nan)
    return cells


def perm_null(rows, eps, shifts=PERM_SHIFTS, win=None):
    """Circular-shift null for pre-peak coverage: shifts each indicator by a random offset (>= 1 year) so its
    own persistence and on-rate are kept but its timing vs the episodes is random. -> (null mean, p-value).
    The shift is circular WITHIN each indicator's own span (first defined session .. end), so the leading no-data
    block stays where it is and the null coverage is a mean over the same episodes as the observed one (rolling the
    whole row moved the no-data block onto other episodes: p moved by up to 0.46 on synthetic data; L12). An
    indicator with no defined episode gets p = NaN (it used to get the smallest p). win = window before the peak
    (default PRE_WIN = 60; 20 and 40 for the multi-window check, L14)."""
    K, T = rows.shape
    rng = np.random.default_rng(SEED + 7)
    offs = rng.integers(min(250, T // 4), max(min(250, T // 4) + 1, T - min(250, T // 4)), size=shifts)
    fin = np.isfinite(rows)
    first = np.where(fin.any(1), fin.argmax(1), T)
    obs = coverage(rows, eps, win=win)
    with np.errstate(invalid="ignore"):
        obs_cov = np.nanmean(obs, axis=0) if len(eps) else np.full(K, np.nan)
    ge = np.zeros(K)
    tot = np.zeros(K)
    cnt = np.zeros(K)
    all100 = np.zeros(K)
    groups = [(f, first == f) for f in np.unique(first[first < T])]
    for o in offs:
        rr = np.full_like(rows, np.nan)
        for f, sel in groups:
            span = T - f
            m0 = min(250, span // 4)
            rr[sel, f:] = np.roll(rows[sel, f:], m0 + (int(o) - m0) % max(1, span - 2 * m0), axis=1)
        with np.errstate(invalid="ignore"):
            cv = np.nanmean(coverage(rr, eps, win=win), axis=0)
        ok = np.isfinite(cv) & np.isfinite(obs_cov)
        ge += ok & (cv >= obs_cov - 1e-12)
        tot += np.where(ok, cv, 0)
        cnt += ok
        all100 += ok & (cv >= 1 - 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / cnt, np.where(cnt > 0, (1 + ge) / (1 + cnt), np.nan), all100 / cnt


def running_high_days(C):
    """Days on which the close set a new reference peak in detect_episodes(split=True) while not in a fall: every
    episode peak is one of them (the last one before its -10% breach)."""
    C = np.asarray(C, float)
    out, pk, inep, lo = [], 0, False, None
    for t in range(1, len(C)):
        if not inep:
            if C[t] >= C[pk]:
                pk = t
                out.append(t)
            elif C[t] <= (1 - FALL) * C[pk]:
                inep, lo = True, t
        else:
            if C[t] < C[lo]:
                lo = t
            if C[t] > C[pk] or C[t] >= (1 + RALLY) * C[lo]:
                inep = False
                pk = lo + int(np.argmax(C[lo:t + 1]))
    return np.array(out, int)


def highs_null(rows, eps, C, reps=PERM_SHIFTS, win=None, excl=None):
    """Matched-control null (L13). Every episode peak is a new running high by construction, so variants that need
    the index at or near a high after a run-up (above the 200-day average by X%, RSI >= 75, 2-year run-up, bearish
    divergence, 'rising near high', bank / Nifty 500 non-confirmation, narrow leadership) are on before peaks on PURE
    NOISE and beat the circular-shift null, which moves the indicator away from the highs. Control = sets of len(eps)
    OTHER new running highs (same rule as detect_episodes, not an episode peak, >= 60 sessions from the series end):
    whether a high turns out to be the last one before a fall depends only on what came after it, so on noise the
    indicator is as often on before them as before the peaks. p = share of control sets whose coverage (window `win`,
    default 60 sessions) >= the observed pre-peak coverage. -> (control mean, p); NaN if fewer than 3x len(eps)
    control days."""
    K, T = rows.shape
    nanK = np.full(K, np.nan)
    if not eps:
        return nanK, nanK
    days = np.setdiff1d(running_high_days(C), [e["peak"] for e in (excl or eps)])   # excl: all episodes (per-type test, L23)
    days = days[(days >= (win or PRE_WIN)) & (days < T - 60)]
    if len(days) < 3 * len(eps):
        return nanK, nanK
    rng = np.random.default_rng(SEED + 11)
    with np.errstate(invalid="ignore"):
        obs_cov = np.nanmean(coverage(rows, eps, win=win), axis=0)
    ge, tot, cnt = np.zeros(K), np.zeros(K), np.zeros(K)
    for _ in range(reps):
        fake = [{"peak": int(p), "mark5": int(p) + 1} for p in rng.choice(days, size=len(eps), replace=False)]
        with np.errstate(invalid="ignore"):
            cv = np.nanmean(coverage(rows, fake, win=win), axis=0)
        okc = np.isfinite(cv) & np.isfinite(obs_cov)
        ge += okc & (cv >= obs_cov - 1e-12)
        tot += np.where(okc, cv, 0)
        cnt += okc
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / cnt, np.where(cnt > 0, (1 + ge) / (1 + cnt), np.nan)


def pbinom_tail(ps, k):
    """P(at least k successes) for independent trials with success probabilities ps (L25). None if no trials."""
    if not ps:
        return None
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] *= (1 - p)
    return float(d[int(k):].sum())


def roll_chance(ev, x, day_mask, ep_mask, s0, reps=PERM_SHIFTS):
    """Chance level of an after-split scorecard (L13): the rule's own on/off path from s0 on is rolled at random
    (>= 250 sessions) inside that segment, so its on-rate and persistence are kept but its timing vs the later falls
    is random. -> (mean recall_pre_peak, p of the observed one, mean recall to -10%, p of the observed N60 lift)."""
    x = np.asarray(x, float)
    seg = x[s0:]
    if len(seg) < 600:
        return None, None, None, None
    rng = np.random.default_rng(SEED + 13)
    o0 = ev.row(x, day_mask=day_mask, ep_mask=ep_mask, boot=False)
    obs, olift = o0["recall_pre_peak"], o0["N60"]["lift"]
    rp, rc, lf = [], [], []
    for o in rng.integers(250, len(seg) - 250, size=reps):
        y = x.copy()
        y[s0:] = np.roll(seg, int(o))
        q = ev.row(y, day_mask=day_mask, ep_mask=ep_mask, boot=False, robust=False)
        lf.append(q["N60"]["lift"] or 0.0)
        if q["recall_pre_peak"] is not None:
            rp.append(q["recall_pre_peak"])
            rc.append(q["recall"])
    lp = float((1 + sum(v >= olift - 1e-12 for v in lf)) / (1 + len(lf))) if olift is not None else None
    if not rp or obs is None:
        return None, None, None, lp
    # L25: before-the-peak recall at random timing understates the chance level of near-high rules (every peak is a new
    # high); also score the rule at other new highs from s0 on and report the larger, with p against the larger
    hc = control_high_rate(x, ev.C, ev.eps, after=s0 + PRE_WIN)
    m_rp = float(np.mean(rp)) if hc is None else max(float(np.mean(rp)), hc)
    p_rp = float((1 + sum(v >= obs - 1e-12 for v in rp)) / (1 + len(rp)))
    if hc is not None and hc > float(np.mean(rp)):
        ne = len([z for z in ev.recall(x, ep_mask) if z["defined"]])
        p_rp = max(p_rp, float(sum(math.comb(ne, k) * hc ** k * (1 - hc) ** (ne - k) for k in range(int(round(obs * ne)), ne + 1)))) if ne else p_rp
    return m_rp, p_rp, max(float(np.mean(rc)), m_rp), lp


def control_high_rate(x, C, eps, after=0, span=0):
    """Matched control for 'caught before the peak' (L25): share of OTHER new running highs (running_high_days, not an
    episode peak, >= 60 sessions from the end, on/after `after`) at which rule x was on at least once in
    [high-60, high+span] (span = sessions after the high; 0 = up to the high, as 'caught'). Every peak is a new high, so
    a rule that needs the index near a high (above its 200-day average by X%, non-confirmation, narrow leadership,
    RSI divergence) is 'on before the peak' of a fall on pure noise; the circular shift moves it away from the highs
    and understates its chance level (25 pure-noise worlds: before-peak catches 305 vs 227 by shift, 302 vs these
    controls). None if fewer than 5 control highs have data."""
    x = np.asarray(x, float)
    T = len(x)
    days = np.setdiff1d(running_high_days(C), [e["peak"] for e in eps])
    days = days[(days >= max(PRE_WIN, after)) & (days < T - 60 - span)]
    hit = n = 0
    for d in days:
        w = x[d - PRE_WIN:d + span + 1]
        if np.isfinite(w).mean() >= 0.5:
            n += 1
            hit += bool((w == 1).any())
    return hit / n if n >= 5 else None


def catch_chance(x, e, reps=PERM_SHIFTS, until="peak", C=None, eps=None):
    """Chance that rule x is on at least once in episode e's window at a random timing (circular shift >= 250
    sessions; L13, for the leave-one-out count). until='peak': [peak-60, peak] (the 'caught' used everywhere since
    r2); 'breach': [peak-60, -10% mark). With C and eps (L25) it is the larger of that and the same window around
    other new running highs (control_high_rate), as chance_p takes the larger of the shift and highs nulls."""
    x = np.asarray(x, float)
    T = len(x)
    if T < 600:
        return None
    s = max(0, e["peak"] - PRE_WIN)
    b = e["peak"] + 1 if until == "peak" else e["breach"]
    rng = np.random.default_rng(SEED + 17)
    hit = n = 0
    for o in rng.integers(250, T - 250, size=reps):
        w = np.roll(x, int(o))[s:b]
        if np.isfinite(w).mean() >= 0.5:
            n += 1
            hit += bool((w == 1).any())
    sh = hit / n if n else None
    if C is None or eps is None:
        return sh
    hc = control_high_rate(x, C, eps, span=max(0, b - 1 - e["peak"]))
    return sh if hc is None else (hc if sh is None else max(sh, hc))


# ───────────────────────────── combinations, walk-forward, leave-one-episode-out ─────────────────────────────
def pool(specs, rows):
    """Combo building blocks chosen WITHOUT labels: on 2%-40% of defined days and defined on >= 40% of sessions;
    if more than COMBO_POOL, keep the ones with the widest data coverage (ties: name)."""
    cand = []
    for i, s in enumerate(specs):
        d = np.isfinite(rows[i])
        if s["family"] == "warning_count" or d.mean() < 0.4:
            continue
        of = (rows[i][d] == 1).mean()
        if 0.02 <= of <= 0.40:
            cand.append((-d.mean(), s["name"], i))
    return [i for _, _, i in sorted(cand)[:COMBO_POOL]]


def combo_list(pool_idx):
    out = []
    for a, b in combinations(pool_idx, 2):
        out += [("AND", (a, b)), ("OR", (a, b))]
    for a, b, c in combinations(pool_idx, 3):
        out += [("AND", (a, b, c)), ("OR", (a, b, c))]
    return out


def combo_row(rows, op, idx):
    sub = rows[list(idx)]
    on = (sub == 1).all(0) if op == "AND" else (sub == 1).any(0)
    dfd = np.isfinite(sub).all(0)          # a combo is defined only where all parts have data (conservative)
    return np.where(dfd, on.astype(float), np.nan)


def combo_name(specs, op, idx):
    return f" {op} ".join(specs[i]["name"] for i in idx)


def candidate_stats(rows, cands, ev, split_idx, blocks, chunk=400):
    """For every candidate (singles + combos): counts in-sample (days < split_idx), totals, counts inside each
    leave-one-episode-out block, and per-episode caught/defined flags (window [peak-60, breach))."""
    y = ev.Y[H_MAIN]
    ly = np.isfinite(y)
    yy = ly & (y == 1)
    T = rows.shape[1]
    # L14: the brief's label needs the fall's -10% mark, which can come months after the peak; the in-sample counts use
    # only falls whose -10% mark is known by the split date (no post-split prices in training labels)
    y_is = ahead_label([e for e in ev.eps if e["breach"] < split_idx + H_MAIN], T, H_MAIN)
    y_is[split_idx:] = np.nan
    ly_is = np.isfinite(y_is)
    yy_is = ly_is & (y_is == 1)
    wins = ev.windows()
    ws = np.array([s for _, s, _ in wins])
    we = np.array([b for _, _, b in wins])
    bs = np.array([b[0] for b in blocks])
    be = np.array([b[1] for b in blocks])
    res = {k: [] for k in ("is", "tot", "blk", "caught", "caught_pk", "defd", "onfrac")}
    wp = np.array([ev.eps[i]["peak"] + 1 for i, _, _ in wins])          # pre-peak window end (as coverage())
    for c0 in range(0, len(cands), chunk):
        part = cands[c0:c0 + chunk]
        R = np.array([rows[c[1][0]] if c[0] == "ONE" else combo_row(rows, c[0], c[1]) for c in part])
        on, de = R == 1, np.isfinite(R)
        m = de & ly
        arrs = [on & m & yy, on & m, m, m & yy]
        cs = [np.concatenate([np.zeros((len(part), 1), np.int32), np.cumsum(a, axis=1, dtype=np.int32)], axis=1) for a in arrs]
        m_is = de & ly_is
        res["is"].append(np.stack([a.sum(1, dtype=np.int64) for a in (on & m_is & yy_is, on & m_is, m_is, m_is & yy_is)], -1))
        res["tot"].append(np.stack([c[:, T] for c in cs], -1))
        res["blk"].append(np.stack([c[:, be] - c[:, bs] for c in cs], -1))
        cso = np.concatenate([np.zeros((len(part), 1), np.int32), np.cumsum(on, axis=1, dtype=np.int32)], axis=1)
        csd = np.concatenate([np.zeros((len(part), 1), np.int32), np.cumsum(de, axis=1, dtype=np.int32)], axis=1)
        res["caught"].append((cso[:, we] - cso[:, ws]) > 0)
        res["caught_pk"].append((cso[:, wp] - cso[:, ws]) > 0)
        res["defd"].append((csd[:, we] - csd[:, ws]) >= 0.5 * np.maximum(we - ws, 1))
        res["onfrac"].append(cs[1][:, T] / np.maximum(cs[2][:, T], 1))
    return {k: np.concatenate(v) for k, v in res.items()}


def select(cnt, caught, defd, ep_mask, min_days=500, cands=None):
    """Pre-registered choice: on 1%-25% of defined days, >= 500 defined days, >= 3 defined episodes and
    recall >= 60% of them; maximise lift (precision / base rate, N=60); ties -> recall, then fewer parts.
    With cands (pre-run change r3, L23, made before any real data was seen): an AND combination may not drop a training
    fall that one of its parts caught on its own.
    Callers pass caught = on at least once in [peak-60, peak] (cs["caught_pk"]): the owner's question is a warning
    BEFORE the fall; the [peak-60, -10%) window let OR combos and drawdown variants pass on the fall itself (L12).
    -> (order of eligible candidates best first, lift, recall)."""
    A, B, D, Y = (cnt[:, j].astype(float) for j in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        lift = (A / B) / (Y / D)
        onf = B / D
    dm = defd & ep_mask[None, :]
    nd = dm.sum(1)
    rec = np.where(nd > 0, (caught & dm).sum(1) / np.maximum(nd, 1), np.nan)
    ok = (D >= min_days) & (onf >= COMBO_ONFRAC[0]) & (onf <= COMBO_ONFRAC[1]) & (nd >= 3) & (rec >= COMBO_MIN_RECALL) & np.isfinite(lift)
    if cands is not None:
        # L23: an AND combination may not drop a training fall that one of its parts caught on its own (cands[i] for i < K
        # are the singles, so part p's flags are caught[p]). Otherwise 'working precursor AND unrelated rule' wins on lift
        # by keeping only ~60% of the falls: a planted precursor on before 10/10 falls was caught in 4/10 leave-one-out
        # folds through such picks, 10/10 with this rule.
        hit = caught & dm
        for j in np.flatnonzero(ok):
            c = cands[j]
            if c[0] == "AND" and any((hit[p] & dm[j] & ~hit[j]).any() for p in c[1]):
                ok[j] = False
    idx = np.flatnonzero(ok)
    order = idx[np.lexsort((-rec[idx], -lift[idx]))]
    return order, lift, rec


def loo_folds(blocks):
    """Leave-one-CLUSTER-out folds. Holding out only episode e leaves neighbouring legs in training whose recall
    windows [peak-60, breach) lie inside e's block (Nifty 2021-22: 35-40 of the held-out window's own sessions), so
    the held-out days still earn credit in training. Fold e drops every episode whose block overlaps e's block,
    and the union of those blocks from the day counts. -> [(member indices incl. e, (start, end))]."""
    out = []
    for s, t in blocks:
        mem = [j for j, (s2, t2) in enumerate(blocks) if s2 < t and s < t2]
        out.append((mem, (min(blocks[j][0] for j in mem), max(blocks[j][1] for j in mem))))
    return out


# ───────────────────────────── Q5: tax book & quantity backtest ─────────────────────────────
def rate_on(sched, date):
    r = sched[0][1]
    for d0, v in sched:
        if str(date) >= d0:
            r = v
    return r


def fy_of(date):
    y, m = int(str(date)[:4]), int(str(date)[5:7])
    return y if m >= 4 else y - 1


class TaxBook:
    """Indian capital-gains tax on realised gains, settled sale by sale as the change in the financial year's
    liability (so a later loss in the same FY refunds earlier tax). Set-off: short-term losses against
    short-term then long-term gains, long-term losses against long-term gains only; unused losses carried
    forward 8 FYs. LTCG exemption per FY after set-off. Higher-rate gains are offset first. Rates carry cess (CESS,
    by FY of the sale) and the flat TAX_SURCHARGE (TAX_ADDONS; or per book: cess=, surcharge=). LTCG exempt under s.10(38) (sales 1 Oct 2004 - 31 Mar 2018, rate 0)
    is left out entirely: it cannot absorb short-term losses, and a long-term loss in that period is not carried
    forward (Gujarat HC, Kishorebhai Virani; contrary ITAT Kolkata view exists: owner to confirm).
    mode: 'short' (every gain STCG at 15% / 20% from 23 Jul 2024: the owner's default), 'curlaw' (every gain STCG at
    today's 20% + 4% cess on all years), 'actual' (holding period > 12 months -> LTCG; schedule TAX_ACTUAL;
    grandfathering at 31 Jan 2018), 'pretax' (no tax)."""

    def __init__(self, mode, cess=None, surcharge=None):
        self.mode = mode
        self.cess, self.surcharge = cess, surcharge      # None = module settings (TAX_ADDONS, TAX_SURCHARGE) at each sale
        self.items, self.fy, self.paid_fy, self.cf, self.total = [], None, 0.0, [], 0.0

    def _compute(self, commit=False):
        st = sorted([[a, r] for a, k, r in self.items if k == "S" and a > 0], key=lambda z: -z[1])
        lt = sorted([[a, r] for a, k, r in self.items if k == "L" and a > 0], key=lambda z: -z[1])
        stl = -sum(a for a, k, r in self.items if k == "S" and a < 0)
        ltl = -sum(a for a, k, r in self.items if k == "L" and a < 0)

        def absorb(gains, loss):
            for g in gains:
                u = min(g[0], loss)
                g[0] -= u
                loss -= u
            return loss
        ltl = absorb(lt, ltl)                                # LT losses fit only LT gains: use them first (same tax
        stl = absorb(st, stl)                                # now; the carried loss stays short-term = more usable)
        stl = absorb(lt, stl)
        cf = [list(z) for z in self.cf]
        for z in sorted(cf, key=lambda z: (z[2], z[1] != "L")):   # oldest first; long-term before short-term
            if z[1] == "S":
                z[0] = absorb(st, z[0])
                z[0] = absorb(lt, z[0])
            else:
                z[0] = absorb(lt, z[0])
        ex = ltcg_exemption(self.fy) if self.mode == "actual" else 0.0
        ex = absorb(lt, ex)
        tax = sum(a * r for a, r in st) + sum(a * r for a, r in lt)
        if commit:
            self.cf = [z for z in cf if z[0] > 1e-9]
            if stl > 1e-9:
                self.cf.append([stl, "S", self.fy + 8])
            if ltl > 1e-9:
                self.cf.append([ltl, "L", self.fy + 8])
        return tax

    def _roll(self, date):
        fy = fy_of(date)
        if self.fy is None:
            self.fy = fy
        elif fy != self.fy:
            self._compute(commit=True)
            self.items, self.paid_fy, self.fy = [], 0.0, fy
            self.cf = [z for z in self.cf if z[2] >= fy]

    def realize(self, date, gains):
        """gains: list of (amount, 'S'|'L'). Returns tax payable now (negative = refund)."""
        if self.mode == "pretax":
            return 0.0
        self._roll(date)
        add = TAX_ADDONS if self.cess is None else bool(self.cess)
        sc = (TAX_SURCHARGE if TAX_ADDONS else 0.0) if self.surcharge is None else float(self.surcharge)
        for amt, kind in gains:
            cess = rate_on(CESS, date) if add else 0.0
            if self.mode == "short":
                kind = "S"
                r = rate_on(TAX_SHORT_CASE["S"], date)
            elif self.mode == "curlaw":
                kind, cess = "S", (CESS[-1][1] if add else 0.0)
                r = TAX_CURLAW["S"][-1][1]
            else:
                r = rate_on(TAX_ACTUAL[kind], date)
            if r == 0 and not EXEMPT_SETOFF:
                continue    # s.10(38) exempt LTCG: outside the set-off; its losses are neither set off nor carried forward
            self.items.append((amt, kind, r * (1 + sc) * (1 + cess)))
        tax = self._compute()
        delta = tax - self.paid_fy
        self.paid_fy = tax
        self.total += delta
        return delta


def charges(value, side):
    """Zerodha delivery charges (2026 schedule, applied to all years). -> (total, deductible for tax: all but STT)."""
    exch, sebi = EXCH * value, SEBI * value
    gst = GST * (exch + sebi)
    stt = STT * value
    stamp = STAMP * value if side == "buy" else 0.0
    dp = DP * N_SCRIPS if side == "sell" else 0.0
    tot = stt + exch + sebi + gst + stamp + dp
    return tot, tot - stt


BUY_RATE = STT + EXCH + SEBI + GST * (EXCH + SEBI) + STAMP


def reentry_cond(rule, C, sig_row, ivix):
    """1/0/NaN condition at each close (NaN = no data)."""
    if rule in ("sma50", "sma200"):
        m = sma(C, 50 if rule == "sma50" else 200)
        return boolf(C > m, m)
    if rule == "ivix_lt20":
        return boolf(ivix < 20, ivix)
    if rule == "signal_off":
        s = np.asarray(sig_row, float)
        return np.where(np.isfinite(s), (s != 1).astype(float), np.nan)   # NaN kept for rebuy_reason (L29); backtest counts it as off
    return np.zeros(len(C))


ARM = 20          # cross-back re-entry: if the condition is never false within 20 sessions of the exit (the fall did
                  # not come), rebuy at the next session (21 after the exit); also used when the condition has no data
                  # at the exit
NEVER = 250       # a cross-back rule that armed but never re-triggered rebuys after 250 sessions


REENTRY = {   # name: (kind, param, fallback sessions or None)
    "sma50": ("cross", "sma50", None), "sma200": ("cross", "sma200", None),
    "ivix_lt20": ("cross", "ivix_lt20", None), "n20": ("n", 20, None), "n60": ("n", 60, None),
    "dip5_fb120": ("dip", 0.05, 120), "dip10_fb120": ("dip", 0.10, 120), "dip10_nofb": ("dip", 0.10, None),
    "signal_off": ("cond", "signal_off", None),
}


def backtest(dates, O, H, L, C, fire_idx, cond, rule, exec_mode="open", tax_mode="short", start=0,
             slip=SLIP, cash_rate=CASH_RATE, cost_ratio=1.0, q0=None, detail=False, dip_on="low", cess=None, surcharge=None):
    """Hold Q0 units of the index proxy from `start`; on a signal fire at close t sell everything at t+1's
    open (or close), rebuy with all cash under `rule`; a new exit needs a fresh fire after the rebuy.
    Starting lot: cost = start close x cost_ratio; acquired 3 years before start ('actual' mode: LTCG at first
    exit; 'short' mode taxes every gain as STCG regardless). Fractional units (a portfolio proxy).
    dip_on: 'low' = buy limit filled on the index intraday low (default), 'close' = a close at or below the level,
    bought at the next session (basket-realistic sensitivity, L18). cess / surcharge: None = module settings
    (TAX_ADDONS, TAX_SURCHARGE); explicit values for the sensitivity cases (L21).
    A run that ends in cash is valued as if rebought at the last close, and that open trip counts in the owner's
    cash, the time out and the dividends forgone (L17). Returns the quantity comparison and a per-trip ledger."""
    n = len(C)
    P = O if exec_mode == "open" else C
    P = np.where(np.isfinite(P) & (P > 0), P, C)
    q0 = q0 if q0 is not None else PORTFOLIO_INR / C[start]
    acq0 = dates[start] - np.timedelta64(3 * 365, "D")
    lots = [[q0, q0 * C[start] * cost_ratio, acq0]]
    book = TaxBook(tax_mode, cess, surcharge)
    # owner's literal trade (L26): sell the SAME q0 units at every exit, rebuy q0, keep the difference in cash.
    # Own tax book and cost basis, so set-off, carry-forward, refunds and the fixed DP charge are exact (scaling
    # the compounding trip by q0/units_sold was off by up to ~3% of the starting value and could flip sign near 0).
    lit_book, lit_lots, net_l = TaxBook(tax_mode, cess, surcharge), [[q0, q0 * C[start] * cost_ratio, acq0]], 0.0
    gf_i = np.searchsorted(dates, np.datetime64(GF_DATE), side="right") - 1
    fmv = C[gf_i] if gf_i >= 0 else np.nan
    if gf_i >= 0 and np.isfinite(H[gf_i]) and fmv <= H[gf_i] <= 1.05 * fmv:
        fmv = float(H[gf_i])        # s.55(2)(ac): FMV = highest price quoted on 31 Jan 2018 (index high, sane-print check; L15/L16)

    def lot_gains(lots_, units_, px_, ded_, day):
        """Per-lot (gain, 'S'|'L'). Long-term = held MORE than 12 months (calendar months: a leap-year 366-day hold of
        exactly 12 months is short-term). Grandfathering (s.55(2)(ac)): cost = max(cost, min(FMV, full value of the
        consideration)) (L15/L16)."""
        out = []
        for u, cost, acq in lots_:
            sale = u * px_ - ded_ * u / units_
            lt = pd.Timestamp(day) > pd.Timestamp(acq) + pd.DateOffset(months=12)
            c_ = cost
            if tax_mode == "actual" and lt and acq < np.datetime64("2018-02-01") and str(day) >= "2018-04-01" and np.isfinite(fmv):
                c_ = max(cost, min(u * fmv, u * px_))
            out.append((sale - c_, "L" if lt else "S"))
        return out

    def accrue(c, days):            # interest on cash while out, taxed at slab when credited (L17/L20)
        return c + c * ((1 + cash_rate) ** (max(0, days) / 365.0) - 1) * (1 - CASH_TAX) if cash_rate else c

    cash, units = 0.0, q0
    trips, chg_tot = [], 0.0
    kind, par, fb = REENTRY[rule]
    fire_idx = np.asarray(fire_idx)
    fire_idx = fire_idx[fire_idx >= start]
    t = start
    while True:
        k = np.searchsorted(fire_idx, t)
        if k >= len(fire_idx) or fire_idx[k] + 1 >= n:
            break
        f = int(fire_idx[k])
        ex = f + 1
        px = P[ex] * (1 - slip)
        V = units * px
        ch, ded = charges(V, "sell")
        gains = lot_gains(lots, units, px, ded, dates[ex])
        tax = book.realize(dates[ex], gains)
        cash += V - ch - tax
        chl, dedl = charges(q0 * px, "sell")
        net_l = q0 * px - chl - lit_book.realize(dates[ex], lot_gains(lit_lots, q0, px, dedl, dates[ex]))
        chg_tot += ch
        trip = {"signal_date": str(dates[f]), "exit_date": str(dates[ex]), "exit_px": float(P[ex]), "units_sold": units,
                "gain": float(sum(g for g, _ in gains)), "tax": float(tax), "charges_sell": float(ch),
                "cash_after_sale": float(cash)}
        units, lots = 0.0, []
        # find rebuy session r (execution index) and price; why = the rule or the fallback that fired (L18)
        r, rpx, why, limit_fill = None, None, rule, False
        if kind == "n":
            r = ex + par
            if r < n:
                rpx = P[r]
        elif kind == "dip":
            level = P[ex] * (1 - par)
            lim = n if fb is None else min(n, ex + 1 + fb)
            if dip_on == "close":
                # basket-realistic sensitivity (L18): a close at or below the level, buy at the next session's P
                hit = np.flatnonzero(C[ex + 1:lim] <= level)
                if len(hit) and ex + 2 + int(hit[0]) < n:
                    r = ex + 2 + int(hit[0])
                    rpx = P[r]
            else:
                # buy limit on the index: fills when the intraday low touches the level, at the open if it gapped
                # below. An open equal to the close is a replaced vendor open or a flat O=H=L=C bar: the intraday
                # path is unknown, so take the limit price (a buy limit never fills above it), not a close below it
                # (L18/L19)
                hit = np.flatnonzero(L[ex + 1:lim] <= level)
                if len(hit):
                    r = ex + 1 + int(hit[0])
                    o = O[r] if np.isfinite(O[r]) and O[r] > 0 and O[r] != C[r] else level
                    rpx, limit_fill = min(o, level), True
            if r is None and fb is not None and ex + 1 + fb < n:
                why = "dip_fallback"
                r = ex + 1 + fb
                rpx = P[r]
        elif kind == "cross":
            # "back above the average" / "VIX back below 20": the condition must first be false (price below the
            # average / VIX >= 20) at a close on or after the exit day, then true again -> buy at the next session.
            # A session without data neither arms nor triggers (L19).
            seg = np.asarray(cond[ex:], float)
            if not np.isfinite(seg[0]):
                j, why = ex + ARM, "no_data_fallback"
            else:
                off = np.flatnonzero(seg < 0.5)
                if not len(off) or off[0] > ARM:
                    j, why = ex + ARM, "never_false_fallback"
                else:
                    on2 = np.flatnonzero(seg[off[0]:] > 0.5)
                    ok2 = bool(len(on2)) and on2[0] <= NEVER
                    j = ex + off[0] + (int(on2[0]) if ok2 else NEVER)
                    why = rule if ok2 else "never_true_fallback"
            if j + 1 < n:
                r = j + 1
                rpx = P[r]
        else:                                           # signal_off: the signal not on for DEBOUNCE closes in a row
            # (L18: with a one-close test about half the rebuys saw the signal back on within 5 sessions; that is
            # not a fresh fire under the debounce, so the backtest then held through the rest of the warning)
            cv = np.asarray(cond[ex:], float)
            offc = ((cv > 0.5) | ~np.isfinite(cv)).astype(int)          # no data counts as off, as in fires()
            ok = np.flatnonzero(np.convolve(offc, np.ones(DEBOUNCE, int))[:len(offc)] >= DEBOUNCE)
            if len(ok) and ex + int(ok[0]) + 1 < n:
                r = ex + int(ok[0]) + 1
                rpx = P[r]
                if not np.isfinite(cv[max(0, int(ok[0]) - DEBOUNCE + 1):int(ok[0]) + 1]).all():
                    why = "signal_off_no_data"   # the signal went undefined (series stale or ended), not a real 'off' (L29)
        if r is None or r >= n:
            trip.update({"rebuy_date": None, "rebuy_px": None, "units_bought": None, "rebuy_reason": None,
                         "fires_while_out": int((fire_idx > ex).sum())})
            trips.append(trip)
            t = n
            break
        days = (dates[r] - dates[ex]).astype(int)
        cash = accrue(cash, days)
        bpx = rpx * (1 + slip)
        Vb = cash / (1 + BUY_RATE)
        chb, dedb = charges(Vb, "buy")
        units = Vb / bpx
        lots = [[units, Vb + dedb, dates[r]]]
        chg_tot += chb
        cash -= Vb + chb
        net_l = accrue(net_l, days)
        chbl, dedbl = charges(q0 * bpx, "buy")
        lit_trip = net_l - q0 * bpx - chbl
        lit_lots = [[q0, q0 * bpx + dedbl, dates[r]]]
        # Fall avoided / missed rebound: from the lowest CLOSE the trade stood aside from (an intraday low cannot be
        # bought by a basket; L20). Window (L19): the exit day's close only after an open exit; the rebuy day's close
        # only for a close rebuy; floored at the rebuy price. The intraday-low version is kept as *_low_pct, where the
        # rebuy day's low also counts for an intraday limit fill.
        a_ = ex + (exec_mode == "close")
        bc, bl = r + (exec_mode == "close" and not limit_fill), r + (exec_mode == "close" or limit_fill)   # an intraday limit fill comes before that day's close (L29)
        with np.errstate(invalid="ignore"):
            lo_c = float(min(np.nanmin(C[a_:bc]), rpx)) if bc > a_ and np.isfinite(C[a_:bc]).any() else float(rpx)
            lo_l = float(min(np.nanmin(L[a_:bl]), rpx)) if bl > a_ and np.isfinite(L[a_:bl]).any() else float(rpx)
        trip.update({"rebuy_date": str(dates[r]), "rebuy_px": float(rpx), "units_bought": float(units),
                     "unit_change": float(units - trip["units_sold"]), "sessions_out": int(r - ex), "rebuy_reason": why,
                     # fresh fires while out are not acted on; if the signal is still on at the rebuy, the next exit
                     # waits for a new fire (L18: ~40% of cross-back / n20 rebuys on synthetic data)
                     "fires_while_out": int(((fire_idx > ex) & (fire_idx < r)).sum()),
                     # owner's framing: rebuy the same quantity q0, keep the difference in cash (Rs; negative = had
                     # to add cash): net sale proceeds of q0 units after charges and the literal book's tax, minus q0
                     # units' all-in rebuy cost (L26)
                     "cash_saved_if_same_qty_inr": float(lit_trip),
                     "fall_avoided_pct": float(1 - lo_c / P[ex]), "rebound_missed_pct": float(rpx / lo_c - 1),
                     "fall_avoided_low_pct": float(1 - lo_l / P[ex]), "rebound_missed_low_pct": float(rpx / lo_l - 1),
                     # missed-rebound cost: extra units a rebuy at the lowest close would have bought, valued at the rebuy price
                     "rebound_missed_inr": float((Vb / (lo_c * (1 + slip)) - units) * bpx),
                     "rebuy_vs_exit_pct": float(rpx / P[ex] - 1)})
        trips.append(trip)
        t = r
    end = n - 1
    out_at_end = units == 0
    if out_at_end and trips:
        tr = trips[-1]                                  # the open trip: no rebuy before the data end (L17)
        ex_o = int(np.searchsorted(dates, np.datetime64(tr["exit_date"])))
        cash = accrue(cash, int((dates[end] - dates[ex_o]).astype(int)))     # interest also after the last exit (L20)
        units_eq = (cash / (1 + BUY_RATE)) / (C[end] * (1 + slip))
        # marked as if rebought at the last close, so the owner's cash, time out and dividends agree with units_eq
        tr.update({"open_at_end": True, "unit_change_if_rebought_at_end": float(units_eq - tr["units_sold"]),
                   "sessions_out": int(end - ex_o),
                   "cash_saved_if_same_qty_inr": float(accrue(net_l, int((dates[end] - dates[ex_o]).astype(int)))
                                                       - q0 * C[end] * (1 + slip) * (1 + BUY_RATE))})
    elif out_at_end:
        units_eq = (cash / (1 + BUY_RATE)) / (C[end] * (1 + slip))
    else:
        units_eq = units
    # Like-for-like after-tax view (L16): both legs sold at the last close (charges, then tax with the strategy's own
    # FY items and carried-forward losses), so holding pays its deferred tax too. Pre-tax mode = net of charges only.
    pe = C[end] * (1 - slip)

    def liquidate(bk, lots_, u_):
        if u_ <= 0:
            return 0.0
        ch_, ded_ = charges(u_ * pe, "sell")
        return u_ * pe - ch_ - bk.realize(dates[end], lot_gains(lots_, u_, pe, ded_, dates[end]))
    liq_s = cash + liquidate(copy.deepcopy(book), lots, units)
    liq_h = liquidate(TaxBook(tax_mode, cess, surcharge), [[q0, q0 * C[start] * cost_ratio, acq0]], q0)
    nxt = [trips[i + 1]["exit_date"] if i + 1 < len(trips) else None for i in range(len(trips))]
    for i, tr in enumerate(trips):
        if tr.get("rebuy_date"):
            r = int(np.searchsorted(dates, np.datetime64(tr["rebuy_date"])))
            e = int(np.searchsorted(dates, np.datetime64(nxt[i]))) if nxt[i] else n
            tr["value_extra_units_next_peak"] = float(tr["unit_change"] * np.nanmax(C[r:max(e, r + 1)]))
            tr["value_extra_units_end"] = float(tr["unit_change"] * C[end])
    done = [tr for tr in trips if tr.get("rebuy_date")]
    res = {"start": str(dates[start]), "end": str(dates[end]), "units_hold": q0, "units_end": units_eq,
           "qty_gain_pct": 100 * (units_eq / q0 - 1), "extra_units": units_eq - q0,
           "value_extra_units_end_inr": (units_eq - q0) * C[end], "out_at_end": bool(out_at_end),
           "open_trip_marked_at_end": bool(out_at_end and trips),
           "trips": len(trips), "trips_completed": len(done),
           "trips_fewer_units": sum(1 for tr in done if tr["unit_change"] < 0),
           "trips_with_fire_while_out": sum(1 for tr in done if tr["fires_while_out"] > 0),
           "rebuy_reasons": {w: sum(1 for tr in done if tr["rebuy_reason"] == w) for w in sorted({tr["rebuy_reason"] for tr in done})},
           "units_bought_back_total": float(sum(tr["units_bought"] for tr in done)),
           "cash_saved_if_same_qty_inr_total": float(sum(tr["cash_saved_if_same_qty_inr"] for tr in trips if "cash_saved_if_same_qty_inr" in tr)),
           "value_extra_units_next_peak_inr": float(sum(tr.get("value_extra_units_next_peak", 0.0) for tr in done)),
           "tax_paid_inr": book.total, "charges_inr": chg_tot,
           "qty_gain_after_exit_tax_pct": 100 * (liq_s / liq_h - 1) if liq_h > 0 else None,
           "liquidation_value_inr": liq_s, "liquidation_value_hold_inr": liq_h,
           "time_out_pct": 100 * sum(tr.get("sessions_out", 0) for tr in trips) / max(1, end - start),
           "median_rebound_missed_pct": float(np.median([100 * tr["rebound_missed_pct"] for tr in done])) if done else None,
           "median_fall_avoided_pct": float(np.median([100 * tr["fall_avoided_pct"] for tr in done])) if done else None,
           "rebound_missed_inr_total": float(sum(tr["rebound_missed_inr"] for tr in done)),
           "trips_rebought_above_exit": sum(1 for tr in done if tr["rebuy_vs_exit_pct"] > 0)}
    if detail:
        res["ledger"] = trips
    return res


# ───────────────────────────── Q6: events, historian cross-check ─────────────────────────────
def load_events(path):
    """events.csv from the historian: date + event|name, category, india_specific, source_url|source. Rows
    with unparseable dates are skipped (counted)."""
    if not path or not os.path.exists(path):
        return [], {"path": path, "rows": 0, "note": "events file not found: event study skipped"}
    d = pd.read_csv(path, dtype=str).fillna("")
    out, bad = [], 0
    for _, r in d.iterrows():
        try:
            day = np.datetime64(pd.to_datetime(r["date"]).date(), "D")
        except Exception:
            bad += 1
            continue
        out.append({"d": day, "date": str(day), "name": r.get("name") or r.get("event", ""),
                    "category": r.get("category", ""), "india_specific": r.get("india_specific", ""),
                    "reported_move": r.get("reported_index_move", ""),
                    "source": r.get("source") or r.get("source_url", "")})
    return out, {"path": path, "rows": len(out), "unparsed": bad}


def event_study(events, dates, C, eps, specs, rows, count, dd):
    n = len(C)
    out = []
    for e in events:
        b = int(np.searchsorted(dates, e["d"], side="left")) - 1      # last close strictly before the event date
        r = {"date": e["date"], "name": e["name"], "category": e["category"], "india_specific": e["india_specific"]}
        if b < 0 or b >= n - 1:
            r["note"] = "before price data" if b < 0 else "after price data"
            out.append(r)
            continue
        r["base_session"] = str(dates[b])
        r["first_session"] = str(dates[b + 1])                        # weekend/after-hours -> next India session
        for k in (1, 5, 20, 60):
            r[f"ret_{k}"] = float(C[b + k] / C[b] - 1) if b + k < n else None
        w = C[b + 1:min(n, b + 61)]
        r["min_60"] = float(w.min() / C[b] - 1) if len(w) else None
        r["fall10_within_60"] = (bool(r["min_60"] <= -FALL) if (b + 60 < n or (r["min_60"] is not None and r["min_60"] <= -FALL)) else None)
        r["episode_breach_within_60"] = any(b < ep["breach"] <= b + 60 for ep in eps)
        r["in_episode_already"] = any(ep["peak"] <= b < (ep["end"] if ep["end"] is not None else n) and ep["breach"] <= b for ep in eps)
        r["dd52w_at_event"] = float(dd[b]) if np.isfinite(dd[b]) else None
        r["warning_count_before"] = float(count[b])
        r["indicators_on_before"] = [s["name"] for i, s in enumerate(specs) if rows[i, b] == 1]
        out.append(r)
    return out


def event_summary(rows_ev, specs):
    have = [r for r in rows_ev if "ret_1" in r]
    def grp(sel):
        f = [r for r in sel if r.get("fall10_within_60") is not None]
        med = lambda k: float(np.median([r[k] for r in sel if r.get(k) is not None])) if any(r.get(k) is not None for r in sel) else None
        return {"n": len(sel), "n_known": len(f), "fall10_within_60": sum(r["fall10_within_60"] for r in f),
                "share_fall10": (sum(r["fall10_within_60"] for r in f) / len(f)) if f else None,
                "median_ret_1": med("ret_1"), "median_ret_5": med("ret_5"), "median_ret_20": med("ret_20"),
                "median_ret_60": med("ret_60"), "mean_warning_count": med("warning_count_before"),
                "n_known_not_already_in_fall": sum(1 for r in f if not r.get("in_episode_already")),
                "fall10_within_60_not_already_in_fall": sum(r["fall10_within_60"] for r in f if not r.get("in_episode_already"))}
    out = {"all": grp(have), "by_category": {}, "by_india_specific": {}}
    for c in sorted({r["category"] for r in have}):
        out["by_category"][c] = grp([r for r in have if r["category"] == c])
    for c in sorted({r["india_specific"] for r in have}):
        out["by_india_specific"][c] = grp([r for r in have if r["india_specific"] == c])
    fall = [r for r in have if r.get("fall10_within_60")]
    nof = [r for r in have if r.get("fall10_within_60") is False]
    diffs = []
    for s in specs:
        a = np.mean([s["name"] in r["indicators_on_before"] for r in fall]) if fall else np.nan
        b = np.mean([s["name"] in r["indicators_on_before"] for r in nof]) if nof else np.nan
        diffs.append((s["name"], a, b))
    diffs = [z for z in diffs if np.isfinite(z[1]) and np.isfinite(z[2])]
    diffs.sort(key=lambda z: -(z[1] - z[2]))
    out["indicators_more_often_on_before_falls"] = [{"name": a, "on_before_fall_events": b, "on_before_other_events": c} for a, b, c in diffs[:15]]
    out["events_followed_by_fall10"] = [{"date": r["date"], "name": r["name"], "min_60": r["min_60"]} for r in fall]
    return out


def parse_hdate(s, end=False):
    import re
    s = str(s)
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return np.datetime64(m.group(0), "D")
    m = re.search(r"(\d{4})-(\d{2})", s)
    if m:
        d = pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)
        return np.datetime64((d + pd.offsets.MonthEnd(0)).date() if end else d.date(), "D")
    m = re.search(r"(\d{4})", s)
    if m:
        return np.datetime64(f"{m.group(1)}-12-31" if end else f"{m.group(1)}-01-01", "D")
    return None


def historian_match(path, base_eps, first_date):
    """Match code episodes ({(base, conv): [(id, peak_date, trough_date)]}) to the historian's falls_history.csv
    rows by date overlap (+-20 days slack on the historian's approximate dates)."""
    if not path or not os.path.exists(path):
        return None
    h = pd.read_csv(path, dtype=str).fillna("")
    H = []
    for _, r in h.iterrows():
        p, t = parse_hdate(r["peak_date"]), parse_hdate(r["trough_date"], end=True)
        H.append({"id": r["id"], "index": r.get("index", ""), "p": p, "t": t, "fall": r.get("reported_fall_pct", ""),
                  "cause": r.get("cause_context", "")})
    slack = np.timedelta64(20, "D")
    table = {}
    for key, eps in base_eps.items():
        code_rows, hit_h = [], set()
        for cid, pd_, td_ in eps:
            pd_, td_ = np.datetime64(pd_), np.datetime64(td_)
            m = [x["id"] for x in H if x["p"] is not None and x["t"] is not None and pd_ <= x["t"] + slack and td_ >= x["p"] - slack]
            hit_h |= set(m)
            code_rows.append({"code_id": cid, "peak": str(pd_), "trough": str(td_), "historian_ids": m,
                              "historian_cause": " | ".join(x["cause"] for x in H if x["id"] in m)})
        unmatched_h = [{"id": x["id"], "index": x["index"], "peak": str(x["p"]), "trough": str(x["t"]), "reported_fall": x["fall"],
                        "reason": ("before price data" if x["t"] is not None and x["t"] < first_date[key[0]] else "no code episode overlaps")}
                       for x in H if x["id"] not in hit_h]
        table[f"{key[0]}_{key[1]}"] = {"code": code_rows, "code_unmatched": [r["code_id"] for r in code_rows if not r["historian_ids"]],
                                       "historian_unmatched": unmatched_h}
    return table


# ───────────────────────────── per-base analysis ─────────────────────────────
def drop_live_bar(df, key):
    """Before a frame goes into the raw cache (L24): a Yahoo bar dated today can be a live intraday bar. India/Asia
    ('same') bars: drop_partial_today. US/FX/futures ('after') bars dated today (New York date) before 18:00 New
    York: dropped. The analysis never uses those bars, but a later run whose download fails reads the cache and would
    take the intraday value as that day's close."""
    if df is None or not len(df) or SERIES.get(key, ("",))[0] != "yahoo":
        return df
    if SERIES[key][2] == "same":
        return drop_partial_today(df, key)
    now = (FETCHED_AT.get(key) or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone(dt.timedelta(hours=-4)))
    return df.iloc[:-1] if df.index[-1].date() >= now.date() and now.hour < 18 else df


def drop_partial_today(df, key=None):
    """Yahoo shows a live bar during India hours: drop a bar dated today (IST) before 16:00 IST, judged at the time the
    download started (a bar fetched at 15:20 is live even if this check runs after 16:00: L32)."""
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = (FETCHED_AT.get(key) or dt.datetime.now(ist)).astimezone(ist)
    if df is not None and len(df) and df.index[-1].date() == now.date() and now.hour < 16:
        return df.iloc[:-1]
    return df


def bad_print_days(df, other, big=0.05, ratio=0.4, max_n=20):
    """Days where this base index moved >= 5% close-to-close while the other base index (same session, same
    information) moved < 40% as much: a bad print, not a market move. Removed one at a time (the day after a bad
    print would otherwise look like one too). Only where both indices have data (Nifty from 2007). (L09)"""
    if other is None or "close" not in other or not len(other):
        return []
    s, o, bad = df["close"].copy(), other["close"], []
    for _ in range(max_n):
        a = s.pct_change(fill_method=None)
        b = o.reindex(s.index).pct_change(fill_method=None)
        an, bn = a.shift(-1), b.shift(-1)
        # L39: a 2.5-5% bad close undone next day was never caught (a -3.5% print made a fake -10% fall), and one of
        # 4.8-5% was not caught while its >= 5% REVERSAL (a real day) was dropped, then the real days after it. The bad
        # day is the one this index alone undoes next day; a >= 5% day is kept when the other index makes the same move
        # a day late (the other has a stale copy: Nifty's real 4 Jun 2024 was dropped against a stale Sensex close)
        rev = an.notna() & bn.notna() & (an * a < 0) & (an.abs() >= 0.6 * a.abs()) & (bn.abs() < ratio * a.abs())
        late = an.notna() & bn.notna() & ~rev & (((1 + a) * (1 + an) - (1 + b) * (1 + bn)).abs() < 0.25 * a.abs())
        m = b.notna() & (b.abs() < ratio * a.abs()) & (((a.abs() >= 0.025) & rev) | ((a.abs() >= big) & ~late))
        if not m.any():
            break
        d = m.idxmax()
        bad.append(d)
        s = s.drop(d)
    return bad


def base_arrays(frames, key):
    df = drop_partial_today(frames[key], key)
    df = df[np.isfinite(df["close"]) & (df["close"] > 0)]
    if "open" in df:
        # vendor fill judged on the RAW previous close, before bad closes are dropped: an open copied from a close that is
        # dropped below (spike / cross-index bad print) is that bad print again, used as the next exit or rebuy fill (L37)
        df = df.assign(_vf=df["open"].to_numpy(float) == np.r_[np.nan, df["close"].to_numpy(float)[:-1]])
    other = frames.get({"BSESN": "NSEI", "NSEI": "BSESN"}.get(key))
    bad_days = bad_print_days(df, other)
    BAD_PRINTS[key] = [str(d.date()) for d in bad_days]
    if bad_days:
        df = df.drop(bad_days)
    c = df["close"].to_numpy(float)
    spike = np.zeros(len(c), bool)
    if len(c) > 2:   # isolated bad print in one series (also Sensex before 2007): >10% move undone to within 3% next day (L08)
        spike[1:-1] = (np.abs(c[1:-1] / c[:-2] - 1) > 0.10) & (np.abs(c[2:] / c[:-2] - 1) < 0.03)
    dq = {"bad_prints_dropped": [str(d.date()) for d in df.index[spike]]}
    df = df[~spike]
    if key in BASES.values():
        dq["cross_index_check"] = other is not None and len(other) > 0     # off when the other base index is missing (L28)
    # Sensex before Nifty starts (1997-2007) has no cross-index check: say from when it applies. Where no cross-index check
    # covers a day (that, the other base missing, other indices) a >= 5% close move back within 2% of the prior close
    # within 1-3 sessions is listed: a 5-10% one-day print or a 2-3 day bad block makes or removes a -10% breach there,
    # and the spike filter above needs > 10% undone the next day (L37)
    dq["cross_index_check_from"] = str(other.index[0].date()) if key in BASES.values() and other is not None and len(other) else None
    c2 = df["close"].to_numpy(float)
    unc = np.asarray(df.index < pd.Timestamp(dq["cross_index_check_from"])) if dq["cross_index_check_from"] else np.ones(len(c2), bool)
    rev = np.zeros(len(c2), bool)
    if len(c2) > 3:
        r_, cp_ = np.r_[0.0, c2[1:] / c2[:-1] - 1], np.r_[c2[:1], c2[:-1]]
        for k_ in (1, 2, 3):
            rev |= (np.abs(r_) >= 0.05) & np.r_[np.abs(c2[k_:] / cp_[:len(c2) - k_] - 1) < 0.02, np.zeros(k_, bool)]
    dq["suspect_reversals_unchecked"] = [str(d.date()) for d in df.index[rev & unc]]
    g = np.diff(df.index.values).astype("timedelta64[D]").astype(int) if len(df) > 1 else np.array([], int)
    dq["gaps_gt_7d"] = [f"{df.index[i].date()}..{df.index[i + 1].date()}" for i in np.flatnonzero(g > 7)]   # holes (L28)
    if {"open", "high", "low"} <= set(df.columns):
        o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        flat = (o == c) & (h == c) & (l == c)
        dq["flat_ohlc_sessions"] = int(flat.sum())
        dq["flat_ohlc_last"] = str(df.index[flat][-1].date()) if flat.any() else None
        dq["open_eq_prev_close_sessions"] = int((np.abs(o[1:] / c[:-1] - 1) < 1e-7).sum()) if len(c) > 1 else 0
    DQ[key] = dq
    dates = df.index.values.astype("datetime64[D]")
    C = df["close"].to_numpy(float).copy()
    O = df["open"].to_numpy(float).copy() if "open" in df else C.copy()
    H = df["high"].to_numpy(float).copy() if "high" in df else C.copy()
    L = df["low"].to_numpy(float).copy() if "low" in df else C.copy()
    bad = ~(np.isfinite(O) & (O > 0)) | np.r_[False, O[1:] == C[:-1]]   # missing, or open = previous close (vendor fill; L01)
    vf = df["_vf"].to_numpy(bool) if "_vf" in df else np.zeros(len(C), bool)
    copied = vf & ~bad          # open = a previous close that was dropped as a bad print (L37)
    bad |= vf
    # an open > 12% below / 13.6% above BOTH the previous close and the same day's close never traded: a 10% index move
    # halts the whole market (since 2001), and no Sensex/Nifty day opened that far from both (13 Mar 2020 Sensex opened
    # ~8.5% below the previous close and closed above it: kept). Exits and n-day rebuys fill at the open, dip limits at
    # min(open, level), and the bad-low test below measures from min(open, close): one bad open 15% off flipped every dip
    # rule unflagged with the earlier 20%/25% bounds (L35, L37). Opens 7-12% beyond both are kept and listed.
    with np.errstate(invalid="ignore"):
        Cp = np.r_[C[:1], C[:-1]]
        lo_, hi_ = np.minimum(C, Cp), np.maximum(C, Cp)
        badopen = ~bad & ((O < 0.88 * lo_) | (O > hi_ / 0.88))
        oddopen = ~bad & ~badopen & ((O < 0.93 * lo_) | (O > hi_ / 0.93))
    DQ[key]["bad_opens_replaced"] = [str(d) for d in dates[badopen | copied]]
    DQ[key]["suspect_opens_kept"] = [str(d) for d in dates[oddopen]]
    bad |= badopen
    O[bad] = C[bad]
    H = np.where(np.isfinite(H) & (H > 0), np.maximum(H, np.maximum(O, C)), np.maximum(O, C))
    L = np.where(np.isfinite(L) & (L > 0), np.minimum(L, np.minimum(O, C)), np.minimum(O, C))
    # an intraday low > 20% below both open and close is a vendor bad tick (5 Oct 2012 flash crash: 14.9%, kept);
    # dip-rebuy limit orders fill on L, so it would buy at a price that never traded (L32)
    # on a day whose open was replaced as a bad print, a low 7%+ below the repaired open/close is that same bad tick
    # (vendors often print the bad open as the low too): replaced, or a dip limit still fills on it (L37)
    badlow = (L < 0.80 * np.minimum(O, C)) | ((badopen | copied) & (L < 0.93 * np.minimum(O, C)))
    DQ[key]["bad_lows_replaced"] = [str(d) for d in dates[badlow]]
    # 10-20% below min(open, close): kept (5 Oct 2012 Nifty flash crash, 14.9%) but named, since a dip limit fills on it
    # and one such tick flips a dip rule's result; the next deepest real Sensex/Nifty low is ~9% (22 Jan 2008) (L37)
    DQ[key]["deep_lows_kept"] = [str(d) for d in dates[~badlow & (L < 0.90 * np.minimum(O, C))]]
    L = np.where(badlow, np.minimum(O, C), L)
    # L39: a 3-12% bad open or a 3-10% bad low passes every one-series test above (real gap opens and deep lows look the
    # same) and still moves exit, rebuy and dip fills. Where the other base index has the day, an open gap or a low (vs
    # the previous close) > 3 points away from the other's is listed for checking by hand (13 Mar 2020-type opens and
    # 5 Oct 2012 Nifty flash-crash low are real and listed; 22 Jan 2008 lows differ 1.7 points)
    off = np.zeros(len(C), bool)
    if other is not None and len(other) and {"open", "low"} <= set(other.columns):
        ocp = other["close"].shift(1)
        og = (other["open"].where((other["open"] > 0) & (other["open"] != ocp)) / ocp - 1).reindex(df.index).to_numpy(float)
        ol = (other["low"].where(other["low"] > 0) / ocp - 1).reindex(df.index).to_numpy(float)
        Cp_ = np.r_[np.nan, C[:-1]]
        with np.errstate(invalid="ignore"):
            off = (~bad & (np.abs(O / Cp_ - 1 - og) > 0.03)) | (~badlow & (L / Cp_ - 1 < ol - 0.03))
    DQ[key]["opens_lows_off_other_base"] = [str(d) for d in dates[off]]
    return dates, O, H, L, C, int(bad.sum())


def despike(df, key):
    """Non-base Yahoo price series: drop a one-day move of >= 40% that is undone to within 5% the next day (a bad print;
    genuine VIX spikes such as 5 Feb 2018 and 5 Aug 2024 do not revert that fully). Rates (^TNX/^IRX) and WTI excluded. (L28)"""
    if df is None or key in BASES.values() or SERIES.get(key, ("",))[0] != "yahoo" or key in ("TNX", "IRX", "WTI") \
            or "close" not in df or len(df) < 3:
        return df
    c = df["close"].to_numpy(float)
    bad = np.zeros(len(c), bool)
    with np.errstate(all="ignore"):
        r1, r2 = c[1:-1] / c[:-2], c[2:] / c[:-2]
        bad[1:-1] = ((r1 >= 1.4) | (r1 <= 1 / 1.4)) & (np.abs(r2 - 1) < 0.05) & (c[:-2] > 0)
        # L39: equity indices feed 52-week highs (drawdown, non-confirmation): one bad up-print 10-39% undone next day
        # turned hangseng_dd_ge10 on for every later session and added a family vote to today's count, unnamed. Up >= 10%
        # (down >= 15%) undone to within 3% next day is dropped; Indian indices use the base rule (> 10%), as on their
        # trade path. Real days kept: Hang Seng 27/28 Oct 2008 (-12.7%, +14.4%), 28/29 Oct 1997, Nikkei 5/6 Aug 2024,
        # Nasdaq 3 Jan 2001, S&P 13 Oct 2008. 5-10% moves undone to within 1.5% are listed, not dropped
        if key in EQ_SPIKE:
            up, dn = EQ_SPIKE[key]
            bad[1:-1] |= ((r1 >= 1 + up) | (r1 <= 1 - dn)) & (np.abs(r2 - 1) < 0.03) & (c[:-2] > 0)
            kept = ~bad[1:-1] & (np.abs(r1 - 1) >= 0.05) & (np.abs(r2 - 1) < 0.015) & (c[:-2] > 0)
            if kept.any():
                SERIES_SUSPECT[key] = [str(d.date()) for d in df.index[1:-1][kept]]
    if bad.any():
        SERIES_SPIKES[key] = [str(d.date()) for d in df.index[bad]]
        return df[~bad]
    return df


def make_ctx(frames, key, breadth):
    dates, O, H, L, C, nbad = base_arrays(frames, key)
    S = {k: align(despike(frames.get(k), k), dates, k) for k in SERIES}
    B = {}
    for c in ("pct50", "pct200", "newlow", "newhigh", "netadv"):
        if breadth is not None:
            s = breadth[c].dropna()
            m = pd.merge_asof(pd.DataFrame({"t": pd.DatetimeIndex(dates).astype("datetime64[ns]")}),
                              pd.DataFrame({"t": pd.DatetimeIndex(s.index).astype("datetime64[ns]"), "v": s.to_numpy(float)}),
                              on="t", direction="backward", tolerance=pd.Timedelta(days=0))
            B[c] = m["v"].to_numpy(float)
        else:
            B[c] = np.full(len(dates), np.nan)
    return Ctx(dates, C, O, H, L, S, B), nbad


def first_valid(x):
    f = np.flatnonzero(np.isfinite(x))
    return int(f[0]) if len(f) else None


def r4(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else (round(float(x), 4) if isinstance(x, (float, np.floating)) else x)


def analyse_base(base, frames, breadth, events, log_counts=True):
    ctx, nbad = make_ctx(frames, BASES[base], breadth)
    dates, C = ctx.dates, ctx.C
    specs, rows = build_indicators(ctx)
    fams, V, count, avail, wspecs, wrows = warning_rows(specs, rows)
    S_all = specs + wspecs
    R_all = np.vstack([rows, wrows])
    K = len(S_all)
    legs, full = detect_episodes(C, True), detect_episodes(C, False)
    tag_types(legs, dates, events)
    tag_types(full, dates, events)
    ev = Evaluator(C, dates, legs)
    r1 = np.r_[0.0, C[1:] / C[:-1] - 1]
    big = np.flatnonzero(np.abs(r1) > 0.15)
    rn = np.r_[r1[1:], 0.0]
    spk = np.flatnonzero((np.abs(r1) >= 0.07) & (np.sign(rn) == -np.sign(r1)) & (np.abs(rn) >= 0.7 * np.abs(r1)))
    res = {"base": base, "first_date": str(dates[0]), "last_date": str(dates[-1]), "sessions": len(C),
           "data_quality": {"days_abs_move_gt_15pct": [str(dates[i]) for i in big], **DQ.get(BASES[base], {}),
                            "bad_prints_dropped_other_index_flat": BAD_PRINTS.get(BASES[base], []),
                            "suspect_spike_reversals_kept": [str(dates[i]) for i in spk], "opens_replaced_by_close": nbad},
           "series_stale_at_last_session": sorted(k for k in SERIES if k in frames and not np.isfinite(ctx.S[k][-1])),
           "opens_replaced_by_close": nbad, "families": fams, "n_variants": len(specs), "n_warning_variants": len(wspecs)}
    res["episodes_legs"] = episode_rows(legs, dates, C, base, "legs", events)
    res["episodes_full"] = episode_rows(full, dates, C, base, "full", events)
    # Q4 per-indicator statistics
    stats = []
    for i, s in enumerate(S_all):
        st = ev.row(R_all[i], by_year=True)
        fv = first_valid(R_all[i])
        stats.append({"name": s["name"], "family": s["family"], "desc": s["desc"], "feat": s["feat"], "op": s["op"], "thr": s["thr"],
                      "first_defined": str(dates[fv]) if fv is not None else None, **st})
    res["indicators"] = stats
    # Q2 checkpoint states, Q3/Q3b coverage + chance null
    cps = checkpoint_states(legs, R_all)
    res["checkpoint_labels"] = [f"peak{o}" for o in CHECKPOINTS] + ["mark5"]
    res["checkpoint_states"] = {r["id"]: [[None if not np.isfinite(v) else int(v) for v in cps[e][k]] for k in range(K)]
                                for e, r in enumerate(res["episodes_legs"])}
    res["checkpoint_warning_count"] = {r["id"]: [float(count[t]) if 0 <= t < len(C) else None
                                                 for t in [legs[e]["peak"] + o for o in CHECKPOINTS] + [legs[e]["mark5"]]]
                                       for e, r in enumerate(res["episodes_legs"])}
    cov_pk, cov_m5 = coverage(R_all, legs, "peak"), coverage(R_all, legs, "mark5")
    null_mean, null_p, null_all = perm_null(R_all, legs)
    hn_mean, hn_p = highs_null(R_all, legs, C)
    # L14: a 'beats chance' result that holds with a 60-session window but not with 20 or 40 is window-picking; on
    # synthetic data only planted precursors beat chance at all three windows (noise above_sma200_ge15 passed at 60 only)
    # Each window's p is the larger of the shift p and the before-other-highs p, as for the 60-session window (L13).
    p_win = {w: np.fmax(perm_null(R_all, legs, win=w)[1], highs_null(R_all, legs, C, win=w)[1]) for w in (20, 40)}
    heat = np.where(np.isfinite(cov_pk), np.where(cov_pk == 1, 2, np.where(cov_m5 == 1, 1, 0)), np.nan)
    res["heatmap"] = {"legend": "2 = on in the 60 sessions before the peak; 1 = on only between the peak and the -5% mark; 0 = not on; null = no data",
                      "episodes": [r["id"] for r in res["episodes_legs"]], "indicators": [s["name"] for s in S_all],
                      "cells": [[None if not np.isfinite(v) else int(v) for v in row] for row in heat]}
    cover = []
    for i, s in enumerate(S_all):
        d = np.isfinite(cov_pk[:, i])
        d5 = np.isfinite(cov_m5[:, i])
        cp = float(np.nanmean(cov_pk[:, i])) if d.any() else None
        cc, pv, of = r4(null_mean[i]), r4(null_p[i]), stats[i]["on_frac"]
        hc, hp = r4(hn_mean[i]), r4(hn_p[i])
        ps = pv
        # chance_p = the larger (stricter) of the shift p and the before-ordinary-highs p (L13: on pure noise the shift
        # null alone passes 2-3x the nominal 5%, almost all of them variants that need the index near a high)
        pv = None if pv is None else (max(pv, hp) if hp is not None else pv)
        cc = None if cc is None else (max(cc, hc) if hc is not None else cc)
        cover.append({"name": s["name"], "family": s["family"], "episodes_defined": int(d.sum()),
                      "coverage_pre_peak": cp,
                      "coverage_pre_mark5": float(np.nanmean(cov_m5[:, i])) if d5.any() else None,
                      "chance_coverage": cc, "chance_p": pv, "chance_prob_100pct": r4(null_all[i]),
                      "chance_p_shift": ps, "chance_coverage_shift": r4(null_mean[i]), "chance_p_vs_highs": hp, "chance_coverage_vs_highs": hc,
                      # coverage lift vs ordinary days: coverage before falls / coverage of the same indicator at random
                      # dates (circular shift >= 1 year) -- 1.0 = no better than any 60-session window
                      "coverage_lift": r4(cp / max(cc, 0.5 / d.sum())) if cp is not None and cc is not None and d.any() else None,
                      "beats_chance": bool(pv is not None and pv <= 0.05 and of is not None and of <= COMBO_ONFRAC[1]),
                      "chance_p_win20": r4(p_win[20][i]), "chance_p_win40": r4(p_win[40][i]),
                      "beats_chance_all_windows": bool(pv is not None and pv <= 0.05 and of is not None and of <= COMBO_ONFRAC[1]
                                                       and p_win[20][i] <= 0.05 and p_win[40][i] <= 0.05),
                      "lift_N60_drop_one_fall_min": r4(stats[i]["lift_N60_drop_one_fall_min"]), "lift_N60_ex_2008_2020": r4(stats[i]["lift_N60_ex_2008_2020"]),
                      "lift_N60": r4(stats[i]["N60"]["lift"]), "on_frac": of})
    # Ranking (L05/L06/L09, integrator): variants with data in < 5 episodes last; then rare variants that beat the chance
    # test; then coverage lift vs ordinary days; then chance p and raw coverage. Raw coverage alone put variants that
    # are on most days on top (they reach 100% by themselves) and hid the planted precursor (rank 42).
    cover.sort(key=lambda z: (z["episodes_defined"] < 5, not z["beats_chance"], -(z["coverage_lift"] or 0),
                              z["chance_p"] if z["chance_p"] is not None else 9, -(z["coverage_pre_peak"] or 0)))
    res["coverage"] = cover
    every = {}
    # drawdown-from-high variants at <= 5% are on at/before the -5% mark by construction: not evidence
    mech = {s["name"] for s in S_all if s.get("feat") == "dd252" and s["thr"] <= 0.05}
    every["mechanical_before_mark5_excluded"] = sorted(mech)
    for j, lab in enumerate(res["checkpoint_labels"]):
        names = []
        for i, s in enumerate(S_all):
            if lab == "mark5" and s["name"] in mech:
                continue
            v = np.array([cps[e][i][j] for e in range(len(legs))])
            v = v[np.isfinite(v)]
            if len(v) >= 5 and (v == 1).all():
                names.append(s["name"])
        every[lab] = names
    every["window_pre_peak"] = [c["name"] for c in cover if c["coverage_pre_peak"] == 1 and c["episodes_defined"] >= 5]
    every["window_pre_mark5"] = [c["name"] for c in cover if c["coverage_pre_mark5"] == 1 and c["episodes_defined"] >= 5 and c["name"] not in mech]
    every["expected_by_chance_window_pre_peak"] = r4(float(np.nansum([c["chance_prob_100pct"] or 0 for c in cover if c["episodes_defined"] >= 5])))
    res["present_every_episode"] = every
    types = {}
    for ty in ("fast_shock", "slow_macro"):
        m = np.array([e["type"] == ty for e in legs])
        if m.sum() == 0:
            continue
        sub = cov_pk[m]
        # L23: chance level per type (the two nulls of the main table on this type's falls; the other type's peaks are not
        # used as 'ordinary highs'). With 4-6 falls of a type, variants on 13-35% of days reach 100% by luck and filled the
        # list beside a planted fast-only precursor; sorted like the main table.
        sub_eps = [e for e, mm in zip(legs, m) if mm]
        tn_mean, tn_p, _ = perm_null(R_all, sub_eps)
        th_mean, th_p = highs_null(R_all, sub_eps, C, excl=legs)
        mx = lambda a, b: (None if not np.isfinite(a) else float(a)) if not np.isfinite(b) else (float(b) if not np.isfinite(a) else float(max(a, b)))
        lst = []
        for i, s in enumerate(S_all):
            d = np.isfinite(sub[:, i])
            if d.sum() >= 2:
                cvt, cc, pp, of = float(np.nanmean(sub[:, i])), mx(tn_mean[i], th_mean[i]), mx(tn_p[i], th_p[i]), stats[i]["on_frac"]
                lst.append({"name": s["name"], "family": s["family"], "coverage_pre_peak": cvt,
                            "episodes_defined": int(d.sum()), "on_frac": of, "chance_coverage": r4(cc), "chance_p": r4(pp),
                            "coverage_lift": r4(cvt / max(cc, 0.5 / d.sum())) if cc is not None else None,
                            "beats_chance": bool(pp is not None and pp <= 0.05 and of is not None and of <= COMBO_ONFRAC[1])})
        lst.sort(key=lambda z: (not z["beats_chance"], -(z["coverage_lift"] or 0), -z["coverage_pre_peak"],
                                z["on_frac"] if z["on_frac"] is not None else 1))
        types[ty] = {"episodes": int(m.sum()), "ids": [r["id"] for r, mm in zip(res["episodes_legs"], m) if mm], "top": lst[:25],
                     "tested": len(lst), "beat_chance": int(sum(z["beats_chance"] for z in lst))}   # L38: luck count beside the tags
    res["types"] = types
    res["warning_count_now"] = {"date": str(dates[-1]), "count": float(count[-1]), "families_with_data": int(avail[-1]),
                                "days_at_or_above": (r4(float(np.mean(count[np.isfinite(count)] >= count[-1] - 1e-12)))
                                                     if np.isfinite(count[-1]) and np.isfinite(count).any() else None),
                                "votes": {f: (None if not np.isfinite(V[j, -1]) else int(V[j, -1])) for j, f in enumerate(fams)}}
    with np.errstate(invalid="ignore", divide="ignore"):
        wshare = np.where(avail > 0, count / np.maximum(avail, 1), np.nan)
    cpw = np.array([[wshare[t] if 0 <= t < len(C) else np.nan for t in [e["peak"] + o for o in CHECKPOINTS] + [e["mark5"]]]
                    for e in legs], float).reshape(len(legs), len(CHECKPOINTS) + 1)
    res["warning_share"] = {"note": "families on / families with data (one vote per family); compares falls with ordinary days",
                            "all_days_median": r4(float(np.nanmedian(wshare))) if np.isfinite(wshare).any() else None,
                            "checkpoint_median": {lab: (r4(float(np.nanmedian(cpw[:, j]))) if len(legs) and np.isfinite(cpw[:, j]).any() else None)
                                                  for j, lab in enumerate(res["checkpoint_labels"])},
                            "now": r4(float(wshare[-1])),
                            # L27: how ordinary the current reading is (share of past days at or above it)
                            "now_days_at_or_above": (r4(float(np.mean(wshare[np.isfinite(wshare)] >= wshare[-1] - 1e-12)))
                                                     if np.isfinite(wshare[-1]) and np.isfinite(wshare).any() else None)}
    # Q3 combos + Q7 walk-forward / leave-one-episode-out
    split = np.datetime64(SPLIT_DATE)
    n_is = int(np.searchsorted(dates, split, side="right"))
    split_idx = max(0, n_is - H_MAIN)
    pidx = pool(specs, rows)                    # full sample (label-free): descriptive combos + leave-one-out only
    pidx_wf = pool(specs, rows[:, :split_idx])  # walk-forward: pool from in-sample sessions only (L02/L03; embargo excluded too)
    cands = [("ONE", (i,)) for i in range(K)] + combo_list(pidx)
    blocks = []
    for e in legs:
        end = e["end"] if e["end"] is not None else min(len(C), e["trough"] + 60)
        blocks.append((max(0, e["peak"] - PRE_WIN - H_MAIN), min(len(C), end + 1)))
    loo = loo_folds(blocks)
    cs = candidate_stats(R_all, cands, ev, split_idx, [f[1] for f in loo])
    if list(pidx_wf) == list(pidx):
        cands_wf, cs_wf = cands, cs
    else:
        cands_wf = [("ONE", (i,)) for i in range(K)] + combo_list(pidx_wf)
        cs_wf = candidate_stats(R_all, cands_wf, ev, split_idx, [f[1] for f in loo])
    cname = lambda c: S_all[c[1][0]]["name"] if c[0] == "ONE" else combo_name(S_all, c[0], c[1])
    crow = lambda c: R_all[c[1][0]] if c[0] == "ONE" else combo_row(R_all, c[0], c[1])
    ep_is = np.array([dates[e["breach"]] <= split for e in legs])
    oos_day = dates > split
    wf = {"split": SPLIT_DATE, "train_sessions": split_idx, "episodes_in_sample": int(ep_is.sum()),
          "episodes_out_of_sample": int((~ep_is).sum()), "candidates": len(cands_wf), "candidates_full_pool": len(cands),
          "pool": [S_all[i]["name"] for i in pidx_wf], "pool_full_sample": [S_all[i]["name"] for i in pidx],
          "pool_note": "walk-forward pool built from in-sample sessions only (before the 60-session embargo at SPLIT_DATE); the full-sample pool (label-free but it sees post-split on-rates and coverage) is used for the descriptive combos and leave-one-out"}
    # L14: the recall gate counts a fall as caught only if the rule was on by the peak (caught_pk). With the window
    # running to -10%, coincident rules (nasdaq_dd_ge10, lower_high_lower_low in a 2008-like bear) entered the top 6.
    order, lift, rec = select(cs_wf["is"], cs_wf["caught_pk"], cs_wf["defd"], ep_is, cands=cands_wf)
    top, used, n_copies = [], set(), 0
    for j in order:
        if len(top) >= 10:
            break
        c = cands_wf[j]
        if top and used & set(c[1]):      # near-copy of a listed entry ('A AND anything'): skipped (integrator r3, L23 S3)
            n_copies += 1
            continue
        used |= set(c[1])
        x = crow(c)
        oos = ev.row(x, day_mask=oos_day, ep_mask=~ep_is, boot=True)
        top.append({"rule": cname(c), "parts": len(c[1]), "is_lift": r4(lift[j]), "is_recall": r4(rec[j]),
                    "oos": {k: oos[k] for k in ("on_frac", "fires", "recall", "recall_pre_peak", "recall_ci95", "episodes_defined", "episodes_caught",
                                                 "median_lead_vs_breach", "median_fallen_at_fire")} | {"N60": oos["N60"], "per_episode": oos["per_episode"]}})
    wf["top_in_sample"] = top
    wf["top_in_sample_near_copies_skipped"] = n_copies
    wf["top_in_sample_note"] = ("de-duplicated: a candidate that shares an indicator with a higher-ranked entry is not listed; "
                                "the first entry is the pick either way (selection itself is unchanged)")
    # L23: the top-10 list can be ten near-copies of one rule (it AND anything that keeps its in-sample days: a planted
    # pre-2015-only precursor took all ten places and hid a working one); the best singles are listed separately.
    # Only the first entry of either list is the walk-forward pick.
    ts = []
    for j in [j for j in order if cands_wf[j][0] == "ONE"][:5]:
        o = ev.row(crow(cands_wf[j]), day_mask=oos_day, ep_mask=~ep_is, boot=False, robust=False)
        ts.append({"rule": cname(cands_wf[j]), "is_lift": r4(lift[j]), "is_recall": r4(rec[j]), "oos_on_frac": r4(o["on_frac"]),
                   "oos_recall_pre_peak": r4(o["recall_pre_peak"]), "oos_recall": r4(o["recall"]), "oos_episodes": o["episodes_defined"],
                   "oos_lift_N60": r4(o["N60"]["lift"])})
    wf["top_singles_in_sample"] = ts
    wf["chosen"] = top[0]["rule"] if top else None
    o1 = [j for j in order if cands_wf[j][0] == "ONE"]
    wf["chosen_single"] = cname(cands_wf[o1[0]]) if o1 else None
    ow = [j for j in order if cands_wf[j][0] == "ONE" and S_all[cands_wf[j][1][0]]["family"] == "warning_count"]
    wf["chosen_warning_k"] = cname(cands_wf[ow[0]]) if ow else None
    # Out-of-sample scorecard of each chosen rule (days after SPLIT_DATE; falls whose -10% mark came after it). This,
    # leave-one-out and the after-split trade are the only results the "Answer first" block uses as evidence.
    wf["chosen_oos"] = {}
    # L14: the naive rule "already >= 5% below the 52-week high" is scored over the same period as the bar to beat
    for nm in dict.fromkeys(filter(None, [wf["chosen"], wf["chosen_single"], wf["chosen_warning_k"], "dd52w_ge5"])):
        c = next((c for c in cands_wf if cname(c) == nm), None)
        if c is None:
            continue
        # boot=True: lift 95% range (L12); roll_chance: the same on/off path at random timing after the split (L13)
        o = ev.row(crow(c), day_mask=oos_day, ep_mask=~ep_is, boot=True)
        rpc, rpp, rcc, lcp = roll_chance(ev, crow(c), oos_day, ~ep_is, max(0, split_idx - PRE_WIN))
        o["recall_pre_peak_chance"], o["recall_pre_peak_chance_p"], o["recall_chance"], o["lift_chance_p"] = rpc, rpp, rcc, lcp
        wf["chosen_oos"][nm] = {k: o.get(k) for k in ("on_frac", "fires", "defined_years", "recall", "recall_pre_peak", "recall_pre_peak_ci95",
                                                     "recall_before_mark5", "episodes_defined", "episodes_caught", "median_lead_vs_peak",
                                                     "median_fallen_at_fire", "lift_N60_drop_one_fall_min", "lift_N60_drop_one_fall_which",
                                                     "recall_pre_peak_chance", "recall_pre_peak_chance_p", "recall_chance", "lift_chance_p")} | {
            "N60": {k: o["N60"].get(k) for k in ("precision_days", "base_rate", "lift", "lift_ci95", "fire_precision", "false_alarms_per_year",
                                                 "lift_fwd10")}}
    wf["naive_baseline"] = "dd52w_ge5" if "dd52w_ge5" in wf["chosen_oos"] else None
    res["walk_forward"] = wf
    allm = np.ones(len(legs), bool)
    order_f, lift_f, rec_f = select(cs["tot"], cs["caught_pk"], cs["defd"], allm, cands=cands)
    res["combos_full_sample_descriptive"] = [{"rule": cname(cands[j]), "lift": r4(lift_f[j]), "recall": r4(rec_f[j]),
                                              "on_frac": r4(cs["onfrac"][j])} for j in order_f[:15]]
    dm = cs["defd"]
    nd = dm.sum(1)
    n_to_breach = int(((nd >= 5) & ((cs["caught"] & dm).sum(1) == nd) & (cs["onfrac"] <= COMBO_ONFRAC[1]) & (cs["onfrac"] > 0)).sum())
    allc = np.flatnonzero((nd >= 5) & ((cs["caught_pk"] & dm).sum(1) == nd) & (cs["onfrac"] <= COMBO_ONFRAC[1]) & (cs["onfrac"] > 0))
    A, B, D, Y = (cs["tot"][:, j].astype(float) for j in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        lt = (A / B) / (Y / D)
    allc = allc[np.argsort(-np.nan_to_num(lt[allc]))]
    res["combos_in_every_episode"] = {"count": int(len(allc)), "of_candidates": len(cands),
                                      "window": "on at least once in the 60 sessions before the peak (same as the singles)",
                                      "count_if_window_runs_to_minus10": n_to_breach,
                                      "top_by_lift": [{"rule": cname(cands[j]), "lift": r4(lt[j]), "on_frac": r4(cs["onfrac"][j]),
                                                       "episodes": int(nd[j])} for j in allc[:15]]}
    loeo = []
    for e in range(len(legs)):
        cnt = cs["tot"] - cs["blk"][:, e, :]          # blk[e] = union block of e's cluster (loo_folds)
        m = allm.copy()
        m[loo[e][0]] = False                          # overlapping neighbour legs leave training too
        clus = [res["episodes_legs"][j]["id"] for j in loo[e][0] if j != e]
        od, _, _ = select(cnt, cs["caught_pk"], cs["defd"], m, cands=cands)
        if not len(od):
            loeo.append({"episode": res["episodes_legs"][e]["id"], "rule": None, "also_held_out": clus})
            continue
        j = od[0]
        loeo.append({"episode": res["episodes_legs"][e]["id"], "also_held_out": clus, "rule": cname(cands[j]),
                     # caught = on before the held-out fall's peak (L12/L14); caught_by_minus10 = on by its -10% mark
                     "caught": bool(cs["caught_pk"][j, e]) if cs["defd"][j, e] else None,
                     "caught_pre_peak": bool(cs["caught_pk"][j, e]) if cs["defd"][j, e] else None,
                     "caught_by_minus10": bool(cs["caught"][j, e]) if cs["defd"][j, e] else None, "rule_on_frac": r4(cs["onfrac"][j]),
                     # L25: larger of random timing and other new highs (near-high rules: 15/24 vs 8.1 'by chance' on pure noise)
                     "catch_chance": r4(catch_chance(crow(cands[j]), legs[e], C=C, eps=legs)) if cs["defd"][j, e] else None,
                     "catch_chance_shift_only": r4(catch_chance(crow(cands[j]), legs[e])) if cs["defd"][j, e] else None,
                     "catch_chance_by_minus10": r4(catch_chance(crow(cands[j]), legs[e], until="breach", C=C, eps=legs)) if cs["defd"][j, e] else None})
    kn = [z for z in loeo if z.get("caught") is not None]
    res["leave_one_episode_out"] = {"method": "leave-one-cluster-out: legs whose [peak-120, end] blocks overlap the held-out one are removed from training too",
                                    "caught_means": "on at least once in the 60 sessions up to the held-out fall's peak (caught_by_minus10: up to its -10% mark)",
                                    "folds": loeo, "held_out_caught": sum(z["caught"] for z in kn), "held_out_defined": len(kn),
                                    "held_out_caught_by_minus10": sum(bool(z["caught_by_minus10"]) for z in kn),
                                    "held_out_caught_pre_peak": sum(bool(z.get("caught_pre_peak")) for z in kn),
                                    # chance level (L13): the same rules at random timing (expected count of held-out falls)
                                    "held_out_caught_by_chance": r4(float(sum(z["catch_chance"] or 0 for z in kn))),
                                    "held_out_caught_by_minus10_by_chance": r4(float(sum(z["catch_chance_by_minus10"] or 0 for z in kn))),
                                    "held_out_caught_by_chance_shift_only": r4(float(sum(z["catch_chance_shift_only"] or 0 for z in kn))),
                                    # one-sided p of the held-out count against independent per-fold chance levels (Poisson-binomial)
                                    "held_out_caught_chance_p": r4(pbinom_tail([z["catch_chance"] or 0 for z in kn], sum(z["caught"] for z in kn))),
                                    "rate": (sum(z["caught"] for z in kn) / len(kn)) if kn else None}
    # L30: the same count for the falls after SPLIT_DATE only. A precursor that worked only before 2015 is still picked and
    # 'caught' in every earlier fold, so the all-folds count can read as a working rule while it caught none of the later falls.
    ka = [z for e, z in enumerate(loeo) if z.get("caught") is not None and not ep_is[e]]
    res["leave_one_episode_out"].update(held_out_after_split_caught=sum(z["caught"] for z in ka), held_out_after_split_defined=len(ka),
                                        held_out_after_split_by_chance=r4(float(sum(z["catch_chance"] or 0 for z in ka))))
    # Q5 backtests
    ivix = ctx.S["INDIAVIX"]
    conds = {r: reentry_cond(REENTRY[r][1], C, None, ivix) for r in REENTRY if REENTRY[r][0] == "cross"}
    def run_bt(x, rule, start=None, **kw):
        fi = fires(x)
        st = start if start is not None else max(252, first_valid(x) or 252)
        cond = reentry_cond("signal_off", C, x, None) if rule == "signal_off" else conds.get(rule)
        return backtest(dates, ctx.O, ctx.H, ctx.L, C, fi, cond, rule, start=st, **kw)
    grid = []
    for i, s in enumerate(S_all):
        if first_valid(R_all[i]) is None or first_valid(R_all[i]) >= len(C) - 300:
            continue
        for rule in REENTRY:
            for exm in ("open", "close"):
                b = run_bt(R_all[i], rule, exec_mode=exm)
                grid.append({"signal": s["name"], "rule": rule, "exec": exm, **{k: r4(b[k]) for k in
                             ("start", "qty_gain_pct", "trips", "trips_fewer_units", "time_out_pct", "tax_paid_inr", "out_at_end",
                              "median_rebound_missed_pct", "median_fall_avoided_pct")}})
    res["backtest_grid"] = {"tax_mode": "short", "slippage": SLIP, "rows": grid, "count": len(grid)}
    head_sigs = [w["name"] for w in wspecs]
    ranked = sorted([s for s in stats if s["family"] != "warning_count" and (s["recall_pre_peak"] or 0) >= 0.5 and s["N60"]["lift"]],
                    key=lambda s: -s["N60"]["lift"])[:5]
    head_sigs += [s["name"] for s in ranked]
    sig_rows = {s["name"]: R_all[i] for i, s in enumerate(S_all)}
    for rname in filter(None, [wf.get("chosen"), wf.get("chosen_single")]):
        if rname not in sig_rows:
            c = next(c for c in cands_wf + cands if cname(c) == rname)
            sig_rows[rname] = crow(c)
        if rname not in head_sigs:
            head_sigs.append(rname)
    detail = {}
    for nm in head_sigs:
        x = sig_rows[nm]
        if first_valid(x) is None:
            continue
        d = {}
        for rule in REENTRY:
            cases = {"open_short": dict(exec_mode="open", tax_mode="short"),
                     "close_short": dict(exec_mode="close", tax_mode="short"),
                     "open_ltcg": dict(exec_mode="open", tax_mode="actual"),
                     "open_ltcg_cost50": dict(exec_mode="open", tax_mode="actual", cost_ratio=0.5),
                     "open_pretax": dict(exec_mode="open", tax_mode="pretax"),
                     "open_short_slip15bp": dict(exec_mode="open", tax_mode="short", slip=SLIP_STRESS),
                     "open_short_cash6pct": dict(exec_mode="open", tax_mode="short", cash_rate=CASH_RATE_ALT),
                     "open_short_curlaw": dict(exec_mode="open", tax_mode="curlaw"),
                     "open_short_dipclose": dict(exec_mode="open", tax_mode="short", dip_on="close"),
                     "open_short_nocess": dict(exec_mode="open", tax_mode="short", cess=False, surcharge=0.0),
                     "open_short_sc15": dict(exec_mode="open", tax_mode="short", surcharge=SURCHARGE_STRESS)}
            d[rule] = {cn: run_bt(x, rule, detail=(cn == "open_short"), **kw) for cn, kw in cases.items()}
        detail[nm] = d
    res["backtest_headline"] = detail
    # Walk-forward (after-split) trades, every re-entry rule, for each walk-forward pick and for the naive rule
    # 'already >= 5% below the 52-week high' as the bar to beat (L14). Cases: main = next open, short-term tax with cess
    # (and TAX_SURCHARGE); pretax; today's law (L16); next close (L17); stress = 0.15% slippage, worse of open/close
    # (+ dividends in honest_trade; L17); cash at 6% taxed at slab (L20); 15% surcharge (L21).
    wf_bt, wf_bt_pre, wf_bt_cur, wf_bt_close, wf_bt_stress, wf_bt_cash, wf_bt_sc15, wf_rows = {}, {}, {}, {}, {}, {}, {}, {}
    wf_bt_ltcg = {}   # long-term rules (L26): a holder since the split pays LTCG + exemption + grandfathering, not STCG
    naive = "dd52w_ge5" if "dd52w_ge5" in sig_rows else None
    for nm in dict.fromkeys(filter(None, [wf.get("chosen"), wf.get("chosen_single"), wf.get("chosen_warning_k"), naive])):
        x = sig_rows.get(nm)
        if x is None:
            c = next(c for c in cands_wf + cands if cname(c) == nm)
            x = crow(c)
        st0 = min(n_is, len(C) - 2)
        wf_rows[nm] = x
        wf_bt[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="short", detail=True) for rule in REENTRY}
        wf_bt_pre[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="pretax") for rule in REENTRY}
        wf_bt_cur[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="curlaw") for rule in REENTRY}
        wf_bt_close[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="close", tax_mode="short") for rule in REENTRY}
        wf_bt_stress[nm] = {rule: min((run_bt(x, rule, start=st0, exec_mode=em, tax_mode="short", slip=SLIP_STRESS)
                                       for em in ("open", "close")), key=lambda b: _stress_key(b))
                            for rule in REENTRY}
        wf_bt_cash[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="short", cash_rate=CASH_RATE_ALT) for rule in REENTRY}
        wf_bt_sc15[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="short", surcharge=SURCHARGE_STRESS) for rule in REENTRY}
        wf_bt_ltcg[nm] = {rule: run_bt(x, rule, start=st0, exec_mode="open", tax_mode="actual") for rule in REENTRY}
    res["walk_forward_trade_naive_baseline"] = naive
    res["backtest_walk_forward_oos"] = wf_bt
    res["backtest_walk_forward_oos_pretax"] = wf_bt_pre
    res["backtest_walk_forward_oos_curlaw"] = wf_bt_cur
    res["backtest_walk_forward_oos_close"] = wf_bt_close          # next close instead of next open (brief: report both)
    res["backtest_walk_forward_oos_stress"] = wf_bt_stress        # 0.15% slippage, worse of open/close per rule (L17)
    res["backtest_walk_forward_oos_cash6pct"] = wf_bt_cash        # 6% on cash while out, interest taxed at slab (L20)
    res["backtest_walk_forward_oos_sc15"] = wf_bt_sc15            # 15% surcharge (income above Rs 1 crore) (L21)
    res["backtest_walk_forward_oos_ltcg"] = wf_bt_ltcg            # long-term rules on both sides (L26)
    # L25: chance level of the after-split trade. The pick's own after-split on/off path is rolled at random (>= 250
    # sessions; same on-rate, persistence and number of exits) and traded under the same 9 rules (next open, short-term
    # tax). On pure noise a pick with ~7-20 trips reached 4 of 9 rules with more units, pre-tax median +8% to +18%,
    # against a naive bar of -3% to -17%: without this line that reads as a working exit signal.
    wf_tc, tc_off = {}, {}
    rng_t = np.random.default_rng(SEED + 19)
    s0t = max(0, split_idx - PRE_WIN)
    st0 = min(n_is, len(C) - 2)
    for nm, x in wf_rows.items():
        seg = x[s0t:]
        q_obs = [b["qty_gain_pct"] for b in wf_bt[nm].values() if b.get("qty_gain_pct") is not None]
        if len(seg) < 600 or not q_obs:
            continue
        obs = float(np.median(q_obs))
        meds, more = [], []
        tc_off[nm] = [int(o) for o in rng_t.integers(250, len(seg) - 250, size=TRADE_NULL_REPS)]
        for o in tc_off[nm]:
            y = x.copy()
            y[s0t:] = np.roll(seg, int(o))
            q = [run_bt(y, rule, start=st0, exec_mode="open", tax_mode="short")["qty_gain_pct"] for rule in REENTRY]
            q = [v for v in q if v is not None]
            if q:
                meds.append(float(np.median(q)))
                more.append(int(sum(v > 0 for v in q)))
        if meds:
            wf_tc[nm] = {"reps": len(meds), "median_of_medians": r4(float(np.median(meds))),
                         "p90_of_medians": r4(float(np.percentile(meds, 90))),
                         "p_median_ge_observed": r4(float((1 + sum(v >= obs - 1e-12 for v in meds)) / (1 + len(meds)))),
                         "median_rules_more_units": r4(float(np.median(more)))}
    res["backtest_walk_forward_oos_random_timing"] = wf_tc
    extra_oos = {}
    extra = {}
    for key in EXTRA_TRADE_INDEX.get(base, []):
        if key not in frames:
            res.setdefault("backtest_other_indices_skipped", {})[key] = {"missing": True}   # named, not silent (L28)
            continue
        # same cleaning as the bases (spike filter, open = previous close -> close, low <= min(open, close)); L20
        dx, Oa, _, La, Ca, _ = base_arrays(frames, key)
        res.setdefault("other_index_data_quality", {})[key] = {k: DQ.get(key, {}).get(k) for k in (
            "bad_prints_dropped", "bad_lows_replaced", "bad_opens_replaced", "suspect_opens_kept", "deep_lows_kept", "suspect_reversals_unchecked", "gaps_gt_7d")}   # named, not silent (L35, L37)
        df = pd.DataFrame({"open": Oa, "low": La, "close": Ca}, index=pd.DatetimeIndex(dx)).reindex(pd.DatetimeIndex(dates))
        if df["close"].notna().sum() < 500:
            res.setdefault("backtest_other_indices_skipped", {})[key] = {"sessions_with_bar": int(df["close"].notna().sum())}
            continue
        Cx = df["close"].to_numpy(float)
        ok = np.isfinite(Cx)
        Cx = pd.Series(Cx).ffill().to_numpy()
        Ox = df["open"].to_numpy(float)
        Lx = df["low"].to_numpy(float)
        Ox = np.where(np.isfinite(Ox) & (Ox > 0) & ~np.r_[False, Ox[1:] == Cx[:-1]], Ox, Cx)   # open = prev close: vendor fill (as base_arrays)
        Lx = np.where(np.isfinite(Lx) & (Lx > 0), np.minimum(Lx, np.minimum(Ox, Cx)), np.minimum(Ox, Cx))
        f0 = first_valid(np.where(ok, Cx, np.nan))
        nfill = int((~ok[f0:]).sum())
        if nfill > 0.02 * (len(C) - f0):         # many Nifty sessions without a bar: fills would use stale carried-forward prices
            res.setdefault("backtest_other_indices_skipped", {})[key] = {"sessions_without_bar": nfill}
            continue
        ex = {}
        for nm in head_sigs:
            x = sig_rows[nm]
            fvx = first_valid(x)
            if fvx is None:
                continue
            st = max(252, fvx, f0)
            if st >= len(C) - 300:
                continue
            fi = fires(x)
            ex[nm] = {}
            for rule in REENTRY:
                cond = reentry_cond(REENTRY[rule][1], Cx, x, ivix)
                b = backtest(dates, Ox, Cx, Lx, Cx, fi, cond, rule, start=st)
                ex[nm][rule] = {k: r4(b[k]) for k in ("start", "qty_gain_pct", "trips", "trips_fewer_units", "time_out_pct", "out_at_end")}
        extra[key] = ex
        for nm, x in wf_rows.items():                  # the honest (after-split) trade on this index too
            st0 = max(n_is, f0)
            if st0 >= len(C) - 300:
                continue
            fi = fires(x)
            q = [backtest(dates, Ox, Cx, Lx, Cx, fi, reentry_cond(REENTRY[rule][1], Cx, x, ivix), rule, start=st0)["qty_gain_pct"]
                 for rule in REENTRY]
            extra_oos.setdefault(nm, {})[key] = {"start": str(dates[st0]), "min": r4(min(q)), "median": r4(float(np.median(q))),
                                                 "max": r4(max(q)), "rules_more_units": int(sum(v > 0 for v in q)), "rules": len(q)}
            # chance level on this index (integrator r3): the first OTHER_NULL_REPS rolled paths used for the base's chance level
            meds = []
            for o in tc_off.get(nm, [])[:OTHER_NULL_REPS]:
                y = x.copy()
                y[s0t:] = np.roll(x[s0t:], o)
                fy = fires(y)
                qq = [backtest(dates, Ox, Cx, Lx, Cx, fy, reentry_cond(REENTRY[rule][1], Cx, y, ivix), rule, start=st0)["qty_gain_pct"]
                      for rule in REENTRY]
                qq = [v for v in qq if v is not None]
                if qq:
                    meds.append(float(np.median(qq)))
            if meds:
                obs = float(np.median(q))
                extra_oos[nm][key]["random_timing"] = {"reps": len(meds), "median_of_medians": r4(float(np.median(meds))),
                                                       "p_median_ge_observed": r4(float((1 + sum(v >= obs - 1e-12 for v in meds)) / (1 + len(meds))))}
    res["backtest_other_indices"] = extra
    res["backtest_walk_forward_oos_other_indices"] = extra_oos
    # Q6
    if events:
        er = event_study(events, dates, C, legs, specs, rows, count, ctx.F["dd252"])
        res["event_study"] = {"rows": er, "summary": event_summary(er, specs)}
        # L31: the event counts mean nothing without an ordinary day: the same label (close falls >= 10% below the
        # close within 60 sessions) on all days and on days not already >= 10% down (same test as in_episode_already)
        _y = ev.Yfwd[60]
        _in = np.zeros(len(C), bool)
        for _e in legs:
            _in[_e["breach"]:(_e["end"] if _e["end"] is not None else len(C))] = True
        res["event_study"]["summary"]["all_days"] = {
            "share_fall10_within_60": r4(float(np.nanmean(_y))) if np.isfinite(_y).any() else None,
            "share_fall10_within_60_not_already_in_fall": r4(float(np.nanmean(_y[~_in]))) if np.isfinite(_y[~_in]).any() else None}
    # latest state (dashboard)
    latest = []
    cov_by = {z["name"]: z for z in cover}   # L30 + L31: one lookup (res["coverage"] is cover)
    _nv = (wf.get("chosen_oos", {}).get("dd52w_ge5") or {}).get("N60", {}).get("lift")
    for i, s in enumerate(S_all):
        f = ctx.F.get(s["feat"]) if s["family"] != "warning_count" else (wshare if s["feat"] == "warning_share" else count)
        v = f[-1] if f is not None else np.nan
        lv = first_valid(f[::-1]) if f is not None else None
        st = stats[i]
        latest.append({"name": s["name"], "family": s["family"], "desc": s["desc"], "value": r4(float(v)) if np.isfinite(v) else None,
                       "op": s["op"], "threshold": s["thr"], "on": None if not np.isfinite(R_all[i, -1]) else bool(R_all[i, -1] == 1),
                       "value_as_of_session": str(dates[len(f) - 1 - lv]) if lv is not None else None,
                       "precision_N60": r4(st["N60"]["precision_days"]), "base_rate_N60": r4(st["N60"]["base_rate"]),
                       "lift_N60": r4(st["N60"]["lift"]), "recall": r4(st["recall"]), "episodes_defined": st["episodes_defined"],
                       "false_alarms_per_year_N60": r4(st["N60"]["false_alarms_per_year"]), "on_frac": r4(st["on_frac"]),
                       # L30: the figures above are full-sample (in-sample, ~150 variants tested); an 'on' indicator with a high lift
                       # is not an exit signal unless it also beats the chance test (larger of time-shift and other-new-highs p)
                       "basis": "IN-SAMPLE: full history, many variants tested", "chance_p": cov_by.get(s["name"], {}).get("chance_p"),
                       "beats_chance": bool(cov_by.get(s["name"], {}).get("beats_chance"))})
        # L31: a dashboard row must never show an in-sample number alone. Added: the pre-peak share, the full-sample lift
        # range and coverage chance test (IN-SAMPLE), the after-split record with its random-timing chance level, the
        # data status and a reads_as that never calls one indicator an exit signal.
        oo = ev.row(R_all[i], day_mask=oos_day, ep_mask=~ep_is, boot=False, robust=False)
        _rc = (roll_chance(ev, R_all[i], oos_day, ~ep_is, max(0, split_idx - PRE_WIN), reps=DASH_REPS)
               if oo["N60"]["lift"] is not None else (None, None, None, None))
        olp, orpp = _rc[3], _rc[1]   # L33: the lift test alone passes near-high rows on pure noise; the before-peak test too
        cv = cov_by.get(s["name"], {})
        on_now = latest[-1]["on"]
        olift_only = bool(olp is not None and olp <= 0.05 and oo["N60"]["lift"] is not None and (_nv is None or oo["N60"]["lift"] > _nv))
        obeat = olift_only and orpp is not None and orpp <= 0.05
        latest[-1].update({
            "recall_pre_peak": r4(st.get("recall_pre_peak")), "lift_N60_ci95": st["N60"].get("lift_ci95"),
            "coverage_pre_peak": cv.get("coverage_pre_peak"), "coverage_chance": cv.get("chance_coverage"),
            "coverage_chance_p": cv.get("chance_p"), "coverage_beats_chance": cv.get("beats_chance"),
            "in_sample_fields": ["chance_p", "beats_chance", "precision_N60", "base_rate_N60", "lift_N60", "lift_N60_ci95", "recall", "recall_pre_peak",
                                 "false_alarms_per_year_N60", "on_frac", "coverage_pre_peak", "coverage_chance", "coverage_chance_p",
                                 "coverage_beats_chance"],
            "oos_period": f"after {SPLIT_DATE}", "oos_on_frac": r4(oo["on_frac"]), "oos_fires": oo["fires"],
            "oos_lift_N60": r4(oo["N60"]["lift"]), "oos_precision_N60": r4(oo["N60"]["precision_days"]),
            "oos_base_rate_N60": r4(oo["N60"]["base_rate"]), "oos_false_alarms_per_year_N60": r4(oo["N60"]["false_alarms_per_year"]),
            "oos_recall_pre_peak": r4(oo["recall_pre_peak"]), "oos_episodes": oo["episodes_defined"],
            "oos_lift_chance_p": r4(olp), "oos_naive_lift_N60": r4(_nv), "oos_beats_chance_and_naive": obeat,
            "oos_recall_pre_peak_chance": r4(_rc[0]), "oos_recall_pre_peak_chance_p": r4(orpp), "oos_lift_test_only_passed": olift_only,
            "data_status": ("ok" if on_now is not None else "no data" if latest[-1]["value_as_of_session"] is None
                            else f"undefined today (last value {latest[-1]['value_as_of_session']})"),
            "reads_as": ("no reading today (no data)" if on_now is None else "off today" if not on_now else
                         "on today; its after-split record beat random timing and the naive rule, and it was on before more later peaks "
                         "than chance - a caution to read with the trade "
                         "results, not an exit signal on its own" if obeat else
                         f"on today; no after-split record to test (no lift after {SPLIT_DATE}) - NOT an exit signal" if olp is None else
                         "on today; its after-split record did not beat " + " or ".join(   # L36: only the test(s) it failed
                             [t for t, bad in (("random timing (lift)", not (olp is not None and olp <= 0.05)),
                                               ("the naive rule", not (oo["N60"]["lift"] is not None and (_nv is None or oo["N60"]["lift"] > _nv))),
                                               ("the before-the-peak chance level", not (orpp is not None and orpp <= 0.05))) if bad])
                         + " - NOT an exit signal")})
    # L34: a 'Market risk' tab shows a row's reads_as alone; a per-row pass at p <= 0.05 among ~110 rows needs its luck count beside it
    _npass = sum(1 for x in latest if x["oos_beats_chance_and_naive"])
    _ntest = sum(1 for x in latest if x["oos_lift_chance_p"] is not None)
    for x in latest:
        if x["on"] and x["oos_beats_chance_and_naive"]:
            x["reads_as"] += (f" ({_npass} of {_ntest} rows passed this per-row test; about {0.05 * _ntest:.0f} would by luck on the lift "
                              "test alone, and 0 to 3 of about 113 passed both tests in synthetic pure-noise worlds)"   # L36
                              + (": no more than luck gives, so not evidence" if _npass <= 3 else ""))   # L38
    res["latest"] = latest
    res["_internal"] = {"legs": legs, "dates": dates, "C": C}
    if log_counts:
        log(f"{base}: sessions {len(C)}, variants {len(specs)}+{len(wspecs)}, episodes legs {len(legs)} full {len(full)}, "
            f"candidates {len(cands)}, backtests {len(grid)}")
    return res


def cross_check(rs, rn):
    """Sensex vs Nifty on overlapping dates: return correlation, big disagreements, episode matching."""
    if rs is None or rn is None:
        return None
    a = pd.Series(rs["_internal"]["C"], index=rs["_internal"]["dates"])
    b = pd.Series(rn["_internal"]["C"], index=rn["_internal"]["dates"])
    j = pd.concat([a.pct_change(), b.pct_change()], axis=1, join="inner").dropna()
    out = {"overlap_sessions": len(j), "return_corr": r4(float(j.corr().iloc[0, 1])) if len(j) > 10 else None,
           "days_abs_diff_gt_2pct": int((abs(j.iloc[:, 0] - j.iloc[:, 1]) > 0.02).sum())}
    sd = [np.datetime64(e["peak_date"]) for e in rs["episodes_legs"]]
    m, un = [], []
    for e in rn["episodes_legs"]:
        p = np.datetime64(e["peak_date"])
        best = min(sd, key=lambda d: abs((d - p).astype(int))) if sd else None
        if best is not None and abs((best - p).astype(int)) <= 30:
            m.append([e["id"], str(best)])
        else:
            un.append(e["id"])
    out["nifty_episodes_matched_to_sensex"] = m
    out["nifty_episodes_without_sensex_match"] = un
    first_n = np.datetime64(rn["first_date"])
    out["sensex_episodes_without_nifty_match_after_nifty_start"] = [
        e["id"] for e in rs["episodes_legs"] if np.datetime64(e["peak_date"]) > first_n + np.timedelta64(250, "D")
        and not any(abs((np.datetime64(f["peak_date"]) - np.datetime64(e["peak_date"])).astype(int)) <= 30 for f in rn["episodes_legs"])]
    return out


# ───────────────────────────── outputs ─────────────────────────────
def _clean(o, cnt):
    if isinstance(o, float):
        if math.isfinite(o):
            return float(o)
        cnt[0] += 1
        return None
    if isinstance(o, dict):
        return {(k.item() if isinstance(k, np.generic) else str(k)): _clean(x, cnt) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(x, cnt) for x in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist(), cnt)
    if isinstance(o, np.generic):
        return _clean(o.item(), cnt)
    if isinstance(o, (np.datetime64, dt.date)):
        return str(o)
    return o


def to_json(obj):
    """Strict JSON (NaN/inf -> null, numpy -> Python)."""
    cnt = [0]
    b = json.dumps(_clean(obj, cnt), separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    if cnt[0]:
        log(f"{cnt[0]} non-finite value(s) written as null")
    return b


DIV_YIELD = 0.013                # sensitivity only: index dividend yield the holder reinvests and the exiter forgoes while out


def div_adjusted(b, dy=DIV_YIELD):
    """Approximate units vs holding if both legs reinvest dividends (pre-tax): the strategy forgoes them while out."""
    if not b or b.get("qty_gain_pct") is None:
        return None
    yrs = (np.datetime64(b["end"]) - np.datetime64(b["start"])).astype(int) / 365.25
    out_yrs = yrs * (b.get("time_out_pct") or 0) / 100
    return 100 * ((1 + b["qty_gain_pct"] / 100) * (1 + dy) ** (-out_yrs) - 1)


def _stress_key(b):
    """Dividend-adjusted units for picking the worse of open/close in the stress case (None sorts last)."""
    v = div_adjusted(b)
    return float("inf") if v is None else v


def verdict(r):
    """Fixed-rule reading of the coverage and warning-count tables (L06), so the summary can say yes or no without
    hand-picked wording. The coverage and warning-count parts are IN-SAMPLE (all falls); the trade part is not."""
    cov = [c for c in r["coverage"] if c["episodes_defined"] >= 5 and c["chance_p"] is not None and c["coverage_pre_peak"] is not None]
    every = [c for c in cov if c["coverage_pre_peak"] == 1]
    floor = 1 / (PERM_SHIFTS + 1)
    v = {"every_episode_count": len(every), "every_episode_expected_by_chance": r["present_every_episode"]["expected_by_chance_window_pre_peak"],
         "every_episode_on_most_days": [c["name"] for c in every if (c["on_frac"] or 0) > 0.5],
         "every_episode_on_over_25pct": [c["name"] for c in every if 0.25 < (c["on_frac"] or 0) <= 0.5],   # L23: too frequent to be 'rare'
         "every_episode_rare_and_beat_chance": [c["name"] for c in every if c["family"] != "warning_count"
                                                and (c["on_frac"] or 1) <= COMBO_ONFRAC[1] and c["chance_p"] <= 0.05],
         "every_episode_rare_beat_chance_all_windows": [c["name"] for c in every if c["family"] != "warning_count" and c.get("beats_chance_all_windows")],
         "beat_chance_p05": int(sum(c["chance_p"] <= 0.05 for c in cov)), "beat_chance_expected_by_luck": round(0.05 * len(cov), 1),
         "beat_chance_all_windows": int(sum(bool(c.get("beats_chance_all_windows")) for c in cov)),
         "chance_p_floor": round(floor, 4), "chance_p_floor_above_bonferroni": bool(floor > 0.05 / max(1, len(cov))),
         "basis": "coverage and warning-count readings: IN-SAMPLE (all falls, full history); trade: rules chosen to SPLIT_DATE, traded after it"}
    wk = []
    cvp = {c["name"]: c.get("chance_p") for c in r["coverage"]}
    for s in r["indicators"]:
        if s["family"] != "warning_count":
            continue
        ci = s["N60"].get("lift_ci95")
        cp = cvp.get(s["name"])
        # L38: a lift CI above 1 alone is the lift-only gate: every peak is a new high and the count has near-high votes
        # (trend, overheat, momentum, internals), so on pure noise warn_10/11 and warnshare_70 read 'better than chance'
        # (2 of 9 noise worlds, and in a world whose only precursor sat in one family). Same two tests as everywhere else:
        # the lift AND the before-the-peak chance test (coverage chance_p: larger of time-shift and other-new-highs p).
        if (s["on_frac"] or 0) > 0.5:
            tag = "on most days: no information"
        elif not ci or ci[0] <= 1:
            tag = "not better than chance"
        elif cp is None or cp > 0.05:
            tag = ("not better than chance (lift above 1, but not on before more falls than at random timing or before other "
                   "new highs: near-high days come before every peak)")
        elif (s["on_frac"] or 1) > COMBO_ONFRAC[1] or (s["recall_pre_peak"] or 0) < 0.6:
            tag = "better than chance but on too often or misses falls (full sample, in-sample)"
        else:
            tag = "better than chance (full sample, in-sample)"
        wk.append({"k": s["name"], "reads_as": tag, "coverage_chance_p": cp})
    v["warning_count_reads_as"] = wk
    oos = {}
    for nm, d in r.get("backtest_walk_forward_oos", {}).items():
        bs = [b for b in d.values() if b.get("qty_gain_pct") is not None]
        if bs:
            q = [b["qty_gain_pct"] for b in bs]
            oos[nm] = {"median_of_rules": r4(float(np.median(q))), "worst": r4(float(min(q))), "best": r4(float(max(q))),
                       "rules_more_units": int(sum(x > 0 for x in q)), "rules": len(q),
                       "median_of_rules_div13": r4(float(np.median([div_adjusted(b) for b in bs])))}
    v["trade_after_2015_rules_chosen_to_2015"] = oos
    return v


def honest_trade(r):
    """Walk-forward picks traded only after SPLIT_DATE (next open, short-term tax with cess, all 9 re-entry rules): the
    only quantity result free of selection hindsight. Includes the owner's literal trade (rebuy the SAME quantity and
    keep the cash), the rupee value of the extra units, and the sensitivity medians (pre-tax, today's law, both sides
    sold at the end, next close, stress, cash at 6% taxed, 15% surcharge, other indices). A run that ends in cash is
    counted as if rebought at the last close (L17)."""
    out = {}

    def med(case, nm, f=lambda b: b["qty_gain_pct"]):
        v = [f(b) for b in r.get(case, {}).get(nm, {}).values() if b.get("qty_gain_pct") is not None]
        v = [z for z in v if z is not None]
        return r4(float(np.median(v))) if v else None
    naive = r.get("walk_forward_trade_naive_baseline")
    for nm, d in r.get("backtest_walk_forward_oos", {}).items():
        bs = [b for b in d.values() if b.get("qty_gain_pct") is not None]
        if not bs:
            continue
        q = [b["qty_gain_pct"] for b in bs]
        cash = [b.get("cash_saved_if_same_qty_inr_total") or 0.0 for b in bs]
        vend = [b.get("value_extra_units_end_inr") or 0.0 for b in bs]
        dc = r.get("backtest_walk_forward_oos_close", {}).get(nm, {})
        qcl = {rl: b["qty_gain_pct"] for rl, b in dc.items() if b.get("qty_gain_pct") is not None}
        qs = [div_adjusted(b) for b in r.get("backtest_walk_forward_oos_stress", {}).get(nm, {}).values()
              if b.get("qty_gain_pct") is not None]
        qs = [z for z in qs if z is not None]
        out[nm] = {"start": bs[0]["start"], "end": bs[0]["end"], "min": r4(min(q)), "median": r4(float(np.median(q))), "max": r4(max(q)),
                   "is_naive_baseline": nm == naive,
                   "rules_more_units": int(sum(x > 0 for x in q)), "rules": len(q),
                   "median_trips": r4(float(np.median([b["trips"] for b in bs]))),
                   "median_div13": r4(float(np.median([div_adjusted(b) for b in bs]))),
                   "median_pretax": med("backtest_walk_forward_oos_pretax", nm),
                   "median_curlaw": med("backtest_walk_forward_oos_curlaw", nm),
                   "median_after_exit_tax": med("backtest_walk_forward_oos", nm, lambda b: b.get("qty_gain_after_exit_tax_pct")),
                   "median_ltcg": med("backtest_walk_forward_oos_ltcg", nm),
                   "median_ltcg_after_exit_tax": med("backtest_walk_forward_oos_ltcg", nm, lambda b: b.get("qty_gain_after_exit_tax_pct")),
                   "median_close": r4(float(np.median(list(qcl.values())))) if qcl else None,
                   "open_close_sign_flips": int(sum((d[rl]["qty_gain_pct"] > 0) != (qcl[rl] > 0) for rl in qcl if rl in d)),
                   "stress_median": r4(float(np.median(qs))) if qs else None,
                   "stress_rules_more_units": int(sum(x > 0 for x in qs)) if qs else None,
                   "stress_case": "0.15% slippage a side, worse of next open / next close per rule, 1.3%/yr dividends forgone while out",
                   "median_cash6pct_taxed": med("backtest_walk_forward_oos_cash6pct", nm),
                   "median_surcharge15": med("backtest_walk_forward_oos_sc15", nm),
                   "rules_out_at_end": int(sum(bool(b.get("out_at_end")) for b in bs)),
                   "random_timing": r.get("backtest_walk_forward_oos_random_timing", {}).get(nm),
                   "median_rebound_missed_inr": r4(float(np.median([b.get("rebound_missed_inr_total") or 0.0 for b in bs]))),
                   "other_indices": r.get("backtest_walk_forward_oos_other_indices", {}).get(nm, {}),
                   "same_qty_cash_saved_inr": {"min": r4(min(cash)), "median": r4(float(np.median(cash))), "max": r4(max(cash))},
                   "value_extra_units_end_inr_median": r4(float(np.median(vend))),
                   "portfolio_inr_at_start": PORTFOLIO_INR,
                   "by_rule": {rl: {k: r4(b.get(k)) for k in ("qty_gain_pct", "trips", "trips_fewer_units", "time_out_pct", "out_at_end",
                                                             "cash_saved_if_same_qty_inr_total", "value_extra_units_end_inr",
                                                             "qty_gain_after_exit_tax_pct", "rebound_missed_inr_total")}
                                    | {"rebuy_reasons": b.get("rebuy_reasons")}
                               for rl, b in d.items()}}
    return out


def headline(res):
    h = {"generated_utc": res["meta"]["generated_utc"], "caution": res["meta"]["caution"], "bases": {}}
    keys = ("qty_gain_pct", "trips", "trips_fewer_units", "time_out_pct", "out_at_end", "extra_units", "value_extra_units_end_inr",
            "value_extra_units_next_peak_inr", "cash_saved_if_same_qty_inr_total", "tax_paid_inr", "charges_inr",
            "median_fall_avoided_pct", "median_rebound_missed_pct", "qty_gain_after_exit_tax_pct", "rebound_missed_inr_total",
            "trips_rebought_above_exit", "trips_with_fire_while_out", "rebuy_reasons")
    for base, r in res["bases"].items():
        warn = [{"k": s["name"], "recall_pre_peak": r4(s["recall_pre_peak"]), "recall_before_mark5": r4(s["recall_before_mark5"]),
                 "recall": r4(s["recall"]), "episodes": s["episodes_defined"], "lift_N60": r4(s["N60"]["lift"]),
                 "lift_ci95": s["N60"].get("lift_ci95"), "precision_N60": r4(s["N60"]["precision_days"]),
                 "base_rate_N60": r4(s["N60"]["base_rate"]), "false_alarms_per_year": r4(s["N60"]["false_alarms_per_year"]),
                 "median_lead_vs_peak": s["median_lead_vs_peak"], "median_lead_vs_breach": s["median_lead_vs_breach"],
                 "median_fallen_at_fire": r4(s["median_fallen_at_fire"]), "on_frac": r4(s["on_frac"])}
                for s in r["indicators"] if s["family"] == "warning_count"]
        bt = {}
        for nm, d in r["backtest_headline"].items():
            best = max(d.items(), key=lambda kv: kv[1]["open_short"]["qty_gain_pct"])
            bt[nm] = {"best_rule": best[0], "best_rule_selected_in_hindsight": True,
                      **{cn: {k: r4(best[1][cn][k]) for k in keys}
                         for cn in ("open_short", "close_short", "open_ltcg", "open_pretax", "open_short_slip15bp", "open_short_curlaw",
                                    "open_short_cash6pct", "open_short_dipclose", "open_short_nocess", "open_short_sc15")},
                      "all_rules_open_short_qty_gain_pct": {k: r4(v["open_short"]["qty_gain_pct"]) for k, v in d.items()},
                      "median_all_rules_open_short": r4(float(np.median([v["open_short"]["qty_gain_pct"] for v in d.values()]))),
                      "best_rule_open_short_div13": r4(div_adjusted(best[1]["open_short"])),
                      "sign_depends_on_tax_view": bool((best[1]["open_short"]["qty_gain_pct"] > 0) != (best[1]["open_pretax"]["qty_gain_pct"] > 0)),
                      "selected_in_hindsight": True}
        g = r["backtest_grid"]["rows"]
        pos = [x for x in g if x["exec"] == "open" and (x["qty_gain_pct"] or -1e9) > 0]
        vd = verdict(r)
        pe = r["present_every_episode"]
        wf = r["walk_forward"]
        co = wf.get("chosen_oos", {})

        dmap = {s["name"]: s["desc"] for s in r["indicators"]}

        def plain(nm):   # L27: indicator codes in plain words (combinations: 'a AND b')
            return " ".join(dmap.get(t, t) for t in nm.split(" ")) if nm else None

        def oos_card(nm):
            o = co.get(nm)
            if not nm or not o:
                return None
            return {"rule": nm, "desc": plain(nm), "period": f"after {SPLIT_DATE}", "on_frac": r4(o["on_frac"]), "precision_N60": r4(o["N60"]["precision_days"]),
                    "base_rate_N60": r4(o["N60"]["base_rate"]), "lift_N60": r4(o["N60"]["lift"]), "lift_N60_ci95": o["N60"].get("lift_ci95"),
                    "fires": o.get("fires"), "fire_precision_N60": r4(o["N60"].get("fire_precision")), "recall_pre_peak_ci95": o.get("recall_pre_peak_ci95"),
                    "false_alarms_per_year": r4(o["N60"]["false_alarms_per_year"]), "recall": r4(o["recall"]),
                    "recall_pre_peak": r4(o["recall_pre_peak"]), "episodes": o["episodes_defined"],
                    "recall_pre_peak_chance": r4(o.get("recall_pre_peak_chance")), "recall_pre_peak_chance_p": r4(o.get("recall_pre_peak_chance_p")),
                    "recall_chance": r4(o.get("recall_chance")), "lift_chance_p": r4(o.get("lift_chance_p")),
                    "median_lead_vs_peak": o["median_lead_vs_peak"], "median_fallen_at_fire": r4(o["median_fallen_at_fire"]),
                    "lift_N60_drop_one_fall_min": r4(o.get("lift_N60_drop_one_fall_min")), "lift_N60_drop_one_fall_which": o.get("lift_N60_drop_one_fall_which"),
                    "lift_fwd10_N60": r4(o["N60"].get("lift_fwd10"))}
        honest = honest_trade(r)
        hind = max(((nm, b["best_rule"], b["open_short"]["qty_gain_pct"]) for nm, b in bt.items() if b["open_short"]["trips"]),
                   key=lambda z: z[2], default=None)
        ws = r.get("warning_share", {})
        lo = r["leave_one_episode_out"]
        answer = {
            "basis": f"Evidence = out-of-sample only: rules chosen on data to {SPLIT_DATE} (pool from pre-split sessions) and judged / traded "
                     "after it, plus leave-one-out (each fall held out with overlapping neighbour legs). Fields listed in in_sample_fields "
                     "describe all falls over the full history and are not evidence.",
            "portfolio_proxy_note": PROXY_NOTE,   # L29: the proxy disclosure travels with the numbers in headline.json too
            "in_sample_fields": ["every_episode_count", "every_episode_expected_by_chance", "every_episode_rare_and_beats_chance",
                                 "warning_share_all_days_median", "warning_share_before_falls", "warning_share_now",
                                 "warning_share_now_days_at_or_above", "hindsight_best_trade"],
            "oos_chosen_rule": oos_card(wf.get("chosen")), "oos_chosen_single": oos_card(wf.get("chosen_single")),
            "walk_forward_warning_k": oos_card(wf.get("chosen_warning_k")), "naive_baseline_dd5": oos_card(wf.get("naive_baseline")),
            "leave_one_out": {k: lo.get(k) for k in ("held_out_caught", "held_out_defined", "rate", "held_out_caught_pre_peak",
                                                     "held_out_caught_by_minus10", "held_out_caught_by_chance", "held_out_caught_chance_p",
                                                     "held_out_caught_by_chance_shift_only",
                                                     "held_out_caught_by_minus10_by_chance", "held_out_after_split_caught",
                                                     "held_out_after_split_defined", "held_out_after_split_by_chance")},
            "every_episode_count": len(pe["window_pre_peak"]), "every_episode_expected_by_chance": pe["expected_by_chance_window_pre_peak"],
            "every_episode_rare_and_beats_chance": vd["every_episode_rare_and_beat_chance"],
            "warning_share_all_days_median": ws.get("all_days_median"), "warning_share_before_falls": ws.get("checkpoint_median"),
            "warning_share_now": ws.get("now"), "warning_share_now_days_at_or_above": ws.get("now_days_at_or_above"),
            "honest_trade_after_split_open_short_qty_gain_pct_across_rules": honest,
            "hindsight_best_trade": {"signal": hind[0], "rule": hind[1], "qty_gain_pct": r4(hind[2]),
                                     "label": "picked with hindsight over all years; not achievable in advance",
                                     "pairs": len([x for x in g if x["exec"] == "open"]),
                                     "share_pairs_more_units": r4(len(pos) / max(1, len([x for x in g if x["exec"] == "open"])))} if hind else None}
        _wk, _nb = answer["walk_forward_warning_k"], answer["naive_baseline_dd5"]
        # L30: number of distinct rules tested after the split; the 'Now' gate and the Q1 lead allow for it (a pure-noise world
        # passed the r3 gate with warnshare_60 p = 0.016, one of 4 rules tested, while no precursor existed after 2015)
        answer["n_oos_rules"] = max(1, len({z["rule"] for z in (answer["oos_chosen_rule"], answer["oos_chosen_single"], _wk, _nb) if z}))
        if _wk:
            _wk["n_oos_rules"] = answer["n_oos_rules"]
        now_ctx = dict(r["warning_count_now"], share_now=ws.get("now"), share_days_at_or_above=ws.get("now_days_at_or_above"),
                       oos_warning_k=(_wk or {}).get("rule"), oos_lift_N60=(_wk or {}).get("lift_N60"),
                       oos_lift_chance_p=(_wk or {}).get("lift_chance_p"), n_oos_rules=answer["n_oos_rules"],
                       naive_lift_N60=(_nb or {}).get("lift_N60"), beats_chance_out_of_sample=now_beats_chance(_wk, _nb),
                       reads_as="a reading, not a forecast. " + now_reading_text(_wk, _nb, next(
                           (x["on"] for x in r.get("latest", []) if _wk and x["name"] == _wk["rule"]), None)))
        h["bases"][base] = {
            "answer": answer,
            "span": [r["first_date"], r["last_date"]], "episodes_legs": len(r["episodes_legs"]), "episodes_full": len(r["episodes_full"]),
            "episodes": [{k: e[k] for k in ("id", "peak_date", "trough_date", "depth_pct", "speed", "recover_date", "context_events")} for e in r["episodes_legs"]],
            "variants_tested": r["n_variants"], "warning_variants": r["n_warning_variants"], "families": len(r["families"]),
            "top_coverage_pre_peak": r["coverage"][:15], "present_every_episode": r["present_every_episode"],
            "warning_count": warn, "warning_count_now": now_ctx,
            "walk_forward": {k: wf.get(k) for k in ("chosen", "chosen_single", "chosen_warning_k", "episodes_in_sample", "episodes_out_of_sample", "candidates")}
                            | {"top3": [{k: t[k] for k in ("rule", "is_lift", "is_recall")} | {"oos_recall": t["oos"]["recall"], "oos_recall_pre_peak": t["oos"]["recall_pre_peak"],
                                        "oos_lift": t["oos"]["N60"]["lift"], "oos_episodes": t["oos"]["episodes_defined"]} for t in wf["top_in_sample"][:3]]},
            "leave_one_episode_out": {k: lo.get(k) for k in ("held_out_caught", "held_out_defined", "rate", "held_out_caught_by_minus10",
                                                             "held_out_caught_by_chance", "held_out_caught_chance_p")},
            "walk_forward_trade_after_split": {nm: x["by_rule"] for nm, x in honest.items()},
            "combos_in_every_episode": r["combos_in_every_episode"]["count"],
            "backtest_signals": bt,
            "backtest_signals_note": "IN-SAMPLE: warn_k and the top-5 singles are scored on the same history they trade; walk-forward picks here include their training years; best_rule is chosen in hindsight",
            "backtest_grid_share_positive_open_short": r4(len(pos) / max(1, len([x for x in g if x["exec"] == "open"]))),
            "events": r.get("event_study", {}).get("summary", {}).get("all"),
            "events_all_days": r.get("event_study", {}).get("summary", {}).get("all_days"), "verdict": vd,
            # L34: e.g. combos_in_every_episode (hundreds) or present_every_episode shown alone would read as 'signs before every fall'
            "in_sample_keys": ["top_coverage_pre_peak", "present_every_episode", "warning_count", "combos_in_every_episode", "backtest_signals",
                               "backtest_grid_share_positive_open_short", "verdict"],
            "in_sample_keys_note": "IN-SAMPLE (all falls, full history, ~150 variants and ~40,000 combinations tested; the grid was designed "
                                   "knowing every fall): descriptions, not evidence. Evidence: answer (except answer.in_sample_fields), "
                                   "leave_one_episode_out, walk_forward_trade_after_split, warning_count_now.reads_as."}
    return h


FALL_TXT = "a >=10% fall started within 60 sessions (or was under way, short of -10%)"
OWNER_SHOCKS = (("Covid", r"covid|omicron|lockdown"), ("Russia-Ukraine", r"ukrain|crimea"), ("Iran (US-Iran, Israel-Iran)", r"\biran"),
                ("North Korea", r"north korea|\bnk\b"), ("China / Taiwan military", r"(china|chinese).*(missile|drill|clash|standoff|nuclear)|\bpla\b|galwan|doklam|joint sword|strait thunder|justice mission"))


def shock_lines(es, indent=""):
    """L31: shock events against an ordinary day, and each shock group the owner named with what followed, built from
    the event rows (r3 printed a fixed 'every other event (Covid, ... North Korea ...)' sentence even when those events
    were in the list followed by a fall)."""
    import re
    if not es:
        return []
    s = es.get("summary", {})
    a, d = s.get("all") or {}, s.get("all_days") or {}
    out = []
    if a.get("n_known"):
        out.append(f"{indent}Of {a['n_known']} shock events with 60 sessions of data after them, {a['fall10_within_60']} ({pct(a.get('share_fall10'), 0)}) "
                   f"were followed by a >=10% fall within 60 sessions (from the close before the event); on an ordinary day the same "
                   f"happened {pct(d.get('share_fall10_within_60'), 0)} of the time ({pct(d.get('share_fall10_within_60_not_already_in_fall'), 0)} "
                   f"of days not already >= 10% down; events not already in such a fall: {a.get('fall10_within_60_not_already_in_fall')} of "
                   f"{a.get('n_known_not_already_in_fall')}). An event is known only on its day, so it is not an advance warning in itself.")
    rows = [z for z in es.get("rows", []) if "ret_1" in z]
    for lab, rx in OWNER_SHOCKS:
        g = [z for z in rows if re.search(rx, str(z.get("name", "")).lower())]
        k = [z for z in g if z.get("fall10_within_60") is not None]
        f = [z for z in k if z["fall10_within_60"]]
        # L34: events the owner named that fall before the index data (China 1996 on Sensex) or are too recent must be named, not dropped
        pre = [z for z in es.get("rows", []) if "ret_1" not in z and re.search(rx, str(z.get("name", "")).lower())]
        tail = ((f"; too recent to judge (under 60 sessions after): {len(g) - len(k)}" if len(g) > len(k) else "")
                + (f"; before this index's data, not counted: {', '.join(str(z['date']) for z in pre)}" if pre else ""))
        if not g:
            out.append(f"{indent}- {lab}: no event with price data{tail}.")
            continue
        out.append(f"{indent}- {lab}: {len(f)} of {len(k)} events followed by a >=10% fall within 60 sessions"
                   + (f" ({sum(bool(z.get('in_episode_already')) for z in f)} of them when the index was already >= 10% down)" if f else "")
                   + ("" if not f else ": " + "; ".join(f"{z['date']} {str(z['name'])[:50]} ({pct(z.get('min_60'))})" for z in f))
                   + (f"; not followed: {len(k) - len(f)}" if f and len(k) > len(f) else "") + tail + ".")
    # L34: Q6 asks what the indicators showed beforehand; the text pointed to a section that did not show it
    fw = [z["warning_count_before"] for z in rows if z.get("fall10_within_60") and z.get("warning_count_before") is not None]
    nw = [z["warning_count_before"] for z in rows if z.get("fall10_within_60") is False and z.get("warning_count_before") is not None]
    if fw and nw:   # no 'top indicators' list: the largest gaps of ~150 over a dozen events are large by construction
        out.append(f"{indent}What the indicators showed beforehand (IN-SAMPLE; {len(fw)} events followed by a fall are too few to test): the session "
                   f"before those events a median {np.median(fw):.0f} indicator families were on, against {np.median(nw):.0f} before the other events. "
                   "Per event: events.csv (indicators_on_before, warning_count_before).")
    return out


def now_beats_chance(wk, nb=None):
    """True only if the walk-forward warning count beat chance after SPLIT_DATE (random-timing lift p <= 0.05 / rules tested)
    AND its before-the-peak share beat its chance level (recall_pre_peak_chance_p <= 0.05: larger of random timing and other
    new highs) AND its lift was above the naive rule's. Anything else = no better than chance.
    L33: the lift's random-timing roll moves the count away from the price path, so a count with near-high votes (overheat,
    momentum, trend, internals) passes it on pure noise: picked warning counts passed 0.05/n in 4 of 58 noise runs (full reps;
    nominal <= 1.7%); every one of them was on before 70-100% of the later peaks against a chance level of 90-98%. With the
    before-the-peak test as well: 0 of 58; planted precursors keep their power (15/15, 11/11, 9/10 vs 15/15, 11/11, 10/10)."""
    if not wk or wk.get("lift_chance_p") is None or wk.get("lift_N60") is None or wk["lift_chance_p"] > 0.05 / max(1, wk.get("n_oos_rules") or 1):
        return False
    if wk.get("recall_pre_peak_chance_p") is None or wk["recall_pre_peak_chance_p"] > 0.05:
        return False
    return not (nb and nb.get("lift_N60") is not None and wk["lift_N60"] <= nb["lift_N60"])


def now_reading_text(wk, nb=None, on_now=None):
    """Chance level for today's warning reading (L27): the out-of-sample record of the warning count, in words that do not
    let a no-better-than-chance reading pass for an exit signal. L31: on_now = whether that picked count is on today, so a
    better-than-chance record is never read as today's alarm when the picked count is off."""
    sp = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    if wk and on_now is not None:
        return (now_reading_text(wk, nb) + f" The picked count ({wk['rule']}) is {'ON' if on_now else 'off'} today.")
    if not wk:
        return (f"No warning count passed the pre-registered selection on data to {SPLIT_DATE}, so there is no out-of-sample "
                "record behind this reading: it is NOT an exit signal.")
    t = (f"Its chance level: the warning count picked on data to {SPLIT_DATE} ({wk['rule']}) had a lift after it of "
         f"{'n/a' if wk.get('lift_N60') is None else '%.1f' % wk['lift_N60']}, which the same on/off pattern at random timing reached in "
         f"{'under 1%' if 0 < (wk.get('lift_chance_p') or 0) < 0.0095 else sp(wk.get('lift_chance_p'))} of tries; on before "
         f"{sp(wk.get('recall_pre_peak'))} of the later peaks against a chance level of {sp(wk.get('recall_pre_peak_chance'))}")
    if not now_beats_chance(wk, nb):
        _lf = (wk.get("lift_chance_p") is None or wk.get("lift_N60") is None                      # L34: name the test(s) it failed
               or wk["lift_chance_p"] > 0.05 / max(1, wk.get("n_oos_rules") or 1))
        _rf = wk.get("recall_pre_peak_chance_p") is None or wk["recall_pre_peak_chance_p"] > 0.05
        _nf = bool(nb and nb.get("lift_N60") is not None and wk.get("lift_N60") is not None and wk["lift_N60"] <= nb["lift_N60"])
        return t + (" - " + " and ".join(([("no better than chance" + (" (allowing for the %d rules tested after the split)" % wk["n_oos_rules"]
                                                                       if (wk.get("n_oos_rules") or 1) > 1 else ""))] if _lf else [])
                                         + (["not on before more of the later peaks than chance"] if _rf else [])
                                         + (["not above the naive rule (lift %.1f)" % nb["lift_N60"]] if _nf else []))
                    + ", so this reading is NOT an exit signal.")
    return t + (" - better than chance on that test" + (" (also after allowing for the %d rules tested after the split)" % wk["n_oos_rules"]
                if (wk.get("n_oos_rules") or 1) > 1 else "") + " and on the before-the-peak test, but with few later falls it is a caution to read with the trade results "
                "below, not an exit signal on its own.")
PROXY_NOTE = 'The index stands in for your portfolio: units are fractional index units (no tracking error, no whole-share rounding, dividends only where stated). In a simulation (24%/yr stock-specific risk) a 10-stock basket ended with the opposite sign to the index in about 1 in 10 random baskets, and about 1 in 4 when the index result was within 10% of zero (50 stocks: about 1 in 25 / 1 in 9). The other-index results (Nifty 500, Bank Nifty, Midcap 50) trade the same signal dates on those prices.'


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def answer_md(a, vd, r):
    """The owner's three questions answered first, in plain words (L05 + L06 merged). Evidence comes only from the
    out-of-sample results; full-sample descriptions are marked IN-SAMPLE."""
    r = r or {}
    sp = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    pp = lambda x: "n/a" if x is None else ("under 1%" if 0 < x < 0.0095 else f"{100 * x:.0f}%")   # L31/L33: a p never reads '0%' (full-reps floor 1/201 = 0.005)
    rs = lambda x: "n/a" if x is None else f"Rs {x:,.0f}"
    ws = a["warning_share_before_falls"] or {}
    L = ["### Answer first (plain words)", "",
         f"How to read this: the evidence below is OUT-OF-SAMPLE only. Rules were picked on data up to {SPLIT_DATE} and then judged on "
         "the falls and the trading that came after; leave-one-out picks a rule without each fall (and its overlapping neighbours) and "
         "checks that fall. Lines marked IN-SAMPLE describe all falls with hindsight and are not evidence.", ""]
    c, lo = a["oos_chosen_rule"], a["leave_one_out"]
    L.append("1. **Was any sign there before every fall?**")
    if c:
        _nb = a.get("naive_baseline_dd5")
        _ch = c.get("lift_chance_p") is not None and c["lift_chance_p"] <= 0.05
        _gt = bool(_nb) and c["lift_N60"] is not None and _nb["lift_N60"] is not None and c["lift_N60"] > _nb["lift_N60"]
        # L30: the lead line carries the pre-peak chance level and the fire count, and 'beat chance' allows for the rules tested
        # after the split (on pure noise the pick's p was <= 0.05 in several worlds and the lead read 'beat chance')
        _n = max(1, len({z["rule"] for z in (c, a.get("oos_chosen_single"), a.get("walk_forward_warning_k"), _nb) if z}))
        _rpp = c.get("recall_pre_peak_chance_p")
        _ln = _ch and c["lift_chance_p"] <= 0.05 / _n
        _bf = _ln and _rpp is not None and _rpp <= 0.05   # L33: same two tests as now_beats_chance()
        _lx = lambda v: "n/a" if v is None else "%.1f" % v
        L.append(f"   In short (out-of-sample): the sign picked on data to {SPLIT_DATE} was on before the peak of {sp(c['recall_pre_peak'])} of the "
                 f"{c['episodes']} later falls (chance level {sp(c.get('recall_pre_peak_chance'))}: "
                 f"{'above it' if _rpp is not None and _rpp <= 0.05 else 'not clearly above it'}; {c.get('fires')} separate fires); "
                 f"its lift ({_lx(c['lift_N60'])}; naive rule {_lx(_nb['lift_N60']) if _nb else 'n/a'}) "
                 + ("beat chance, also after allowing for the %d rules tested (a 5%% test: about 1 run in 30 with no real sign "
                    "read this in pure-noise test worlds), and" % _n if _bf else
                    ("beat random timing, also after allowing for the %d rules tested, but it was not on before more of the later "
                     "peaks than chance (a lift earned near highs or during the fall, not ahead of it), so it is not evidence on its "
                     "own, and" % _n if _ln else
                    ("beat chance on its own test only (random timing reached it in %s of tries; with %d rules tested one share that low "
                     "turns up by luck about %.0f%% of the time), so it is not evidence on its own, and" % (pp(c["lift_chance_p"]), _n, 100 * (1 - 0.95 ** _n))
                     if _ch else "did not beat chance and")))
                 + f" was {'above' if _gt else 'not above'} the naive rule's (details below)."
                 + (f" {c['episodes']} later falls are too few to settle the question either way." if c["episodes"] < 10 else "")
                 + (f" Leave-one-out (each fall held out in turn): on before the peak of {lo['held_out_caught']} of {lo['held_out_defined']} "
                    f"(chance about {lo.get('held_out_caught_by_chance') or 0:.1f}"
                    + (f"; falls after {SPLIT_DATE} alone: {lo['held_out_after_split_caught']} of {lo['held_out_after_split_defined']}, "
                       f"chance about {lo.get('held_out_after_split_by_chance') or 0:.1f}" if lo.get("held_out_after_split_defined") else "")
                    + ")." if lo.get("held_out_defined") else "")
                 + (" So, a sign before EVERY fall: "
                    + ("consistent with these few falls, not proven." if (c["recall_pre_peak"] == 1 and _bf and lo.get("held_out_defined")
                                                                          and lo["held_out_caught"] == lo["held_out_defined"])
                       else "not shown.")))
        L.append(f"   Out-of-sample: the rule picked on data to {SPLIT_DATE}, {c['rule']}{' (' + c['desc'] + ')' if c.get('desc') else ''}, was on before the peak in {sp(c['recall_pre_peak'])} "
                 f"of the {c['episodes']} later falls with data (on by the -10% mark in {sp(c['recall'])}); the same on/off pattern at random "
                 f"timing or before ordinary new highs, whichever is higher, would be on before {sp(c.get('recall_pre_peak_chance'))} "
                 f"(a share this high by luck: {pp(c.get('recall_pre_peak_chance_p'))}) (and by -10% in {sp(c.get('recall_chance'))}); it counts as evidence only if this share AND the lift "
                 f"below both beat chance (L36). After {SPLIT_DATE}, when it was on, "
                 f"{FALL_TXT} {sp(c['precision_N60'])} of the time, against {sp(c['base_rate_N60'])} on any day "
                 f"(lift {'n/a' if c['lift_N60'] is None else '%.1f' % c['lift_N60']}"
                 f"{'' if not c.get('lift_N60_ci95') else ', 95%% range %.1f-%.1f' % tuple(c['lift_N60_ci95'])}"
                 f"; the same on/off pattern at random timing reached that lift in {pp(c.get('lift_chance_p'))} of tries); "
                 f"{(c['false_alarms_per_year'] or 0):.1f} false alarms a year. It fired {c.get('fires')} times after {SPLIT_DATE}; with "
                 f"{c['episodes']} later falls, the true share caught before the peak could be anywhere in "
                 f"{'n/a' if not c.get('recall_pre_peak_ci95') or c['recall_pre_peak_ci95'][0] is None else '%.0f%%-%.0f%%' % tuple(100 * v for v in c['recall_pre_peak_ci95'])} (95%).")
    else:
        L.append(f"   Out-of-sample: no rule passed the pre-registered selection on data to {SPLIT_DATE}, so there is nothing to test after it.")
    nb = a.get("naive_baseline_dd5")
    lx = lambda v: "n/a" if v is None else "%.1f" % v

    def chk(z):   # L14: fire count, drop-one-fall lift and the naive bar to beat, next to every out-of-sample claim
        return (f"   Check on {z['rule']}: {z['fires']} separate fires after {SPLIT_DATE}, {sp(z['fire_precision_N60'])} of them followed by a fall "
                f"starting within 60 sessions; lift without the one fall that helps it most: {lx(z['lift_N60_drop_one_fall_min'])} "
                f"(that fall: peak {z['lift_N60_drop_one_fall_which'] or 'n/a'})."
                + f" When it first fired in a fall, the index was typically already {sp(z.get('median_fallen_at_fire'))} below the peak."
                + (f" Bar to beat, the naive rule 'already 5% below the 52-week high', same period: lift {lx(nb['lift_N60'])}, "
                   f"{(nb['false_alarms_per_year'] or 0):.1f} false alarms a year, on before the peak in {sp(nb['recall_pre_peak'])} of the "
                   f"{nb['episodes']} later falls (by the -10% mark in {sp(nb['recall'])}), typically already "
                   f"{sp(nb.get('median_fallen_at_fire'))} below the peak at its first fire." if nb else ""))
    if c:
        L.append(chk(c))
    rv = sorted({p for z in (c, a.get("oos_chosen_single"), a.get("walk_forward_warning_k")) if z for p in z["rule"].split(" ") if p in REVISED_VARIANTS})
    nlo = sum(1 for f in r.get("leave_one_episode_out", {}).get("folds", []) if any(p in REVISED_VARIANTS for p in (f.get("rule") or "").split(" ")))
    if rv or nlo:
        L.append(f"   CAUTION (look-ahead): {', '.join(rv) or 'none of the walk-forward picks'}"
                 f"{'' if not nlo else ' and %d leave-one-out pick(s)' % nlo} use NFCI / St Louis stress / excess bond premium, which "
                 f"are re-estimated over the full history at every release (latest vintage, data after {SPLIT_DATE} included): "
                 "their out-of-sample and leave-one-out readings are not fully out-of-sample.")
    n_oos = len({z["rule"] for z in (a.get("oos_chosen_rule"), a.get("oos_chosen_single"), a.get("walk_forward_warning_k"),
                                       a.get("naive_baseline_dd5")) if z})
    if n_oos:
        L.append(f"   {n_oos} rules are tested after {SPLIT_DATE} for this index (and the same again for the other index, which moves "
                 "almost in step, so it is not a second test): one 'random timing reached that lift' share at or below 5% among them "
                 f"turns up by luck about {100 * (1 - 0.95 ** n_oos):.0f}% of the time.")
    L.append(f"   Leave-one-out: the rule picked without each fall was on before the peak of {lo['held_out_caught']} of "
             f"{lo['held_out_defined']} held-out falls (the same rules at random timing or before ordinary new highs, whichever is higher: about "
             f"{lo.get('held_out_caught_by_chance') or 0:.1f}; a count this high or higher by luck: {pp(lo.get('held_out_caught_chance_p'))}"
             + ("" if lo.get("held_out_after_split_defined") is None else
                f"; of the falls after {SPLIT_DATE} alone: {lo['held_out_after_split_caught']} of {lo['held_out_after_split_defined']}, "
                f"chance level about {lo.get('held_out_after_split_by_chance') or 0:.1f}") + "); "
             f"on by the -10% mark: {lo.get('held_out_caught_by_minus10', 'n/a')} (chance level, same two controls: about {lo.get('held_out_caught_by_minus10_by_chance') or 0:.1f}).")
    L.append(f"   IN-SAMPLE description: {a['every_episode_count']} indicators were on at some point in the 60 sessions before every fall's peak. "
             f"Chance alone would give about {a['every_episode_expected_by_chance'] or 0:.0f}: an indicator that is on most days is 'there before every "
             f"fall' without telling you anything ({len(vd['every_episode_on_most_days'])} of them are on most days, "
             f"{len(vd.get('every_episode_on_over_25pct', []))} more on over 25% of days). Rare (on <= 25% of days) AND beating "
             f"a chance test (p <= 0.05 against BOTH the same indicator shifted at random by a year or more AND the same indicator before "
             f"other new highs that were not followed by a fall; every peak is a new high, so 'near a high' signs pass the first test on pure noise): "
             f"{', '.join(a['every_episode_rare_and_beats_chance']) or 'none'}. "
             f"Across all variants {vd['beat_chance_p05']} beat the chance test; about {vd['beat_chance_expected_by_luck']} would by luck alone. "
             f"Rare variants that still beat it with a 20- and a 40-session window instead of 60: {vd['beat_chance_all_windows']}"
             f" (on before every fall as well: {', '.join(vd['every_episode_rare_beat_chance_all_windows']) or 'none'})."
             + (f" The smallest p this test can give is {vd['chance_p_floor']}, so no single variant can pass a multiple-testing correction here."
                if vd["chance_p_floor_above_bonferroni"] else ""))
    wk = a["walk_forward_warning_k"]
    if wk and not wk.get("n_oos_rules"):   # integrator r4: same multiplicity allowance as the Q1 lead (L30)
        wk = dict(wk, n_oos_rules=max(1, n_oos))
    L.append("2. **How many signs were on together?**")
    L.append(f"   In short: the day before a fall's peak a median {sp(ws.get('peak-1'))} of the indicator families with data were on, "
             f"against {sp(a['warning_share_all_days_median'])} on an ordinary day (IN-SAMPLE). "
             + (f"The warning count picked on data to {SPLIT_DATE} ({wk['rule']}) {'beat' if now_beats_chance(wk, nb) else 'did not beat'} "
                "chance and the naive rule after it (out-of-sample, details below)." if wk else
                f"No warning count passed the selection on data to {SPLIT_DATE}, so there is no out-of-sample test of 'many signs together'."))
    if wk:
        L.append(f"   Out-of-sample: the warning count picked on data to {SPLIT_DATE}, {wk['rule']}{' (' + wk['desc'] + ')' if wk.get('desc') else ''}, was on {sp(wk['on_frac'])} of days after it; "
                 f"{FALL_TXT} {sp(wk['precision_N60'])} of the time it was on, against {sp(wk['base_rate_N60'])} on any day "
                 f"(lift {'n/a' if wk['lift_N60'] is None else '%.1f' % wk['lift_N60']}"
                 f"{'' if not wk.get('lift_N60_ci95') else ', 95%% range %.1f-%.1f' % tuple(wk['lift_N60_ci95'])}"
                 f"; at random timing that lift was reached in {pp(wk.get('lift_chance_p'))} of tries); "
                 f"{(wk['false_alarms_per_year'] or 0):.1f} false alarms a year; on before the peak in {sp(wk['recall_pre_peak'])} of the {wk['episodes']} later falls "
                 f"(at random timing or before ordinary new highs, whichever is higher: {sp(wk.get('recall_pre_peak_chance'))}).")
        L.append(chk(wk))
    else:
        L.append(f"   Out-of-sample: no warning count passed the pre-registered selection rule on data to {SPLIT_DATE}.")
    L.append(f"   IN-SAMPLE description: of the indicator families with data, a median {sp(ws.get('peak-20'))} were on 20 sessions before the peak, "
             f"{sp(ws.get('peak-1'))} the day before the peak and {sp(ws.get('mark5'))} at the -5% mark; on an ordinary day {sp(a['warning_share_all_days_median'])}. "
             f"Now: {sp(a['warning_share_now'])} of families on. This is a reading, not a forecast: the share was this high or higher on "
             f"{sp(a.get('warning_share_now_days_at_or_above'))} of past days. " + now_reading_text(
                 wk, nb, next((x["on"] for x in r.get("latest", []) if wk and x["name"] == wk["rule"]), None)) + " "
             f"Warning counts over all years (IN-SAMPLE; a count reads 'better than chance' only with its lift range above 1 AND the "
             f"before-the-peak chance test passed; {len(vd['warning_count_reads_as'])} counts tested at 5% each, so about "
             f"{0.05 * len(vd['warning_count_reads_as']):.0f} can pass by luck): "
             + "; ".join(f"{w['k']} {w['reads_as']}" for w in vd["warning_count_reads_as"]) + ".")
    L.append("3. **Would selling everything and rebuying have left more shares?** Honest test (rules chosen on data to "
             f"{SPLIT_DATE} only, traded only afterwards, next open, Zerodha charges, short-term tax with cess"
             f"{'' if not TAX_SURCHARGE else ' and %.0f%% surcharge' % (100 * TAX_SURCHARGE)}; Rs {PORTFOLIO_INR:,.0f} at the start). "
             + PROXY_NOTE)
    fmt = lambda v: "n/a" if v is None else "%+.1f%%" % v
    ht = a["honest_trade_after_split_open_short_qty_gain_pct_across_rules"]
    if ht:   # L27: one plain, number-bound lead line for question 3
        L.append("   In short (out-of-sample, after short-term tax and charges), against simply holding: " + "; ".join(
            f"{'the naive rule ' if x.get('is_naive_baseline') else ''}{nm} ended with more units under {x['rules_more_units']} of {x['rules']} "
            f"buy-back rules (median {x['median']:+.1f}% units, median {x.get('median_trips') or 0:.0f} round trips"
            + ("" if not x.get("random_timing") else f"; the same signal at random timing: median {x['random_timing']['median_of_medians']:+.1f}%, "
               f"matched or beaten in {sp(x['random_timing']['p_median_ge_observed'])} of tries")
            + ")"
            for nm, x in sorted(ht.items(), key=lambda kv: bool(kv[1].get("is_naive_baseline")))) + "."
            + (lambda pk: "" if not pk else f" So: on the median buy-back rule, {sum(x['median'] > 0 for x in pk)} of {len(pk)} rule(s) picked "
               f"in advance left more units than holding.")([x for x in ht.values() if not x.get("is_naive_baseline")]))
    for nm, x in sorted(ht.items(), key=lambda kv: bool(kv[1].get("is_naive_baseline"))):
        cs_ = x["same_qty_cash_saved_inr"]
        tag = " [bar to beat: the naive rule 'already 5% below the 52-week high', traded the same way]" if x.get("is_naive_baseline") else ""
        L.append(f"   - {nm}{tag} (from {x['start']}): units vs holding {x['min']:+.1f}% to {x['max']:+.1f}% across the {x['rules']} re-entry rules "
                 f"(median {x['median']:+.1f}%); {x['rules_more_units']} of {x['rules']} rules ended with more units; "
                 f"median {x.get('median_trips') or 0:.0f} round trips per rule. "
                 + (lambda z: "" if not z else (f"Chance level: the same on/off pattern at random timing after {SPLIT_DATE}, traded the same way, "
                                                f"gave a median of {z['median_of_medians']:+.1f}% (best tenth {z['p90_of_medians']:+.1f}%) and matched or "
                                                f"beat this median in {sp(z['p_median_ge_observed'])} of {z['reps']} tries. "))(x.get("random_timing"))
                 + ""
                 f"Same trades, median: pre-tax {fmt(x['median_pretax'])}; at today's law (20% + 4% cess on every trip) {fmt(x.get('median_curlaw'))}; "
                 f"both sides sold at the end so holding pays its deferred tax too (at the short-term rate) {fmt(x.get('median_after_exit_tax'))}; "
                 f"with long-term rules instead (LTCG after 12 months with the exemption and 31 Jan 2018 grandfathering; each exit restarts "
                 f"the clock) {fmt(x.get('median_ltcg'))}, both sides sold at the end {fmt(x.get('median_ltcg_after_exit_tax'))}; "
                 f"with 1.3%/yr dividends {fmt(x['median_div13'])}; with a 15% surcharge (income above Rs 1 crore) {fmt(x.get('median_surcharge15'))}. "
                 f"Your trade (rebuy the same quantity, keep the difference in cash): {rs(cs_['min'])} to {rs(cs_['max'])} (median {rs(cs_['median'])}; "
                 f"negative = cash you would have had to add). Rupee value of the extra units at the end: median {rs(x['value_extra_units_end_inr_median'])}. "
                 f"With cash earning {100 * CASH_RATE_ALT:.0f}% a year while out (interest taxed at {100 * CASH_TAX:.1f}%): median {fmt(x.get('median_cash6pct_taxed'))}. "
                 f"Missed-rebound cost (rebuying above the lowest close while out): median {rs(x.get('median_rebound_missed_inr'))}."
                 + (f" At the next close instead of the next open: median {x['median_close']:+.1f}% ({x['open_close_sign_flips']} of {x['rules']} rules change sign)."
                    if x.get("median_close") is not None else "")
                 + (f" Stress (0.15% slippage, worse of open/close, 1.3%/yr dividends forgone): median {x['stress_median']:+.1f}%, "
                    f"{x['stress_rules_more_units']} of {x['rules']} rules with more units." if x.get("stress_median") is not None else "")
                 + (f" {x['rules_out_at_end']} rule(s) were still in cash at the data end: counted as if rebought at the last close."
                    if x.get("rules_out_at_end") else ""))
        for k, o in (x.get("other_indices") or {}).items():
            L.append(f"     Same rule and signal dates on {EXTRA_INDEX_NAME.get(k, k)} (out-of-sample, from {o['start']}; next open, short-term tax with cess): median {o['median']:+.1f}% "
                     f"({o['min']:+.1f}% to {o['max']:+.1f}%), {o['rules_more_units']} of {o['rules']} rules ended with more units"
                     + (lambda z: "." if not z else (f"; chance level: the same on/off pattern at random timing on this index gave a median of "
                                                     f"{z['median_of_medians']:+.1f}% and matched or beat this median in "
                                                     f"{sp(z['p_median_ge_observed'])} of {z['reps']} tries."))(o.get("random_timing")))
    oth = {k for x in ht.values() for k in (x.get("other_indices") or {})}
    skp = r.get("backtest_other_indices_skipped") or {}
    why = lambda v: ("no data" if v.get("missing") else f"{v['sessions_without_bar']} sessions without a bar" if "sessions_without_bar" in v
                     else f"only {v.get('sessions_with_bar', 0)} sessions with a bar")
    if ht and not oth:   # L29: say so when no other-index line could be shown, instead of leaving the reader to look for it
        L.append("   - Nifty 500 / Bank Nifty / Midcap 50: no out-of-sample trade here ("
                 + ("; ".join(f"{EXTRA_INDEX_NAME.get(k, k)} skipped, {why(v)}" for k, v in skp.items())
                    or "no data, or history too short") + "), so the index line above is the only quantity result.")
    elif skp:
        L.append("   - Other indices not traded: " + ", ".join(f"{EXTRA_INDEX_NAME.get(k, k)} ({why(v)})" for k, v in skp.items()) + ".")
    if not [x for x in ht.values() if not x.get("is_naive_baseline")]:
        L.append("   - no rule passed the selection, so there is no honest trade test.")
    hb = a["hindsight_best_trade"]
    if hb:
        L.append(f"   Hindsight best (IN-SAMPLE: signal AND re-entry rule both picked after seeing all years, so not achievable in advance): "
                 f"{hb['signal']} with {hb['rule']}, {hb['qty_gain_pct']:+.1f}%. It is the best of {hb.get('pairs', 'n/a')} signal x re-entry pairs, "
                 f"of which {sp(hb.get('share_pairs_more_units'))} ended with more units; a best-of-many pick says nothing about a rule chosen in advance "
                 "(that is the honest test above).")
    L += ["   Short-term tax is charged on every exit gain while holding pays none until you sell. The 'both sides sold at the end' "
          "figure charges holding its deferred tax as well (like for like); the pre-tax figure is the upper bound. Dividends are ignored "
          "on both sides unless stated (being out costs about 1.2-1.5% a year of them, less after tax).",
          "   'Units' are units of the index (a stand-in for a 50-stock portfolio: fractional units, no tracking error, no whole-share rounding). "
          "A portfolio of mid/small caps or a few stocks falls and rebounds differently: read the other-index lines, where present, before "
          "applying this to your own holdings.", ""]
    es = r.get("event_study")
    if es and (es.get("summary", {}).get("all") or {}).get("n_known"):   # L31: the owner's named shocks, answered first too
        L.append("4. **Did the shocks you named (Covid, wars, missile and nuclear tests) give a warning?**")
        L += shock_lines(es, "   ")
        L += [""]
    return L


def bottom_line(h):
    """L31: the owner's questions across both indices in a few lines, before the data-status block: the two bases can
    disagree and the reader must not have to reconcile two Answer-first blocks on his own."""
    sp = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    L = ["## Bottom line (out-of-sample only; each index in detail below)", ""]
    for b, hb in h["bases"].items():
        a, wn = hb["answer"], hb["warning_count_now"]
        c, lo = a.get("oos_chosen_rule"), a.get("leave_one_out") or {}
        ht = a.get("honest_trade_after_split_open_short_qty_gain_pct_across_rules") or {}
        pk = [(nm, x) for nm, x in ht.items() if not x.get("is_naive_baseline")]
        _n = a.get("n_oos_rules") or max(1, len({z["rule"] for z in (c, a.get("oos_chosen_single"), a.get("walk_forward_warning_k"),
                                                                   a.get("naive_baseline_dd5")) if z}))
        _p = (c or {}).get("lift_chance_p")
        _rq = (c or {}).get("recall_pre_peak_chance_p")
        _bt = ("beat chance, also after allowing for the %d rules tested (a 5%% test: about 1 run in 30 with no real sign read this in "
               "pure-noise test worlds)" % _n if _p is not None and _p <= 0.05 / _n and _rq is not None and _rq <= 0.05 else
               "beat random timing but was not on before more of the later peaks than chance, so it is not evidence" if _p is not None and _p <= 0.05 / _n else
               "beat chance on its own test only, not after allowing for the %d rules tested" % _n if _p is not None and _p <= 0.05 else
               "did not beat chance")
        # L34: the coverage share and the lift test are two claims; 'was on before 50% (chance 27%) and beat chance' read as one
        _rp = (c or {}).get("recall_pre_peak_chance_p")
        sign = (f"the sign picked on data to {SPLIT_DATE} ({c['rule']}{' = ' + c['desc'] if c.get('desc') else ''}) was on before the peak of "
                f"{sp(c['recall_pre_peak'])} of {c['episodes']} later falls (chance level {sp(c.get('recall_pre_peak_chance'))}: "
                f"{'above it' if _rp is not None and _rp <= 0.05 else 'not clearly above it'}) and its lift {_bt}"
                + (f"; {c['episodes']} later falls are too few to settle it" if c["episodes"] < 10 else "")
                if c else "no sign passed the selection")
        _every = bool(c and c["recall_pre_peak"] == 1 and _p is not None and _p <= 0.05 / _n and _rq is not None and _rq <= 0.05   # L36: both tests, as the Q1 lead
                      and lo.get("held_out_defined")
                      and lo["held_out_caught"] == lo["held_out_defined"])
        ev, ed = hb.get("events") or {}, hb.get("events_all_days") or {}
        shk = (f" Shocks and other events: {ev['fall10_within_60']} of {ev['n_known']} followed by a >=10% fall within 60 sessions, against "
               f"{sp(ed.get('share_fall10_within_60'))} of ordinary days (item 4)." if ev.get("n_known") else "")
        _lp = lo.get("held_out_caught_chance_p")
        L.append(f"- {b.title()}: {sign}; leave-one-out caught {lo.get('held_out_caught', 'n/a')} of {lo.get('held_out_defined', 'n/a')} before the peak "
                 f"(chance about {lo.get('held_out_caught_by_chance') or 0:.1f}"
                 + ("" if _lp is None else f", a count this high by luck: {'under 1%' if _lp < 0.0095 else '%.0f%%' % (100 * _lp)}")
                 + (f"; falls after {SPLIT_DATE} alone: {lo['held_out_after_split_caught']} of {lo['held_out_after_split_defined']}, chance about "
                    f"{lo.get('held_out_after_split_by_chance') or 0:.1f}" if lo.get("held_out_after_split_defined") else "")
                 + "). So, a sign before EVERY fall: "
                 f"{'consistent with these few falls, not proven' if _every else 'not shown'}. Selling everything and rebuying (short-term tax, charges): "
                 + ("; ".join(f"{nm} median {x['median']:+.1f}% units vs holding, {x['rules_more_units']} of {x['rules']} buy-back rules ahead" for nm, x in pk)
                    or "no rule to trade") + "." + shk + f" Now: {sp(wn.get('share_now'))} of families on - {wn.get('reads_as', '')}")
    L += ["- Sensex and Nifty move almost in step after 2007, so two indices are not two independent tests; where they disagree the "
          "question is not settled. The index stands in for your portfolio (fractional units; a 10-stock basket can end with the "
          "opposite sign, see item 3).", ""]
    return L


def markdown(res, h):
    m = res["meta"]
    lim = str((pd.Timestamp(min(r["first_date"] for r in res["bases"].values())) + pd.Timedelta(days=365)).date())
    late = ", ".join(f"{k} ({v['first']})" for k, v in m.get("series_first_obs", {}).items() if v["first"] > lim) or "none"
    L = ["# Research-03: what came before every >=10% fall in the Indian market", "",
         f"Generated {m['generated_utc']}. {m['caution']}", "",
         *bottom_line(h),
         *([f"**WARNING: a base index's latest session is {m['base_last_session_age_days']} days old ({', '.join(f'{b} {a}' for b, a in m.get('base_last_session_age_days_by_base', {}).items())}).**", ""] if m["base_last_session_age_days"] > 5 else []),
         *(["**Last-session jumps not yet confirmed by a next session (check by hand; they feed the 'Now' reading): "
            + ", ".join("%s %s%% on %s" % (k, v["move_pct"], v["date"]) for k, v in m["unconfirmed_last_move"].items()) + ".**", ""]
           if m.get("unconfirmed_last_move") else []),
         *([f"**WARNING: requested but not analysed (missing, truncated or stale): {', '.join(m['bases_dropped'])}.**", ""] if m.get("bases_dropped") else []),
         f"Series: {m['series_counts']}. Missing: {', '.join(m['series_missing']) or 'none'}. Starting more than a year after the first index session (after {lim}): {late}. "
         f"From the cache (download failed): {', '.join(m['series_from_cache']) or 'none'}. "
         f"Not downloaded (budget spent or host timing out): {', '.join(m['series_not_downloaded']) or 'none'}. "
         f"Spliced onto cached older history: {', '.join(m['series_spliced']) or 'none'}. "
         f"Download much shorter than the cache (cache kept): {', '.join(m['series_shorter_than_cache']) or 'none'}. "
         f"Rows filled from the cache (head, holes or tail): {', '.join(f'{k} {v}' for k, v in m.get('series_cache_rows_filled', {}).items()) or 'none'}. "
         f"Download ends before the cache (source stopped updating?): {', '.join(m.get('series_behind_cache', [])) or 'none'}. "
         f"Download disagrees with the cache on common dates (rescaled/adjusted? not filled): {', '.join(m.get('series_cache_mismatch', [])) or 'none'}. "
         f"One-day spikes dropped from other series: {', '.join(f'{k} {len(v)}' for k, v in m.get('series_spikes_dropped', {}).items()) or 'none'}. "
         f"Equity-index 5-10% one-day moves undone next day, kept (check by hand; dates in results.json): {', '.join(f'{k} {len(v)}' for k, v in m.get('series_reversals_kept', {}).items()) or 'none'}. "
         f"Stale at the last session (indicators undefined there): {', '.join(m['series_stale_at_last_session']) or 'none'}. "
         f"Indicator variants tested: {m['grid']['single_variants']} singles in {m['grid']['families']} vote families "
         f"(+{m['grid']['warning_variants']} warning-count rules, {m['grid']['combos_per_base']} combinations per base). "
         f"Bonferroni at 5% over singles alone: p < {m['grid']['bonferroni_alpha_singles']:.5f}.", ""]
    for base, r in res["bases"].items():
        hb = h["bases"][base]
        dq = r["data_quality"]
        L += [f"## {base.title()} ({r['first_date']} to {r['last_date']})", "",
              f"Data quality: bad prints dropped (other index flat): {', '.join(dq['bad_prints_dropped_other_index_flat']) or 'none'}; "
              f"isolated spikes undone next day, dropped: {', '.join(dq.get('bad_prints_dropped', [])) or 'none'}; "
              f"spike-and-reversal days kept (check by hand): {', '.join(dq['suspect_spike_reversals_kept']) or 'none'}; "
              f"days moving > 15%: {', '.join(dq['days_abs_move_gt_15pct']) or 'none'}; "
              f"holes (no session for > 7 days): {', '.join(dq.get('gaps_gt_7d', [])) or 'none'}"
              + (f"; bad intraday lows replaced by min(open, close): {', '.join(dq['bad_lows_replaced'])}" if dq.get("bad_lows_replaced") else "")
              + (f"; bad opens replaced by the close: {', '.join(dq['bad_opens_replaced'])}" if dq.get("bad_opens_replaced") else "")
              + (f"; opens 7-12% beyond both closes kept (check by hand): {', '.join(dq['suspect_opens_kept'])}" if dq.get("suspect_opens_kept") else "")
              + (f"; intraday lows 10-20% below open and close kept (check by hand; dip limits fill on them): {', '.join(dq['deep_lows_kept'])}" if dq.get("deep_lows_kept") else "")
              + (f"; open = previous close (vendor fill), exits/rebuys there fill at the close: {dq['opens_replaced_by_close']} sessions" if dq.get("opens_replaced_by_close") else "")
              + (f"; opens or lows > 3 points from the other base index's (check by hand): {', '.join(dq['opens_lows_off_other_base'])}" if dq.get("opens_lows_off_other_base") else "")
              + (f"; cross-index check only from {dq['cross_index_check_from']}" if dq.get("cross_index_check_from") and dq["cross_index_check_from"] > r["first_date"] else "")
              + (f"; moves >= 5% reversed within 3 sessions where no cross-index check applies (check by hand): {', '.join(dq['suspect_reversals_unchecked'])}" if dq.get("suspect_reversals_unchecked") else "")
              + ("; **cross-index bad-print check OFF (other base index missing)**" if dq.get("cross_index_check") is False else "")
              + "".join(f"; {EXTRA_INDEX_NAME.get(k, k)}: {sum(len(q.get(kk) or []) for kk in ('bad_prints_dropped', 'bad_lows_replaced', 'bad_opens_replaced'))} prices repaired, "
                        f"{sum(len(q.get(kk) or []) for kk in ('suspect_opens_kept', 'deep_lows_kept', 'suspect_reversals_unchecked'))} kept for checking by hand (dates in results.json other_index_data_quality), "
                        f"{len(q.get('gaps_gt_7d') or [])} holes" for k, q in (r.get("other_index_data_quality") or {}).items() if any(q.values()))
              + (f"; other indices not traded: {', '.join(r['backtest_other_indices_skipped'])}" if r.get("backtest_other_indices_skipped") else "") + ".", "",
              *answer_md(hb["answer"], hb["verdict"], r),
              f"### Q1 episodes (split at >=10% rallies): {len(r['episodes_legs'])}; without splitting: {len(r['episodes_full'])}", "",
              "| id | peak | -10% | trough | depth | speed | recovered | context |", "|---|---|---|---|---|---|---|---|"]
        for e in r["episodes_legs"]:
            L.append(f"| {e['id']} | {e['peak_date']} | {e['breach10_date']} | {e['trough_date']} | {e['depth_pct']}% | {e['speed']} | {e['recover_date'] or 'not yet'} | {(e['context_events'] or '')[:90]} |")
        L += ["", "### Q3/Q3b common signs (IN-SAMPLE): coverage in the 60 sessions before the peak (top 15, ranked by the chance test, then coverage lift vs ordinary days)", "",
              "Coverage = share of falls where the indicator was on at least once in the 60 sessions up to the peak (not after it). Chance coverage = "
              "what the same indicator scores with its dates shifted at random by a year or more (no link to the falls), i.e. on ordinary days. "
              "Coverage lift = coverage / chance coverage. An indicator that is on most days scores near 100% either way, so a high coverage means "
              "little unless it beats chance and is rare. Indicators with data in fewer than 5 falls are ranked last.", "",
              "| indicator | family | coverage | before -5% | chance coverage | coverage lift | chance p | on % of days | day lift N60 | beats chance? |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in r["coverage"][:15]:
            ok = "yes" if c["beats_chance"] else ("no: on most days" if (c["on_frac"] or 0) > 0.5 else ("no: on > 25% of days" if (c["on_frac"] or 0) > 0.25 else "no"))
            L.append(f"| {c['name']} | {c['family']} | {pct(c['coverage_pre_peak'],0)} of {c['episodes_defined']} | {pct(c['coverage_pre_mark5'],0)} | "
                     f"{pct(c['chance_coverage'],0)} | {c['coverage_lift']} | {c['chance_p']} | {pct(c['on_frac'],0)} | {c['lift_N60']} | {ok} |")
        pe = r["present_every_episode"]
        L += ["", f"On before EVERY episode (window up to the peak, >= 5 episodes with data): {len(pe['window_pre_peak'])} variants "
                  f"(expected by chance about {(pe['expected_by_chance_window_pre_peak'] or 0):.0f}): {', '.join(pe['window_pre_peak'][:20]) or 'none'}.",
              f"Combinations (AND/OR of 2-3, on <= 25% of days) present before every episode (up to the peak): {r['combos_in_every_episode']['count']} of {r['combos_in_every_episode']['of_candidates']} "
              f"({r['combos_in_every_episode'].get('count_if_window_runs_to_minus10', 'n/a')} if the window ran to the -10% mark). "
              "There is no chance estimate for combinations; with this many candidates many are present every time by luck, so this count is not evidence on its own.", ""]
        for ty, t in r["types"].items():
            L.append(f"- {ty} ({t['episodes']} episodes; ranked like the table above; chance = the same indicator at random timing or before "
                     f"other new highs, whichever is higher; {t.get('beat_chance', 'n/a')} of {t.get('tested', 'n/a')} variants beat it, about "
                     f"{0.05 * (t.get('tested') or 0):.0f} would by luck alone): "
                     + ", ".join(f"{z['name']} {pct(z['coverage_pre_peak'],0)} (chance {pct(z.get('chance_coverage'),0)}, on {pct(z['on_frac'],0)} of days"
                                 f"{', beats chance' if z.get('beats_chance') else ''})" for z in t["top"][:8]))
        L += ["", "### Warning count (families on; one vote each; full sample, IN-SAMPLE)", "",
              "| rule | on before the peak | on by -10% | lift N60 (95% CI) | precision | base | false exits/yr (debounced: a rule on most days shows ~0) | median lead to -10% (sessions) | on % |",
              "|---|---|---|---|---|---|---|---|---|"]
        for w in hb["warning_count"]:
            ci = w["lift_ci95"]
            L.append(f"| {w['k']} | {pct(w['recall_pre_peak'],0)} | {pct(w['recall'],0)} of {w['episodes']} | {w['lift_N60'] if w['lift_N60'] is not None else 'n/a'} ({', '.join(f'{v:.2f}' for v in ci) if ci else 'n/a'}) | {pct(w['precision_N60'])} | {pct(w['base_rate_N60'])} | {w['false_alarms_per_year']} | {w['median_lead_vs_breach']} | {pct(w['on_frac'],0)} |")
        wc = hb["warning_count_now"]
        wn = next((w for w in hb["warning_count"] if math.isfinite(wc["count"]) and w["k"] == f"warn_{int(wc['count'])}"), None)
        L += ["", f"Now ({wc['date']}): {wc['count']:.0f} of {wc['families_with_data']} families on. This is a reading, not a forecast: "
              f"at least this many were on on {pct(wc.get('days_at_or_above'), 0)} of past days." + (
              f" IN-SAMPLE: in the past, on days with >= {int(wc['count'])} families on, {FALL_TXT} {pct(wn['precision_N60'])} of the time "
              f"(any day: {pct(wn['base_rate_N60'])}); the rest were false alarms." if wn and wn["precision_N60"] is not None else "")
              + " " + now_reading_text(hb["answer"]["walk_forward_warning_k"], hb["answer"]["naive_baseline_dd5"], next(
                  (x["on"] for x in r.get("latest", []) if hb["answer"]["walk_forward_warning_k"]
                   and x["name"] == hb["answer"]["walk_forward_warning_k"]["rule"]), None)), "",
              "### Q7 walk-forward and leave-one-episode-out", "",
              f"Chosen on <= {SPLIT_DATE} ({r['walk_forward']['episodes_in_sample']} episodes, {r['walk_forward']['candidates']} candidates, pool from pre-split data only): {r['walk_forward']['chosen']}."]
        if r["walk_forward"].get("top_in_sample_near_copies_skipped"):
            L.append(f"(Top list de-duplicated: {r['walk_forward']['top_in_sample_near_copies_skipped']} near-copies sharing an indicator with a "
                     "higher-ranked entry are not listed.)")
        for t in r["walk_forward"]["top_in_sample"][:5]:
            L.append(f"- {t['rule']}: in-sample lift {t['is_lift']}, on before the peak {pct(t['is_recall'],0)}; after {SPLIT_DATE[:4]} on before the peak in {pct(t['oos']['recall_pre_peak'],0)} "
                     f"and by -10% in {pct(t['oos']['recall'],0)} of {t['oos']['episodes_defined']}, "
                     + (f"lift {r4(t['oos']['N60']['lift'])}" if t['oos']['N60']['lift'] is not None else "never on after the split"))
        ts = r["walk_forward"].get("top_singles_in_sample") or []
        if ts:
            L.append("Best single indicators in-sample (only the first is the walk-forward pick; the others are shown so that near-copies above "
                     "do not hide them, not as picks): " + "; ".join(
                         f"{z['rule']} (in-sample lift {z['is_lift']}; after the split on before the peak in {pct(z['oos_recall_pre_peak'],0)} of "
                         f"{z['oos_episodes']}, lift {z['oos_lift_N60'] if z['oos_lift_N60'] is not None else 'n/a'})" for z in ts))
        lo = r["leave_one_episode_out"]
        L += [f"Leave-one-episode-out (overlapping neighbour legs held out too): the rule chosen without each episode was on before the peak of "
              f"{lo['held_out_caught']} of {lo['held_out_defined']} held-out episodes (chance level about {lo.get('held_out_caught_by_chance') or 0:.1f}; "
              f"a count this high by luck: {pct(lo.get('held_out_caught_chance_p'), 0)}) (by the -10% mark: {lo.get('held_out_caught_by_minus10', 'n/a')}).", "",
              f"Walk-forward picks traded only after {SPLIT_DATE} (the only quantity result free of selection hindsight; next open, short-term tax; units vs holding; same-quantity cash):"]
        rtc = r.get("backtest_walk_forward_oos_random_timing", {})
        for nm, d in hb.get("walk_forward_trade_after_split", {}).items():
            z = rtc.get(nm)
            L.append(f"- {nm}: " + "; ".join(f"{rl} {b['qty_gain_pct']:+.1f}% ({b['trips']} trips, Rs {b['cash_saved_if_same_qty_inr_total'] or 0:,.0f})"
                                            for rl, b in d.items() if b.get("qty_gain_pct") is not None)
                     + ("" if not z else f". Chance level: the same on/off pattern at random timing, median of the 9 rules {z['median_of_medians']:+.1f}% "
                        f"(best tenth {z['p90_of_medians']:+.1f}%); this pick's median matched or beaten in {pct(z['p_median_ge_observed'], 0)} of {z['reps']} tries."))
        L += ["", "### Q5 exit-and-rebuy over the whole history (IN-SAMPLE: signals scored on the same years they trade; quantity vs holding; short-term tax case, next open)", "",
              "IN-SAMPLE, for description only: the signals are every warning count, the top 5 singles by full-sample lift and the walk-forward picks, "
              "all traded over the whole history, and the best of 9 re-entry rules is picked after the fact. The honest test is in the answer above.", ""]
        wfn = {r["walk_forward"].get(k) for k in ("chosen", "chosen_single", "chosen_warning_k")} - {None}
        onf = {s["name"]: s["on_frac"] for s in r["indicators"]}
        for nm, b in hb["backtest_signals"].items():
            o = b["open_short"]
            tag = "walk-forward pick, traded from the start" if nm in wfn else ("warning count" if nm.startswith("warn_") else "HINDSIGHT pick: top lift over all years")
            if not o["trips"]:
                L.append(f"- {nm} [{tag}]: never fired after the start (on {pct(onf.get(nm), 0)} of days), so nothing to compare.")
                continue
            L.append(f"- {nm} [{tag}]: best re-entry (hindsight) {b['best_rule']}: units {o['qty_gain_pct']:+.1f}% vs holding, {o['trips']} trips ({o['trips_fewer_units']} ended with fewer units), "
                     f"out {o['time_out_pct']:.0f}% of the time; extra units worth Rs {o['value_extra_units_end_inr'] or 0:,.0f} at the end "
                     f"(Rs {o['value_extra_units_next_peak_inr'] or 0:,.0f} at the next peaks; same-quantity rebuy would have pocketed Rs {o['cash_saved_if_same_qty_inr_total'] or 0:,.0f}); "
                     f"tax Rs {o['tax_paid_inr'] or 0:,.0f}, charges Rs {o['charges_inr'] or 0:,.0f}; median fall avoided {'n/a' if o['median_fall_avoided_pct'] is None else '%.1f%%' % o['median_fall_avoided_pct']}, "
                     f"median rebound missed {'n/a' if o['median_rebound_missed_pct'] is None else '%.1f%%' % o['median_rebound_missed_pct']}; "
                     f"LTCG case {b['open_ltcg']['qty_gain_pct']:+.1f}%, pre-tax {b['open_pretax']['qty_gain_pct']:+.1f}%, slippage 0.15% {b['open_short_slip15bp']['qty_gain_pct']:+.1f}%, "
                     f"cash at {100 * CASH_RATE_ALT:.0f}% taxed at {100 * CASH_TAX:.1f}% {b['open_short_cash6pct']['qty_gain_pct']:+.1f}%; "
                     f"with 1.3%/yr dividends {b['best_rule_open_short_div13']:+.1f}%; median of the 9 rules {b['median_all_rules_open_short']:+.1f}%"
                     + (" (the sign flips between the taxed and pre-tax views)." if b["sign_depends_on_tax_view"] else "."))
        L.append(f"Share of all {r['backtest_grid']['count'] // 2} signal x re-entry combinations (next open) that ended with more units: {pct(hb['backtest_grid_share_positive_open_short'],0)} (IN-SAMPLE). "
                 "Best-of-9 re-entry numbers are chosen in hindsight.")
        es = r.get("event_study")
        if es:
            a = es["summary"]["all"]
            L += ["", "### Q6 shock events", "", f"{a['n']} events with price data; {a['fall10_within_60']} of {a['n_known']} were followed by a >=10% fall within 60 sessions "
                  f"({pct(a['share_fall10'],0)}); leaving out events that came when the index was already >= 10% down: {a['fall10_within_60_not_already_in_fall']} of {a['n_known_not_already_in_fall']}. "
                  f"Median move after 1/5/20/60 sessions: {pct(a['median_ret_1'])}, {pct(a['median_ret_5'])}, {pct(a['median_ret_20'])}, {pct(a['median_ret_60'])}.", ""]
            for c, g in es["summary"]["by_category"].items():
                L.append(f"- {c}: {g['n']} events, {g['fall10_within_60']} followed by a 10% fall, median 20-session move {pct(g['median_ret_20'])}")
            fl = es["summary"].get("events_followed_by_fall10", [])
            L += ["", "Events followed by a >=10% fall within 60 sessions: " + ("; ".join(f"{z['date']} {z['name'][:60]} ({pct(z['min_60'])})" for z in fl) or "none")
                  + ". Every event with its 1/5/20/60-session move is in events.csv.", ""] + shock_lines(es)
        L.append("")
    cc = res.get("historian_crosscheck")
    if cc:
        L += ["## Cross-check vs the historian's falls_history.csv", ""]
        for k, t in cc.items():
            L.append(f"- {k}: code episodes without a historian match: {', '.join(t['code_unmatched']) or 'none'}; historian rows without a code match: "
                     + (", ".join(f"{x['id']} ({x['reason']})" for x in t["historian_unmatched"]) or "none"))
    L += ["", "## Gaps", ""] + [f"- {g}" for g in GAPS] + ["", "## Assumptions", ""] + [f"- {a}" for a in m["assumptions"]]
    return "\n".join(L) + "\n"


def csv_bytes(rows, cols=None):
    if not rows:
        return b""
    df = pd.DataFrame(rows)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return df.to_csv(index=False).encode()


ASSUMPTIONS = [
    "Episodes on daily closes (close-to-close); primary set = legs split at >= 10% rallies; 'full' = peak to new high.",
    "Signal on day t uses data known at India close t; US/European/commodity/FX series from the previous US session; FRED with publication lags (SERIES).",
    "Precision label (brief, L14): a >= 10% fall starts (episode peak) within N sessions, or has started and not yet reached -10%. Used for precision, lift, false alarms, the bootstrap and the selection rule; in-sample selection labels use only falls whose -10% mark is on or before SPLIT_DATE. Secondary: precision_fwd10 / lift_fwd10 = close falls >= 10% below the signal-day close within N (also credits days inside a fall already under way).",
    "Robustness (L14): lift_N60_drop_one_fall_min = lift with the fall that helps most removed (its [peak-120, end] cluster block); lift_N60_ex_2008_2020 = lift without calendar 2008 and 2020; chance_p_win20 / win40 = the coverage chance test with 20- and 40-session windows; beats_chance_all_windows needs p <= 0.05 at 20, 40 and 60.",
    "Recall: the variant was on at least once from 60 sessions before the peak to the session before the -10% mark (>= 50% of the window with data). 'On before the peak' (recall_pre_peak, the owner's question) counts only a first 'on' at or before the peak close; the common-sign coverage, the every-episode lists and the combination counts also stop at the peak.",
    "Common signs are ranked: data in < 5 episodes last; then rare (on <= 25% of days) variants beating the chance test (p <= 0.05, where p = the larger of the circular-shift p, shifted within the indicator's own data span, and the p against the same indicator before other new running highs that were not followed by a fall: every peak is a new high, so 'near a high' signs pass the shift test on pure noise; L12/L13); then coverage lift vs ordinary days (coverage before falls / chance coverage).",
    "Answer first uses only out-of-sample evidence: the walk-forward picks (chosen on data to SPLIT_DATE, pool built from pre-split sessions) scored and traded after SPLIT_DATE, and leave-one-out; full-sample figures are labelled IN-SAMPLE.",
    "Fires are debounced: on after >= 5 sessions not on. False alarms per year = fires with no fall starting within N sessions (and not inside a fall short of -10%), per defined year.",
    "Lift CI: circular block bootstrap over sessions (250-session blocks). Recall CI: Wilson over episodes. Coverage chance: circular time shifts (>= 1 year) and other new highs as controls (highs_null). Out-of-sample chance levels (recall_pre_peak_chance, lift_chance_p) roll the rule's own after-split path at random (>= 250 sessions); the leave-one-out chance count is the expected number of held-out falls caught, per fold the larger of random timing and the same window before other new running highs (L13/L25), with a Poisson-binomial p; the out-of-sample before-peak chance is also the larger of the two. Trade chance level: the pick's after-split on/off path rolled at random (>= 250 sessions) and traded under the same 9 rules (backtest_walk_forward_oos_random_timing, L25); the other-index lines use the first OTHER_NULL_REPS of the same rolled paths on that index's prices (random_timing inside backtest_walk_forward_oos_other_indices). Today's warning reading is always shown with the share of past days at or above it and the out-of-sample chance level of the warning count; when that count did not beat chance (or the naive rule) the reading is labelled 'NOT an exit signal'.",
    "Combinations: AND/OR of 2-3 variants from a pool of <= 50 chosen without labels (on 2-40% of days, data on >= 40% of sessions); a combo is defined where all parts are.",
    "Selection rule (walk-forward and leave-one-out): on 1-25% of days, >= 500 days, >= 3 episodes, on BEFORE THE PEAK (at least once in the 60 sessions up to the peak close) in >= 60% of the training falls; an AND combination may not drop a training fall that one of its parts caught on its own (pre-run change r3, L23: made before any real data was seen); maximise lift at N=60 on the brief's label. A fall counts as caught (selection gate, leave-one-out, every-episode counts) only if the signal was on by the market top; 'by the -10% mark' figures are secondary (L12/L14).",
    "Warning share rules (warnshare_40..80, L12): families on / families with data >= 40..80% (defined where >= 8 families have data), so the rule keeps one meaning while families come online; warn_k needs k families whatever the number with data.",
    "Trade: index as a portfolio proxy with fractional units; sell everything at the next open after a fire (close variant: next close); rebuy with all cash; a new exit needs a new fire.",
    f"Re-entry rules (decided at a close, bought at the next session; sessions counted from the exit session): n20/n60 rebuy 20/60 sessions after the exit. sma50/sma200/ivix_lt20: the index must first close below the average (India VIX >= 20) on or after the exit day, then close back above it (VIX below 20) -> rebuy the next session; if it never closes below within {ARM} sessions of the exit, or has no data at the exit, rebuy {ARM + 1} sessions after the exit (India VIX starts in 2008, so before that ivix_lt20 is a plain {ARM + 1}-session rule); if it never comes back within {NEVER} sessions of turning, rebuy then; days without data neither arm nor trigger. dip5/dip10: a limit buy 5%/10% below the exit price from the session after the exit, filled when the index intraday low reaches it (at the open if it opens below; at the limit when the open is a vendor fill or a flat bar); fb120 = otherwise rebuy 121 sessions after the exit, nofb = stay out (cash valued at the last close). The index low is not a basket of 50 limit orders, so dip fills are optimistic; a close-triggered dip variant (open_short_dipclose) is reported as a sensitivity. signal_off: rebuy after the signal has been off for {DEBOUNCE} closes in a row (no data counts as off), so a return is a fresh fire (L18); a rebuy whose off-run included sessions without data is labelled signal_off_no_data (L29). Fresh fires while out are not acted on (fires_while_out); rebuy_reason gives the rule or fallback used.",
    "A run that ends in cash (no rebuy before the data end) is valued as if rebought at the last close; that open trip counts in the owner's same-quantity cash, the time out and the dividends forgone (L17).",
    "Fall avoided and missed rebound are measured from the lowest CLOSE the trade stood aside from (the exit day's close only after an open exit, the rebuy day's close only for a close rebuy), floored at the rebuy price; rebound_missed_inr = extra units a rebuy at that close would have bought, valued at the rebuy price. The intraday-low versions are kept as *_low_pct.",
    "Other indices (Nifty 500, Bank, Midcap 50) trade each base's signal dates (Sensex and Nifty picks alike; L29) on their own prices, cleaned like the bases, in-sample and after the split (backtest_walk_forward_oos_other_indices); Yahoo history for them starts ~2007 at best (first dates in meta.series_first_obs).",
    "Whole shares: with Rs 50,000 a scrip (Rs 25 lakh / 50), a +g% unit gain buys an extra share only where the share price is below g x Rs 50,000; on a Nifty-like price mix a +5% gain is about +3% in whole shares, +2% about +0.6% and a -5% loss about -8% (losses round down too); the rest, about 1-3% of the value, stays as uninvested cash (wealth is the same at the trade; the share count is not). The owner's literal trade (same quantity back, keep the cash) has no rounding (L26).",
    "Tax is settled at each sale (a same-FY loss refunds at once). Real advance tax / refunds come later; this timing helps or hurts by at most the tax amount x the move between the two sales (small).",
    f"Charges: Zerodha delivery 2026 schedule on all years (STT 0.1% each side, exchange 0.00307%, SEBI, 18% GST, stamp 0.015% on buys, DP Rs 15.34 x {N_SCRIPS} scrips per exit); slippage 0.05% a side (stress 0.15%).",
    "Tax default ('short'): every exit gain is STCG at 15% (sales before 23 Jul 2024) or 20% (from 23 Jul 2024), as the owner specified; actual law was 10% from 1 Oct 2004 to 31 Mar 2008 and slab rates (up to 30%) before, so in-sample trips before Apr 2008 use a stand-in rate. 'curlaw' case: today's 20% + 4% cess on every year (what the same trades would cost now). Losses set off within the FY, carried forward 8 years (needs a return filed by the due date); tax settled at each sale as the change in the FY liability (in practice paid as advance tax later: conservative for the exit).",
    f"Cess is added to every taxed case by FY of the sale (2% from FY2004-05, 3% from FY2007-08, 4% from FY2018-19; history before 2018 unverified); surcharge {TAX_SURCHARGE:.0%} on all years (CRASH_SURCHARGE, alias CRASH_TAX_SURCHARGE; 10% above Rs 50 lakh total income, 15% above Rs 1 crore, capped at 15% on these gains): owner to set from his own income. So 20% STCG = {20 * (1 + TAX_SURCHARGE) * 1.04:.2f}% effective. Cases: open_short_nocess (statutory rates, no cess), open_short_sc15 and the walk-forward 'with a 15% surcharge' median (income above Rs 1 crore).",
    "LTCG exemption (Rs 1 lakh FY2018-19..2023-24, Rs 1.25 lakh from FY2024-25) is assumed fully available to this portfolio (other long-term gains in the year would use it up). Exempt LTCG under s.10(38) (1 Oct 2004 - 31 Mar 2018) does not absorb short-term losses, and long-term losses then are not carried forward (conservative reading; owner to confirm).",
    "qty_gain_after_exit_tax_pct: both legs sold at the last close, so holding pays its deferred tax too (like for like); qty_gain_pct alone taxes only the strategy's exits.",
    "Tax 'actual' (sensitivity): starting lot bought 3 years before the start at the start price (cost50: half of it), so the first exit is LTCG; STCG 30%/10%/15%/20% and LTCG 10%/0%/10%/12.5% by period; Rs 1 lakh / 1.25 lakh exemption; 31 Jan 2018 grandfathering at that day's high; Oct 2004-Mar 2018 long-term gains were exempt, so long-term losses from then are neither set off nor carried forward; an exit resets the holding period.",
    "Pre-tax view reported because tax on a gain is deferred, not avoided, by holding.",
    "Hindsight in the design: the families, thresholds, horizons, the 10% definition and the 2015 split were chosen in 2026 knowing every episode, and several [lit] indicators were published after episodes they are scored on (EBP 2012, EPU 2016, GPR 2018-22, Sahm rule 2019). Walk-forward removes selection on outcomes WITHIN this grid, not the hindsight that built it: read out-of-sample numbers as an upper bound for what a 2015 investor could have done.",
    "Leave-one-out holds out each leg together with neighbouring legs whose windows overlap it; the combination pool for leave-one-out is label-free but uses full-sample on-rates.",
    "Follow-on legs: a leg that starts below the prior high (peak_below_prior_high_pct > 0) has a 60-session pre-peak window that can contain the previous leg's fall, so 'already in a falling market' indicators earn recall there; median_dd_from_high_at_fire shows how far below the running high the first fire came.",
    f"Portfolio Rs {PORTFOLIO_INR:,.0f} at the start. Size enters only through the fixed DP charge (Rs {DP} x {N_SCRIPS} scrips per exit = {100 * DP * N_SCRIPS / PORTFOLIO_INR:.3f}% of the starting value; 0.153% at Rs 5 lakh with 50 scrips, 0.008% at Rs 1 crore) and the LTCG exemption ('actual' case); every other charge and the short-term tax scale with value, so the units result is otherwise the same at any size. Not modelled: tracking error of a real basket vs the index (L21 simulation, 24%/yr stock-specific risk: a 10-stock basket ended with the opposite sign to the index proxy in ~10% of random baskets and ~23% when the proxy was within 10%; ~4% / ~11% with 50 stocks), whole-share rounding, one contract note per scrip. Impact cost at this size in Nifty 50 stocks is within the 0.05% slippage, not in midcaps. Cash earns 0% while out ({100 * CASH_RATE_ALT:.0f}% as sensitivity, the interest taxed at slab {100 * CASH_TAX:.1f}% (CRASH_CASH_TAX) when credited, also after the last exit of a run that ends in cash). Dividends are ignored for both legs in the main figures; the '1.3%/yr dividends' figures charge the exiter the gross dividends forgone while out (since FY2020-21 dividends are taxed at slab, so the net loss is nearer 0.9%/yr).",
    "Breadth: public daily archive (stocks listed in 2026), survivorship-biased, from 2020-09 (+ raw_ohlc_hist where present); 200-day breadth starts ~mid-2021.",
    "Events: weekend/after-hours dates map to the next India session; returns are from the last close before the event date; pre-1997 rows are listed without price stats.",
]


def probe(frames, status, priv):
    """CRASH_PROBE=1: per series status, rows, first/last date, long gaps, >15% moves, flat OHLC bars and fetch
    seconds. Counts and dates only (no values) in the public log; probe.json goes to the private repo."""
    out = {}
    for k in SERIES:
        df = frames.get(k)
        r = {"status": status.get(k), "seconds": FETCH_INFO["seconds"].get(k)}
        if df is not None and len(df):
            idx = df.index
            gaps = np.diff(idx.values).astype("timedelta64[D]").astype(int) if len(idx) > 1 else np.array([])
            c = df["close"].to_numpy(float)
            r.update(rows=len(df), first=str(idx[0].date()), last=str(idx[-1].date()), cols=len(df.columns),
                     gaps_gt_10d=int((gaps > 10).sum()), gaps_gt_45d=int((gaps > 45).sum()))
            if SERIES[k][0] == "yahoo" and len(c) > 1:
                r["moves_gt_15pct"] = int((np.abs(c[1:] / c[:-1] - 1) > 0.15).sum())
                if {"open", "high", "low"} <= set(df.columns):
                    o, h, l = (df[x].to_numpy(float) for x in ("open", "high", "low"))
                    flat = (o == c) & (h == c) & (l == c)
                    r["flat_ohlc"] = int(flat.sum())
                    r["flat_ohlc_last"] = str(idx[flat][-1].date()) if flat.any() else None
                    r["open_eq_prev_close"] = int((np.abs(o[1:] / c[:-1] - 1) < 1e-7).sum())
        out[k] = r
        log(f"probe {k}: " + ", ".join(f"{a}={b}" for a, b in r.items()))
    for b, key in BASES.items():
        if key not in frames or len(frames[key]) < MIN_BASE_SESSIONS:
            log(f"::warning::probe: base {b} has {len(frames.get(key, [])) if key in frames else 0} sessions")
    rep = {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"), "series": out, "fetch_info": FETCH_INFO}
    data = to_json(rep)
    if os.environ.get("CRASH_OUT"):
        os.makedirs(os.environ["CRASH_OUT"], exist_ok=True)
        with open(os.path.join(os.environ["CRASH_OUT"], "probe.json"), "wb") as f:
            f.write(data)
    if priv is not None:
        priv.put_bytes(f"{OUT_DIR}/probe.json", data, "crash study: fetch probe")
    return 0


def main():
    t0 = time.time()
    priv = None
    if not os.environ.get("CRASH_LOCAL_DATA"):
        from private_repo import PrivateRepo
        priv = PrivateRepo()
        os.environ.pop("SECRETS_REPO_PAT", None)   # the token now lives only in priv: not in the env seen by yfinance/urllib3 or child processes
        if not priv.ok:
            log("No private-repo access: nothing to do.")
            return 0
    frames, status = load_series(priv)
    counts = {s: sum(1 for v in status.values() if v == s) for s in sorted(set(status.values()))}
    log(f"Series: {len(frames)} loaded of {len(SERIES)} ({counts})")
    log(f"Fetch: {sum(FETCH_INFO['seconds'].values()):.0f}s, skipped {len(FETCH_INFO['skipped'])}, "
        f"spliced {len(FETCH_INFO['spliced'])}, shorter than cache {len(FETCH_INFO['short_vs_cache'])}")
    if PROBE:
        return probe(frames, status, priv)
    # A requested base that is missing or shorter than MIN_BASE_SESSIONS (truncated download, no cache) stops the run
    # BEFORE anything is written, so last good outputs are never replaced by a partial run (L08/L09).
    want = [x.strip() for x in os.environ.get("CRASH_BASES", "sensex,nifty").split(",") if x.strip()]
    lost = [b for b in want if BASES.get(b) not in frames or int((frames[BASES[b]]["close"] > 0).sum()) < MIN_BASE_SESSIONS]   # usable closes (L32)
    for b in want:   # a base whose download disagrees with its cached history (rescaled block): a fake crash or rally (L32)
        if b not in lost and BASES.get(b) in FETCH_INFO["cache_mismatch"]:
            log(f"::error::{b}: download disagrees with the cached history (rescaled/adjusted?); cache_only=true analyses the cached copy")
            lost.append(b)
    if not os.environ.get("CRASH_LOCAL_DATA") and os.environ.get("CRASH_CACHE_ONLY") != "1":
        today = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date()
        for b in want:   # a base that stopped updating (no newer cache either) would overwrite the dashboard with an old reading (L28)
            if b not in lost and (today - frames[BASES[b]].index[-1].date()).days > MAX_BASE_AGE_D:
                log(f"::error::{b}: last session more than {MAX_BASE_AGE_D} days old (cache_only=true accepts it)")
                lost.append(b)
    bases_requested = list(want)
    for b in lost:
        n = len(frames[BASES[b]]) if BASES.get(b) in frames else 0
        log(f"::error::{b}: {n} sessions (< {MIN_BASE_SESSIONS}) or missing")
    if lost and (os.environ.get("CRASH_ALLOW_PARTIAL") != "1" or len(lost) == len(want)):
        log(f"::error::{len(lost)} requested base index series missing or truncated: nothing written (CRASH_ALLOW_PARTIAL=1 analyses the others)")
        return 1
    want = [b for b in want if b not in lost]
    dirs = [d for d in os.environ.get("CRASH_BREADTH_DIRS", "data/backtest/raw_ohlc_hist,data/backtest/raw_ohlc").split(",") if d and os.path.isdir(d)]
    breadth, binfo = load_breadth(dirs) if dirs else (None, {"note": "no breadth archive found"})
    log(f"Breadth stocks: {binfo.get('stocks', 0)}")
    events, einfo = load_events(os.environ.get("CRASH_EVENTS", "data/crash_study/events.csv"))
    log(f"Events: {einfo.get('rows', 0)}")
    res = {"bases": {}}
    for b in want:
        res["bases"][b] = analyse_base(b, frames, breadth, events)
    if not res["bases"]:
        log("::error::no base index data")
        return 1
    internals = {b: r.pop("_internal") for b, r in res["bases"].items()}
    for b, r in res["bases"].items():
        r["_internal"] = internals[b]
    res["cross_check_sensex_nifty"] = cross_check(res["bases"].get("sensex"), res["bases"].get("nifty"))
    hist_path = os.environ.get("CRASH_FALLS", os.path.join(os.path.dirname(os.environ.get("CRASH_EVENTS", "data/crash_study/events.csv")), "falls_history.csv"))
    base_eps = {}
    for b, r in res["bases"].items():
        for conv in ("legs", "full"):
            base_eps[(b, conv)] = [(e["id"], e["peak_date"], e["trough_date"]) for e in r[f"episodes_{conv}"]]
    res["historian_crosscheck"] = historian_match(hist_path, base_eps, {b: np.datetime64(r["first_date"]) for b, r in res["bases"].items()})
    log(f"Historian cross-check sets: {len(res['historian_crosscheck'] or {})}")
    for r in res["bases"].values():
        r.pop("_internal", None)
    any_b = next(iter(res["bases"].values()))
    nsing = any_b["n_variants"]
    ncomb = any_b["walk_forward"]["candidates_full_pool"] - nsing - any_b["n_warning_variants"]
    last_obs = {k: str(v.index[-1].date()) for k, v in frames.items()}
    first_obs = {k: {"first": str(v.index[0].date()), "rows": int(len(v))} for k, v in frames.items()}
    today_ist = np.datetime64(dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date())
    base_ages = {b: int((today_ist - np.datetime64(r["last_date"])).astype(int)) for b, r in res["bases"].items()}
    stale_now = sorted({k for r in res["bases"].values() for k in r.get("series_stale_at_last_session", [])})
    base_age = max(base_ages.values())   # the OLDEST analysed base: a stale cached Nifty must not hide behind a fresh Sensex (L32)
    unconf = {}                          # last-session jumps no next session has confirmed yet (despike cannot see them: L32)
    for k, v in frames.items():
        if SERIES.get(k, ("",))[0] != "yahoo" or k in ("TNX", "IRX", "WTI") or "close" not in v or len(v) < 2:
            continue
        c2 = v["close"].to_numpy(float)[-2:]
        lim = 1.10 if k in BASES.values() else 1.4
        if c2[0] > 0 and (c2[1] / c2[0] >= lim or c2[1] / c2[0] <= 1 / lim):
            unconf[k] = {"date": str(v.index[-1].date()), "move_pct": round(100 * (c2[1] / c2[0] - 1), 1)}
    res["meta"] = {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                   "caution": "Research, not financial advice. Many variants were tested; read lifts with the multiple-testing count and the walk-forward results. The indicator grid, thresholds and the 2015 split were designed in 2026 knowing every fall, so even walk-forward results are an optimistic upper bound.",
                   "series_status": status, "series_counts": counts, "series_missing": [k for k, v in status.items() if v == "missing"],
                   "series_last_obs": last_obs, "series_first_obs": first_obs, "breadth": binfo, "events": einfo,
                   "series_from_cache": sorted(k for k, v in status.items() if v == "cache"), "series_spliced": list(FETCH_INFO["spliced"]),
                   "series_shorter_than_cache": list(FETCH_INFO["short_vs_cache"]), "series_not_downloaded": list(FETCH_INFO["skipped"]),
                   "series_stale_at_last_session": stale_now, "base_last_session_age_days": base_age,
                   "base_last_session_age_days_by_base": base_ages, "unconfirmed_last_move": unconf,
                   "bases_requested": bases_requested, "bases_dropped": [b for b in bases_requested if b not in res["bases"]],
                   "series_cache_rows_filled": dict(FETCH_INFO["filled_rows"]), "series_behind_cache": list(FETCH_INFO["behind_cache"]),
                   "series_cache_mismatch": list(FETCH_INFO["cache_mismatch"]), "series_spikes_dropped": dict(SERIES_SPIKES),
                   "series_reversals_kept": dict(SERIES_SUSPECT),
                   "grid": {"single_variants": nsing, "families": len(any_b["families"]), "no_vote_families": sorted(NO_VOTE_FAMILIES),
                            "warning_variants": any_b["n_warning_variants"], "combos_per_base": ncomb,
                            "horizons": list(HORIZONS), "reentry_rules": list(REENTRY),
                            "bonferroni_alpha_singles": 0.05 / max(1, nsing * len(HORIZONS)),
                            "registry": {f: [s for s in [x["name"] for x in any_b["indicators"] if x["family"] == f]] for f in sorted({x["family"] for x in any_b["indicators"]})}},
                   "fetch_info": FETCH_INFO, "assumptions": ASSUMPTIONS, "gaps": GAPS, "runtime_s": None}
    h = headline(res)
    # stale / cached / spliced / dropped data named in every JSON output, not only summary.md and results.json (L32)
    h["data_status"] = {k: res["meta"].get(k) for k in (
        "bases_requested", "bases_dropped", "base_last_session_age_days", "base_last_session_age_days_by_base", "series_missing",
        "series_from_cache", "series_not_downloaded", "series_spliced", "series_shorter_than_cache", "series_cache_rows_filled",
        "series_behind_cache", "series_cache_mismatch", "series_spikes_dropped", "series_reversals_kept", "series_stale_at_last_session",
        "unconfirmed_last_move")}
    cx = res.get("cross_check_sensex_nifty") or {}
    h["data_status"]["sensex_nifty_check"] = {k: cx.get(k) for k in ("days_abs_diff_gt_2pct", "nifty_episodes_without_sensex_match",
                                                                     "sensex_episodes_without_nifty_match_after_nifty_start")}   # L39
    # per-base price repairs, holes and a disabled cross-index check travel with the dashboard reading too (L35)
    h["data_status"]["base_data_quality"] = {b: {k: (r.get("data_quality") or {}).get(k) for k in (
        "gaps_gt_7d", "cross_index_check", "cross_index_check_from", "bad_prints_dropped", "bad_prints_dropped_other_index_flat",
        "bad_lows_replaced", "bad_opens_replaced", "suspect_opens_kept", "deep_lows_kept", "suspect_spike_reversals_kept", "suspect_reversals_unchecked",
        "days_abs_move_gt_15pct", "opens_replaced_by_close", "open_eq_prev_close_sessions", "flat_ohlc_sessions", "opens_lows_off_other_base")}
        for b, r in res["bases"].items()}   # L39: vendor-fill opens replaced (every exit/rebuy there fills at the close) named too
    h["data_status"]["other_index_data_quality"] = {b: r.get("other_index_data_quality") for b, r in res["bases"].items()}   # L37
    res["meta"]["runtime_s"] = round(time.time() - t0, 1)
    md = markdown(res, h)
    lb = "nifty" if "nifty" in res["bases"] else next(iter(res["bases"]))
    lr = res["bases"][lb]
    latest = {"base": lb, "session": lr["last_date"], "generated_utc": res["meta"]["generated_utc"], "caution": res["meta"]["caution"],
              "warning_count": h["bases"][lb]["warning_count_now"],   # with its ordinary-day level and out-of-sample chance level (L27)
              "warning_count_reads_as": h["bases"][lb]["verdict"]["warning_count_reads_as"],
              "warning_count_reads_as_note": ("IN-SAMPLE tags over all years; 'better than chance' needs the lift range above 1 AND the "
                                              "before-the-peak chance test (coverage_chance_p <= 0.05; L38), with no allowance for the "
                                              f"{len(h['bases'][lb]['verdict']['warning_count_reads_as'])} counts tested (about 1 passes by luck); "
                                              "the out-of-sample chance level is warning_count.reads_as"),
              "indicators": lr["latest"],
              "indicators_note": (f"Per indicator: value / op / threshold / on today, data_status and reads_as. Fields in in_sample_fields are "
                                  "IN-SAMPLE over the full history (the grid was designed knowing every fall): not evidence. 'recall' counts a "
                                  "fall caught by its -10% mark, 'recall_pre_peak' only up to the peak. oos_* = after "
                                  f"{SPLIT_DATE} only; oos_lift_chance_p = share of random-timing rolls of the same on/off path reaching that "
                                  f"lift ({DASH_REPS} rolls; smallest possible p {1 / (DASH_REPS + 1):.3f}). With "
                                  f"{sum(x.get('oos_lift_chance_p') is not None for x in lr['latest'])} rows tested, about 5% pass the lift test by luck "
                                  f"alone on average, and related rows pass together (synthetic pure-noise worlds: 2 to 12 of about 113 rows); "
                                  f"{sum(bool(x.get('oos_lift_test_only_passed')) for x in lr['latest'])} passed it here. A row also needs its "
                                  "before-the-peak share above its chance level (oos_recall_pre_peak_chance_p <= 0.05; larger of random timing and "
                                  f"other new highs): {sum(bool(x.get('oos_beats_chance_and_naive')) for x in lr['latest'])} passed both and the naive "
                                  "rule (no multiple-testing allowance per row; synthetic pure-noise worlds: 0 to 3 of about 113 rows "
                                  "passed both). No single row "
                                  "is an exit signal; the warning_count block carries the study's out-of-sample reading."),
              "oos_rows_with_chance_test": sum(x.get("oos_lift_chance_p") is not None for x in lr["latest"]),
              "oos_rows_beat_chance_and_naive": sum(bool(x.get("oos_beats_chance_and_naive")) for x in lr["latest"]),
              "oos_rows_lift_test_only_passed": sum(bool(x.get("oos_lift_test_only_passed")) for x in lr["latest"]),
              "oos_rows_expected_by_luck": round(0.05 * sum(x.get("oos_lift_chance_p") is not None for x in lr["latest"]), 1),
              "walk_forward_chosen": lr["walk_forward"].get("chosen"), "series_last_obs": last_obs,
              "series_stale": res["meta"]["series_stale_at_last_session"], "base_age_days": base_ages[lb],
              "series_status": status, "schema_version": 1, **h["data_status"]}
    ep_rows = [e for r in res["bases"].values() for e in r["episodes_legs"] + r["episodes_full"]]
    ev_rows = []
    for b, r in res["bases"].items():
        for x in r.get("event_study", {}).get("rows", []):
            y = dict(x, base=b)
            y["indicators_on_before"] = ";".join(y.get("indicators_on_before", []))
            ev_rows.append(y)
    st_rows = []
    for b, r in res["bases"].items():
        names = [s["name"] for s in r["indicators"]]
        for eid, mat in r["checkpoint_states"].items():
            for nm, v in zip(names, mat):
                st_rows.append({"episode": eid, "indicator": nm, **dict(zip(r["checkpoint_labels"], v))})
    outs = {"results.json": to_json(res), "headline.json": to_json(h), "summary.md": md.encode(),
            "episodes.csv": csv_bytes(ep_rows), "events.csv": csv_bytes(ev_rows) or b"note\nno events file: event study skipped\n", "episode_states.csv": csv_bytes(st_rows),
            "signal_state_latest.json": to_json(latest)}
    rows = []                                    # falls_crosscheck.csv is always written, so a stale copy never lingers (L10)
    if res.get("historian_crosscheck"):
        for k, t in res["historian_crosscheck"].items():
            rows += [{"set": k, "side": "code", "id": c["code_id"], "peak": c["peak"], "trough": c["trough"], "matched": ";".join(c["historian_ids"]), "cause": c.get("historian_cause", "")} for c in t["code"]]
            rows += [{"set": k, "side": "historian_unmatched", "id": x["id"], "peak": x["peak"], "trough": x["trough"], "matched": x["reason"]} for x in t["historian_unmatched"]]
    outs["falls_crosscheck.csv"] = csv_bytes(rows) or b"set,side,id,peak,trough,matched,cause\n"
    if not os.environ.get("CRASH_LOCAL_DATA") and base_ages[lb] > MAX_BASE_AGE_D:   # the dashboard base's own age (L32)
        # cache_only runs may analyse an old base, but its reading must never replace the dashboard's (L28, integrator r3)
        outs.pop("signal_state_latest.json")
        log(f"::warning::latest base session more than {MAX_BASE_AGE_D} days old: signal_state_latest.json not written")
    out_local = os.environ.get("CRASH_OUT")
    failed = []
    for name, data in outs.items():
        if out_local:
            os.makedirs(out_local, exist_ok=True)
            with open(os.path.join(out_local, name), "wb") as f:
                f.write(data)
        if priv is not None:
            for k in range(3):                           # a 5xx/timeout on one file must not lose the others
                try:
                    priv.put_bytes(f"{OUT_DIR}/{name}", data, f"crash study: {name}")
                    break
                except Exception:
                    if k == 2:
                        failed.append(name)
                    else:
                        time.sleep(10 * (k + 1))
    if failed:
        log(f"::error::{len(failed)} output upload(s) failed: {', '.join(failed)}")
    log(f"Done: {len(res['bases'])} bases, {nsing} variants, {ncomb} combos per base, {len(outs)} files, "
        f"results.json {len(outs['results.json']) / 1e6:.1f} MB, {time.time() - t0:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages
        import traceback
        if os.environ.get("CRASH_DEBUG") == "1":
            traceback.print_exc()
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        print(f"::error::{type(e).__name__}; message withheld from the public log")
        sys.exit(1)
