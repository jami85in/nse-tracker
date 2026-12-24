#!/usr/bin/env python3
"""
turn_study.py - research-06: which price / volume conditions mark the day a falling stock turns up?

Question (owner, 24 Dec 2026): "what if you add volume analysis along with Stoch rsi or more indicators as deemed fit
to find the turning point for any stock?"  The Stoch RSI dip watch alone tested at no better than its peers.

Data (PRIVATE, read the way cycles_long.py reads it; never printed): release "daily-history" -
daily-from-minute.parquet (symbol, date, open, high, low, close, nbars, turnover, ...) and daily-calendar.parquet
(regular sessions), Feb 2015 on. Corporate actions adjusted as cycles_long.adjusted_bars (intraday_study.ca_events).

Method (fixed before any real data is seen; every pattern is reported):
  * Signal at the close of day t (data up to t only). Entry at the next bar's open. Exit rules (RULES):
      R1 bounce  target +5%, stop -5%, at most 10 sessions
      R2 swing   target +10%, stop -7%, at most 20 sessions
      R3 lasting no target, stop = the signal day's low less 2% (no trade if the entry open is at/below it), 60 sessions
      R0 hold    10 sessions, no stop or target (reference)
    Daily bars: a gap through a level fills at the open; inside a day the stop is taken before the target; a target
    needs a print THROUGH (0.05%) beyond it; a stock whose data stops mid-trade is marked at its last close.
    The buy is a day order: no trade if the stock has no bar in the next session, or opens it locked at an upper
    circuit. Holding time is counted in market sessions: a stock with no bar on its last day leaves at its next open.
    Signals whose longest hold would cross IS_END or the end of the data are left out (no in-sample result uses
    out-of-sample prices, and no trade is judged half-finished).
  * Costs: intraday_study.charges_pct (delivery; a same-day exit is charged as intraday) + slippage a side scaled to
    the stock's turnover (LIQ_* as intraday_study.liq_slip); stress = 0.15% a side (0.25% under Rs 5 cr turnover).
  * Universe: a stock-day is eligible with 250+ earlier sessions, raw close >= Rs 20 and median turnover of the
    previous 60 sessions >= Rs 2 crore.
  * Conditions: CONDS (26 booleans). Patterns: every conjunction of 1, 2 or 3 (2,951). A "turning-point" candidate
    includes at least one FALL condition and no condition another one already implies (IMPLIES: K2+K10 is K2). A signal is FRESH when the same pattern was not on (on an eligible day) in
    the previous N sessions (N = the rule's longest hold): one fall, one trade.
  * Benchmark: the average net result, under the same rule, of every eligible stock entered on the same date
    ("excess" = a trade's net less that average). R3 also allows for the stop distance (see pass 0).
  * A pick counts only if verdict() passes: out of sample its excess interval (the wider of a month-block bootstrap and
    a calendar-quarter cluster t) is above zero, its t beats a Bonferroni bar over the frozen rows judged, it makes
    money after costs and at stress costs, and the edge survives counting each date once and most years.
  * In-sample = signal dates to IS_END; out-of-sample after. Picks per rule: the 10 candidates with the best
    in-sample mean excess (IS trades >= MIN_IS, IS net mean > 0). Frozen, then judged out of sample with a
    month-block bootstrap; the whole pattern library's IS and OOS figures are kept (share positive, rank correlation).

Output (PRIVATE repo, analysis/research-06/): results.json (strict JSON), headline.json, summary.md, trades.csv.gz.
Public log: counts and timings only.
Env: SECRETS_REPO_PAT, SECRETS_REPO. Tests: TURN_LOCAL_ROOT (folder holding the two parquet files), TURN_OUT (local
output folder), TURN_FAST=1 (fewer bootstrap draws), TURN_MAX_SYMBOLS (first n symbols only).
Not financial advice; nothing here trades.
"""
import gzip, io, itertools, json, math, os, re, sys, time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402
import minute_daily as md             # noqa: E402

OUT_DIR = "analysis/research-06"
IS_END = "2022-12-31"
MIN_BARS, MIN_PRICE, MIN_TURNOVER = 250, 20.0, 2e7
MIN_IS, TOP_N = 300, 10
MAX_YEAR_SHARE = 0.5                   # a pick may not have more than half of its in-sample trades in one year (one crash)
NEAR_DUP = 0.8                         # nested patterns whose trade counts are this close are one pattern
DIST = [.025, .03, .035, .04, .05, .06, .07, .08, .10, .13]    # R3 stop distance groups (entry open over the stop)
MIN_OOS_N, MIN_OOS_DAYS, MIN_OOS_QTRS = 100, 30, 8      # fewer than this out of sample: too few to judge
THROUGH = 0.0005
RULES = {                              # name: (target, stop, max sessions, kind)
    "R1": (0.05, 0.05, 10, "pct"),
    "R2": (0.10, 0.07, 20, "pct"),
    "R3": (None, 0.02, 60, "low"),
    "R0": (None, None, 10, "hold"),
}
RULE_TEXT = {"R1": "bounce: +5% target, -5% stop, 10 sessions", "R2": "swing: +10% target, -7% stop, 20 sessions",
             "R3": "lasting low: stop 2% under the signal day's low, 60 sessions", "R0": "plain 10-session hold"}
CONDS = [                              # (key, what it means, is a fall / oversold condition)
    ("K2", "Stoch RSI (40,60,3,3) K below 2", True),
    ("K10", "Stoch RSI K below 10", True),
    ("KX", "Stoch RSI K crossed up through D today, both under 20", True),
    ("RSI30", "RSI 14 below 30", True),
    ("RSI2", "RSI 2 below 10", True),
    ("BB", "close below the lower Bollinger band (20, 2)", True),
    ("DD20", "close 20% or more below the 60-session high", True),
    ("DD30", "close 30% or more below the 60-session high", True),
    ("LOW20", "today's low is the 20-session low", True),
    ("STRK", "four or more down closes in a row", True),
    ("DIV", "price at a 20-session low under the previous such low (5-40 sessions ago) with RSI 14 higher", True),
    ("SUP", "today's low within -2%..+3% of a swing low made 20-250 sessions ago, close at or above it", True),
    ("HL", "a 20-session low in the last 3 sessions, then today a higher low and a close above yesterday's high", True),
    ("CLMX", "selling climax: a down day at a 20-session low, range at least 1.5x its 14-day average, turnover at least 2x its median, close off the low (above the bottom 40% of the range)", True),
    ("OBVD", "price at a 20-session low under the previous such low (5-40 sessions ago) with on-balance turnover higher", True),
    ("HAM", "hammer: lower wick at least twice the body, close in the top 40% of a normal-size range", False),
    ("REV", "key reversal: below yesterday's low in the day, close above yesterday's close", False),
    ("UPD", "after three down closes, an up day closing in the top quarter of its range", False),
    ("V2", "turnover at least 2x its 20-session median", False),
    ("V3", "turnover at least 3x its 20-session median", False),
    ("VDRY", "turnover at most half its 20-session median", False),
    ("VUP", "up day on turnover above yesterday's and at least 1.5x the median", False),
    ("ACC", "turnover on up days at least 1.5x that on down days over 10 sessions", False),
    ("A200", "close above the 200-session average", False),
    ("B200", "close below the 200-session average", False),
    ("NUP", "Nifty (NIFTYBEES) above its 50-session average", False),
]
KEYS = [c[0] for c in CONDS]
NC = len(CONDS)
FALL = np.array([c[2] for c in CONDS])
IMPLIES = [("K2", "K10"), ("DD30", "DD20"), ("V3", "V2"), ("DIV", "LOW20"), ("OBVD", "LOW20"), ("CLMX", "LOW20"), ("CLMX", "V2")]
                                       # the first is never on without the second: together they are the first alone
NIFTY = "NIFTYBEES"
FAST = os.environ.get("TURN_FAST") == "1"
BOOT = 300 if FAST else 2000
SEED = 20261224


def patterns():
    """[(i, j, k)] with repeats for singles and pairs: 26 + 325 + 2600."""
    out = [(i, i, i) for i in range(NC)]
    out += [(i, j, j) for i, j in itertools.combinations(range(NC), 2)]
    out += list(itertools.combinations(range(NC), 3))
    return out


PATS = patterns()
P1 = np.array([p[0] for p in PATS]); P2 = np.array([p[1] for p in PATS]); P3 = np.array([p[2] for p in PATS])
NP_ = len(PATS)
PAT_DUP = np.array([any(KEYS.index(a) in p and KEYS.index(b) in p for a, b in IMPLIES) for p in PATS])   # a copy of a shorter pattern
PAT_FALL = (FALL[P1] | FALL[P2] | FALL[P3]) & ~PAT_DUP


def pat_name(i):
    return "+".join(dict.fromkeys(KEYS[x] for x in PATS[i]))


PAT_NAMES = [pat_name(i) for i in range(NP_)]


# ── indicators ───────────────────────────────────────────────────────────────────────────────────────────────
def wilder_rsi(c, n):
    d = np.diff(c, prepend=np.nan)
    g = pd.Series(np.where(d > 0, d, 0.0)); l = pd.Series(np.where(d < 0, -d, 0.0))
    g.iloc[0] = np.nan; l.iloc[0] = np.nan
    ag = g.ewm(alpha=1.0 / n, adjust=False, ignore_na=True).mean().values
    al = l.ewm(alpha=1.0 / n, adjust=False, ignore_na=True).mean().values
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100.0 - 100.0 / (1.0 + ag / al)
    r = np.where(al == 0, np.where(ag > 0, 100.0, 50.0), r)
    r[:n] = np.nan
    return r


def stoch_rsi(c, n_rsi=40, n_st=60, k=3, d=3):
    r = pd.Series(wilder_rsi(c, n_rsi))
    lo, hi = r.rolling(n_st).min(), r.rolling(n_st).max()
    raw = np.where(hi == lo, 100.0, (r - lo) / (hi - lo) * 100.0)
    raw = pd.Series(np.where(np.isnan(lo.values), np.nan, raw))
    K = raw.rolling(k).mean()
    D = K.rolling(d).mean()
    warm = 3 * n_rsi + n_st + k
    K = K.values.copy(); D = D.values.copy()
    K[:warm] = np.nan; D[:warm + d] = np.nan
    return K, D


def conditions(o, h, l, c, tv, nifty_up):
    """Arrays (adjusted o/h/l/c, rupee turnover, market flag) -> bool matrix [T, NC]; False where not computable."""
    T = len(c)
    S = pd.Series
    cs, hs, ls, tvs = S(c), S(h), S(l), S(tv)
    pc = cs.shift(1).values
    K, D = stoch_rsi(c)
    Kp, Dp = np.r_[np.nan, K[:-1]], np.r_[np.nan, D[:-1]]
    rsi14, rsi2 = wilder_rsi(c, 14), wilder_rsi(c, 2)
    ma20, sd20 = cs.rolling(20).mean().values, cs.rolling(20).std(ddof=0).values
    hi60 = hs.rolling(60).max().values
    lo20 = ls.rolling(20).min().values
    low20 = l <= lo20
    down = c < pc
    dn = S(down.astype(float))
    strk = dn.rolling(4).sum().values >= 4
    rng = h - l
    tr = np.maximum(rng, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = S(tr).rolling(14).mean().shift(1).values
    body = np.abs(c - o)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(rng > 0, (c - l) / rng, 0.5)
    ham = ((np.minimum(o, c) - l) >= 2 * body) & (pos >= 0.6) & (rng >= 0.8 * atr) & (rng > 0)
    pl, ph = ls.shift(1).values, hs.shift(1).values
    rev = (l < pl) & (c > pc)
    dn3 = dn.shift(1).rolling(3).sum().values >= 3
    upd = dn3 & (c > o) & (c > pc) & (pos >= 0.75)
    low20_recent = S(low20.astype(float)).shift(1).rolling(3).sum().values >= 1
    hl = low20_recent & (l > pl) & (c > ph)
    med20 = tvs.shift(1).rolling(20).median().values
    with np.errstate(divide="ignore", invalid="ignore"):
        vr = np.where(med20 > 0, tv / med20, np.nan)
    ptv = tvs.shift(1).values
    vup = (c > pc) & (tv > ptv) & (vr >= 1.5)
    up_tv = S(np.where(c > pc, tv, 0.0)).rolling(10).sum().values
    dn_tv = S(np.where(c < pc, tv, 0.0)).rolling(10).sum().values
    acc = (up_tv >= 1.5 * dn_tv) & (dn_tv > 0)
    ma200 = cs.rolling(200).mean().values
    # DIV: a 20-session low under the previous such low 5-40 sessions back, with RSI 14 higher than then
    # OBVD: the same two lows with on-balance turnover (running sum, + on up closes, - on down closes) higher than then
    div = np.zeros(T, bool); obvd = np.zeros(T, bool)
    obv = np.cumsum(np.where(c > pc, tv, np.where(c < pc, -tv, 0.0)))
    idx = np.flatnonzero(low20 & np.isfinite(rsi14))
    for n_, i in enumerate(idx):
        for j in idx[max(0, n_ - 40):n_][::-1]:
            gap = i - j
            if gap > 40:
                break
            if gap >= 5:
                if l[i] < l[j] and rsi14[i] > rsi14[j]:
                    div[i] = True
                if l[i] < l[j] and obv[i] > obv[j]:
                    obvd[i] = True
                break
    # SUP: testing a confirmed swing low (the low of a +-10 window) made 20-250 sessions ago
    sup = np.zeros(T, bool)
    piv = np.flatnonzero(l == ls.rolling(21, center=True).min().values)
    if len(piv):
        for i in range(30, T):
            a = np.searchsorted(piv, i - 250); b = np.searchsorted(piv, i - 20, side="right")
            if b > a:
                p = l[piv[a:b]]
                ok = (l[i] >= p * 0.98) & (l[i] <= p * 1.03) & (c[i] >= p)
                # the swing low must still stand: no close under it by more than 2% between then and now
                if ok.any():
                    for q in piv[a:b][ok]:
                        if c[q + 1:i].min(initial=np.inf) >= l[q] * 0.98:
                            sup[i] = True
                            break
    with np.errstate(invalid="ignore"):
        clmx = low20 & down & (rng >= 1.5 * atr) & (vr >= 2) & (pos >= 0.4)
    M = np.zeros((T, NC), bool)
    cols = {
        "K2": K < 2, "K10": K < 10, "KX": (K > D) & (Kp <= Dp) & (K < 20) & (D < 20),
        "RSI30": rsi14 < 30, "RSI2": rsi2 < 10, "BB": c < ma20 - 2 * sd20,
        "DD20": c <= 0.8 * hi60, "DD30": c <= 0.7 * hi60, "LOW20": low20, "STRK": strk, "DIV": div, "SUP": sup,
        "HL": hl, "CLMX": clmx, "OBVD": obvd, "HAM": ham, "REV": rev, "UPD": upd, "V2": vr >= 2, "V3": vr >= 3, "VDRY": vr <= 0.5, "VUP": vup,
        "ACC": acc, "A200": c > ma200, "B200": c < ma200, "NUP": nifty_up,
    }
    with np.errstate(invalid="ignore"):
        for j, k in enumerate(KEYS):
            M[:, j] = np.asarray(cols[k], bool) if np.asarray(cols[k]).dtype == bool else False
    return M


# ── trades ───────────────────────────────────────────────────────────────────────────────────────────────────
def simulate(o, h, l, c, rule, ci=None):
    """For every signal day t: (gross return entry->exit, bars held) under `rule`; NaN where there is no trade.
    Entry at o[t+1]. ci: each bar's market-session number (default: no missing sessions)."""
    tgt_p, stp_p, N, kind = RULES[rule]
    T = len(c)
    ret = np.full(T, np.nan); held = np.zeros(T, np.int16)
    if T < 2:
        return ret, held
    E = np.r_[o[1:], np.nan]
    ok = np.isfinite(E) & (E > 0)
    ci = np.arange(T) if ci is None else np.asarray(ci)
    ok[:-1] &= np.diff(ci) == 1                                                  # no bar next session: the order lapses
    ok[:-1] &= ~((h[1:] == l[1:]) & (o[1:] > c[:-1] * 1.015))                    # locked at the upper circuit: no seller
    if kind == "pct":
        stop, tgt = E * (1 - stp_p), E * (1 + tgt_p)
    elif kind == "low":
        stop, tgt = l * (1 - stp_p), np.full(T, np.inf)
        ok &= E > stop
    else:
        stop, tgt = np.full(T, -np.inf), np.full(T, np.inf)
    # a one-price day at a circuit: nobody could buy a stock locked up at the open, or sell one locked down
    pc = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore"):
        lock_dn = ((h == l) & (c < pc * 0.985)).astype(float)
        lock_up = (h == l) & (o > pc * 1.015)
    ok &= ~np.r_[lock_up[1:], False]
    alive = ok.copy()
    px = np.full(T, np.nan)
    last_c = np.full(T, np.nan)

    def sh(a, k):
        out = np.full(T, np.nan)
        if k < T:
            out[:T - k] = a[k:]
        return out
    for k in range(N):
        oj, hj, lj, cj = sh(o, k + 1), sh(h, k + 1), sh(l, k + 1), sh(c, k + 1)
        gone = alive & ~np.isfinite(cj)             # the data ends: marked at the last close seen
        if gone.any():
            px[gone] = last_c[gone]; held[gone] = k; alive &= ~gone
        free = sh(lock_dn, k + 1) != 1             # a stop met on a locked-down day waits for the next session
        if k > 0:
            g = alive & (oj <= stop) & free
            px[g] = oj[g]; held[g] = k + 1; alive &= ~g
            g = alive & (oj >= tgt)
            px[g] = oj[g]; held[g] = k + 1; alive &= ~g
        since = sh(ci, k + 1) - ci
        g = alive & (since > N)                     # no bar on the last holding day: out at the next open there is
        px[g] = oj[g]; held[g] = k + 1; alive &= ~g
        g = alive & (lj <= stop) & free
        px[g] = stop[g]; held[g] = k + 1; alive &= ~g
        g = alive & (hj >= tgt * (1 + THROUGH))
        px[g] = tgt[g]; held[g] = k + 1; alive &= ~g
        g = alive & (since == N)
        px[g] = cj[g]; held[g] = k + 1; alive &= ~g
        last_c = np.where(np.isfinite(cj), cj, last_c)
    good = ok & np.isfinite(px) & (held > 0)
    ret[good] = px[good] / E[good] - 1
    held[~good] = 0
    return ret, held


def slippage(tv):
    """Per-side slippage from the median turnover of the previous LIQ_WIN sessions (intraday_study.liq_slip)."""
    med = pd.Series(tv).shift(1).rolling(isd.LIQ_WIN, min_periods=isd.LIQ_MINN).median().values
    with np.errstate(divide="ignore", invalid="ignore"):
        s = isd.SLIP * np.sqrt(isd.LIQ_REF / med)
    s = np.clip(s, isd.LIQ_MIN, isd.LIQ_MAX)
    s[~np.isfinite(med) | (med <= 0)] = isd.LIQ_MAX
    return s, med


C_DEL, C_INTRA = isd.charges_pct("delivery"), isd.charges_pct("intraday")

# Funds are not stocks. symbols_meta.json flags most ETFs, but misses some (BANK10ADD, SBINMID150, HSBCGOLD ...), so a
# ticker pattern and NSE's equity list (which carries no ETF) are used too. Real companies with fund-like names are kept.
FUND_RE = re.compile(r"BEES$|ETF|^LIQ|LIQUID|CASE$|BETA$|ADD$|GSEC|GILT|SENSEX|NIFTY|NIF\d|BHARATBOND|MID150|MIDMOM|MIDCAP$|SMALL250|"
                     r"NEXT50|NXT\d|LARGEMID|MOM\d|LOWVOL|QUAL30|BANK10|^SILVER\d|"
                     r"^(HDFC|SBI|ICICI|TATA|AONE|BBNPP?|LIC|LICMF|HSBC|IVZ|IVZIN|GROWW|UNION|MO|DECN|KOTAK|AXIS|EDEL|DSP|ABSL|UTI|TWC|E)"
                     r"(GOLD|SILVER)$|^(VALUE|INFRA|TOP10|DEFENCE|MOMETAL|MOREIT|SMALLGROWW)$")
NOT_FUNDS = {"JETFREIGHT", "PNBGILTS", "SKYGOLD", "SHANTIGOLD", "GOLDIAM", "GOLDTECH", "GOLDSTAR", "BETA"}
SERIES = re.compile(r"-(SM|ST|SZ|RE\d?|BE|BZ|E\d|IV|RR|MF|GB)$")


def fund_filter():
    """-> f(symbol, still trading) = why a symbol is not a main-board stock, or None. Data files as the other studies."""
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    def rd(name):
        try:
            with open(os.path.join(base, name)) as f:
                x = json.load(f)
            return x if isinstance(x, dict) else {}
        except Exception:
            print(f"::warning::{name} not readable: funds are told by the other signals only")
            return {}
    meta = rd("symbols_meta.json")
    eq = {str(k).upper() for k in (rd("nse_security_names.json").get("names") or {})}
    eq = eq if len(eq) >= 2000 else set()

    def why(sym, live):
        s = str(sym).upper()
        m_ = SERIES.search(s)
        if m_ and m_.group(1) not in ("BE", "BZ"):
            return "not_main_board"
        b = SERIES.sub("", s)
        if b in NOT_FUNDS:
            return None
        m = meta.get(b)
        m = m if isinstance(m, dict) else {}
        if m.get("is_etf") or m.get("is_etf_nse") or FUND_RE.search(b):
            return "fund"
        if eq and live and b not in eq:            # trades today but is not on NSE's equity list (a stock that has
            return "fund"                          # stopped trading is kept: dropping it would add survivorship)
        return None
    return why


def bad_print_rows(O, C):
    """Daily rows that cannot be a market move: out of the price band one way and straight back the next open, or an
    open out of the band with the close back within 10% of the previous close. A real crash or surge stays out."""
    T = len(C)
    bad = np.zeros(T, bool)
    if T < 3:
        return bad
    lo, hi = isd.BAND_LO, isd.BAND_HI
    x, y, z = C[1:-1] / C[:-2], O[2:] / C[1:-1], O[2:] / C[:-2]
    bad[1:-1] = (((x > hi) & (y < lo)) | ((x < lo) & (y > hi))) & (np.abs(z - 1) <= 0.10)
    a, b, d = O[1:] / C[:-1], C[1:] / O[1:], C[1:] / C[:-1]
    bad[1:] |= (((a > hi) & (b < lo)) | ((a < lo) & (b > hi))) & (np.abs(d - 1) <= 0.10)
    return bad


def prepare(sym, g, calendar, unadj, nifty_flag):
    """One stock's rows -> dict of arrays on its own bar sequence, or None."""
    g = g.sort_values("date", kind="stable").drop_duplicates("date", keep="last")
    days = g["date"].values.astype("datetime64[D]")
    kd = np.isin(days, calendar)
    if kd.sum() < MIN_BARS + 70:
        return None
    days = days[kd]
    O = g["open"].values[kd].astype(float); H = g["high"].values[kd].astype(float)
    L = g["low"].values[kd].astype(float); C = g["close"].values[kd].astype(float)
    TV = np.nan_to_num(g["turnover"].values[kd].astype(float), nan=0.0)
    bad = ~(np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (L > 0) & (H >= L)
            & (O > 0) & (C > 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        prints = bad_print_rows(O, C) & ~bad
    n_print = int(prints.sum()); bad |= prints
    if bad.any():
        keep = ~bad
        days, O, H, L, C, TV = days[keep], O[keep], H[keep], L[keep], C[keep], TV[keep]
        if len(days) < MIN_BARS + 70:
            return None
    raw_c = C.copy()
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, O, C, prev_ok, unadj)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
            ev[j_] = True; fct[j_] = float(O[j_] / C[j_ - 1])
    # a fall of 21-40% across missing sessions is a run of locked lower circuits (days under 60 candles have no bar),
    # not a 1:2 / 1:3 bonus: keep it as a real loss
    hole_fall = ev & ~prev_ok & (fct > 0.6) & (fct < 1)
    ev &= ~hole_fall; fct = np.where(hole_fall, 1.0, fct)
    # a jump over missing sessions that even a run of 20% circuit days could not make is a corporate action too
    # (ca_events takes one over a hole only at a standard ratio); a smaller one stays a real move
    miss = np.r_[1, np.maximum(1, np.diff(ci))]
    jump = np.r_[1.0, O[1:] / C[:-1]]
    hole = (miss > 1) & (miss <= 20) & ~ev & ~hole_fall & ((jump < isd.BAND_LO ** miss) | (jump > isd.BAND_HI ** miss))
    ev = ev | hole; fct = np.where(hole, jump, fct)
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        O, H, L, C = O * mult, H * mult, L * mult, C * mult
    T = len(days)
    slip, med60 = slippage(TV)
    elig = (np.arange(T) >= MIN_BARS) & (raw_c >= MIN_PRICE) & np.isfinite(med60) & (med60 >= MIN_TURNOVER)
    # a corporate-action night inside a trade is adjusted, but a wrong factor would be a fake move: keep signals
    # away from the 2 sessions before an event
    near_ca = np.zeros(T, bool)
    for j in np.flatnonzero(ev):
        near_ca[max(0, j - 2):j] = True
    elig &= ~near_ca
    # after a long suspension the 60-bar turnover and the indicators are months old: 60 bars must fit in 90 sessions
    span = np.full(T, 10 ** 6); span[59:] = ci[59:] - ci[:T - 59]
    elig &= span <= 90
    if not elig.any():
        return None
    nf = nifty_flag[ci] if nifty_flag is not None else np.zeros(T, bool)
    M = conditions(O, H, L, C, TV, nf)
    M &= elig[:, None]
    rets = {}
    stress = np.maximum(1.5 * slip, np.where(np.isfinite(med60) & (med60 < 5e7), 0.0025, isd.SLIP_STRESS))   # never under the base case
    for r in RULES:
        gross, held = simulate(O, H, L, C, r, ci)
        cost = np.where(held == 1, C_INTRA, C_DEL)
        net = gross - cost - 2 * slip
        rets[r] = (net.astype(np.float32), (gross - cost - 2 * stress).astype(np.float32), held)
    dist = np.digitize(np.r_[O[1:], np.nan] / (L * (1 - RULES["R3"][1])) - 1, DIST).astype(np.int8)
    return {"sym": sym, "dist": dist, "ci": ci.astype(np.int32), "elig": elig, "M": M, "rets": rets, "med60": med60, "nf": nf,
            "checks": {"eligible_days": int(elig.sum()), "no_bar_next_session": int((elig[:-1] & (np.diff(ci) != 1)).sum()),
                       "locked_up_next_open": int((elig[:-1] & (H[1:] == L[1:]) & (O[1:] > C[:-1] * 1.015)).sum()),
                       "corporate_action_nights": int(ev.sum()), "falls_across_missing_sessions": int(hole_fall.sum())},
            "dq": {"bad_print_rows": n_print, "ca_events": int(ev.sum()), "ca_over_hole": int(hole.sum()),
                   "ca_standard_over_hole": int((ev & ~prev_ok & ~hole).sum()),      # a halving here may be real locked falls
                   "ca_nonstandard_down": int((ev & (fct < 1) & ~np.isin(fct, isd.CA_FACTORS)).sum())}}


def fresh(P, elig_n, N):
    """Signals not preceded by the same signal in the previous N bars. P: bool [T, k]."""
    cs = np.cumsum(P, axis=0, dtype=np.int32)
    T = len(P)
    prev = np.zeros_like(cs)
    prev[1:] = cs[:-1]
    back = np.zeros_like(cs)
    if T > N + 1:
        back[N + 1:] = cs[:T - N - 1]
    return P & ((prev - back) == 0)


def pattern_matrix(M, sel=None):
    if sel is None:
        return M[:, P1] & M[:, P2] & M[:, P3]
    return M[:, P1[sel]] & M[:, P2[sel]] & M[:, P3[sel]]


# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────
def block_ci(months, vals, reps, rng):
    """Mean of vals with a month-block bootstrap 95% interval. months: int labels."""
    if len(vals) == 0:
        return None
    u, inv = np.unique(months, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(u)); n = np.bincount(inv, minlength=len(u)).astype(float)
    if len(u) < 6:
        return {"mean": float(vals.mean()), "lo": None, "hi": None, "months": int(len(u))}
    pick = rng.integers(0, len(u), size=(reps, len(u)))
    m = s[pick].sum(1) / np.maximum(n[pick].sum(1), 1)
    return {"mean": float(vals.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "months": int(len(u))}


def trimmed(x):
    """Mean without the lowest and highest 1% (at least one each side): shows whether a few trades carry the average."""
    k = max(1, len(x) // 100)
    return float(np.sort(x)[k:-k].mean()) if len(x) > 2 * k else None


def t_quantile(q, df):
    """Upper-tail Student t quantile: P(T > x) = q (numeric integration and bisection; no scipy on the runner)."""
    lc = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    u = (np.arange(4000) + 0.5) / 4000

    def tail(x):                       # x..inf mapped to 0..1 by v = x + s/(1-s)
        v = x + u / (1 - u)
        return float(np.sum(np.exp(lc - (df + 1) / 2 * np.log1p(v * v / df)) / (1 - u) ** 2) / 4000)
    lo, hi = 0.0, 200.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > q else (lo, mid)
    return (lo + hi) / 2


def cluster_t(labels, vals):
    """Mean of vals with a cluster-robust standard error (clusters = labels, here calendar quarters: longer than any
    hold but the last weeks of R3) and a Student t 95% interval on clusters - 1 degrees of freedom."""
    if len(vals) == 0:
        return None
    u, inv = np.unique(labels, return_inverse=True)
    G, m = len(u), float(vals.mean())
    if G < 4:
        return {"mean": m, "lo": None, "hi": None, "t": None, "df": G - 1}
    e = np.bincount(inv, weights=vals - m, minlength=G)
    se = math.sqrt(G / (G - 1) * float(e @ e)) / len(vals)
    if se <= 0:
        return {"mean": m, "lo": None, "hi": None, "t": None, "df": G - 1}
    w = t_quantile(0.025, G - 1) * se
    return {"mean": m, "lo": m - w, "hi": m + w, "t": m / se, "df": G - 1}


def widest(a, b):
    """The wider reading of two intervals: (lowest lower end, highest upper end), or None."""
    x = [i for i in (a, b) if i and i["lo"] is not None]
    return [pct(min(i["lo"] for i in x)), pct(max(i["hi"] for i in x))] if x else None


def by_date_mean(ci, vals):
    """Every signal date counts once, however many stocks signalled."""
    u, inv = np.unique(ci, return_inverse=True)
    return float((np.bincount(inv, weights=vals) / np.bincount(inv)).mean())


def closure(i):
    s = {KEYS[x] for x in PATS[i]}
    return s | {b for a, b in IMPLIES if a in s}


def choose(score, n, ok):
    """The TOP_N best patterns by score among ok, skipping a pattern nested in (or containing) one already chosen with
    nearly the same trade count. Exact ties go to the simplest pattern. -> (chosen, {skipped: the pick it repeats})"""
    top, dup = [], {}
    for i in sorted(np.flatnonzero(ok).tolist(), key=lambda i: (-round(float(score[i]), 9), i)):
        ci = closure(i)
        same = next((j for j in top if (ci <= closure(j) or closure(j) <= ci)
                     and min(n[i], n[j]) >= NEAR_DUP * max(n[i], n[j])), None)
        if same is not None:
            dup[i] = same
            continue
        top.append(i)
        if len(top) == TOP_N:
            break
    return top, dup


def verdict(o, tests):
    """Does a frozen pick count? o = its out-of-sample row, tests = how many frozen rows are judged. Every reason it fails."""
    why = []
    if o["n"] < MIN_OOS_N or o["days"] < MIN_OOS_DAYS or o["quarters"] < MIN_OOS_QTRS or o["excess_t"] is None:
        return {"passes": False, "reason": f"too few to judge ({o['n']} trades, {o['days']} dates, {o['quarters']} quarters)", "t": o["excess_t"], "t_needed": None}
    need = t_quantile(0.025 / max(1, tests), o["excess_df"])
    if not o["excess_ci95_pct"][0] > 0:
        why.append("excess interval includes zero or is below it")
    if not o["excess_t_full"] >= need:                 # unrounded: 4.006 is not 4.0098
        why.append(f"t {o['excess_t_full']:.4f} is under the {need:.4f} needed for {tests} tests")
    if not o["net_pct"] > 0:
        why.append("loses money after costs")
    elif not o["stress_net_pct"] > 0:
        why.append("loses money at stress costs")
    if not o["excess_by_date_pct"] > 0:
        why.append("no edge when each date counts once")
    ys = [v[2] for v in o["by_year"].values() if v[0] >= 20]
    if sum(y > 0 for y in ys) * 2 <= len(ys):
        why.append(f"beat the same-day average in only {sum(y > 0 for y in ys)} of {len(ys)} years")
    return {"passes": not why, "reason": "; ".join(why) or "passes every check", "t": o["excess_t"], "t_needed": round(need, 2)}


def rank_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    ra, rb = pd.Series(a[ok]).rank().values, pd.Series(b[ok]).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def pct(x, d=2):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, d)


def load():
    root = os.environ.get("TURN_LOCAL_ROOT")
    if root:
        bars, sources = md.read_parquet(os.path.join(root, md.BARS))
        cal, _ = md.read_parquet(os.path.join(root, md.CAL))
        return bars, cal, sources, None
    rel = md.DailyRel()
    r = rel._json(f"https://api.github.com/repos/{rel.repo}/releases/tags/{md.TAG}")
    assets = {a["name"]: a for a in rel.assets(r)}
    os.makedirs(md.WORK, exist_ok=True)
    bp, cp = os.path.join(md.WORK, md.BARS), os.path.join(md.WORK, md.CAL)
    rel.download(assets[md.BARS], bp); rel.download(assets[md.CAL], cp)
    bars, sources = md.read_parquet(bp)
    cal, _ = md.read_parquet(cp)
    return bars, cal, sources, rel


def main():
    t0 = time.time()
    try:
        bars_df, cal_df, sources, rel = load()
    except Exception as e:
        print(f"::error::daily history not available ({type(e).__name__})")
        return 1
    calendar = np.array(sorted(set(cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]").tolist())), dtype="datetime64[D]")
    ND = len(calendar)
    import cycles_long as cl
    unadj = cl.unadj_from_sources(sources)
    is_end_i = int(np.searchsorted(calendar, np.datetime64(IS_END, "D"), side="right"))     # calendar index < this = IS
    years = calendar.astype("datetime64[Y]").astype(int) + 1970
    months = (calendar.astype("datetime64[M]").astype(int)).astype(np.int32)
    ylist = sorted(set(years.tolist()))
    yi = np.searchsorted(ylist, years)
    NY = len(ylist)
    groups = {s: g for s, g in bars_df.groupby("symbol", sort=True)}
    del bars_df
    # market flag from NIFTYBEES (raw closes are fine for an ETF; a split would be a CA event, handled by ca_events)
    nifty_flag, nifty_ok = None, False
    if NIFTY in groups:
        g = groups[NIFTY].sort_values("date")
        d_ = g["date"].values.astype("datetime64[D]"); kd = np.isin(d_, calendar) & (g["close"].values > 0) & (g["open"].values > 0)
        d_, c_ = d_[kd], g["close"].values[kd].astype(float); o_ = g["open"].values[kd].astype(float)
        ci_ = np.searchsorted(calendar, d_)
        f_, e_ = isd.ca_events(d_, o_, c_, np.r_[False, np.diff(ci_) == 1], unadj)
        if e_.any():
            c_ = c_ * np.r_[np.cumprod(f_[::-1])[::-1][1:], 1.0]
        up = c_ > pd.Series(c_).rolling(50).mean().values
        nifty_flag = np.zeros(ND, bool)
        nifty_flag[ci_] = up
        # a session the ETF has no bar for keeps the previous session's reading
        have = np.zeros(ND, bool); have[ci_] = True
        last = np.maximum.accumulate(np.where(have, np.arange(ND), -1))
        nifty_flag = np.where(last >= 0, nifty_flag[np.maximum(last, 0)], False)
        nifty_ok = True
    why = fund_filter()
    live_from = calendar[max(0, ND - 10)]
    left_out = {}
    syms = []
    for s, g in groups.items():
        w = "fund" if s == NIFTY else why(s, g["date"].values.astype("datetime64[D]").max() >= live_from)
        if w:
            left_out[w] = left_out.get(w, 0) + 1
        else:
            syms.append(s)
    print("left out, not main-board stocks: " + (", ".join(f"{n} {k}" for k, n in sorted(left_out.items())) or "none"))
    mx = int(os.environ.get("TURN_MAX_SYMBOLS", "0") or 0)
    if mx:
        syms = syms[:mx]
    print(f"daily history: {len(groups)} symbols, {ND} regular sessions, market flag {'ok' if nifty_ok else 'missing'}")

    # pass 0: arrays per stock, the date-matched benchmark
    stocks, skipped, failed, errs = [], 0, 0, set()
    bsum = {r: np.zeros(ND) for r in RULES}; bcnt = {r: np.zeros(ND) for r in RULES}
    fsum = {r: np.zeros(ND) for r in RULES}; fcnt = {r: np.zeros(ND) for r in RULES}      # stocks with any FALL condition on
    for s in syms:
        try:
            p = prepare(s, groups[s], calendar, unadj, nifty_flag)
        except Exception as e:
            failed += 1; errs.add(type(e).__name__)
            continue
        if p is None:
            skipped += 1
            continue
        for r in RULES:
            net = p["rets"][r][0]
            v = p["elig"] & np.isfinite(net)
            np.add.at(bsum[r], p["ci"][v], net[v]); np.add.at(bcnt[r], p["ci"][v], 1)
        stocks.append(p)
        groups[s] = None
    for r, (_, _, N, _) in RULES.items():              # purge: a hold that would cross IS_END or the end of the data
        for end in (is_end_i, ND):
            bsum[r][max(0, end - N):end] = 0; bcnt[r][max(0, end - N):end] = 0
    bench = {r: np.where(bcnt[r] >= 20, bsum[r] / np.maximum(bcnt[r], 1), np.nan) for r in RULES}
    # R3's stop sits under the signal day's low, so a pattern that closes far above its low has a wider stop, stays in
    # longer and earns more of the market's drift: an "edge" that shows up in pure noise. Its same-day average is
    # therefore corrected by the mean gap of all eligible trades with a like stop distance in the same year.
    gs, gc = np.zeros((NY, len(DIST) + 1)), np.zeros((NY, len(DIST) + 1))
    for p in stocks:
        g = p["rets"]["R3"][0] - bench["R3"][p["ci"]]
        v = p["elig"] & np.isfinite(g)
        np.add.at(gs, (yi[p["ci"][v]], p["dist"][v]), g[v]); np.add.at(gc, (yi[p["ci"][v]], p["dist"][v]), 1)
    gap = np.where(gc >= 50, gs / np.maximum(gc, 1), 0.0)
    for p in stocks:
        p["adj"] = {r: gap[yi[p["ci"]], p["dist"]] if r == "R3" else np.zeros(len(p["ci"])) for r in RULES}
        fallen = p["M"][:, FALL].any(1)
        for r in RULES:
            net = p["rets"][r][0] - p["adj"][r]
            v = fallen & np.isfinite(net)
            np.add.at(fsum[r], p["ci"][v], net[v]); np.add.at(fcnt[r], p["ci"][v], 1)
    fbench = {r: np.where(fcnt[r] >= 20, fsum[r] / np.maximum(fcnt[r], 1), np.nan) for r in RULES}
    print(f"pass 0: {len(stocks)} stocks kept, {skipped} too short or never liquid, {failed} failed{' (' + ', '.join(sorted(errs)) + ')' if errs else ''}, {time.time() - t0:.0f}s")
    if failed > 0.02 * max(1, len(syms)):
        print("::error::too many stocks failed: nothing written")
        return 1
    if len(stocks) < 5:
        print("::error::too few stocks to study")
        return 1

    # pass 1: every pattern, by year. The extra last row (NY) takes the in-sample signals whose longest hold runs past
    # IS_END: their results use out-of-sample prices, so they are in neither sample.
    A = {r: {k: np.zeros((NY + 1, NP_)) for k in ("n", "net", "ex", "win", "sq", "stress")} for r in RULES}
    bad1 = 0
    for p in stocks:
        try:                                        # one stock's sums are added only once all of them are worked out
            sp, st = np.nonzero(pattern_matrix(p["M"]).T)      # every signal, by pattern then session
            gap = np.where(np.diff(sp, prepend=-1) == 0, np.diff(st, prepend=0), 1 << 30)   # sessions since the pattern's last one
            got = []
            for r, (_, _, N, _) in RULES.items():
                yrow = np.where((p["ci"] < is_end_i) & (p["ci"] + N >= is_end_i), NY, yi[p["ci"]])
                net, strs, _ = p["rets"][r]
                b = bench[r][p["ci"]] + p["adj"][r]
                on = (gap > N) & (np.isfinite(net) & np.isfinite(b))[st]       # fresh(): none in the previous N sessions
                ti, pj = st[on], sp[on]
                if not len(ti):
                    continue
                cell = yrow[ti].astype(np.int64) * NP_ + pj
                n_, x_ = net[ti].astype(np.float64), (net[ti] - b[ti]).astype(np.float64)
                for k, w in (("n", None), ("net", n_), ("ex", x_), ("win", (n_ > 0).astype(float)), ("sq", x_ ** 2), ("stress", strs[ti].astype(np.float64))):
                    got.append((r, k, np.bincount(cell, weights=w, minlength=(NY + 1) * NP_).reshape(NY + 1, NP_)))
        except Exception:
            bad1 += 1
            continue
        for r, k, x in got:
            A[r][k] += x
    print(f"pass 1: {NP_} patterns x {len(RULES)} rules, {bad1} stocks failed, {time.time() - t0:.0f}s")
    if bad1 > 0.02 * len(stocks):
        print("::error::too many stocks failed: nothing written")
        return 1
    assert IS_END.endswith("-12-31")                       # the year rows split the samples exactly
    is_y = np.array([y <= int(IS_END[:4]) for y in ylist] + [False])
    oos_y = np.array([y > int(IS_END[:4]) for y in ylist] + [False])

    def agg(r, mask):
        a = A[r]
        n = a["n"][mask].sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return {"n": n, "net": a["net"][mask].sum(0) / n, "ex": a["ex"][mask].sum(0) / n,
                    "win": a["win"][mask].sum(0) / n, "stress": a["stress"][mask].sum(0) / n}
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "is_end": IS_END,
           "sessions": [str(calendar[0]), str(calendar[-1])], "stocks": len(stocks), "patterns": NP_,
           "left_out": left_out, "data_quality": {k: int(sum(p["dq"][k] for p in stocks)) for k in stocks[0]["dq"]},
           "candidates": int(PAT_FALL.sum()), "market_flag": nifty_ok,
           "data_checks": {k: int(sum(p["checks"][k] for p in stocks)) for k in stocks[0]["checks"]},
           "conditions": {c[0]: {"text": c[1], "fall": bool(c[2])} for c in CONDS}, "rules": RULE_TEXT,
           "costs": {"delivery_pct": pct(C_DEL, 3), "intraday_pct": pct(C_INTRA, 3)}, "by_rule": {}}
    picks = {}
    for r in RULES:
        IS, OOS = agg(r, is_y), agg(r, oos_y)
        yshare = A[r]["n"][is_y].max(0) / np.maximum(IS["n"], 1)
        cand = PAT_FALL & (IS["n"] >= MIN_IS) & np.isfinite(IS["ex"])
        elig_pick = cand & (IS["net"] > 0) & (yshare <= MAX_YEAR_SHARE)
        top, dup = choose(IS["ex"], IS["n"], elig_pick)
        n_distinct = len({(int(IS["n"][i]), round(float(IS["ex"][i]), 9)) for i in np.flatnonzero(cand)})
        k2 = [i for i in range(NP_) if "K2" in PAT_NAMES[i].split("+") and len(set(PATS[i])) <= 2]
        singles = list(range(NC))
        picks[r] = {"top": top, "k2": k2, "singles": singles}
        both = cand & (OOS["n"] >= 50)
        dec = np.zeros(NP_, bool)
        if both.sum() >= 20:
            thr = np.nanpercentile(IS["ex"][both], 90)
            dec = both & (IS["ex"] >= thr)
        lib = {"candidates_with_enough_trades": int(both.sum()), "distinct_candidates": n_distinct,
               "left_out_one_year": int((cand & (IS["net"] > 0) & (yshare > MAX_YEAR_SHARE)).sum()),
               "repeats_skipped": {PAT_NAMES[i]: PAT_NAMES[j] for i, j in dup.items()},
               "share_oos_excess_positive": pct((OOS["ex"][both] > 0).mean(), 1) if both.any() else None,
               "share_oos_net_positive": pct((OOS["net"][both] > 0).mean(), 1) if both.any() else None,
               "is_oos_rank_corr_excess": rank_corr(IS["ex"][both], OOS["ex"][both]),
               "top_is_decile": {"n": int(dec.sum()),
                                 "median_is_excess_pct": pct(np.nanmedian(IS["ex"][dec])) if dec.any() else None,
                                 "median_oos_excess_pct": pct(np.nanmedian(OOS["ex"][dec])) if dec.any() else None,
                                 "share_oos_excess_positive": pct((OOS["ex"][dec] > 0).mean(), 1) if dec.any() else None},
               "bonferroni_z": round(_z(0.025 / max(1, n_distinct)), 2)}
        tab = []
        for i in np.flatnonzero((IS["n"] + OOS["n"]) >= 30):
            tab.append([PAT_NAMES[i], int(IS["n"][i]), pct(IS["net"][i]), pct(IS["ex"][i]), pct(IS["win"][i], 1),
                        int(OOS["n"][i]), pct(OOS["net"][i]), pct(OOS["ex"][i]), pct(OOS["win"][i], 1), pct(OOS["stress"][i])])
        allrow = {"is_bench_net_pct": pct(np.nansum(np.where(bcnt[r][:is_end_i] > 0, bsum[r][:is_end_i], 0)) / max(1, bcnt[r][:is_end_i].sum())),
                  "oos_bench_net_pct": pct(np.nansum(bsum[r][is_end_i:]) / max(1, bcnt[r][is_end_i:].sum()))}
        allrow["by_half_year"] = {}                    # what kind of market the out-of-sample years were
        for hy in np.unique(months[is_end_i:] // 6):
            q = np.flatnonzero((months // 6 == hy) & (np.arange(ND) >= is_end_i))
            allrow["by_half_year"][f"{1970 + hy // 2}H{hy % 2 + 1}"] = [
                pct(bsum[r][q].sum() / bcnt[r][q].sum()) if bcnt[r][q].sum() else None,
                pct(nifty_flag[q].mean(), 0) if nifty_ok else None]          # [mean net, % of sessions Nifty was above its 50-day]
        res["by_rule"][r] = {"library": lib, "benchmark": allrow,
                             "columns": ["pattern", "is_n", "is_net", "is_excess", "is_win", "oos_n", "oos_net", "oos_excess", "oos_win", "oos_stress_net"],
                             "patterns": tab}

    # pass 2: the picks' trades
    rng = np.random.default_rng(SEED)
    trades_csv = io.StringIO()
    trades_csv.write("rule,pattern,kind,symbol,date,net_pct,excess_pct,stress_net_pct,held,tier,market_up,sample\n")
    last_i = ND - 1
    tests = sum(len(picks[r]["top"]) for r in RULES) + len(RULES)          # the frozen picks and K2 alone, over all rules
    today = {r: {} for r in RULES}
    bad2 = 0
    for r, (_, _, N, _) in RULES.items():
        sel = sorted(set(picks[r]["top"]) | set(picks[r]["k2"]) | set(picks[r]["singles"]))
        sel_a = np.array(sel)
        col = {k: [] for k in ("p", "s", "ci", "net", "ex", "exf", "st", "held", "tier", "nf")}
        for si, p in enumerate(stocks):
            try:
                P = pattern_matrix(p["M"], sel_a)
                net, strs, held = p["rets"][r]
                b = bench[r][p["ci"]] + p["adj"][r]
                Fr = fresh(P, None, N)
                v = np.isfinite(net) & np.isfinite(b)
                F = Fr & v[:, None]
                # today's fresh signals (no result yet): the last session in the data
                if p["ci"][-1] == last_i:
                    for j in np.flatnonzero(Fr[-1]):
                        today[r].setdefault(PAT_NAMES[sel[j]], []).append(p["sym"])
                ti, pj = np.nonzero(F)
                if not len(ti):
                    continue
                tier = np.where(p["med60"][ti] < 5e7, 0, np.where(p["med60"][ti] < 25e7, 1, 2))
                col["p"].append(sel_a[pj]); col["s"].append(np.full(len(ti), si)); col["ci"].append(p["ci"][ti])
                col["net"].append(net[ti]); col["ex"].append(net[ti] - b[ti]); col["exf"].append((net - p["adj"][r] - fbench[r][p["ci"]])[ti]); col["st"].append(strs[ti])
                col["held"].append(held[ti]); col["tier"].append(tier); col["nf"].append(p["nf"][ti])
            except Exception:
                bad2 += 1
        if not col["p"]:
            res["by_rule"][r]["picks"] = []
            continue
        col = {k: np.concatenate(v) for k, v in col.items()}
        oos = col["ci"] >= is_end_i
        ins = col["ci"] + N < is_end_i                     # a signal between the two is in neither sample
        out = []
        for i in sel:
            m = col["p"] == i
            kind = "top" if i in picks[r]["top"] else "k2" if i in picks[r]["k2"] else "single"
            if i in picks[r]["top"] and i in picks[r]["k2"]:
                kind = "top"
            row = {"pattern": PAT_NAMES[i], "kind": kind, "text": [CONDS[x][1] for x in dict.fromkeys(PATS[i])],
                   "rank": picks[r]["top"].index(i) + 1 if i in picks[r]["top"] else None}
            for nm, mm in (("is", m & ins), ("oos", m & oos)):
                n = int(mm.sum())
                if not n:
                    row[nm] = {"n": 0}
                    continue
                net, ex = col["net"][mm].astype(float), col["ex"][mm].astype(float)
                mo = months[col["ci"][mm]]
                d = {"n": n, "days": int(len(np.unique(col["ci"][mm]))), "stocks": int(len(np.unique(col["s"][mm]))),
                     "net_pct": pct(net.mean()), "median_pct": pct(np.median(net)), "win_pct": pct((net > 0).mean(), 1),
                     "excess_pct": pct(ex.mean()), "net_trim_pct": pct(trimmed(net)), "excess_trim_pct": pct(trimmed(ex)), "stress_net_pct": pct(col["st"][mm].astype(float).mean()),
                     "worst_pct": pct(net.min()), "best_pct": pct(net.max()),
                     "avg_held": round(float(col["held"][mm].mean()), 1)}
                ct = cluster_t(mo // 3, ex)
                exf = col["exf"][mm].astype(float); exf = exf[np.isfinite(exf)]
                dcnt = np.sort(np.unique(col["ci"][mm], return_counts=True)[1])[::-1]
                d.update({"quarters": int(len(np.unique(mo // 3))), "net_by_date_pct": pct(by_date_mean(col["ci"][mm], net)),
                          "excess_by_date_pct": pct(by_date_mean(col["ci"][mm], ex)), "busiest_5_dates_share_pct": pct(dcnt[:5].sum() / n, 1),
                          "excess_vs_fallen_pct": pct(exf.mean()) if len(exf) else None,       # against stocks with any fall condition on that day
                          "excess_t": None if ct["t"] is None else round(ct["t"], 2), "excess_t_full": ct["t"], "excess_df": ct["df"]})
                if nm == "oos":
                    bn, be = block_ci(mo, net, BOOT, rng), block_ci(mo, ex, BOOT, rng)
                    # the wider of the month-block bootstrap and the calendar-quarter cluster t interval
                    d["net_ci95_pct"] = widest(bn, cluster_t(mo // 3, net))
                    d["excess_ci95_pct"] = widest(be, ct)
                    d["by_half_year"] = {}
                    for hy in np.unique(mo // 6):
                        q = mo // 6 == hy
                        d["by_half_year"][f"{1970 + hy // 2}H{hy % 2 + 1}"] = [int(q.sum()), pct(net[q].mean()), pct(ex[q].mean())]
                    d["by_year"] = {str(y): [int((mm & (years[col["ci"]] == y)).sum()),
                                             pct(col["net"][mm & (years[col["ci"]] == y)].astype(float).mean()) if (mm & (years[col["ci"]] == y)).any() else None,
                                             pct(col["ex"][mm & (years[col["ci"]] == y)].astype(float).mean()) if (mm & (years[col["ci"]] == y)).any() else None]
                                    for y in ylist if y > int(IS_END[:4])}
                    d["by_tier"] = {t: [int((mm & (col["tier"] == k)).sum()),
                                        pct(col["net"][mm & (col["tier"] == k)].astype(float).mean()) if (mm & (col["tier"] == k)).any() else None]
                                    for k, t in enumerate(("under_5cr", "5_to_25cr", "over_25cr"))}
                    d["by_market"] = {t: [int((mm & (col["nf"] == k)).sum()),
                                          pct(col["net"][mm & (col["nf"] == k)].astype(float).mean()) if (mm & (col["nf"] == k)).any() else None]
                                      for k, t in ((True, "nifty_above_50d"), (False, "nifty_below_50d"))} if nifty_ok else None
                    srt = np.sort(net)
                    cut = max(1, n // 100)
                    d["net_without_best_1pct"] = pct(srt[:-cut].mean()) if n > cut else None
                    u, cnt = np.unique(col["s"][mm], return_counts=True)
                    d["top_stock_share_pct"] = pct(cnt.max() / n, 1)
                row[nm] = d
            if (kind == "top" or PAT_NAMES[i] == "K2") and row["oos"]["n"]:
                row["verdict"] = verdict(row["oos"], tests)
            elif kind == "top":
                row["verdict"] = {"passes": False, "reason": "no out-of-sample trades", "t": None, "t_needed": None}
            out.append(row)
            if (kind == "top" and row["rank"] <= 3) or PAT_NAMES[i] == "K2":      # the three best picks and the owner's own
                for j in np.flatnonzero(m):
                    trades_csv.write(f"{r},{PAT_NAMES[i]},{kind},{stocks[col['s'][j]]['sym']},{calendar[col['ci'][j]]},"
                                     f"{col['net'][j] * 100:.2f},{col['ex'][j] * 100:.2f},{col['st'][j] * 100:.2f},"
                                     f"{int(col['held'][j])},{int(col['tier'][j])},{int(col['nf'][j])},{'oos' if oos[j] else 'is' if ins[j] else 'between'}\n")
        res["by_rule"][r]["picks"] = out
    for r in RULES:
        good = [x["pattern"] for x in res["by_rule"][r]["picks"] if x["kind"] == "top" and x["verdict"]["passes"]]
        nt = len(picks[r]["top"])
        res["by_rule"][r]["verdict"] = {"passes": bool(good), "passing": good, "picks": nt, "tests": tests,
                                        "text": f"{len(good)} of {nt} picks held up out of sample" if nt else "no pattern qualified as a pick in sample"}
    print(f"pass 2 done, {bad2} stock-rules failed, {time.time() - t0:.0f}s")
    if bad2 > 0.02 * len(stocks) * len(RULES):
        print("::error::too many stocks failed: nothing written")
        return 1

    head = {"generated_at": res["generated_at"], "is_end": IS_END, "data_to": str(calendar[-1]), "stocks": len(stocks), "rules": {}}
    for r in RULES:
        pk = [x for x in res["by_rule"][r].get("picks", []) if x["kind"] == "top"]
        pk.sort(key=lambda x: x["rank"])
        k2 = next((x for x in res["by_rule"][r].get("picks", []) if x["pattern"] == "K2"), None)
        head["rules"][r] = {"text": RULE_TEXT[r], "library": res["by_rule"][r]["library"], "benchmark": res["by_rule"][r]["benchmark"],
                            "verdict": res["by_rule"][r]["verdict"],
                            "top": [{"pattern": x["pattern"], "passes": x["verdict"]["passes"], "reason": x["verdict"]["reason"], "is": {k: x["is"].get(k) for k in ("n", "net_pct", "excess_pct", "win_pct")},
                                     "oos": {k: x["oos"].get(k) for k in ("n", "days", "net_pct", "excess_pct", "win_pct", "net_ci95_pct", "excess_ci95_pct", "stress_net_pct",
                                                                         "excess_by_date_pct", "excess_vs_fallen_pct", "excess_t")}}
                                    for x in pk],
                            "stoch_rsi_k2": None if not k2 else {"verdict": k2.get("verdict"), "is": {k: k2["is"].get(k) for k in ("n", "net_pct", "excess_pct", "win_pct")},
                                                                  "oos": {k: k2["oos"].get(k) for k in ("n", "net_pct", "excess_pct", "win_pct", "net_ci95_pct", "excess_ci95_pct")}},
                            "fresh_today": {k: sorted(v) for k, v in today[r].items() if k in {x["pattern"] for x in pk}}}
    md_text = summary_md(res, head)
    files = {"results.json": isd.to_json(res), "headline.json": isd.to_json(head), "summary.md": md_text.encode(),
             "trades.csv.gz": gzip.compress(trades_csv.getvalue().encode())}
    if len(files["trades.csv.gz"]) > 15e6:           # the contents API: keep the out-of-sample trades only
        ls = trades_csv.getvalue().splitlines(True)
        files["trades.csv.gz"] = gzip.compress("".join(ls[:1] + [x for x in ls[1:] if x.endswith(",oos\n")]).encode())
    lost = 0
    local = os.environ.get("TURN_OUT")
    if local:
        os.makedirs(local, exist_ok=True)
        for k, v in files.items():
            with open(os.path.join(local, k), "wb") as f:
                f.write(v)
    else:
        for k, v in files.items():
            for att in range(4):                     # one failed write must not lose the others
                try:
                    rel.priv.put_bytes(f"{OUT_DIR}/{k}", v, f"research-06: {k}")
                    break
                except Exception as e:
                    if att == 3:
                        lost += 1
                        print(f"::error::{k} not written ({type(e).__name__})")
                    else:
                        time.sleep(5 * (att + 1))
    print(f"{len(files) - lost} of {len(files)} files written: {', '.join(f'{k} {len(v)} bytes' for k, v in files.items())}; {time.time() - t0:.0f}s")
    return 1 if lost else 0


def _z(q):
    """Upper-tail normal quantile (Acklam's approximation is not needed: bisection on erfc)."""
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def summary_md(res, head):
    L = ["# research-06: turning points", "",
         f"Data to {head['data_to']}, {res['stocks']} stocks, picks made on signals to {res['is_end']}, judged after. "
         f"After costs. Excess = against every eligible stock entered the same day under the same rule. Not advice.", "",
         "**How to read it.** All figures are average % per trade. IS (in sample) = the years the patterns were chosen on, so those figures are "
         "biased up; OOS (out of sample) = later years, the only ones that count. Trades whose longest hold runs past the split date or the "
         "end of the data are in neither. A + means all conditions on the same day (key at the end). "
         "95% = the likely range of the excess. Stress = higher slippage. Each date once = every signal date counts "
         "once, however many stocks signalled. Excess over fallen stocks = against stocks with any fall condition on that day. "
         "Holds up = passed every out-of-sample check. Many picks share conditions and trades: ten that hold up are not ten separate findings.", "",
         f"Costs: delivery {res['costs']['delivery_pct']}% a round trip at Rs {isd.TRADE_VALUE:,.0f} a trade (a smaller trade pays more), plus slippage by turnover.", ""]
    for r, h in head["rules"].items():
        lib = h["library"]
        L += [f"## {r}: {h['text']}", "", f"**Verdict: {h['verdict']['text']}.**", "",
              f"All eligible stock-days, net: in-sample {h['benchmark']['is_bench_net_pct']}%, out-of-sample {h['benchmark']['oos_bench_net_pct']}%.",
              f"Library: {lib['candidates_with_enough_trades']} candidate patterns; {lib['share_oos_excess_positive']}% beat the same-day average out of sample; "
              f"IS-to-OOS rank correlation {None if lib['is_oos_rank_corr_excess'] is None else round(lib['is_oos_rank_corr_excess'], 3)}; "
              f"the best in-sample tenth: median excess {lib['top_is_decile']['median_is_excess_pct']}% in sample, {lib['top_is_decile']['median_oos_excess_pct']}% out of sample.", "",
              "| # | Pattern | IS n | IS net | IS excess | OOS n | OOS net | OOS excess | OOS excess 95% | OOS win | stress net | each date once: excess | excess over fallen stocks | Holds up? |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, x in enumerate(h["top"], 1):
            o = x["oos"]
            L.append(f"| {i} | {x['pattern']} | {x['is']['n']} | {x['is']['net_pct']} | {x['is']['excess_pct']} | {o.get('n')} | {o.get('net_pct')} | "
                     f"{o.get('excess_pct')} | {o.get('excess_ci95_pct')} | {o.get('win_pct')} | {o.get('stress_net_pct')} | "
                     f"{o.get('excess_by_date_pct')} | {o.get('excess_vs_fallen_pct')} | {'yes' if x['passes'] else 'no: ' + x['reason']} |")
        k = h["stoch_rsi_k2"]
        if k:
            L += ["", f"Stoch RSI K<2 alone: IS n {k['is'].get('n')}, net {k['is'].get('net_pct')}%, excess {k['is'].get('excess_pct')}%; "
                      f"OOS n {k['oos'].get('n')}, net {k['oos'].get('net_pct')}%, excess {k['oos'].get('excess_pct')}% {k['oos'].get('excess_ci95_pct')}. "
                      + ("Holds up: " + ("yes." if k["verdict"]["passes"] else "no: " + k["verdict"]["reason"] + ".") if k.get("verdict") else "")]
        L.append("")
    L += ["## Limits", "- Stocks delisted before today are missing (flatters dip-buying).", "- Daily bars: the stop is assumed to come before the target inside a day.",
          "- Many patterns were tried: only the out-of-sample columns count.",
          "- R3's excess is also corrected for how far the stop sits from the entry price, so it is not simply net less the all-stocks average.",
          "- The Rs 20 price floor uses prices already adjusted for later splits, which removes some later winners.",
          "- Falls over missing sessions: a drop near a half or more is read as a split or bonus, though it could be a run of locked lower circuits (flatters)."]
    used = {c for h in head["rules"].values() for x in h["top"] for c in x["pattern"].split("+")} | {"K2"}
    L += ["", "## Key to the conditions", ""] + [f"- **{k}**: {res['conditions'][k]['text']}" for k in KEYS if k in used]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:                           # a message or traceback could carry a symbol, a price or an address
        tb = e.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        print(f"::error::{type(e).__name__} at line {tb.tb_lineno}; message withheld from the public log")
        rc = 1
    sys.exit(rc)
