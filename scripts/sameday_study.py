#!/usr/bin/env python3
"""
sameday_study.py - research-08: does same-day / few-day range trading have an edge after costs?

The style tested: a resting buy low in the day, sold 1-3% higher the same day or within days, in in-season cycle stocks.
A position in "today's range" is known only at the close, so every entry here is a price that can be written down before
(or at) the open.

Data (PRIVATE, never printed): the 1-minute archive, read and cleaned as intraday_study.py does (source_assets, grid,
ca_events, KNOWN_CA, liq_slip, charges_pct), and the release "daily-history" (regular-session calendar, and daily bars
from Feb 2015 for season windows chosen on earlier years only).

Groups of stock-days (a day can be in several):
  in_season    cycle stocks (grade STRONG or MODERATE today), months of the Cycles tab window. LOOK-AHEAD: the window
               and the grade were fitted on the whole history.
  off_season   the same stocks, other months
  non_cycle    CONTROLS stocks graded WEAK or NONE, nearest in market cap, all months
  wf_season    any stock here, months of the window cycles.py would have picked on data to the previous 31 December,
               if its grade then was STRONG or MODERATE (no look-ahead in the months; the stock list is still today's)
  wf_off       the same stocks and years, other months
  in_held      in_season stocks whose latest walk-forward season held (wf_worked). LOOK-AHEAD: that season is in the test years
A stock-day is eligible on earlier data only: 60+ sessions, close >= Rs 20, median turnover of the previous 60
sessions >= Rs 5 crore, median candles of the previous 20 sessions >= 300.

Entries: ENTRIES. Limits stand from the open (or from 09:16 when set from the open) to 15:00.
  Fill: a 1-minute low must go THROUGH the limit by max(0.05%, one 5-paise tick); fills at the limit. A day that opens
  through the limit fills at the open; a limit set from the open that is already passed when it goes in fills at that
  minute's open. A touch-only fill is a sensitivity run on the picks.
Exits: EXITS = target (1, 1.5, 2, 3%) x sessions carried (0, 2, 5, 10) x STRUCT (no stop, -2%, -4%, one equal lot added
  2% lower with no stop, the same with a -4% stop). Unsold at 15:20 on the last session: sold at that price.
  True minute order. Same minute target and stop: stop. Same minute target and add: the add, no sale. The fill minute can
  hit the stop or the add (the price fell through them after the fill), never the target. A target needs a print
  through it (0.05%); a stop triggers on touch and fills at the worse of stop and that minute's open.
Costs: intraday_study.charges_pct (same-day or delivery, Rs 1 lakh) + slippage a side by turnover on every leg; stress =
  the higher of 1.5x that and 0.15% (0.25% under Rs 5 crore). Return = profit / money set aside: one lot, or two
  lots for the add-on rules whether or not the second is bought. (Dividing by the lots actually bought would halve only
  the losers' percentages and make adding look good in a pure random walk.)
Comparisons
  later   the same exit from the quarter-hour marks of the same stock-day AFTER the fill. The fair one: 0 without an edge.
  any     the same exit from every quarter-hour mark of that day. NOT fair: on a day that fell to the limit, earlier
          buys paid more, so a limit "beats" this even in a random walk. Shown because it is the natural question.
  mirror  is +1.5% reached that day more often than its mirror image -1.5%? Equal without an edge.
  open    the same exit bought at the open, per order placed (an unfilled order earns 0).
  hold    the stock held through the season, whole and scaled to the same share of sessions.
  deposit 7% a year on the money while it is in the trade, and on the money kept ready.
Choice: per entry family and horizon (same day / carried) the best three entries by in-sample net over deposit
  (signals to 2022-12-31), each with its best exit; plus three owner-like rules fixed in advance (OWNER). verdict() judges
  them on 2023 on: profit over a deposit past a Bonferroni bar (calendar-quarter clustered t, never rounded first), "later" at
  t LATER_T (clock and open buys: the family bar), and a list of plain checks. Bars were fixed on synthetic data before the first real run. Every variant is in results.json.
  Signals whose 10-session window crosses 2022-12-31 or the end of the data are left out.

Output (PRIVATE repo, analysis/research-08/, or research-08-subset/ when stocks are named): results.json, stocks.json (each
cycle stock), summary.md, then headline.json, written last and only if the others were: the sign of a complete run. Public
log: counts and timings.
Cache: release "study-cache", files sameday-<key>-NN.parquet (12 stocks each).
Env: SECRETS_REPO_PAT, SECRETS_REPO; SD_SYMBOLS (only these stocks; on GitHub taken from the event file, so
the public log does not show them), SD_CONTROLS (120), SD_REFRESH=1, SD_WORKERS,
SD_EXTRACT_MIN (170). Tests: SD_LOCAL_ROOT (folder releases/<tag>/<file>), SD_OUT, SD_SUMMARY, SD_NO_WF=1.
Not financial advice; nothing here trades.
"""
import hashlib, json, math, os, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402
import minute_daily as md             # noqa: E402
import turn_study as ts               # noqa: E402  (its tested statistics: quarter-cluster t, Student t, bad_print_rows)

OUT_DIR = "analysis/research-08"
WORK = os.environ.get("SD_WORK", "/tmp/sameday")
IS_END = "2022-12-31"
NMIN = isd.NMIN
M_EXIT, M_LASTFILL = isd.M1520, 344                 # time exit at the 15:20 bar's close; buys stand to 14:59
THROUGH, TICK = 0.0005, 0.05
MIN_BARS, MIN_PRICE, MIN_TURNOVER, MIN_CANDLES = 60, 20.0, 5e7, 300
TARGETS, CARRY = (0.01, 0.015, 0.02, 0.03), (0, 2, 5, 10)
STRUCT = ((None, 0), (0.02, 0), (0.04, 0), (None, 1), (0.04, 1))        # (stop, add-on lots)
ADD_AT, MAXN = 0.02, max(CARRY)
EXITS = [(T, N, S, A) for N in CARRY for T in TARGETS for S, A in STRUCT]
NX = len(EXITS)
ENTRIES = [                                          # key, family, meaning
    ("ATR25", "atr", "limit at yesterday's close less 0.25 x ATR"), ("ATR50", "atr", "limit at yesterday's close less 0.5 x ATR"),
    ("ATR75", "atr", "limit at yesterday's close less 0.75 x ATR"), ("ATR100", "atr", "limit at yesterday's close less 1 x ATR"),
    ("ATR150", "atr", "limit at yesterday's close less 1.5 x ATR"),
    ("OPN05", "open", "limit 0.5% below today's open"), ("OPN10", "open", "limit 1% below today's open"),
    ("OPN15", "open", "limit 1.5% below today's open"), ("OPN20", "open", "limit 2% below today's open"),
    ("PDL", "prior_day", "limit at yesterday's low"), ("PD33", "prior_day", "limit at the lower third of yesterday's range"),
    ("LOW5", "range", "limit at the low of the last 5 sessions"), ("THIRD5", "range", "limit at the lower third of the last 5 sessions' range"),
    ("LOW10", "range", "limit at the low of the last 10 sessions"), ("THIRD10", "range", "limit at the lower third of the last 10 sessions' range"),
    ("OPEN", "baseline", "buy at the open"), ("C1000", "baseline", "buy at 10:00"), ("C1100", "baseline", "buy at 11:00"), ("C1300", "baseline", "buy at 13:00"),
]
EK = [e[0] for e in ENTRIES]
NE = len(EK)
CLOCK = {"C1000": 45, "C1100": 105, "C1300": 225}
GRID = np.arange(15, 346, 15)                        # quarter-hour marks 09:30 .. 15:00 (the comparison entries)
NG = len(GRID)
GROUPS = ["in_season", "off_season", "non_cycle", "wf_season", "wf_off", "in_held"]
OWNER = [("PD33", 0.015, 0, None, 0), ("PD33", 0.015, 10, None, 0), ("PD33", 0.015, 10, None, 1)]
TOP_N, MIN_IS = 3, 300
MIN_OOS_N, MIN_OOS_DAYS, MIN_OOS_QTRS = 100, 30, 8
LATER_T = 2.5            # "later" for a limit order: not the family bar, because the strict fill rule already scores it 0.02-0.08% below 0 on random data
VOL_EDGES = np.array([.015, .02, .025, .03, .035, .04, .05])
CONTROLS = int(os.environ.get("SD_CONTROLS") or 120)
SHARD = 12
SEED = 20261226
FD_SESSION = isd.FD_RATE / 248.0                     # deposit interest for one session's money
C_INTRA, C_DEL = isd.charges_pct("intraday"), isd.charges_pct("delivery")
Q = ["n", "net", "over", "stress", "win", "later", "any", "capdays", "gross"]
OQ = ["orders", "fills", "at_open", "day_unfilled", "day_filled", "fwd5_unfilled", "fwd5_filled"]
RQ = ["n", "up", "dn", "any_up", "later_up", "diff"]
TQ = ["n", "diff", "net", "later"]                   # touch fills, +1.5% same day: the kind end of the fill assumption
BIG = 10 ** 6
EXTRACT = {}                                         # how many source files were read or left out (goes into the results)
CUT = {N: N * NMIN + M_EXIT for N in CARRY}          # last usable minute, counted from the entry day's 09:15


def exit_name(x):
    T, N, S, A = EXITS[x]
    return (f"+{T * 100:g}%, " + ("same day" if N == 0 else f"up to {N} sessions") + (f", stop -{S * 100:g}%" if S else ", no stop")
            + (", one lot added 2% lower" if A else ""))


def exit_id(T, N, S, A):
    return EXITS.index((T, N, S, A))


# ── one stock's days ─────────────────────────────────────────────────────────────────────────────────────────
def prepare(table, sym, calendar, unadj, volume=False):
    """Minute table of one stock -> dict of arrays on its regular sessions, corporate actions adjusted; or None."""
    g = isd.grid(table)
    if g is None:
        return None
    kd = np.isin(g["days"], calendar)
    if kd.sum() < MIN_BARS + MAXN + 2:
        return None
    g = {k: v[kd] if isinstance(v, np.ndarray) else v for k, v in g.items()}
    bad = ts.bad_print_rows(g["O"][:, 0], g["C"][:, -1])
    if bad.any():
        g = {k: v[~bad] if isinstance(v, np.ndarray) else v for k, v in g.items()}
    days, O, H, L, C = g["days"], g["O"], g["H"], g["L"], g["C"]
    n = len(days)
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, O[:, 0], C[:, -1], prev_ok, unadj)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j < n and days[j] == np.datetime64(d_, "D") and prev_ok[j] and not ev[j]:
            ev[j] = True; fct[j] = float(O[j, 0] / C[j - 1, -1])
    hole_fall = ev & ~prev_ok & (fct > 0.6) & (fct < 1)          # locked falls over missing sessions stay losses (turn_study)
    ev &= ~hole_fall; fct = np.where(hole_fall, 1.0, fct)
    mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0] if ev.any() else np.ones(n)
    if ev.any():
        O, H, L, C = (a * mult[:, None] for a in (O, H, L, C))
    close, dhi, dlo = C[:, -1], H.max(1), L.min(1)
    pc = np.r_[np.nan, close[:-1]]
    # a carried minute (no trade: one price, equal to the last close) can fill nothing
    idle = np.zeros(H.shape, bool)
    idle[:, 1:] = (H[:, 1:] == L[:, 1:]) & (O[:, 1:] == C[:, 1:]) & (C[:, 1:] == C[:, :-1])
    one = dhi == dlo
    with np.errstate(invalid="ignore"):
        lock_dn, lock_up = one & (close < pc * 0.985), one & (close > pc * 1.015)
    idle |= lock_dn[:, None]                                     # locked at the lower circuit all day: no buyer
    Hm = np.where(idle, -np.inf, H); Lm = np.where(idle, np.inf, L)
    tr = np.fmax(dhi - dlo, np.fmax(np.abs(dhi - pc), np.abs(dlo - pc)))
    atr = pd.Series(tr).rolling(14).mean().shift(1).values
    s = pd.Series
    p = {"sym": sym, "days": days, "ci": ci, "O": O, "C": C, "up": Hm, "dn": -Lm, "mult": mult, "close": close, "pc": pc, "atr": atr,
         "pl": s(dlo).shift(1).values, "ph": s(dhi).shift(1).values,
         "value": minute_value(table, days) if volume else None,
         "lo5": s(dlo).rolling(5).min().shift(1).values, "hi5": s(dhi).rolling(5).max().shift(1).values,
         "lo10": s(dlo).rolling(10).min().shift(1).values, "hi10": s(dhi).rolling(10).max().shift(1).values}
    for k in ("up", "dn"):
        p[k + "_c"] = np.maximum.accumulate(p[k], axis=1); p[k + "_d"] = p[k + "_c"][:, -1]
    # orders worked out from the opening price stand from the minute after the first trade (09:16, or later if trading began late)
    aft = np.arange(NMIN)[None, :] > first_minute(table, days)[:, None]
    p["dn_c1"] = np.maximum.accumulate(np.where(aft, p["dn"], -np.inf)[:, 1:], axis=1)
    p["m1"] = np.where((aft & ~idle).any(1), (aft & ~idle).argmax(1), NMIN - 1)       # the first minute with a trade they can meet
    # stuck at the lower circuit into 15:20 (no buyer): a time exit waits for the next session's open
    with np.errstate(invalid="ignore"):
        pin = lock_dn | ((H[:, M_EXIT - 30:M_EXIT + 1].max(1) <= dlo) & (C[:, M_EXIT] < pc * 0.955))
    p["tx"], p["roll"] = C[:, M_EXIT].copy(), np.zeros(n, int)
    for i in np.flatnonzero(pin[:-1])[::-1]:
        again = lock_dn[i + 1] and p["roll"][i + 1] > 0
        p["tx"][i], p["roll"][i] = (p["tx"][i + 1], p["roll"][i + 1] + 1) if again else (O[i + 1, 0], 1)
    slip = isd.liq_slip(g["turnover"])
    med = s(g["turnover"]).shift(1).rolling(isd.LIQ_WIN, min_periods=MIN_BARS).median().values
    cand = s(g["nbars"].astype(float)).shift(1).rolling(20).median().values
    p["slip"] = slip
    p["stress"] = np.maximum(1.5 * slip, np.where(med < 5e7, 0.0025, isd.SLIP_STRESS))
    with np.errstate(invalid="ignore"):
        el = (np.arange(n) >= MIN_BARS) & (pc / mult >= MIN_PRICE) & (med >= MIN_TURNOVER) & (cand >= MIN_CANDLES) & (atr > 0) & np.isfinite(pc)
    base = el.copy()
    near = np.zeros(n, bool)
    for j in np.flatnonzero(ev):                                 # a wrong factor would be a false move: no trade across one
        near[max(0, j - MAXN):j + 1] = True
    late = np.arange(n) + MAXN >= n
    p["elig"] = el & ~near & ~late & ~lock_up
    p["checks"] = {"eligible_days": int(p["elig"].sum()), "corporate_action_nights": int(ev.sum()),
                   "days_left_out_near_one": int((base & near).sum()), "nonstandard_falls_read_as_one": int((ev & (fct < 1) & ~np.isin(fct, isd.CA_FACTORS)).sum()),
                   "falls_read_as_one_in_adjusted_months": int((ev & (fct < 1) & (np.ones(n, bool) if unadj is None else days < np.datetime64(unadj, "D"))).sum()),
                   "days_stuck_at_lower_circuit_at_1520": int((base & pin).sum()), "days_first_trade_after_0915": int((base & ~aft[:, 1]).sum()),
                   "falls_across_missing_sessions_kept": int(hole_fall.sum()), "bad_print_days": int(bad.sum()),
                   "days_locked_up": int((base & lock_up).sum()), "last_days_left_out_stock_data_ends_early": int((base & late).sum()) if days[-1] < calendar[-1] else 0, "days_locked_down": int((base & lock_dn).sum()),
                   "eligible_days_under_300_candles": int((p["elig"] & (g["nbars"] < MIN_CANDLES)).sum())}
    return p


def first_minute(table, days):
    """Minute (from 09:15) of each day's first candle: earlier minutes only carry its price back."""
    t = table.column("time").to_numpy().astype("datetime64[m]").astype(np.int64) + 330        # UTC -> IST
    d, m = (t // 1440).astype("datetime64[D]"), t % 1440 - 555
    i = np.minimum(np.searchsorted(days, d), len(days) - 1)
    ok = (m >= 0) & (m < NMIN) & (days[i] == d)
    out = np.full(len(days), NMIN - 1)
    np.minimum.at(out, i[ok], m[ok])
    return out


def minute_value(table, days):
    """Rupees traded in each minute, [days x minutes] (only to size fills against real volume)."""
    t = table.select(["time", "close", "volume"]).to_pandas()
    tt = t["time"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    m = (tt.dt.hour * 60 + tt.dt.minute - 555).values
    d = tt.values.astype("datetime64[D]")
    i = np.minimum(np.searchsorted(days, d), len(days) - 1)
    ok = (m >= 0) & (m < NMIN) & (days[i] == d)
    out = np.zeros((len(days), NMIN), np.float32)
    out[i[ok], m[ok]] = (t["close"] * t["volume"].fillna(0)).values[ok]
    return out


# ── entries and exits ────────────────────────────────────────────────────────────────────────────────────────
def limit_price(p, key, r):
    """The limit for entry `key` on rows r: earlier sessions only (OPN*: also today's opening price)."""
    if key.startswith("ATR"):
        return p["pc"][r] - int(key[3:]) / 100 * p["atr"][r]
    if key.startswith("OPN"):
        return p["O"][r, 0] * (1 - int(key[3:]) / 1000)
    return {"PDL": lambda: p["pl"][r], "PD33": lambda: p["pl"][r] + (p["ph"][r] - p["pl"][r]) / 3,
            "LOW5": lambda: p["lo5"][r], "THIRD5": lambda: p["lo5"][r] + (p["hi5"][r] - p["lo5"][r]) / 3,
            "LOW10": lambda: p["lo10"][r], "THIRD10": lambda: p["lo10"][r] + (p["hi10"][r] - p["lo10"][r]) / 3}[key]()


def through(p, r, price, frac=THROUGH, tick=TICK):
    """How far (as a fraction) a print must go past a resting order: 0.05% or one tick, whichever is more."""
    return np.maximum(frac, tick * p["mult"][r] / price)


def fill(p, key, r, touch=False):
    """-> (filled, price, minute, at the open?, scan the fill minute for stop/add?) for an order on rows r."""
    n = len(r)
    if key == "OPEN":
        return np.ones(n, bool), p["O"][r, 0].copy(), np.zeros(n, int), np.ones(n, bool), True
    if key in CLOCK:
        return np.ones(n, bool), p["C"][r, CLOCK[key]].copy(), np.full(n, CLOCK[key]), np.zeros(n, bool), False
    lim = limit_price(p, key, r)
    ok = np.isfinite(lim) & (lim > 0)
    lim = np.where(ok, lim, 1.0)
    lvl = lim * (1 - (0.0 if touch else through(p, r, lim)))
    late = key.startswith("OPN")                                 # placed once the open is known: works from 09:16
    cum = p["dn_c1"] if late else p["dn_c"]
    m = (cum[r] < -lvl[:, None]).sum(1) + (1 if late else 0)
    at_open = np.zeros(n, bool) if late else p["O"][r, 0] <= lvl
    m = np.where(at_open, 0, m)
    price = np.where(at_open, p["O"][r, 0], lim)
    if late:                                                     # already below the limit when the order goes in: filled at that price
        m1 = p["m1"][r]; o1 = p["O"][r, m1]
        now = (o1 <= lvl) & (p["dn"][r, m1] > -np.inf)
        m, price = np.where(now, m1, m), np.where(now, o1, price)
    return ok & (m <= M_LASTFILL), price, m, at_open & ok, True


class Path:
    """Prices from minute start[i] of row rb[i] on, then the next `days` rows. side 'up' = highs, 'dn' = -lows."""
    def __init__(self, p, rb, start, side, days=MAXN):
        self.c, self.rb = p[side + "_c"], rb
        x = np.where(np.arange(NMIN)[None, :] < start[:, None], -np.inf, p[side][rb])
        self.x = np.maximum.accumulate(x, axis=1)
        dm, n = p[side + "_d"], len(p["days"])
        nx = rb[:, None] + np.arange(1, days + 1)[None, :]
        self.d = np.maximum.accumulate(np.where(nx < n, dm[np.minimum(nx, n - 1)], -np.inf), axis=1)

    def first(self, lvl):
        """First minute (from 09:15 of row rb, 375 a session) at which the price is >= lvl; BIG if never."""
        m = (self.x < lvl[:, None]).sum(1)
        out = np.where(m < NMIN, m, BIG)
        k = np.flatnonzero(m == NMIN)
        if len(k) and self.d.shape[1]:
            d = (self.d[k] < lvl[k, None]).sum(1)
            h = d < self.d.shape[1]
            k, d = k[h], d[h]
            if len(k):
                out[k] = (d + 1) * NMIN + (self.c[self.rb[k] + 1 + d] < lvl[k, None]).sum(1)
        return out


def bar_open(p, r, gm):
    """Opening price of minute gm counted from row r (rows where gm is BIG get NaN)."""
    ok = gm < BIG
    d, m = np.where(ok, gm // NMIN, 0), np.where(ok, gm % NMIN, 0)
    return np.where(ok, p["O"][np.minimum(r + d, len(p["O"]) - 1), m], np.nan)


def session_open(gm):
    return (gm < BIG) & (gm >= NMIN) & (gm % NMIN == 0)


def simulate(p, r, E, tau, scan_fill_minute, touch=False):
    """Every exit rule for entries at price E in minute tau of rows r.
    -> dict of [NX, len(r)] arrays: gross (profit / money set aside), net, stress, capdays (sessions x share of that money in use),
    exit (minute counted from the entry day's 09:15), kind (1 target, -1 stop, 0 time), lots; and per entry
    up15 / dn15 (same day: +1.5% reached, its mirror image reached)."""
    n = len(r)
    def th(price):
        return 0.0 if touch else through(p, r, price)
    up = Path(p, r, tau + 1, "up")
    dn = Path(p, r, tau + (0 if scan_fill_minute else 1), "dn")
    gT, pT = {}, {}
    for T in TARGETS:
        lv = E * (1 + T)
        gT[T] = up.first(lv * (1 + th(lv)))
        o = bar_open(p, r, gT[T])
        pT[T] = np.where(session_open(gT[T]), np.fmax(lv, o), lv)          # an opening price beyond the target is what it gets
    gS, pS = {None: np.full(n, BIG)}, {None: np.full(n, np.nan)}
    for S in (0.02, 0.04):
        lv = E * (1 - S)
        gS[S] = dn.first(-lv)
        pS[S] = np.fmin(lv, bar_open(p, r, gS[S]))
    lv = E * (1 - ADD_AT)
    gA = dn.first(-lv * (1 - th(lv)))
    pA = np.where(session_open(gA), np.fmin(lv, bar_open(p, r, gA)), lv)
    has = np.flatnonzero(gA <= CUT[MAXN])
    avg = np.where(gA < BIG, (E + pA) / 2, E)
    gU, pU = {T: np.full(n, BIG) for T in TARGETS}, {T: np.full(n, np.nan) for T in TARGETS}
    if len(has):
        da = gA[has] // NMIN
        ua = Path(p, r[has] + da, gA[has] % NMIN + 1, "up")
        for T in TARGETS:
            lv2 = avg[has] * (1 + T)
            g2 = ua.first(lv2 * (1 + (0.0 if touch else through(p, r[has], lv2))))
            g2 = np.where(g2 < BIG, g2 + da * NMIN, BIG)
            gU[T][has] = g2
            pU[T][has] = np.where(session_open(g2), np.fmax(lv2, bar_open(p, r[has], g2)), lv2)
    slip, stress, ci = p["slip"][r], p["stress"][r], p["ci"]
    out = {k: np.empty((NX, n)) for k in ("gross", "net", "stress", "capdays")}
    out["exit"], out["kind"], out["lots"] = np.empty((NX, n), int), np.empty((NX, n), int), np.empty((NX, n), int)
    out["avg"] = np.empty((NX, n))
    for x, (T, N, S, A) in enumerate(EXITS):
        cut = CUT[N]
        gs, gt, pt, cost_px = gS[S], gT[T], pT[T], E
        added = np.zeros(n, bool)
        if A:                                                    # the add comes first unless the target was sold in an earlier minute
            added = (gA <= gT[T]) & (gA <= cut)
            gt, pt, cost_px = np.where(added, gU[T], gt), np.where(added, pU[T], pt), np.where(added, avg, E)
        stop = (gs <= gt) & (gs <= cut)
        targ = ~stop & (gt <= cut)
        g = np.where(stop, gs, np.where(targ, gt, cut))
        px = np.where(stop, pS[S], np.where(targ, pt, p["tx"][r + N]))
        d = g // NMIN
        lots = 1 + added
        use = lots / (1 + A)                                     # share of the money set aside that is in the trade
        gross = use * (px / cost_px - 1)
        wait = np.where(stop | targ, 0, p["roll"][r + N])        # sessions a time exit had to wait at the lower circuit
        chg = np.where(d + wait == 0, C_INTRA, C_DEL)
        held = (ci[r + d] - ci[r] + 1.0 + wait) / (1 + A)
        if A:
            d2 = np.where(added, gA // NMIN, 0)
            chg = np.where(added, (chg + np.where(d + wait == d2, C_INTRA, C_DEL)) / 2, chg)
            held = np.where(added, held + (ci[r + d] - ci[r + d2] + 1.0 + wait) / 2, held)
        out["gross"][x], out["net"][x], out["stress"][x] = gross, gross - use * (chg + 2 * slip), gross - use * (chg + 2 * stress)
        out["capdays"][x], out["exit"][x], out["lots"][x], out["avg"][x] = held, g, lots, cost_px
        out["kind"][x] = np.where(stop, -1, np.where(targ, 1, 0))
    # +1.5% against its mirror image -1.4778% (the same distance as a ratio), both through, both from the next minute
    mir = E / 1.015
    out["up15"] = gT[0.015] <= CUT[0]
    dn1 = dn if not scan_fill_minute else Path(p, r, tau + 1, "dn", 0)
    out["dn15"] = dn1.first(-mir * (1 - th(mir))) <= CUT[0]
    return out


def group_masks(p, ctx):
    """[len(GROUPS), days] flags."""
    sym = p["sym"]
    mon = p["days"].astype("datetime64[M]").astype(int) % 12 + 1
    yr = p["days"].astype("datetime64[Y]").astype(int) + 1970
    G = np.zeros((len(GROUPS), len(mon)), bool)
    se = ctx["season"].get(sym)
    if se is not None:
        G[0] = np.isin(mon, list(se)); G[1] = ~G[0]
        if sym in ctx["held"]:
            G[5] = G[0]
    else:
        G[2] = True
    w = ctx["wf"].get(sym) or {}
    for y in np.unique(yr):
        if int(y) in w:
            q = yr == y
            G[3, q] = np.isin(mon[q], list(w[int(y)])); G[4, q] = ~G[3, q]
    return G


def sample_of(p, ctx):
    """1 in-sample, 2 out-of-sample, 0 neither (its longest trade would cross the split)."""
    e = ctx["is_end_i"]
    return np.where(p["ci"] >= e, 2, np.where(p["ci"] + MAXN < e, 1, 0))


def month_sums(vals, mo, M):
    """vals [k, n] with mo ascending -> [k, M] sums by month."""
    out = np.zeros((len(vals), M))
    if len(mo):
        st = np.flatnonzero(np.r_[True, mo[1:] != mo[:-1]])
        out[:, mo[st]] = np.add.reduceat(vals, st, axis=1)
    return out


# ── pass 1: every variant, summed by group and month ─────────────────────────────────────────────────────────
def usable_rows(p, ctx):
    G, smp = group_masks(p, ctx), sample_of(p, ctx)
    r = np.flatnonzero(p["elig"] & (smp > 0) & G.any(0))
    return r, G[:, r], smp[r]


def grid_runs(p, r):
    """The comparison entries: gross [NG, NX, n], +1.5% reached [NG, n], for every quarter-hour mark."""
    gg = np.empty((NG, NX, len(r)), np.float32); hit = np.zeros((NG, len(r)), bool)
    for k, m in enumerate(GRID):
        s = simulate(p, r, p["C"][r, m].copy(), np.full(len(r), m), False)
        gg[k] = s["gross"]; hit[k] = s["up15"]
    return gg, hit


def one_stock(p, ctx):
    M, NGp = ctx["M"], len(GROUPS)
    r, G, smp = usable_rows(p, ctx)
    A = np.zeros((NE, NX, NGp, M, len(Q))); OR = np.zeros((NE, NGp, M, len(OQ))); RE = np.zeros((NE, NGp, M, len(RQ)))
    FC = np.zeros((NE, NGp, 3, NG, len(VOL_EDGES) + 1)); GC = np.zeros((2, NGp, 3, NG, len(VOL_EDGES) + 1))
    PS = np.zeros((NE, NX, 2, 3), np.float32); RS = np.zeros((NE, 2, 2, 5))
    TE = np.zeros((NE, NGp, M, len(TQ)))
    if not len(r):
        return A, OR, RE, FC, GC, TE, PS, RS
    mo = ctx["mo"][p["ci"][r]]
    vol = np.digitize(p["atr"][r] / p["pc"][r], VOL_EDGES)
    gg, hit = grid_runs(p, r)
    for gi in range(NGp):
        for k in range(NG):
            q = G[gi]
            np.add.at(GC[0, gi], (smp[q], k, vol[q]), 1); np.add.at(GC[1, gi], (smp[q], k, vol[q]), hit[k, q])
    g_all, h_all = gg.mean(0), hit.mean(0)
    suf = np.cumsum(gg[::-1], axis=0, dtype=np.float64)[::-1]           # sum over marks k..end
    hsuf = np.cumsum(hit[::-1], axis=0)[::-1]
    del gg
    dayret = p["C"][r, M_EXIT] / p["O"][r, 0] - 1
    fwd5 = p["close"][r + 5] / p["O"][r, 0] - 1
    x15 = exit_id(0.015, 0, None, 0)
    for e, key in enumerate(EK):
        ok, E, tau, at_open, sfm = fill(p, key, r)
        if not at_open.all() and key not in CLOCK:
            ok2, E2, tau2, _, _ = fill(p, key, r, touch=True)
            f2 = np.flatnonzero(ok2)
            if len(f2):
                s2 = simulate(p, r[f2], E2[f2], tau2[f2], sfm, touch=True)
                k2 = tau2[f2] // 15
                tv = np.array([np.ones(len(f2)), s2["up15"].astype(float) - s2["dn15"], s2["net"][x15], s2["gross"][x15] - suf[k2, x15, f2] / (NG - k2)])
                for gi in range(NGp):
                    q = G[gi][f2]
                    TE[e, gi] = month_sums(tv[:, q], mo[f2][q], M).T
        f = np.flatnonzero(ok)
        ov = np.array([np.ones(len(r)), ok, at_open & ok, dayret * ~ok, dayret * ok, fwd5 * ~ok, fwd5 * ok])
        for gi in range(NGp):
            q = G[gi]
            OR[e, gi] = month_sums(ov[:, q], mo[q], M).T
        for gi in (0, 1):
            for si in (1, 2):
                RS[e, gi, si - 1, 0] = (G[gi] & (smp == si)).sum()
        if not len(f):
            continue
        s = simulate(p, r[f], E[f], tau[f], sfm)
        k = tau[f] // 15                                               # first quarter-hour mark after the fill minute
        cnt = NG - k
        later = suf[k, :, f].T / cnt
        V = {"n": np.ones((NX, len(f))), "net": s["net"], "over": s["net"] - FD_SESSION * s["capdays"], "stress": s["stress"],
             "win": (s["net"] > 0).astype(float), "later": s["gross"] - later, "any": s["gross"] - g_all[:, f],
             "capdays": s["capdays"], "gross": s["gross"]}
        rv = np.array([np.ones(len(f)), s["up15"], s["dn15"], h_all[f], hsuf[k, f] / cnt, s["up15"].astype(float) - s["dn15"]])
        for gi in range(NGp):
            q = G[gi][f]
            if not q.any():
                continue
            for qi, nm in enumerate(Q):
                A[e, :, gi, :, qi] = month_sums(V[nm][:, q], mo[f][q], M)
            RE[e, gi] = month_sums(rv[:, q], mo[f][q], M).T
            np.add.at(FC[e, gi], (smp[f][q], np.minimum(k[q], NG - 1), vol[f][q]), 1)
        for si in (1, 2):
            q = G[0][f] & (smp[f] == si)
            if q.any():
                PS[e, :, si - 1, 0] = q.sum(); PS[e, :, si - 1, 1] = s["net"][:, q].sum(1); PS[e, :, si - 1, 2] = (s["net"][:, q] > 0).sum(1)
            for gi in (0, 1):
                q = G[gi][f] & (smp[f] == si)
                RS[e, gi, si - 1, 1:] = [q.sum(), s["up15"][q].sum(), s["dn15"][q].sum(), s["net"][x15, q].sum()]
    return A, OR, RE, FC, GC, TE, PS, RS


# ── pass 2: the picks' trades, tails and whole seasons ───────────────────────────────────────────────────────
def seasons_of(p, se, ctx):
    """[(rows, start label, sample, finished)] of a stock's seasons (runs of consecutive in-season months)."""
    ym = p["days"].astype("datetime64[M]").astype(int)
    ins = np.isin(ym % 12 + 1, list(se))
    if len(se) == 12:
        return []
    first = next(m for m in se if (m - 2) % 12 + 1 not in se)              # entry month
    start = ym - (ym % 12 + 1 - first) % 12                                # month number the season began in
    out = []
    for s0 in np.unique(start[ins]):
        rows = np.flatnonzero(ins & (start == s0))
        end = s0 + len(se)                                                 # first month after the season
        full = ym[rows[0]] == s0 and len(rows) >= 14 * len(se)
        a = int(np.searchsorted(ctx["cal_m"], s0)); b = int(np.searchsorted(ctx["cal_m"], end))
        smp = 1 if b <= ctx["is_end_i"] else 2 if a >= ctx["is_end_i"] else 0
        out.append((rows, str(np.datetime64(int(s0), "M")), smp, bool(full), bool(ctx["cal_m"][-1] >= end)))
    return out


def picks_stock(p, ctx, picks):
    """-> (trades of the picks in season, season rows, touch-fill sums)."""
    r, G, smp = usable_rows(p, ctx)
    se = ctx["season"].get(p["sym"])
    if se is None or not len(r) or not G[0].any():
        return [], [], []
    q0 = G[0]
    r, smp = r[q0], smp[q0]
    cache, trades, touch = {}, [], []
    low = -p["dn"]                                                        # +inf where nothing traded
    for pi, (e, x) in enumerate(picks):
        if e not in cache:
            ok, E, tau, _, sfm = fill(p, EK[e], r)
            f = np.flatnonzero(ok)
            s = simulate(p, r[f], E[f], tau[f], sfm) if len(f) else None
            small = np.zeros(len(f), bool)
            if len(f) and p["value"] is not None:
                small = p["value"][r[f], tau[f]] < isd.TRADE_VALUE
            ok2, E2, tau2, _, _ = fill(p, EK[e], r, touch=True)
            f2 = np.flatnonzero(ok2)
            s2 = simulate(p, r[f2], E2[f2], tau2[f2], sfm, touch=True) if len(f2) else None
            cache[e] = (f, s, small, tau, f2, s2, sfm)
        f, s, small, tau, f2, s2, sfm = cache[e]
        if s is None:
            continue
        rf, ex = r[f], s["exit"][x]
        # deepest paper loss while held: lowest traded price from the fill to the exit, against the average cost, on the money set aside
        worst = np.full(len(f), np.inf)
        idx = np.arange(NMIN)[None, :]
        for d in range(EXITS[x][1] + 1):
            on = np.flatnonzero(ex // NMIN >= d)
            if not len(on):
                break
            a = tau[f][on] + (0 if sfm else 1) if d == 0 else np.zeros(len(on), int)
            b = np.where(ex[on] // NMIN == d, ex[on] % NMIN, NMIN - 1)
            seg = np.where((idx >= a[:, None]) & (idx <= b[:, None]), low[rf[on] + d], np.inf).min(1)
            worst[on] = np.minimum(worst[on], seg)
        mae = (np.where(np.isfinite(worst), worst, s["avg"][x]) / s["avg"][x] - 1) * s["lots"][x] / (1 + EXITS[x][3])
        trades.append((pi, p["ci"][rf].astype(np.int32), s["net"][x].astype(np.float32), (ex // NMIN).astype(np.int8), s["kind"][x].astype(np.int8), s["lots"][x].astype(np.int8),
                       mae.astype(np.float32), small, smp[f].astype(np.int8), s["capdays"][x].astype(np.float32)))
        if s2 is not None:
            for si in (1, 2):
                q = smp[f2] == si
                touch.append((pi, si, int(q.sum()), float(s2["net"][x][q].sum())))
    # whole seasons: one order book, one trade at a time
    rows_out = []
    pos = {int(v): i for i, v in enumerate(r)}
    O0, cl, pc = p["O"][:, 0], p["close"], p["pc"]
    by_pick = {}
    for pi, (e, x) in enumerate(picks):
        f, s = cache[e][0], cache[e][1]
        by_pick[pi] = {} if s is None else {int(i): j for j, i in enumerate(f)}
    for rows, label, ss, full, done in seasons_of(p, se, ctx):
        can = [int(v) for v in rows if int(v) in pos]
        if not full or not can or len(can) < 0.6 * len(rows):
            if not (done is False and len(can)):                         # keep the running season, marked unfinished
                continue
        a, b = rows[0], rows[-1]
        cost = C_DEL + 2 * p["slip"][a]
        rec = {"sym": p["sym"], "season": label, "sample": ss, "finished": done, "sessions": len(rows), "order_days": len(can),
               "hold": cl[b] / O0[a] - 1 - cost,
               "intraday": float(np.log(cl[rows] / O0[rows]).sum()), "overnight": float(np.log(O0[rows[1:]] / pc[rows[1:]]).sum()), "picks": []}
        for pi, (e, x) in enumerate(picks):
            s, m = cache[e][1], by_pick[pi]
            free, pnl, nt, cd, inm, od = -1, 0.0, 0, 0.0, 0, 0
            for v in can:
                if v < free:
                    continue
                od += 1
                j = m.get(pos[v])
                if j is None:
                    continue
                d = int(s["exit"][x, j] // NMIN)
                pnl += s["net"][x, j]; cd += s["capdays"][x, j]; nt += 1; inm += int(p["ci"][v + d] - p["ci"][v]) + 1
                free = v + d + 1
            rec["picks"].append((pnl, nt, cd, inm, od))
        rows_out.append(rec)
    return trades, rows_out, touch


# ── workers ──────────────────────────────────────────────────────────────────────────────────────────────────
CTX = {}


def _work(task):
    """One shard: (sums, per-stock parts, failures). Errors carry only their type and line."""
    import pyarrow as pa, pyarrow.parquet as pq
    pa.set_cpu_count(1)
    path, picks = task
    tot, per, errs = None, [], []
    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        try:
            t = pf.read_row_group(i)
            if not t.num_rows:
                continue
            sym = t.column("symbol")[0].as_py()
            p = prepare(t, sym, CTX["calendar"], CTX["unadj"], volume=picks is not None)
            del t
            if p is None:
                per.append((None, None)); continue
            if picks is None:
                res = one_stock(p, CTX)
                if tot is None:
                    tot = list(res[:6])
                else:
                    for a, b in zip(tot, res[:6]):
                        a += b
                per.append((sym, {"PS": res[6], "RS": res[7], "checks": p["checks"], "from": str(p["days"][0]), "to": str(p["days"][-1]), "days": len(p["days"])}))
            else:
                per.append((sym, picks_stock(p, CTX, picks)))
        except Exception as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            errs.append(f"{type(e).__name__} at line {tb.tb_lineno}")
    return tot, per, errs


def run_pool(paths, picks, t0, label):
    workers = int(os.environ.get("SD_WORKERS") or os.cpu_count() or 2)
    tot, per, errs, done = None, [], [], 0
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        # a few shards at a time: a finished shard's sums are about 100 MB
        i = 0
        while i < len(paths):
            batch = paths[i:i + 2 * workers]; i += len(batch)
            for a, b, c in ex.map(_work, [(q, picks) for q in batch]):
                if a is not None:
                    tot = a if tot is None else [x + y for x, y in zip(tot, a)]
                per += b; errs += c; done += 1
            print(f"  {label}: {done}/{len(paths)} files of stocks, {sum(1 for x in per if x[0])} stocks, {time.time() - t0:.0f}s", flush=True)
    return tot, per, errs


# ── data access ──────────────────────────────────────────────────────────────────────────────────────────────
class LocalRel:
    """Tests: the private releases as folders <root>/releases/<tag>/<file>."""
    def __init__(self, root):
        self.root = os.path.join(root, "releases"); self.reads = 0

    def releases(self):
        return [{"tag_name": t, "id": t} for t in sorted(os.listdir(self.root))]

    def assets(self, rel):
        d = os.path.join(self.root, rel["id"])
        return [{"name": f, "path": os.path.join(d, f)} for f in sorted(os.listdir(d))] if os.path.isdir(d) else []

    def download(self, a, path):
        self.reads += 1
        shutil.copyfile(a["path"], path)

    def release(self, tag, title=""):
        os.makedirs(os.path.join(self.root, tag), exist_ok=True)
        return {"id": tag}

    def upload(self, rel, name, path):
        shutil.copyfile(path, os.path.join(self.root, rel["id"], name))


def save_asset(rel, crel, name, path):
    """Swap in a new cache file so that a run that dies half way leaves the old copy or a whole tmp- copy (as
    minute_bars.Releases.replace): upload as tmp-<name>, check its size, delete the old one, rename."""
    if isinstance(rel, LocalRel):
        return rel.upload(crel, name, path)
    api = f"https://api.github.com/repos/{rel.repo}/releases/assets/"
    for att in range(3):
        try:
            new = rel.upload(crel, "tmp-" + name, path)
            if new.get("state") != "uploaded" or new.get("size") != os.path.getsize(path):
                raise OSError("incomplete upload")
            for a in rel.assets(crel):
                if a["name"] == name:
                    rel._json(api + str(a["id"]), "DELETE")
            return rel._json(api + str(new["id"]), "PATCH", json.dumps({"name": name}).encode(), {"Content-Type": "application/json"})
        except Exception:
            if att == 2:
                raise
            time.sleep(15 * (att + 1))


def extract(syms, rel):
    """The stocks' candles as files of SHARD stocks (one row group a stock, time order), from the private cache plus any
    source file not in it. As intraday_study.extract, but spooled to disk: 440 stocks do not fit in memory at once.
    -> (paths, source names) or (None, None) if the time budget ran out (saved; run again)."""
    import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
    os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    shards = [syms[i:i + SHARD] for i in range(0, len(syms), SHARD)]
    key = hashlib.sha256((",".join(syms) + f"|{SHARD}").encode()).hexdigest()[:10]
    names = [f"sameday-{key}-{k:02d}.parquet" for k in range(len(shards))]
    paths = [os.path.join(WORK, n) for n in names]
    crel = rel.release("study-cache", "Study data cache")
    cached = {a["name"]: a for a in rel.assets(crel) if a.get("state", "uploaded") == "uploaded"}     # not a cut-off upload
    have = [set() for _ in shards]
    if os.environ.get("SD_REFRESH") != "1":
        for k, n in enumerate(names):
            a = cached.get(n) or cached.get("tmp-" + n)
            if not a:
                continue
            try:                                                   # a damaged cache file is rebuilt, it must not block every later run
                rel.download(a, paths[k])
                if a.get("size") not in (None, os.path.getsize(paths[k])):
                    raise OSError("short download")
                have[k] = set(json.loads((pq.ParquetFile(paths[k]).schema_arrow.metadata or {}).get(b"sources", b"[]")))
            except Exception as e:
                have[k] = set()
                if os.path.exists(paths[k]):
                    os.remove(paths[k])
                print(f"::warning::a cache file could not be used ({type(e).__name__}); its stocks are read again from the source files")
    print(f"Cache: {sum(1 for h in have if h)} of {len(shards)} files found.")
    srcs = isd.source_assets(rel)
    todo = [a for a in srcs if any(a["name"] not in h for h in have)]
    print(f"Source files: {len(srcs)}; to read now: {len(todo)}.")
    if not srcs:
        raise RuntimeError("no source files")
    schema = pa.schema([("symbol", pa.string()), ("time", pa.timestamp("ms", tz="Asia/Kolkata")), ("open", pa.float64()), ("high", pa.float64()),
                        ("low", pa.float64()), ("close", pa.float64()), ("volume", pa.int64())])
    spool = [os.path.join(WORK, f"spool-{k:02d}.parquet") for k in range(len(shards))]
    wr = [None] * len(shards)
    budget = time.monotonic() + 60 * float(os.environ.get("SD_EXTRACT_MIN", "170"))
    tmp, bad, partial, want = os.path.join(WORK, "src.parquet"), 0, False, pa.array(syms, type=pa.string())
    got = [set() for _ in shards]
    queue, again = list(todo), set()
    for n, a in enumerate(queue, 1):                               # an unreadable file goes to the end of the queue once
        if time.monotonic() > budget:
            partial = True
            print(f"::warning::NO RESULTS from this run. Time budget reached after {n - 1} files: the cache is saved; run again to continue.")
            break
        try:                                                       # the whole file is read before any of it is kept
            rel.download(a, tmp)
            pf = pq.ParquetFile(tmp)
            parts = []
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i, columns=[f.name for f in schema])
                s = pc.cast(t.column("symbol"), pa.string())
                t = t.set_column(0, "symbol", s).filter(pc.is_in(s, value_set=want))
                if t.num_rows:
                    parts.append(t.cast(schema))
            t = pa.concat_tables(parts) if parts else None
        except Exception as e:
            if a["name"] not in again:
                again.add(a["name"]); queue.append(a)
                continue
            bad += 1
            print(f"::warning::a source file could not be read twice ({type(e).__name__}); the next run tries again")
            continue
        for k, sh in enumerate(shards):
            if a["name"] in have[k]:
                continue
            got[k].add(a["name"])
            if t is None:
                continue
            u = t.filter(pc.is_in(t.column("symbol"), value_set=pa.array(sh, type=pa.string())))
            if u.num_rows:
                wr[k] = wr[k] or pq.ParquetWriter(spool[k], schema, compression="zstd", compression_level=3)
                wr[k].write_table(u)
        os.remove(tmp)
        if n % 20 == 0:
            print(f"  read {n}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    for w in wr:
        if w:
            w.close()
    lost = 0
    for k, sh in enumerate(shards):
        if not got[k] and os.path.exists(paths[k]):
            continue
        tabs = {}
        if os.path.exists(paths[k]) and have[k]:
            pf = pq.ParquetFile(paths[k])
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i)
                if t.num_rows:
                    tabs.setdefault(t.column("symbol")[0].as_py(), []).append(t.cast(schema))
        sp = pq.read_table(spool[k]) if wr[k] else None
        out = paths[k] + ".new"
        w = pq.ParquetWriter(out, schema.with_metadata({b"sources": json.dumps(sorted(have[k] | got[k])).encode()}), compression="zstd", compression_level=6)
        for s in sh:
            q = tabs.pop(s, [])
            if sp is not None:
                q.append(sp.filter(pc.equal(sp.column("symbol"), s)).cast(schema))
            t = pa.concat_tables(q) if q else None
            if t is not None and t.num_rows:
                # source order inside a minute is kept: a later file replaces an earlier one (grid keeps the last)
                t = t.append_column("o", pa.array(np.arange(t.num_rows)))
                t = t.take(pc.sort_indices(t, [("time", "ascending"), ("o", "ascending")])).drop_columns(["o"])
                w.write_table(t.cast(schema), row_group_size=max(1, t.num_rows))
        w.close(); del sp, tabs
        os.replace(out, paths[k])
        if wr[k]:
            os.remove(spool[k])
        try:
            save_asset(rel, crel, names[k], paths[k])
        except Exception:
            lost += 1
    if lost:
        print(f"::warning::{lost} cache file(s) not saved; the next run reads their source files again")
    if bad:
        print(f"::warning::{bad} source file(s) skipped this run")
        if bad > min(1, 0.03 * len(srcs)):                         # a history file is a whole month for every stock
            raise RuntimeError("too many unreadable source files")
    EXTRACT.update(files=len(srcs), left_out_unreadable=bad)
    print(f"extract: {len(shards)} files of stocks, {sum(os.path.getsize(q) for q in paths) / 1e6:.0f} MB, {time.time() - t0:.0f}s")
    return (None, None) if partial else (paths, [a["name"] for a in srcs])


def season_months(x):
    e, xm = x.get("entry"), x.get("exit")
    if not e or not xm:
        return None
    ms, m = [], e
    for _ in range(12):
        ms.append(m)
        if m == xm:
            break
        m = m % 12 + 1
    return ms


def only_symbols():
    """The stocks named for this run. On GitHub they come from the event file: a step's env values are printed in the public log."""
    s = os.environ.get("SD_SYMBOLS")
    if not s and os.environ.get("GITHUB_EVENT_PATH"):
        with open(os.environ["GITHUB_EVENT_PATH"]) as f:
            s = (json.load(f).get("inputs") or {}).get("symbols")
    return {x.strip().upper() for x in (s or "").replace(",", " ").split() if x.strip()}


def universe(summary):
    """(cycle rows, control symbols). Controls: WEAK / NONE stocks nearest in market cap to the cycle stocks."""
    st = {x["symbol"]: x for x in summary["stocks"]}
    cyc = {s: x for s, x in st.items() if x.get("grade") in ("STRONG", "MODERATE") and season_months(x)}
    only = only_symbols()
    pool = {s: float(x["mcap_cr"]) for s, x in st.items() if x.get("grade") in ("WEAK", "NONE") and x.get("mcap_cr")}
    if only:
        return {s: x for s, x in cyc.items() if s in only}, sorted(s for s in only if s not in cyc)
    ctl = []
    order = sorted((s for s in cyc if cyc[s].get("mcap_cr")), key=lambda s: hashlib.sha256(f"{SEED}:{s}".encode()).hexdigest())
    for s in order:
        if len(ctl) >= CONTROLS or not pool:
            break
        c = math.log(float(cyc[s]["mcap_cr"]))
        b = min(pool, key=lambda q: (abs(math.log(pool[q]) - c), q))
        ctl.append(b); pool.pop(b)
    return cyc, sorted(ctl)


def wf_windows(summary, bars_df, calendar, unadj, years):
    """{symbol: {year: months}}: the window cycles.py picks on months to the previous December, if it then grades STRONG
    or MODERATE. Benchmark and prices to that December only."""
    import cycles as cy, cycles_long as cl
    want = {x["symbol"] for x in summary["stocks"]}
    prep = {}
    for s, g in bars_df[bars_df["symbol"].isin(want)].groupby("symbol"):
        try:
            bars, _ = cl.adjusted_bars(g.sort_values("date"), calendar, unadj, s)
        except Exception:
            continue
        if bars and len(bars) >= 250 * cy.MIN_YEARS:
            prep[s] = {"months": cy.build_months(bars)}
    out = {}
    for y in years:
        last = f"{y - 1:04d}-12"
        cut = {s: {"months": {k: v for k, v in p["months"].items() if k <= last}} for s, p in prep.items()}
        bench = cy.build_benchmark(cut)
        for s, p in cut.items():
            m = p["months"]
            if len(m) < 12 * cy.MIN_YEARS:
                continue
            try:
                top, table = cy.analyse_windows(m, set(m), bench)
                if not top:
                    continue
                best, _ = cy.select_best(table, cy.peak_trough_timing(m, set(m))[1])
                if cy.grade(best) in ("STRONG", "MODERATE"):
                    out.setdefault(s, {})[y] = season_months(best)
            except Exception:
                continue
    return out


def load_daily(rel):
    r = rel.release(md.TAG, md.TITLE) if isinstance(rel, LocalRel) else rel._json(f"https://api.github.com/repos/{rel.repo}/releases/tags/{md.TAG}")
    a = {x["name"]: x for x in rel.assets(r)}
    os.makedirs(WORK, exist_ok=True)
    bp, cp = os.path.join(WORK, md.BARS), os.path.join(WORK, md.CAL)
    rel.download(a[md.BARS], bp); rel.download(a[md.CAL], cp)
    bars, _ = md.read_parquet(bp)
    cal, _ = md.read_parquet(cp)
    return bars, cal


# ── statistics from month sums ───────────────────────────────────────────────────────────────────────────────
def pct(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, d)


def cluster(S, N, qtr):
    """Ratio of sums S / N with a calendar-quarter cluster standard error. S, N: [..., months]; qtr: labels.
    -> mean, t, quarters with data."""
    u, inv = np.unique(qtr, return_inverse=True)
    def by(a):
        out = np.zeros(a.shape[:-1] + (len(u),))
        for j in range(len(u)):
            out[..., j] = a[..., inv == j].sum(-1)
        return out
    s, n = by(S), by(N)
    tot = n.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = s.sum(-1) / tot
        G = (n > 0).sum(-1)
        se = np.sqrt(G / (G - 1) * ((s - m[..., None] * n) ** 2).sum(-1)) / tot
        t = np.where((G >= 4) & (se > 0), m / se, np.nan)
    return m, t, G


def interval(S, N, mo, seed=SEED):
    """95% interval of a mean from month sums: the wider of the quarter-cluster t and a month-block bootstrap."""
    m, t, G = cluster(S, N, mo // 3)
    if not np.isfinite(t):
        return float(m), None, None, int(G)
    w = ts.t_quantile(0.025, int(G) - 1) * abs(m / t) if t else np.inf
    k = np.flatnonzero(N > 0)
    pick = np.random.default_rng(seed).integers(0, len(k), size=(2000, len(k)))
    b = S[k][pick].sum(1) / N[k][pick].sum(1)
    return float(m), [float(min(m - w, np.percentile(b, 2.5))), float(max(m + w, np.percentile(b, 97.5)))], float(t), int(G)


def choose(over, n, net):
    """Frozen picks: per family and horizon, the TOP_N entries by best in-sample net over deposit, one exit each."""
    picks = []
    N_of = np.array([x[1] for x in EXITS])
    for fam in ("atr", "open", "prior_day", "range", "baseline"):
        for hz, xs in (("same day", np.flatnonzero(N_of == 0)), ("carried", np.flatnonzero(N_of > 0))):
            c = []
            for e in [i for i, z in enumerate(ENTRIES) if z[1] == fam]:
                ok = [x for x in xs if n[e, x] >= MIN_IS and np.isfinite(over[e, x])]
                if ok:
                    x = max(ok, key=lambda q: (over[e, q], -q))
                    c.append((over[e, x], -e, e, int(x)))
            picks += [{"e": e, "x": x, "family": fam, "horizon": hz, "kind": "pick", "rank": k + 1} for k, (_, _, e, x) in enumerate(sorted(c, reverse=True)[:TOP_N])]
    for e, T, N, S, A in OWNER:
        picks.append({"e": EK.index(e), "x": exit_id(T, N, S, A), "family": "owner", "horizon": "same day" if N == 0 else "carried", "kind": "owner", "rank": None})
    return picks


def verdict(o, tests, wf=None, entry=None):
    """Every reason a frozen rule fails out of sample; none = it passes. o: in-season cell, wf: the same rule in season months
    picked on earlier years only. t values are compared unrounded. outcome: passes / loses (the whole 95% range of profit over a
    deposit is below 0) / not proven / too few."""
    if o["n"] < MIN_OOS_N or (o.get("days") or 0) < MIN_OOS_DAYS or o["quarters"] < MIN_OOS_QTRS or o["over_t"] is None or o["later_t"] is None:
        return {"passes": False, "outcome": "too few", "reason": f"too few to judge ({o['n']} trades, {o.get('days')} dates, {o['quarters']} quarters)", "t_needed": None, "edge_seen_8_in_10_pct": None}
    need = ts.t_quantile(0.025 / max(1, tests), o["quarters"] - 1)
    se = abs(o["over_pct"] / o["over_t_exact"]) if o["over_t_exact"] else None
    bar = need if entry == "OPEN" or entry in CLOCK else LATER_T
    why = []
    if not o["net_pct"] > 0:
        why.append("loses money after costs")
    elif not o["over_pct"] > 0:
        why.append("earns less than a 7% deposit on the money while it is in the trade")
    elif not o["over_t_exact"] >= need:
        why.append(f"profit over a deposit could be luck (t {o['over_t_exact']:.3f}, needs {need:.3f} for {tests} tests)")
    if not o["stress_pct"] > 0:
        why.append("loses money at stress costs")
    if not o["later_pct"] > 0:
        why.append("no better than buying the same stock later the same day")
    elif not o["later_t_exact"] >= bar:
        why.append(f"gain over buying later the same day could be luck (t {o['later_t_exact']:.3f}, needs {bar:.3f})")
    if entry != "OPEN" and o.get("open_buy_net_pct") is not None and not o["net_pct"] > o["open_buy_net_pct"]:
        why.append("no better than buying at the open with the same exit")
    if o.get("by_date_over_pct") is not None and not o["by_date_over_pct"] > 0:
        why.append("earns less than a deposit when each date counts once")
    if o.get("net_without_best_5_dates_pct") is not None and o["net_pct"] > 0 and not o["net_without_best_5_dates_pct"] > 0:
        why.append("all the profit came from its five best dates")
    ys = [v[1] for v in o["by_year"].values() if v[0] >= 20]
    if sum(y > 0 for y in ys) * 2 <= len(ys):
        why.append(f"made money in only {sum(y > 0 for y in ys)} of {len(ys)} years")
    if wf is not None and wf["n"] >= MIN_OOS_N:
        if not (wf["over_pct"] > 0 and wf["later_pct"] > 0):
            why.append("does not repeat when the season months are picked on earlier years only")
    else:
        why.append("could not be checked with season months picked on earlier years only")
    hi = (o.get("over_ci95_pct") or [None, None])[1]
    return {"passes": not why, "outcome": "passes" if not why else "loses" if hi is not None and hi < 0 else "not proven", "reason": "; ".join(why) or "passes every check",
            "t_needed": round(need, 3), "edge_seen_8_in_10_pct": None if se is None else round((need + 0.87) * se, 3)}


def longest_run(loss):
    """Longest run of True."""
    best = c = 0
    for v in loss:
        c = c + 1 if v else 0
        best = max(best, c)
    return best


def strip(o):
    return {k: v for k, v in o.items() if not k.startswith("_")}


# ── main ─────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    root = os.environ.get("SD_LOCAL_ROOT")
    if root:
        rel = LocalRel(root)
    else:
        rel = isd.Rel()
        if not rel.priv.ok:
            print("::error::no private-repo access"); return 1
    with open(os.environ.get("SD_SUMMARY", "data/cycles/summary.json")) as f:
        summary = json.load(f)
    cyc, ctl = universe(summary)
    syms = sorted(set(cyc) | set(ctl))
    print(f"Stocks: {len(cyc)} cycle, {len(ctl)} other.")
    if not syms:
        print("::error::no stocks to study"); return 1
    bars, cal_df = load_daily(rel)
    calendar = np.array(sorted(set(cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]").tolist())), dtype="datetime64[D]")
    ND = len(calendar)
    paths, srcs = extract(syms, rel)
    if paths is None:
        return 0
    dl = sorted(s[7:17] for s in srcs if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
    unadj = dl[0] if dl else None
    cal_m = calendar.astype("datetime64[M]").astype(int)
    years = sorted({int(y) for y in calendar.astype("datetime64[Y]").astype(int) + 1970})
    wf = {}
    if os.environ.get("SD_NO_WF") != "1":
        wf = wf_windows(summary, bars, calendar, unadj, years[4:])
    print(f"Calendar: {ND} regular sessions. Windows from earlier years only: {sum(len(v) for v in wf.values())} stock-years, {time.time() - t0:.0f}s")
    del bars
    m0 = int(cal_m[0])
    CTX.update(calendar=calendar, unadj=unadj, cal_m=cal_m, mo=cal_m - m0, M=int(cal_m[-1]) - m0 + 1, wf=wf,
               is_end_i=int(np.searchsorted(calendar, np.datetime64(IS_END, "D"), side="right")),
               season={s: season_months(x) for s, x in cyc.items()}, held={s for s, x in cyc.items() if x.get("wf_worked")})
    mlab = np.arange(CTX["M"]) + m0
    ism, oom = mlab < (2023 - 1970) * 12, mlab >= (2023 - 1970) * 12

    tot, per, errs = run_pool(paths, None, t0, "pass 1")
    info = {s: d for s, d in per if s}
    print(f"pass 1: {len(info)} stocks used, {sum(1 for x in per if not x[0])} too short, {len(errs)} failed {sorted(set(errs)) if errs else ''}")
    if len(errs) > 0.02 * max(1, len(syms)):
        print("::error::too many stocks failed: nothing written"); return 1
    if tot is None:
        print("::error::no usable stock"); return 1
    A, OR, RE, FC, GC, TE = tot
    iq = {k: i for i, k in enumerate(Q)}
    sm = {"is": ism, "oos": oom}

    def cell(e, x, gi, s):
        """One variant in one group and sample: means, quarter-cluster t, by year."""
        a = A[e, x, gi][sm[s]]
        n = a[:, 0].sum()
        if not n:
            return {"n": 0, "quarters": 0, "over_t": None, "later_t": None}
        lab = mlab[sm[s]]
        d = {"n": int(n)}
        for k, nm in (("net", "net_pct"), ("gross", "gross_pct"), ("over", "over_pct"), ("stress", "stress_pct"), ("later", "later_pct"), ("any", "any_pct")):
            d[nm] = pct(a[:, iq[k]].sum() / n)
        d["win_pct"] = pct(a[:, iq["win"]].sum() / n, 1); d["capital_sessions"] = round(float(a[:, iq["capdays"]].sum() / n), 2)
        for k in ("net", "over", "later"):
            m, ci, t, g = interval(a[:, iq[k]], a[:, 0], lab)
            d[k + "_ci95_pct"] = [pct(ci[0]), pct(ci[1])] if ci else None; d[k + "_t"] = None if t is None else round(t, 2); d[k + "_t_exact"] = t; d["quarters"] = g
        d["by_year"] = {str(1970 + y): [int(a[lab // 12 == y, 0].sum()), pct(a[lab // 12 == y, iq["net"]].sum() / a[lab // 12 == y, 0].sum())]
                        for y in np.unique(lab // 12) if a[lab // 12 == y, 0].sum()}
        od = OR[e, gi][sm[s]].sum(0)
        d["orders"] = int(od[0]); d["fill_rate_pct"] = pct(od[1] / od[0], 1) if od[0] else None
        d["net_per_order_pct"] = pct(a[:, iq["net"]].sum() / od[0]) if od[0] else None
        oa = A[EK.index("OPEN"), x, gi][sm[s]]
        ob = oa[:, 0].sum()
        d["open_buy_net_pct"] = pct(oa[:, iq["net"]].sum() / ob) if ob else None                             # every eligible stock at the open, same exit
        d["open_buy_win_pct"] = pct(oa[:, iq["win"]].sum() / ob, 1) if ob else None
        # profit for each session the money was tied up (the deposit earns FD_SESSION of it)
        d["net_per_money_session_pct"] = pct(a[:, iq["net"]].sum() / a[:, iq["capdays"]].sum(), 4) if a[:, iq["capdays"]].sum() else None
        d["open_buy_net_per_money_session_pct"] = pct(oa[:, iq["net"]].sum() / oa[:, iq["capdays"]].sum(), 4) if ob else None
        return d

    # the library, chosen group: in_season
    with np.errstate(divide="ignore", invalid="ignore"):
        lib = {s: {k: A[:, :, 0][:, :, sm[s], iq[k]].sum(-1) / A[:, :, 0][:, :, sm[s], 0].sum(-1) for k in ("net", "over", "later")} for s in sm}
        nn = {s: A[:, :, 0][:, :, sm[s], 0].sum(-1) for s in sm}
    picks = choose(lib["is"]["over"], nn["is"], lib["is"]["net"])
    tests = len(picks)
    if not any(x["kind"] == "pick" for x in picks):
        print("::warning::no variant had enough in-sample trades")
    persist = {}
    N_of = np.array([x[1] for x in EXITS])
    folds = {"to 2022 -> 2023 on": (ism, oom), "to 2019 -> 2020 to 2022": (mlab < 600, (mlab >= 600) & ism)}
    for hz, xs in (("same day", N_of == 0), ("carried", N_of > 0)):
        for fn, (tr, te) in folds.items():
            row = {}
            for k in ("over", "later"):
                with np.errstate(divide="ignore", invalid="ignore"):
                    B = A[:, xs, 0]
                    a_, b_ = ((B[:, :, q, iq[k]].sum(-1) / B[:, :, q, 0].sum(-1)).ravel() for q in (tr, te))
                    na, nb = (B[:, :, q, 0].sum(-1).ravel() for q in (tr, te))
                ok = (na >= MIN_IS) & (nb >= 50)
                if ok.sum() < 10:
                    continue
                top = ok & (a_ >= np.percentile(a_[ok], 90))
                row[k] = {"variants": int(ok.sum()), "rank_corr": round(ts.rank_corr(a_[ok], b_[ok]) or 0, 3), "share_test_positive_pct": pct((b_[ok] > 0).mean(), 1),
                          "top_tenth_train_pct": pct(np.median(a_[top])), "top_tenth_test_pct": pct(np.median(b_[top]))}
            persist[f"{hz}: {fn}"] = row
    # how many variants look good out of sample by themselves, and how many chance would give
    ao = A[:, :, 0][:, :, oom]
    tl = {k: cluster(ao[..., iq[k]], ao[..., 0], mlab[oom] // 3)[1] for k in ("over", "later")}
    enough = nn["oos"] >= MIN_OOS_N
    zb = ts._z(0.025 / max(1, int(enough.sum())))
    multiple = {"variants_tested": int(enough.sum()), "over_t_above_2": int((tl["over"][enough] > 2).sum()), "later_t_above_2": int((tl["later"][enough] > 2).sum()),
                "both_above_2": int(((tl["over"] > 2) & (tl["later"] > 2) & enough).sum()), "expected_above_2_by_chance": round(0.025 * int(enough.sum()), 1),
                "bar_for_all_variants": round(zb, 2), "both_above_that_bar": int(((tl["over"] > zb) & (tl["later"] > zb) & enough).sum())}

    # the owner's question: is +1.5% the same day likelier from a level than from a random entry?
    x15 = exit_id(0.015, 0, None, 0)
    recover = {}

    def tq(S, N, s):
        t = cluster(S, N, mlab[sm[s]] // 3)[1]
        return round(float(t), 4) if np.isfinite(t) else None
    for gi, gn in enumerate(GROUPS):
        recover[gn] = {}
        for s, si in (("is", 1), ("oos", 2)):
            tab = {}
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.where(GC[0, gi, si] > 0, GC[1, gi, si] / GC[0, gi, si], 0)
            for e, key in enumerate(EK):
                a, o = RE[e, gi][sm[s]], OR[e, gi][sm[s]].sum(0)
                n = a[:, 0].sum()
                if not n:
                    continue
                m, ci, t, g = interval(a[:, 5], a[:, 0], mlab[sm[s]])
                z = A[e, x15, gi][sm[s]]
                c2 = TE[e, gi][sm[s]]
                tab[key] = {"orders": int(o[0]), "fill_rate_pct": pct(o[1] / o[0], 1), "filled_at_open_pct": pct(o[2] / max(1, o[1]), 1), "fills": int(n),
                            "reached_up_pct": pct(a[:, 1].sum() / n, 1), "reached_down_pct": pct(a[:, 2].sum() / n, 1),
                            "up_less_down_pct": pct(m, 2), "up_less_down_ci95_pct": [pct(ci[0], 2), pct(ci[1], 2)] if ci else None, "up_less_down_t": None if t is None else round(t, 2), "up_less_down_t_exact": t, "quarters": g,
                            "random_minute_same_day_pct": pct(a[:, 3].sum() / n, 1), "later_minute_same_day_pct": pct(a[:, 4].sum() / n, 1),
                            "random_day_same_clock_and_volatility_pct": pct((FC[e, gi, si] * rate).sum() / FC[e, gi, si].sum(), 1),
                            "net_pct": pct(z[:, iq["net"]].sum() / z[:, 0].sum()), "net_t": tq(z[:, iq["net"]], z[:, 0], s),
                            "against_later_minute_pct": pct(z[:, iq["later"]].sum() / z[:, 0].sum()), "against_later_minute_t": tq(z[:, iq["later"]], z[:, 0], s),
                            "if_filled_on_touch": None if not c2[:, 0].sum() else {"fills": int(c2[:, 0].sum()), "up_less_down_pct": pct(c2[:, 1].sum() / c2[:, 0].sum(), 2),
                                                                                   "net_pct": pct(c2[:, 2].sum() / c2[:, 0].sum()), "against_later_minute_pct": pct(c2[:, 3].sum() / c2[:, 0].sum())},
                            "move_open_to_1520_unfilled_pct": pct(o[3] / max(1, o[0] - o[1])) if o[0] > o[1] else None, "move_open_to_1520_filled_pct": pct(o[4] / max(1, o[1])),
                            "next5_from_open_unfilled_pct": pct(o[5] / max(1, o[0] - o[1])) if o[0] > o[1] else None, "next5_from_open_filled_pct": pct(o[6] / max(1, o[1]))}
            recover[gn][s] = tab

    # pass 2
    e_open = EK.index("OPEN")
    bench = {x: len(picks) + k for k, x in enumerate(sorted({p["x"] for p in picks}))}      # the same exits bought at the open: tails to compare with
    _, per2, errs2 = run_pool(paths, [(p["e"], p["x"]) for p in picks] + [(e_open, x) for x in bench], t0, "pass 2")
    if len(errs2) > 0.02 * max(1, len(syms)):
        print(f"::error::too many stocks failed in pass 2 {sorted(set(errs2))}: nothing written"); return 1
    stocks2 = [(s, d) for s, d in per2 if s]
    seas = [x for _, d in stocks2 for x in d[1]]
    out, bench_tail = [], {}

    def open_tail(x, sv):
        """Win rate, worst 1%, deepest paper loss and longest losing run of the same exit bought at the open."""
        if (x, sv) not in bench_tail:
            tt = [(t[2][t[8] == sv].astype(float), t[6][t[8] == sv]) for _, d in stocks2 for t in d[0] if t[0] == bench[x]]
            tt = [z for z in tt if len(z[0])]
            if not tt:
                return None
            w_, m_ = np.sort(np.concatenate([z[0] for z in tt])), np.sort(np.concatenate([z[1] for z in tt]))
            k_ = max(1, len(w_) // 100)
            bench_tail[(x, sv)] = {"n": len(w_), "win_pct": pct((w_ > 0).mean(), 1), "worst_1pct_mean_pct": pct(w_[:k_].mean(), 2), "worst_trade_pct": pct(w_[0], 2),
                                   "deepest_paper_loss_pct": pct(m_[0], 2), "paper_loss_worst_1pct_pct": pct(m_[:k_].mean(), 2), "longest_losing_run": int(max(longest_run(z[0] <= 0) for z in tt))}
        return bench_tail[(x, sv)]
    for pi, pk in enumerate(picks):
        e, x = pk["e"], pk["x"]
        row = {**pk, "entry": EK[e], "entry_text": ENTRIES[e][2], "exit": exit_name(x), "by_group": {gn: {s: cell(e, x, gi, s) for s in sm} for gi, gn in enumerate(GROUPS)}}
        tr = [(si, t) for si, (_, d) in enumerate(stocks2) for t in d[0] if t[0] == pi]
        for s, sv in (("is", 1), ("oos", 2)):
            c = row["by_group"]["in_season"][s]
            if not c["n"] or not tr:
                continue
            sid = np.concatenate([np.full(len(t[1]), si) for si, t in tr])
            col = [np.concatenate([t[k] for _, t in tr]) for k in range(1, 10)]
            ci, net, held, kind, lots, mae, small, smp, cd_ = col
            net = net.astype(float)
            q = smp == sv
            if not q.any():
                continue
            o = np.lexsort((ci[q], sid[q]))
            v, sd = net[q][o], sid[q][o]
            runs = [longest_run(v[sd == u] <= 0) for u in np.unique(sd)]
            w = np.sort(v); k1 = max(1, len(w) // 100)
            missed = kind[q] == 0
            ud, di = np.unique(ci[q], return_inverse=True)
            dsum, dn_ = np.bincount(di, weights=net[q]), np.bincount(di)
            best5 = np.argsort(-dsum)[:5]
            us, si_ = np.unique(sid[q], return_inverse=True)
            ssum, sn_ = np.bincount(si_, weights=net[q]), np.bincount(si_)
            bs = int(np.argmax(ssum))
            c.update(by_date_over_pct=pct(ts.by_date_mean(ci[q], net[q] - FD_SESSION * cd_[q])),
                     net_without_best_5_dates_pct=pct((dsum.sum() - dsum[best5].sum()) / (dn_.sum() - dn_[best5].sum())) if len(ud) > 5 else None,
                     net_without_best_stock_pct=pct((ssum.sum() - ssum[bs]) / (sn_.sum() - sn_[bs])) if len(us) > 1 else None,
                     busiest_date_share_pct=pct(dn_.max() / dn_.sum(), 1), busiest_stock_share_pct=pct(sn_.max() / sn_.sum(), 1), open_buy_tail=open_tail(x, sv))
            c.update(days=int(len(np.unique(ci[q]))), stocks=int(len(runs)), by_date_pct=pct(ts.by_date_mean(ci[q], net[q])),
                     same_day_exit_pct=pct((held[q] == 0).mean(), 1), target_pct=pct((kind[q] == 1).mean(), 1), stop_pct=pct((kind[q] == -1).mean(), 1),
                     never_reached_pct=pct(missed.mean(), 1), never_reached_net_pct=pct(net[q][missed].mean()) if missed.any() else None,
                     median_win_pct=pct(np.median(v[v > 0])) if (v > 0).any() else None, median_loss_pct=pct(np.median(v[v <= 0])) if (v <= 0).any() else None,
                     worst_1pct_mean_pct=pct(w[:k1].mean(), 2), worst_trade_pct=pct(w[0], 2), net_without_worst_1pct=pct(w[k1:].mean()) if len(w) > k1 else None,
                     deepest_paper_loss_pct=pct(mae[q].min(), 2), paper_loss_worst_1pct_pct=pct(np.sort(mae[q])[:k1].mean(), 2),
                     longest_losing_run=int(max(runs)), typical_longest_losing_run=float(np.median(runs)), added_pct=pct((lots[q] == 2).mean(), 1),
                     order_larger_than_fill_minute_pct=pct(small[q].mean(), 1))
            tc = [t for _, d in stocks2 for t in d[2] if t[0] == pi and t[1] == sv]
            c["touch_fill"] = {"n": sum(t[2] for t in tc), "net_pct": pct(sum(t[3] for t in tc) / max(1, sum(t[2] for t in tc)))}
            nps = np.array([info[u]["PS"][e, x, sv - 1] for u in info])
            en = nps[:, 0] >= 10
            c["stocks_making_money"] = [int((nps[en, 1] > 0).sum()), int(en.sum())]
            z = [(b, b["picks"][pi]) for b in seas if b["sample"] == sv and b["finished"]]
            if z:
                hold = np.array([b["hold"] for b, _ in z]); pnl = np.array([y[0] for _, y in z]); n_s = np.array([b["sessions"] for b, _ in z], float)
                cdy = np.array([y[2] for _, y in z]); inm = np.array([y[3] for _, y in z])
                scaled = hold * np.minimum(1, cdy / n_s)
                idle = np.maximum(0, n_s - cdy) * FD_SESSION                    # deposit interest on the money while it waits: the same for both sides
                c["whole_seasons"] = {"seasons": len(z), "trader_mean_pct": pct(pnl.mean(), 2), "trader_median_pct": pct(np.median(pnl), 2), "hold_mean_pct": pct(hold.mean(), 2),
                                      "hold_median_pct": pct(np.median(hold), 2), "share_of_gain_caught_pct": pct(pnl.mean() / hold.mean(), 1) if hold.mean() > 0 else None,
                                      "hold_same_money_time_pct": pct(scaled.mean(), 2), "idle_money_at_deposit_pct": pct(idle.mean(), 2), "trader_with_idle_at_deposit_pct": pct((pnl + idle).mean(), 2),
                                      "beats_holding_same_money_time": bool(pnl.mean() > scaled.mean()), "beats_whole_season_hold_with_idle_at_deposit": bool((pnl + idle).mean() > hold.mean()), "trader_beat_hold_pct": pct((pnl > hold).mean(), 1), "trader_beat_hold_same_time_pct": pct((pnl > scaled).mean(), 1),
                                      "sessions_with_money_in_pct": pct(inm.sum() / n_s.sum(), 1), "trades_a_season": round(float(np.mean([y[1] for _, y in z])), 1),
                                      "a_year_on_money_kept_ready_pct": pct(pnl.sum() / n_s.sum() * 248, 2), "beats_deposit_on_money_kept_ready": bool(pnl.sum() / n_s.sum() > FD_SESSION),
                                      "a_year_on_money_in_trade_pct": pct(pnl.sum() / cdy.sum() * 248, 2) if cdy.sum() else None}
        row["verdict"] = verdict(row["by_group"]["in_season"]["oos"], tests, row["by_group"]["wf_season"]["oos"], EK[e])
        w = row["by_group"]["wf_season"]["oos"]
        row["holds_with_earlier_year_windows"] = None if w["n"] < MIN_OOS_N else bool(w["net_pct"] > 0 and w["over_pct"] > 0 and w["later_pct"] > 0)
        if row["holds_with_earlier_year_windows"] is False:          # the in-season group knows later years; this one does not
            v_ = row["verdict"]
            v_["reason"] = ("" if v_["passes"] else v_["reason"] + "; ") + "does not hold when the season months are picked on earlier years only"
            v_["passes"] = False
        row["not_special_to_the_season"] = None if row["by_group"]["off_season"]["oos"]["n"] < MIN_OOS_N else bool(row["by_group"]["off_season"]["oos"]["net_pct"] >= row["by_group"]["in_season"]["oos"].get("net_pct", 0))
        out.append(row)
    # where the season's gain is made: in the day, or overnight (which a same-day trader never holds)
    split = {}
    for s, sv in (("is", 1), ("oos", 2)):
        z = [b for b in seas if b["sample"] == sv and b["finished"]]
        if z:
            i_, o_ = np.array([b["intraday"] for b in z]), np.array([b["overnight"] for b in z])
            split[s] = {"seasons": len(z), "open_to_close_sum_mean_pct": pct(i_.mean(), 2), "overnight_sum_mean_pct": pct(o_.mean(), 2),
                        "seasons_with_overnight_larger_pct": pct((o_ > i_).mean(), 1)}
    five = {}                                            # every cycle stock: naming a few here would point at somebody's holdings
    for s in sorted(q for q in info if q in cyc):
        RS, PS = info[s]["RS"], info[s]["PS"]
        five[s] = {"from": info[s]["from"], "to": info[s]["to"], "season": CTX["season"].get(s),
                   "levels": {k: {g: {sn: ([int(RS[e, gi, si, 0]), int(RS[e, gi, si, 1])] + [pct(RS[e, gi, si, j] / RS[e, gi, si, 1], 1) for j in (2, 3)] + [pct(RS[e, gi, si, 4] / RS[e, gi, si, 1])])
                                          if RS[e, gi, si, 1] else [int(RS[e, gi, si, 0]), 0, None, None, None] for si, sn in enumerate(("is", "oos"))}
                                      for gi, g in enumerate(GROUPS[:2])} for e, k in enumerate(EK)},
                   "rules": [{"entry": EK[p["e"]], "exit": exit_name(p["x"]), "kind": p["kind"],
                              **{sn: [int(PS[p["e"], p["x"], si, 0])] + ([pct(PS[p["e"], p["x"], si, 1] / PS[p["e"], p["x"], si, 0]), pct(PS[p["e"], p["x"], si, 2] / PS[p["e"], p["x"], si, 0], 1)] if PS[p["e"], p["x"], si, 0] else [None, None])
                                 for si, sn in enumerate(("is", "oos"))}} for p in picks],
                   "seasons": [{"season": b["season"], "sample": ["neither", "is", "oos"][b["sample"]], "finished": b["finished"], "sessions": b["sessions"], "hold_pct": pct(b["hold"], 2),
                                "open_to_close_pct": pct(b["intraday"], 2), "overnight_pct": pct(b["overnight"], 2),
                                "rules_pct": [pct(y[0], 2) for y in b["picks"][:len(picks)]], "rules_trades": [y[1] for y in b["picks"][:len(picks)]]} for b in seas if b["sym"] == s]}
    table = []
    for e in range(NE):
        for x in range(NX):
            r_ = [EK[e], x]
            for gi in range(len(GROUPS)):
                for s in ("is", "oos"):
                    a = A[e, x, gi][sm[s]].sum(0)
                    r_ += [int(a[0])] + ([pct(a[iq[k]] / a[0]) for k in ("net", "over", "later", "stress")] + [pct(a[iq["win"]] / a[0], 1), round(float(a[iq["capdays"]] / a[0]), 3)] if a[0] else [None] * 6)
            r_ += [None if not np.isfinite(tl[k][e, x]) else round(float(tl[k][e, x]), 2) for k in ("over", "later")]
            table.append(r_)
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "is_end": IS_END, "sessions": [str(calendar[0]), str(calendar[-1])], "stocks": len(info),
           "cycle_stocks": sum(1 for s in info if s in cyc), "other_stocks": sum(1 for s in info if s not in cyc), "failed": len(errs) + len(errs2),
           "wf_stock_years": sum(len(v) for v in wf.values()), "wf_available": bool(wf), "tests": tests, "groups": GROUPS,
           "data_checks": {k: int(sum(d["checks"][k] for d in info.values())) for k in next(iter(info.values()))["checks"]},
           "costs_pct": {"same_day": pct(C_INTRA), "carried": pct(C_DEL)}, "entries": {k: t for k, _, t in ENTRIES}, "exits": [exit_name(x) for x in range(NX)],
           "picks": [strip(p) for p in out], "recover_1_5_pct_same_day": recover, "persistence": persist, "multiple_testing": multiple, "season_gain_split": split, "source_files": EXTRACT,
           "variant_columns": ["entry", "exit_id"] + [f"{g}_{s}_{k}" for g in GROUPS for s in ("is", "oos") for k in ("n", "net", "over_deposit", "vs_later_same_day", "stress_net", "win", "money_sessions")] + ["in_season_oos_over_t", "in_season_oos_later_t"],
           "variants": table}
    head = {k: res[k] for k in ("generated_at", "is_end", "sessions", "stocks", "cycle_stocks", "other_stocks", "failed", "wf_available", "tests", "data_checks", "costs_pct", "persistence", "multiple_testing", "season_gain_split", "source_files")}
    head["passing"] = [f"{p['entry']}: {p['exit']}" for p in out if p["verdict"]["passes"]]
    head["level_answer"] = level_answer(recover["in_season"], recover["wf_season"]["oos"])
    head["picks"] = [{"entry": p["entry"], "exit": p["exit"], "family": p["family"], "kind": p["kind"], "passes": p["verdict"]["passes"], "outcome": p["verdict"]["outcome"], "reason": p["verdict"]["reason"], "t_needed": p["verdict"]["t_needed"], "edge_seen_8_in_10_pct": p["verdict"]["edge_seen_8_in_10_pct"],
                      "holds_with_earlier_year_windows": p["holds_with_earlier_year_windows"], "is": slim(p["by_group"]["in_season"]["is"]), "oos": slim(p["by_group"]["in_season"]["oos"])} for p in out]
    head["recover_in_season_oos"] = recover["in_season"]["oos"]
    files = {"results.json": isd.to_json(res), "stocks.json": isd.to_json({"generated_at": res["generated_at"], "stocks": five}),
             "summary.md": summary_md(res, head).encode(), "headline.json": isd.to_json(head)}      # headline.json last
    lost, local = 0, os.environ.get("SD_OUT")
    out_dir = OUT_DIR + ("-subset" if only_symbols() else "")         # a trial on a few stocks never replaces the full result
    for k, v in files.items():
        if local or root:
            os.makedirs(local or os.path.join(root, "out"), exist_ok=True)
            with open(os.path.join(local or os.path.join(root, "out"), k), "wb") as f:
                f.write(v)
            continue
        if k == "headline.json" and lost:
            lost += 1
            print("::error::headline.json not written: the result set is incomplete")
            continue
        for att in range(4):                                          # one failed write must not lose the others
            try:
                rel.priv.put_bytes(f"{out_dir}/{k}", v, f"research-08: {k}")
                break
            except Exception as ex_:
                if att == 3:
                    lost += 1
                    print(f"::error::{k} not written ({type(ex_).__name__})")
                else:
                    time.sleep(5 * (att + 1))
    print(f"{len(files) - lost} of {len(files)} files written: {', '.join(f'{k} {len(v)} bytes' for k, v in files.items())}; {time.time() - t0:.0f}s")
    return 1 if lost else 0


SLIM = ("n", "fill_rate_pct", "net_pct", "net_ci95_pct", "over_pct", "over_t", "later_pct", "later_ci95_pct", "later_t", "any_pct", "stress_pct", "win_pct", "capital_sessions", "net_per_order_pct",
        "open_buy_net_pct", "net_per_money_session_pct", "open_buy_net_per_money_session_pct", "open_buy_tail", "by_year", "by_date_pct", "by_date_over_pct", "net_without_best_5_dates_pct", "net_without_best_stock_pct", "stocks_making_money",
        "never_reached_pct", "never_reached_net_pct", "worst_1pct_mean_pct", "deepest_paper_loss_pct", "longest_losing_run", "touch_fill", "whole_seasons")


def slim(c):
    return {k: c.get(k) for k in SLIM}


def level_answer(t, wf=None):
    """Levels (not clock or open buys) where, in unseen years, +1.5% came the same day more often than its mirror image (t over a
    bar that allows for the number of levels, same sign in sample) and more often than from a random day's entry at the same
    clock time and volatility, by a wider margin over the mirror image than a buy at the open (a rising season lifts every entry), and paid more than a later buy the same day (t LATER_T or more: a level's own effect, not a season that
    rises all day); and of those, the ones that also made money after costs (t 2 or more)."""
    lv = [e[0] for e in ENTRIES if e[1] != "baseline"]
    qs = [t["oos"][k]["quarters"] for k in lv if t["oos"].get(k)]
    need = ts.t_quantile(0.025 / len(lv), max(3, min(qs, default=4) - 1))
    more = []
    for k in lv:
        o, i = t["oos"].get(k), t["is"].get(k)
        if o and i and o["fills"] >= MIN_OOS_N and (o["up_less_down_t_exact"] or 0) >= need and i["up_less_down_pct"] > 0 \
                and o["reached_up_pct"] > o["random_day_same_clock_and_volatility_pct"] and o["up_less_down_pct"] > t["oos"]["OPEN"]["up_less_down_pct"] and (o["against_later_minute_t"] or 0) >= LATER_T:
            more.append(k)
    good = [k for k in more if t["oos"][k]["net_pct"] > 0 and (t["oos"][k]["net_t"] or 0) >= 2]
    # the in-season months were fitted on later years too: drop a level that fails with months picked on earlier years only
    w = {k: (wf or {}).get(k) for k in good}
    fail = [k for k in good if w[k] and w[k]["fills"] >= MIN_OOS_N and not (w[k]["net_pct"] > 0 and w[k]["against_later_minute_pct"] > 0)]
    good = [k for k in good if k not in fail]
    return {"levels_tested": len(lv), "t_needed": round(need, 2), "more_often_than_chance": more, "and_profitable_after_costs": good, "profitable_only_with_hindsight_months": fail, "answer": "yes" if good else "not shown"}


def summary_md(res, head):
    f = lambda v, u="": "-" if v is None else f"{v}{u}"          # noqa: E731
    la, P = head["level_answer"], res["picks"]
    L = ["# research-08: same-day and few-day range trading, on real minute prices", "",
         f"Minute data {res['sessions'][0]} to {res['sessions'][1]}; {res['cycle_stocks']} cycle stocks and {res['other_stocks']} others. Rules were chosen on signals to {res['is_end']} and judged on 2023 onward. "
         f"All figures are average % per trade after charges and slippage unless stated. Not advice. Run of {res['generated_at']}.", ""]
    if res["source_files"].get("left_out_unreadable"):
        L += [f"**{res['source_files']['left_out_unreadable']} archive file could not be read, so its month or day is missing from this run.**", ""]
    L += [
         "**How to read it.** Judge a rule by three things: the average net per trade, the net for each session the money was tied up, and the tail (worst 1%, deepest paper loss). "
         "**Do not judge it by the share of trades won.** A small target with no stop wins most of the time from any entry, even on random prices where it loses money; the win rate of the same exit bought at the open is printed beside it. "
         "Lots not sold by the last allowed session are sold at that session's 15:20 price and counted, so no open loser is hidden; signals too close to the end of the data for that are left out, winners and losers alike. "
         "'Over a deposit' takes off 7% a year for the sessions the money was in the trade. 'Against later' is the same stock bought later the same day with the same exit; the strict fill rule makes a limit order score about 0.02-0.08% below zero there even without any effect. "
         "t measures how far a figure is from luck; trades in one quarter count as one cluster. 'Smallest edge seen' is the true profit over a deposit that this test would confirm 8 times in 10: a rule that fails with a smaller real edge is 'not proven', not 'shown to be useless'. "
         "Rules share many trades, so several that pass are not separate findings. The longest losing run counts every signal, and signals of a carried rule overlap.", "",
         "## Answers", "",
         f"- **Is there a level where a resting buy recovers +1.5% the same day more often than chance, with money left after costs?** {la['answer'].capitalize()}. "
         f"{len(la['more_often_than_chance'])} of {la['levels_tested']} levels recovered more often than chance ({', '.join(la['more_often_than_chance']) or 'none'}); "
         f"{len(la['and_profitable_after_costs'])} also made money ({', '.join(la['and_profitable_after_costs']) or 'none'}).",
         f"- **Do any of the {res['tests']} frozen rules hold up in unseen years?** {len(head['passing'])}: {'; '.join(head['passing']) or 'none'}."
         + (f" Of these, {sum(bool((p['by_group']['in_season']['oos'].get('whole_seasons') or {}).get('beats_holding_same_money_time')) for p in P if p['verdict']['passes'])} also beat simply holding the stock for the same share of the season." if head['passing'] else " A rule marked 'not proven' may still have an edge smaller than this test can see (last columns of the table)."),
         "- **Does a high share of winning trades show skill?** No: see the bracketed figures, the same exit bought at the open."]
    s = res["season_gain_split"].get("oos")
    if s:
        L.append(f"- **What does a same-day trader miss?** Over {s['seasons']} finished seasons from 2023, the average season added {f(s['open_to_close_sum_mean_pct'])}% between open and close and "
                 f"{f(s['overnight_sum_mean_pct'])}% overnight. A same-day trader never holds the overnight part.")
    for p in P:
        w = p["by_group"]["in_season"]["oos"].get("whole_seasons")
        if p["kind"] == "owner" and w:
            L.append(f"- **Owner-like rule ({p['exit']}):** {f(w['trader_mean_pct'])}% a season against {f(w['hold_mean_pct'])}% for holding; money was in the stock on {f(w['sessions_with_money_in_pct'])}% of sessions. "
                     f"Holding for only that share of the time would have made {f(w['hold_same_money_time_pct'])}%. With the waiting money in a 7% deposit the trader's figure is {f(w['trader_with_idle_at_deposit_pct'])}%.")
    L += ["", "## The frozen rules, in season, 2023 on", "",
          "| Buy | Sell | Fills | Orders filled % | Net | 95% range | Over a deposit (t) | Against later the same day (t) | Net at stress costs | Net per session of money (open buy) | Same exit, bought at the open | Worst 1% (open buy) | Won % (open buy) | Beats holding for the same money-time | Smallest edge seen | Result |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in P:
        o = p["by_group"]["in_season"]["oos"]
        bt, bh = o.get("open_buy_tail") or {}, (o.get("whole_seasons") or {}).get("beats_holding_same_money_time")
        L.append(f"| {p['entry_text']}{' (owner-like, fixed in advance)' if p['kind'] == 'owner' else ''} | {p['exit']} | {o['n']} | {f(o.get('fill_rate_pct'))} | {f(o.get('net_pct'))} | {f(o.get('net_ci95_pct'))} | "
                 f"{f(o.get('over_pct'))} ({f(o.get('over_t'))}) | {f(o.get('later_pct'))} ({f(o.get('later_t'))}) | {f(o.get('stress_pct'))} | {f(o.get('net_per_money_session_pct'))} ({f(o.get('open_buy_net_per_money_session_pct'))}) | {f(o.get('open_buy_net_pct'))} | "
                 f"{f(o.get('worst_1pct_mean_pct'))} ({f(bt.get('worst_1pct_mean_pct'))}) | {f(o.get('win_pct'))} ({f(o.get('open_buy_win_pct'))}) | {'-' if bh is None else 'yes' if bh else 'no'} | {f(p['verdict']['edge_seen_8_in_10_pct'])} | "
                 f"{'passes' if p['verdict']['passes'] else p['verdict']['outcome'] + ': ' + p['verdict']['reason']} |")
    L += ["", "## +1.5% the same day, by level (in season, 2023 on)", "",
          "Compare only 'reached +1.5%' with 'reached the mirror -1.5%': without an edge they are equal. The three columns after the difference are for interest and flatter a limit order even on random prices (about 30% against 18% in a test): "
          "a day that fell to the limit was dearer earlier and livelier than usual, and a later buy has less of the day left.", "",
          "| Buy | Orders filled % | Reached +1.5% | Reached -1.5% | Difference (t) | Random minute, same day | Later minute, same day | Same clock time and volatility, other days | Net | Unfilled days: open to 15:20 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, o in res["recover_1_5_pct_same_day"]["in_season"]["oos"].items():
        L.append(f"| {res['entries'][k]} | {f(o['fill_rate_pct'])} | {f(o['reached_up_pct'])} | {f(o['reached_down_pct'])} | {f(o['up_less_down_pct'])} ({f(o['up_less_down_t'])}) | {f(o['random_minute_same_day_pct'])} | "
                 f"{f(o['later_minute_same_day_pct'])} | {f(o['random_day_same_clock_and_volatility_pct'])} | {f(o['net_pct'])} | {f(o['move_open_to_1520_unfilled_pct'])} |")
    L += ["", "## Is it the season? Net per trade, 2023 on", "", "| Rule | In season | Same stocks, off season | Other stocks | Season months picked on earlier years only |", "|---|---|---|---|---|"]
    for p in P:
        b = {g: p["by_group"][g]["oos"] for g in GROUPS}
        L.append(f"| {p['entry']}: {p['exit']} | " + " | ".join(f"{f(b[g].get('net_pct'))} ({b[g]['n']})" for g in ("in_season", "off_season", "non_cycle", "wf_season")) + " |")
    L += ["", "## The tail, in season, 2023 on", "", "In brackets: the same exit bought at the open.", "", "| Rule | Target never reached % | Their average | Worst trade | Deepest paper loss | Longest losing run (one stock) | Each date once, over a deposit | Without its 5 best dates |", "|---|---|---|---|---|---|---|---|"]
    for p in P:
        o = p["by_group"]["in_season"]["oos"]
        L.append(f"| {p['entry']}: {p['exit']} | {f(o.get('never_reached_pct'))} | {f(o.get('never_reached_net_pct'))} | {f(o.get('worst_trade_pct'))} ({f((o.get('open_buy_tail') or {}).get('worst_trade_pct'))}) | "
                 f"{f(o.get('deepest_paper_loss_pct'))} ({f((o.get('open_buy_tail') or {}).get('deepest_paper_loss_pct'))}) | {f(o.get('longest_losing_run'))} ({f((o.get('open_buy_tail') or {}).get('longest_losing_run'))}) | {f(o.get('by_date_over_pct'))} | {f(o.get('net_without_best_5_dates_pct'))} |")
    L += ["", "## Net per trade by year, in season (2023 on)", "", "| Rule | " + " | ".join(yy := sorted({y for p in P for y in p["by_group"]["in_season"]["oos"].get("by_year", {})})) + " | Stocks making money |", "|---|" + "---|" * (len(yy) + 1)]
    for p in P:
        o = p["by_group"]["in_season"]["oos"]
        sm_ = o.get("stocks_making_money")
        L.append(f"| {p['entry']}: {p['exit']} | " + " | ".join("{} ({})".format(o["by_year"][y][1], o["by_year"][y][0]) if y in o.get("by_year", {}) else "-" for y in yy) + f" | {'-' if not sm_ else f'{sm_[0]} of {sm_[1]}'} |")
    m = res["multiple_testing"]
    L += ["", "## Is choosing by past results worth anything?", "",
          "The rank link is high even on random prices (0.3-0.9 in tests), because costs and half-used money rank rules the same way every year. Read only whether the best tenth made money afterwards.", ""]
    for k, v in res["persistence"].items():
        if v.get("over"):
            L.append(f"- {k}: {v['over']['variants']} variants, rank link {v['over']['rank_corr']}; the best tenth made {f(v['over']['top_tenth_train_pct'])}% over a deposit in the choosing years and {f(v['over']['top_tenth_test_pct'])}% after.")
    L += [f"- Of {m['variants_tested']} variants, {m['both_above_2']} beat both a deposit and a later buy with t above 2 out of sample. Variants overlap heavily, so these are not separate findings.", "",
          "## Limits", "",
          "- Season months and the stock list were fitted on the whole history, so the in-season column is flattered. The last season column removes the look-ahead in the months, not in the list; delisted stocks are missing.",
          "- Rules that add a lot are measured on the money for both lots, bought or not.",
          "- A buy is counted on every day it fills, even while an earlier one is still open, for the rules and for what they are compared with. Only the whole-season figures hold one position at a time.",
          "- Dividends are not added back: a carried trade over an ex-dividend date looks slightly worse than it was.",
          "- A stock stuck at its lower circuit at 15:20 is sold at the next session's open.",
          "- Costs use today's charges at Rs 1 lakh. Slippage is charged on limit orders too, which is on the strict side.",
          "- One-minute bars show that a price traded, not that an order in the queue was filled. The share of fills in minutes that traded under Rs 1 lakh is in results.json.",
          "- From 3 Aug to 4 Dec 2026 F&O stocks stopped continuous trading at 15:15; their 15:20 exit is the last trade before that.",
          "- Nights with a split, bonus or demerger are left out; a real one-day fall beyond 21.5% would be read as one (see data_checks)."]
    if not res["wf_available"]:
        L.append("- Season windows from earlier years could not be built in this run.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:                           # a message could carry a symbol, a price or an address
        tb = e.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        print(f"::error::{type(e).__name__} at line {tb.tb_lineno}; message withheld from the public log")
        rc = 1
    sys.exit(rc)
