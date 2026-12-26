#!/usr/bin/env python3
"""
coretrade_study.py - research-09 on 1-minute data: a core holding kept for the season, with trading lots around it.

The idea tested: hold a core lot through the up-cycle and do not trade it. Around it, buy an extra lot each time the
price falls d%, sell each lot g% above its own buy price, and do it again. The daily-bar test (research-09) had to
assume the order of each day's high and low. Here every fill follows the real order of 1-minute prices.

Data (PRIVATE, never printed): read, cleaned and adjusted for corporate actions by research-08's own functions
(sameday_study.extract / prepare / load_daily, imported, not copied). The stocks are research-08's (cycle stocks graded
STRONG or MODERATE + its comparison stocks), so its cache in the release "study-cache" is reused as it is: that cache
holds every 1-minute candle of those stocks, which is all this study needs.

Season (as cycles.py window_return, review L01 B1): from the stock's LAST session of the entry month (i0, the core is
bought at that close) to its last session of month entry+hold (i1). Trading days are i0+1 .. i1. Off-season = the rest
of the year: from the last session of month entry+hold to the last session of the next entry month (12 - hold months
of trading, which is "off_h = 11 - hold" in the daily script's month count).
Sets
  new      today's STRONG and MODERATE stocks, their window, entry month in 2024 or later. HINDSIGHT: grade and months
           were fitted on all years.
  old      the same, entry month before 2024 (the minute archive starts in Feb 2015). HINDSIGHT.
  off_new  the same stocks, off-season, first trading month in 2024 or later.
  then     NO HINDSIGHT in grade or months: data/cycles/<SYM>.json out_of_sample.tests with grade_then STRONG or
           MODERATE, not pending; the season after fit_to. Overlapping seasons of one stock: the earlier one is kept.
           Every such stock is read, also those graded WEAK or NONE today: leaving them out would bring hindsight back.
           (The universe itself is still today's: delisted stocks are missing.)

Rules (money unit: one lot = the same rupees each time; P&L in % of one lot)
  First buy: a resting limit d% below the highest daily close of the last 10 sessions (never before i0), fixed at the
    start of each day from completed days. With lots open: the next limit is d% below the lowest open lot's buy price,
    up to K lots. Each lot has a resting sell g% above its own buy price, live from the minute after its buy.
  After the book empties: on that day the reference is the lower of the 10-session high and the price of that sale.
    From the next day, "fresh fall" rule (default): the lower of the 10-session high and the highest of (that sale
    price, daily closes since). Variant "nofresh": the 10-session high only (review L01 S3).
  Fills, as research-08: a buy needs a 1-minute low THROUGH the limit by max(0.05%, one 5-paise tick) and fills at the
    limit; a day that opens through the limit fills at the open. A target needs a print through it and fills at the
    target; a day that opens beyond it fills at the open. A stop triggers on touch and fills at the worse of the stop
    and that minute's open. Minutes with no trade fill nothing. "Touch" fills are reported beside every figure.
  Inside one minute (order unknown): stops first, then the resting buy (several ladder lots can fill if the low goes
    through each), then targets of lots bought in earlier minutes. So: stop beats target; a lot is never sold at its
    target in its fill minute but can be stopped in it; a slot freed in a minute can be used from the next minute.
    Not conservative in one rare case: a minute that spans both a target and the next rung (a candle wider than d + g). Had
    the high come first, the re-buy would have cost about g% more.
  An order that is new or moved after a sale (a freed slot, a new lowest lot, an emptied book) works from the next
    minute; if the price is already through it then, it fills at that minute's open (research-08 review L01 S1).
  Stop (variant): s% below the lot's own buy price. Time limit (variant): a lot still open at 15:20 of the 20th
    session after its buy day is sold there.
  Season end: lots open on the last session are sold at 15:20 (research-08's price: stuck at the lower circuit = the next
    session's open; F&O stocks whose candles stopped at 15:14 in Aug-Dec 2026 = their last price). On that day no buy
    after 14:59 and no target or stop after 15:20.
  Costs: research-08's. Carried: delivery charges + slippage a side by turnover, both sides. Bought and sold the same
    day: same-day charges + the same slippage. Stress: its stress slippage. No tax.
Columns: "strict" (above), "touch", and "daily_bars": the daily-bar script's strict rule (no buy on a day a lot was
  sold) on daily bars built from the same minutes, same seasons and costs. It differs in the price order, and also: a
  touch fills, no buy follows a sale that day, and the season ends at the last close, not 15:20.
Grid: d 2, 3, 5% x g 1.5, 3, 5% x K 3, 5, 10; and for (3, 1.5, 5) and (3, 3, 5): stop 5%, stop 8%, time limit 20
  sessions, nofresh. HEADLINE row d3 g1.5 K5 was fixed before any run. No row is chosen by its result.
Compared with (same money = K lots): K lots held all season; the set's average lots in use held all season with the rest
  in a 7% deposit; trading with idle money in the deposit; all of it in the deposit.
Ranges: 95%, seasons clustered by start month and by start quarter (the widest of cluster t and cluster bootstrap).

Output (PRIVATE repo, analysis/research-09/, or research-09-subset/ when stocks are named): results.json, seasons.json
(each season of the headline row), summary.md, then headline.json, written last and only if the others were. Public
log: counts and timings only.
Env: SECRETS_REPO_PAT, SECRETS_REPO; CT_SYMBOLS (on GitHub taken from the event file), CT_CONTROLS (120; must match
research-08's for its cache to be reused), CT_REFRESH=1, CT_WORKERS, CT_EXTRACT_MIN (170). Tests: CT_LOCAL_ROOT (folder
releases/<tag>/<file>), CT_OUT, CT_SUMMARY (cycle files are read from its folder).
Not financial advice; nothing here trades.
"""
import json, math, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# research-08 reads its settings from SD_* when imported: hand ours over first
for _a, _b, _d in (("CT_WORK", "SD_WORK", "/tmp/coretrade"), ("CT_CONTROLS", "SD_CONTROLS", "120"), ("CT_REFRESH", "SD_REFRESH", "0"),
                   ("CT_EXTRACT_MIN", "SD_EXTRACT_MIN", "170"), ("CT_SYMBOLS", "SD_SYMBOLS", ""), ("CT_LOCAL_ROOT", "SD_LOCAL_ROOT", "")):
    _v = os.environ.get(_a) or _d
    if _v:
        os.environ[_b] = _v
    else:
        os.environ.pop(_b, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402
import sameday_study as sd            # noqa: E402  (research-08: data access, cleaning, calendar, corporate actions, costs)
import turn_study as ts               # noqa: E402  (Student t)

OUT_DIR = "analysis/research-09"
NMIN, M_EXIT, M_LASTFILL = sd.NMIN, sd.M_EXIT, sd.M_LASTFILL
THROUGH, TICK = sd.THROUGH, sd.TICK
C_INTRA, C_DEL, FD_SESSION = sd.C_INTRA, sd.C_DEL, sd.FD_SESSION
REF_N = 10                                           # sessions of daily closes in the first-buy reference
MIN_HIST = sd.MIN_BARS                               # sessions of history before a season starts (slippage needs them)
MIN_PER_MONTH = 12                                   # a season with fewer sessions a month than this has a hole: left out
NEW_FROM = 2024
SETS = ["new", "old", "off_new", "then"]
SEED = 20261226
INF = float("inf")
BIGM = 10 ** 6


def _cfg(d, g, K, stop=None, tlim=None, fresh=True):
    key = f"d{d * 100:g}_g{g * 100:g}_K{K}" + (f"_stop{stop * 100:g}" if stop else "") + (f"_t{tlim}" if tlim else "") + ("" if fresh else "_nofresh")
    return {"key": key, "d": d, "g": g, "K": K, "stop": stop, "tlim": tlim, "fresh": fresh}


CONFIGS = [_cfg(d, g, K) for d in (0.02, 0.03, 0.05) for g in (0.015, 0.03, 0.05) for K in (3, 5, 10)]
for _g in (0.015, 0.03):
    CONFIGS += [_cfg(0.03, _g, 5, stop=0.05), _cfg(0.03, _g, 5, stop=0.08), _cfg(0.03, _g, 5, tlim=20), _cfg(0.03, _g, 5, fresh=False)]
HEADLINE = "d3_g1.5_K5"                              # fixed in advance
CK = [c["key"] for c in CONFIGS]
MODES = ["strict", "touch", "daily_bars"]
F = ["trade", "gross", "stress", "ntr", "wins", "lotdays", "peak", "left", "left_pnl", "stops", "timed", "worst_open", "sameday", "buys", "buys_at_market"]
FI = {k: i for i, k in enumerate(F)}


# ── seasons ──────────────────────────────────────────────────────────────────────────────────────────────────
def season_rows(ym, entry, hold):
    """ym: months since 1970-01 of each of the stock's sessions (ascending).
    -> {year of the entry month: (i0, i1)} for finished seasons, and counts of the ones left out by reason.
    i0 = last session of the entry month, i1 = last session of month entry+hold."""
    out, why = {}, {}
    if not len(ym) or not 1 <= hold <= 11:
        return out, why
    for y in range(int(ym[0]) // 12, int(ym[-1]) // 12 + 1):
        s = y * 12 + entry - 1
        e = s + hold
        a, b = int(np.searchsorted(ym, s, "left")), int(np.searchsorted(ym, s, "right"))
        if a == b:                                                  # no session in the entry month
            continue
        i0 = b - 1
        if ym[-1] <= e:
            why["not_finished"] = why.get("not_finished", 0) + 1; continue
        if i0 < MIN_HIST:
            why["history_too_short"] = why.get("history_too_short", 0) + 1; continue
        i1 = int(np.searchsorted(ym, e, "right")) - 1
        if ym[i1] != e or i1 - i0 < MIN_PER_MONTH * hold:
            why["sessions_missing"] = why.get("sessions_missing", 0) + 1; continue
        out[1970 + y] = (i0, i1)
    return out, why


def stock_seasons(days, spec):
    """spec: {"cyc": (entry, hold) or None, "then": [(entry, year, hold, fit_to)]}
    -> ([(set, i0, i1)], {set: {reason: seasons left out}})"""
    ym = days.astype("datetime64[M]").astype(int)
    out, drop = [], {}

    def note(st, why):
        for k, v in why.items():
            drop.setdefault(st, {})[k] = drop.setdefault(st, {}).get(k, 0) + v

    if spec.get("cyc"):
        entry, hold = spec["cyc"]
        rows, why = season_rows(ym, entry, hold)
        for y, (i0, i1) in sorted(rows.items()):
            out.append(("new" if y >= NEW_FROM else "old", i0, i1))
        note("new_or_old", why)
        if 1 <= 12 - hold <= 11:
            rows, why = season_rows(ym, (entry + hold - 1) % 12 + 1, 12 - hold)
            for y, (i0, i1) in sorted(rows.items()):
                if 1970 + (int(ym[i0]) + 1) // 12 >= NEW_FROM:           # year of the first trading month
                    out.append(("off_new", i0, i1))
            note("off_new", why)
    th, why_all = [], {}
    for entry, year, hold, fit_to in spec.get("then") or ():
        rows, why = season_rows(ym, entry, hold)
        if year not in rows:
            why_all["no_finished_season_in_the_data"] = why_all.get("no_finished_season_in_the_data", 0) + 1; continue
        if fit_to and fit_to > f"{year:04d}-{entry:02d}":            # fitted on months after the season began: not "then"
            why_all["fitted_after_start"] = why_all.get("fitted_after_start", 0) + 1; continue
        th.append(rows[year])
    last = -1
    for i0, i1 in sorted(set(th)):
        if i0 >= last:
            out.append(("then", i0, i1)); last = i1
        else:
            why_all["overlaps_an_earlier_one"] = why_all.get("overlaps_an_earlier_one", 0) + 1
    if len(th) != len(set(th)):
        why_all["duplicate"] = len(th) - len(set(th))
    note("then", why_all)
    return out, drop


# ── the walk through a season, minute by minute ──────────────────────────────────────────────────────────────
def ready(p):
    """Plain lists of the daily figures the walks read (faster than numpy scalars)."""
    if "_lo" not in p:
        p["_lo"], p["_hi"], p["_cl"] = (-p["dn_d"]).tolist(), p["up_d"].tolist(), p["close"].tolist()
        p["_tx"], p["_roll"], p["_slip"], p["_strs"], p["_mult"] = p["tx"].tolist(), p["roll"].tolist(), p["slip"].tolist(), p["stress"].tolist(), p["mult"].tolist()
        p["_o0"] = p["O"][:, 0].tolist()
    return p


def _thr(px, mult, touch):
    """How far (as a fraction) a print must go past a resting order (research-08's through())."""
    return 0.0 if touch else max(THROUGH, TICK * mult / px)


def run_minute(p, i0, i1, d, g, K, stop=None, tlim=None, fresh=True, touch=False):
    """One season, true 1-minute order. -> list in the order of F (P&L in lot units: 1 = one lot's money)."""
    ready(p)
    LO, HI, CL, TXL, ROLL, SLIP, STRS, MULT = p["_lo"], p["_hi"], p["_cl"], p["_tx"], p["_roll"], p["_slip"], p["_strs"], p["_mult"]
    UP, DN, OP = p["up"], p["dn"], p["O"]                    # DN = -low; a minute with no trade is -inf in both
    lots = []       # [0 buy price, 1 day, 2 minute, 3 target, 4 target trigger, 5 stop price (-1 none), 6 cost carried, 7 cost same day, 8 extra cost at stress]
    st = dict(pnl=0.0, gross=0.0, strs=0.0, ntr=0, wins=0, stops=0, timed=0, sameday=0, left=0, left_pnl=0.0, last_px=None)
    since = None            # highest of (the sale that last emptied the book, daily closes since)
    emptied = None          # the price at which the book emptied today
    new_order = True        # the buy order is new: at its first traded minute it fills at that minute's open if already through
    lotdays = peak = buys = mkt = 0
    worst = 0.0
    base = 0.0

    def limit_now(ls):
        """The resting buy limit for a book ls, or None when all K lots are in use."""
        if len(ls) >= K:
            return None
        if ls:
            return min(x[0] for x in ls) * (1 - d)
        return (base if emptied is None or emptied > base else emptied) * (1 - d)

    def make(px, i, j, mu):
        T = px * (1 + g)
        s2 = 2 * SLIP[i]
        return [px, i, j, T, T * (1 + _thr(T, mu, touch)), px * (1 - stop) if stop else -1.0, C_DEL + s2, C_INTRA + s2, 2 * (STRS[i] - SLIP[i])]

    def sell(x, px, i, kind, wait=0):
        same = x[1] == i and wait == 0
        r = px / x[0] - 1.0
        net = r - (x[7] if same else x[6])
        st["gross"] += r; st["pnl"] += net; st["strs"] += net - x[8]; st["ntr"] += 1; st["wins"] += net > 0
        st["last_px"] = px
        if kind == "stop":
            st["stops"] += 1
        elif kind == "time":
            st["timed"] += 1
        elif kind == "end":
            st["left"] += 1; st["left_pnl"] += net
        if x[1] == i and kind != "end":
            st["sameday"] += 1

    def scan(i, a, b, last):
        """Minutes a..b of day i."""
        nonlocal lots, new_order, emptied, since, peak, buys, mkt
        dn, up, op, mu = DN[i], UP[i], OP[i], MULT[i]
        bt = min(b, M_LASTFILL) if last else b                  # last minute a buy can fill
        m = a
        while m <= b:
            lim = limit_now(lots) if m <= bt else None
            lvl = lim * (1 - _thr(lim, mu, touch)) if lim is not None else None
            j, market = BIGM, False
            if lim is not None and new_order:
                seg = dn[m:bt + 1] > -INF
                k = int(seg.argmax())
                if seg[k]:
                    if op[m + k] <= lvl:
                        j, market = m + k, True                 # already through when the order goes in: that minute's open
                    else:
                        new_order = False                       # it rests from here
            if not market:
                if lim is not None and not new_order:
                    seg = dn[m:bt + 1] >= -lvl
                    k = int(seg.argmax())
                    if seg[k]:
                        j = m + k
                if lots:
                    seg = up[m:b + 1] >= min(x[4] for x in lots)
                    k = int(seg.argmax())
                    if seg[k] and m + k < j:
                        j = m + k
                    if stop:
                        seg = dn[m:b + 1] >= -max(x[5] for x in lots)
                        k = int(seg.argmax())
                        if seg[k] and m + k < j:
                            j = m + k
                if j == BIGM:
                    return
            lo, hi, o = -float(dn[j]), float(up[j]), float(op[j])
            start = lots
            out_stop = [x for x in start if lo <= x[5]]
            keep = [x for x in start if lo > x[5]]
            out_tgt = [x for x in keep if hi >= x[4]]
            keep = [x for x in keep if hi < x[4]]
            bought = []
            if lim is not None and j <= bt and (market or (not new_order and lo <= lvl)):
                px, cap = (o if market else lim), K - len(start)
                mkt += market
                while cap > 0:
                    x = make(px, i, j, mu)
                    bought.append(x); cap -= 1; buys += 1
                    px = px * (1 - d)                           # the next rung, resting below (the fill minute can run on to it, and to a stop)
                    if lo > px * (1 - _thr(px, mu, touch)):
                        break
                new_order = False
            if len(start) + len(bought) > peak:
                peak = len(start) + len(bought)
            if not (out_stop or out_tgt or any(lo <= x[5] for x in bought)):
                lots = keep + bought
                m = j + 1
                continue
            rest = limit_now(start + bought)                    # the order that would be resting had nothing been sold
            for x in sorted(out_stop, key=lambda q: -q[0]):
                sell(x, min(x[5], o), i, "stop")
            for x in bought:
                if lo <= x[5]:
                    sell(x, min(x[5], o), i, "stop")
                else:
                    keep.append(x)
            for x in sorted(out_tgt, key=lambda q: q[0]):
                sell(x, max(x[3], o) if j == 0 else x[3], i, "target")      # a session that opens beyond the target gets the open
            lots = keep
            if not lots:
                emptied = since = st["last_px"]
            if limit_now(lots) != rest:
                new_order = True
            m = j + 1

    for i in range(i0 + 1, i1 + 1):
        last = i == i1
        hi10 = max(CL[max(i0, i - REF_N):i])
        base = hi10 if (since is None or not fresh) else min(hi10, since)
        emptied, new_order = None, True                         # at the open every order gets the opening price if it is through
        mu, dl, dh = MULT[i], LO[i], HI[i]
        lim = limit_now(lots)
        act = last and bool(lots)
        if not act and lim is not None and dl <= lim * (1 - _thr(lim, mu, touch)):
            act = True
        due = False
        if lots:
            due = bool(tlim) and any(i - x[1] >= tlim for x in lots)
            if not act and (due or dh >= min(x[4] for x in lots) or (stop and dl <= max(x[5] for x in lots))):
                act = True
        if act:
            if last or due:
                scan(i, 0, M_EXIT, last)
                if not last:
                    dues = [x for x in lots if i - x[1] >= tlim]
                    if dues:
                        rest = limit_now(lots)
                        for x in dues:
                            sell(x, TXL[i], i, "time", ROLL[i])
                        lots = [x for x in lots if i - x[1] < tlim]
                        if not lots:
                            emptied = since = float(p["C"][i, M_EXIT])      # not TXL: stuck at the lower circuit, that is tomorrow's open
                        if limit_now(lots) != rest:
                            new_order = True
                    scan(i, M_EXIT + 1, NMIN - 1, False)
            else:
                scan(i, 0, NMIN - 1, False)
        if lots:
            if dl < INF:                                        # deepest paper loss: lots open at the end of the day against the day's low since their buy
                s = 0.0
                for x in lots:
                    lw = dl if (x[1] < i and not last) else -float(DN[i][(x[2] if x[1] == i else 0):(M_EXIT + 1 if last else NMIN)].max())
                    if lw < INF:
                        s += lw / x[0] - 1.0
                if s < worst:
                    worst = s
            lotdays += len(lots)
            if last:
                for x in lots:
                    sell(x, TXL[i], i, "end", ROLL[i])
                lots = []
        if since is not None and CL[i] > since:
            since = CL[i]
    return [st["pnl"], st["gross"], st["strs"], st["ntr"], st["wins"], lotdays + st["sameday"], peak, st["left"], st["left_pnl"], st["stops"], st["timed"], worst,
            st["sameday"], buys, mkt]


def run_daily(p, i0, i1, d, g, K, stop=None, tlim=None, fresh=True):
    """The daily-bar script's strict rule (core_trade.run: exits first, no buy on a day a lot was sold, a limit buy whose day
    closes at or above its target is sold at the target that day) on daily bars built from the same minutes; same seasons,
    same costs, the same fresh-fall rule. A day with no trade fills nothing. Lots left are sold at the last close."""
    ready(p)
    LO, HI, CL, O0, SLIP, STRS = p["_lo"], p["_hi"], p["_cl"], p["_o0"], p["_slip"], p["_strs"]
    lots = []                                                   # [buy price, day]
    pnl = gross = strs = left_pnl = worst = 0.0
    ntr = wins = lotdays = peak = stops = timed = sameday = left = buys = mkt = 0
    since = None

    def book(bp, bi, px, same=False):
        nonlocal pnl, gross, strs, ntr, wins
        r = px / bp - 1.0
        net = r - (C_INTRA if same else C_DEL) - 2 * SLIP[bi]
        gross += r; pnl += net; strs += net - 2 * (STRS[bi] - SLIP[bi]); ntr += 1; wins += net > 0
        return net

    for i in range(i0 + 1, i1 + 1):
        o, h, l, c = O0[i], HI[i], LO[i], CL[i]
        if l < INF:
            keep, last_px = [], None
            for bp, bi in lots:
                T = bp * (1 + g); S = bp * (1 - stop) if stop else None; px = None
                if S is not None and o <= S:
                    px = o; stops += 1
                elif o >= T:
                    px = o
                elif S is not None and l <= S:
                    px = S; stops += 1
                elif h >= T:
                    px = T
                elif tlim and i - bi >= tlim:
                    px = c; timed += 1
                if px is None:
                    keep.append([bp, bi])
                else:
                    book(bp, bi, px); last_px = px
            sold_today = len(keep) < len(lots)
            lots = keep
            if sold_today and not lots:
                since = last_px
            if lots:
                ref = min(x[0] for x in lots)
            else:
                ref = max(CL[max(i0, i - REF_N):i])
                if fresh and since is not None and since < ref:
                    ref = since
            while len(lots) < K and not sold_today:
                L = ref * (1 - d)
                if o <= L:
                    bp = o; mkt += 1
                elif l <= L:
                    bp = L
                else:
                    break
                buys += 1
                if c >= bp * (1 + g) and (stop is None or l > bp * (1 - stop) or bp == l) and bp < o:
                    book(bp, i, bp * (1 + g), True); sameday += 1; lotdays += 1
                    if not lots:
                        since = bp * (1 + g)
                    peak = max(peak, len(lots) + 1)
                    break
                lots.append([bp, i]); ref = bp
            peak = max(peak, len(lots)); lotdays += len(lots)
            if lots:
                worst = min(worst, sum(l / x[0] - 1 for x in lots))
        else:
            lotdays += len(lots)
        if since is not None and c > since:
            since = c
    for bp, bi in lots:
        left += 1; left_pnl += book(bp, bi, CL[i1])
    return [pnl, gross, strs, ntr, wins, lotdays, peak, left, left_pnl, stops, timed, worst, sameday, buys, mkt]


def stock_result(p, spec):
    """-> (season records of one stock, seasons left out by set and reason)"""
    seas, drop = stock_seasons(p["days"], spec)
    ready(p)
    mult, out = p["mult"], []
    for st, i0, i1 in seas:
        R = np.zeros((len(CONFIGS), len(MODES), len(F)))
        for k, c in enumerate(CONFIGS):
            a = (c["d"], c["g"], c["K"], c["stop"], c["tlim"], c["fresh"])
            R[k, 0] = run_minute(p, i0, i1, *a)
            R[k, 1] = run_minute(p, i0, i1, *a, touch=True)
            R[k, 2] = run_daily(p, i0, i1, *a)
        hold = p["_tx"][i1] / p["_cl"][i0] - 1.0 - C_DEL - 2 * p["_slip"][i0]
        out.append({"set": st, "sym": p["sym"], "start": str(p["days"][i0])[:7], "end": str(p["days"][i1])[:7], "n": int(i1 - i0), "hold": float(hold),
                    "ca": bool((mult[i0:i1] != mult[i0 + 1:i1 + 1]).any()), "cyc": bool(spec.get("cyc")), "R": R})
    return out, drop


# ── workers ──────────────────────────────────────────────────────────────────────────────────────────────────
CTX = {}


def _work(path):
    """One cache file: (season records, seasons left out, stocks used, stocks too short, failures). Errors carry only their type and line."""
    import pyarrow as pa, pyarrow.parquet as pq
    pa.set_cpu_count(1)
    recs, drops, used, short, errs = [], [], 0, 0, []
    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        try:
            t = pf.read_row_group(i)
            if not t.num_rows:
                continue
            sym = t.column("symbol")[0].as_py()
            p = sd.prepare(t, sym, CTX["calendar"], CTX["unadj"])
            del t
            if p is None:
                short += 1; continue
            r, dr = stock_result(p, CTX["spec"].get(sym) or {})
            recs += r; drops.append(dr); used += 1
        except Exception as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            errs.append(f"{type(e).__name__} at line {tb.tb_lineno}")
    return recs, drops, used, short, errs


def run_pool(paths, t0):
    import multiprocessing as mp
    workers = int(os.environ.get("CT_WORKERS") or os.cpu_count() or 2)
    recs, drops, used, short, errs, done = [], [], 0, 0, [], 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for a, b, c, e, f in ex.map(_work, paths):
            recs += a; drops += b; used += c; short += e; errs += f; done += 1
            if done % 4 == 0 or done == len(paths):
                print(f"  seasons: {done}/{len(paths)} files of stocks, {used} stocks, {len(recs)} seasons, {time.time() - t0:.0f}s", flush=True)
    return recs, drops, used, short, errs


# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────
def pct(x, d=2):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, d)


def num(x, d=2):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def ci95(x, lab, seed=SEED):
    """95% range of the mean of x (one value a season): the widest over clusters of start month and of start quarter
    (research-08's cluster; neighbouring months overlap). None with fewer than 4 start months."""
    a = _ci95(x, lab, seed)
    if a is None or not all(re.fullmatch(r"\d{4}-\d{2}", str(s)) for s in set(lab)):
        return a
    b = _ci95(x, [f"{str(s)[:4]}Q{(int(str(s)[5:]) + 2) // 3}" for s in lab], seed)
    return a if b is None else [min(a[0], b[0]), max(a[1], b[1])]


def _ci95(x, lab, seed):
    """One clustering: the wider of a cluster t and a cluster bootstrap. None with fewer than 4 clusters."""
    x = np.asarray(x, float)
    u, inv = np.unique(np.asarray(lab), return_inverse=True)
    G, n = len(u), len(x)
    if G < 4 or n < 2:
        return None
    m = x.mean()
    s, c = np.bincount(inv, x, G), np.bincount(inv, minlength=G).astype(float)
    se = math.sqrt(G / (G - 1) * float(((s - m * c) ** 2).sum())) / n
    w = ts.t_quantile(0.025, G - 1) * se
    pick = np.random.default_rng(seed).integers(0, G, size=(2000, G))
    b = s[pick].sum(1) / c[pick].sum(1)
    return [pct(min(m - w, np.percentile(b, 2.5))), pct(max(m + w, np.percentile(b, 97.5)))]


def agg(R, K, n, hold, lab, used_strict=None):
    """R [seasons, len(F)] of one set, row and column; n sessions, hold core return, lab start months."""
    S = len(n)
    c = lambda k: R[:, FI[k]]
    tr, ntr = c("trade"), c("ntr").sum()
    q = np.sort(tr)
    k5 = max(1, S // 20)
    used = c("lotdays") / n
    u = float(used.mean()) if used_strict is None else used_strict          # the benchmark's lots: the strict column's average
    idle = np.maximum(K * n - c("lotdays"), 0.0)
    tri = tr + FD_SESSION * idle                                     # trading, idle money in the deposit
    kh = K * hold                                                    # K lots held all season
    ah = u * hold + FD_SESSION * (K - u) * n                         # the average lots in use held, the rest in the deposit
    dep = FD_SESSION * K * n
    out = {"seasons": int(S), "start_months": int(len(set(lab))), "sessions": num(n.mean(), 0),
           "core_hold_pct": pct(hold.mean()), "core_hold_median_pct": pct(np.median(hold)), "core_rose_pct_of_seasons": pct((hold > 0).mean(), 1),
           "trade_pct_of_lot": pct(tr.mean()), "trade_ci95": ci95(tr, lab), "trade_median": pct(np.median(tr)), "seasons_trade_positive_pct": pct((tr > 0).mean(), 1),
           "trade_before_costs": pct(c("gross").mean()), "trade_at_stress_costs": pct(c("stress").mean()),
           "trades_a_season": num(ntr / S, 1), "won_pct": pct(c("wins").sum() / max(1.0, ntr), 1),
           "net_per_trade_pct": pct(tr.sum() / max(1.0, ntr), 3),
           "avg_lots_in_use": num(used.mean()), "peak_lots_avg": num(c("peak").mean()), "seasons_hit_max_lots_pct": pct((c("peak") >= K).mean(), 1),
           "left_open_lots": num(c("left").mean()), "left_open_pnl_pct": pct(c("left_pnl").mean()),
           "worst_season_pct": pct(q[0], 1), "worst_5pct_seasons_avg": pct(q[:k5].mean(), 1),
           "seasons_lost_over_50_pct": pct((tr < -0.5).mean(), 1), "seasons_lost_over_100_pct": pct((tr < -1.0).mean(), 1),
           "deepest_paper_loss_avg_pct": pct(c("worst_open").mean(), 1), "deepest_paper_loss_worst_pct": pct(c("worst_open").min(), 1),
           "stops_a_season": num(c("stops").mean()), "time_exits_a_season": num(c("timed").mean()), "same_day_round_trips_a_season": num(c("sameday").mean()),
           "buys_at_an_opening_or_market_price_pct": pct(c("buys_at_market").sum() / max(1.0, c("buys").sum()), 1)}
    cmp_ = {"trade_plus_idle_deposit": pct(tri.mean()), "trade_plus_idle_deposit_ci95": ci95(tri, lab), "trade_plus_idle_deposit_median": pct(np.median(tri)),
            "K_lots_held": pct(kh.mean()), "K_lots_held_median": pct(np.median(kh)),
            "avg_lots_held_rest_deposit": pct(ah.mean()), "avg_lots_held_rest_deposit_median": pct(np.median(ah)), "avg_lots_used_for_it": num(u),
            "all_deposit": pct(dep.mean()),
            "core_plus_trading": pct((hold + tri).mean()), "K_plus_1_lots_held": pct(((K + 1) * hold).mean()),
            "less_K_held_ci95": ci95(tri - kh, lab), "less_avg_lots_held_ci95": ci95(tri - ah, lab), "less_all_deposit_ci95": ci95(tri - dep, lab),
            "beats": {}}
    for nm, q_ in (("all", np.ones(S, bool)), ("core_rose", hold > 0), ("core_fell", hold <= 0), ("core_above_20pct", hold > 0.2)):
        k = int(q_.sum())
        cmp_["beats"][nm] = {"seasons": k} if not k else {
            "seasons": k, "trade_plus_idle_deposit": pct(tri[q_].mean()), "K_lots_held": pct(kh[q_].mean()), "avg_lots_held_rest_deposit": pct(ah[q_].mean()),
            "beats_K_held_pct": pct((tri[q_] > kh[q_]).mean(), 1), "beats_avg_lots_held_pct": pct((tri[q_] > ah[q_]).mean(), 1),
            "beats_all_deposit_pct": pct((tri[q_] > dep[q_]).mean(), 1)}
    out["against_the_same_money"] = cmp_
    return out


SHORT = ("trade_pct_of_lot", "trade_ci95", "trade_median", "seasons_trade_positive_pct", "trade_before_costs", "trades_a_season", "won_pct", "net_per_trade_pct",
         "avg_lots_in_use", "peak_lots_avg", "left_open_lots", "left_open_pnl_pct", "worst_season_pct", "worst_5pct_seasons_avg", "deepest_paper_loss_avg_pct",
         "same_day_round_trips_a_season", "buys_at_an_opening_or_market_price_pct")


def row_stats(recs, k, K):
    """Every column of row k for a list of season records."""
    n = np.array([r["n"] for r in recs], float); hold = np.array([r["hold"] for r in recs]); lab = np.array([r["start"] for r in recs])
    R = np.stack([r["R"][k] for r in recs])                          # [seasons, modes, F]
    s = agg(R[:, 0], K, n, hold, lab)
    u = float((R[:, 0, FI["lotdays"]] / n).mean())
    t, dly = agg(R[:, 1], K, n, hold, lab, u), agg(R[:, 2], K, n, hold, lab, u)
    s["touch"] = {x: t[x] for x in SHORT}; s["touch"]["trade_plus_idle_deposit"] = t["against_the_same_money"]["trade_plus_idle_deposit"]
    s["daily_bars"] = {x: dly[x] for x in SHORT}; s["daily_bars"]["trade_plus_idle_deposit"] = dly["against_the_same_money"]["trade_plus_idle_deposit"]
    diff = R[:, 0, 0] - R[:, 2, 0]
    s["minute_less_daily_bars"] = {"trade_pct_of_lot": pct(diff.mean()), "ci95": ci95(diff, lab), "seasons_minute_higher_pct": pct((diff > 0).mean(), 1),
                                   "touch_less_daily_bars": pct((R[:, 1, 0] - R[:, 2, 0]).mean())}
    return s


def headline_extra(recs, k, K):
    """For the headline row of one set: by start year, without corporate-action seasons, by whether the stock is on today's list."""
    out = {"by_start_year": {}}

    def small(rs):
        if not rs:
            return None
        s = row_stats(rs, k, K); a = s["against_the_same_money"]
        return {"seasons": s["seasons"], "core_hold_pct": s["core_hold_pct"], "trade_pct_of_lot": s["trade_pct_of_lot"], "trade_median": s["trade_median"], "touch": s["touch"]["trade_pct_of_lot"],
                "daily_bars": s["daily_bars"]["trade_pct_of_lot"], "trade_plus_idle_deposit": a["trade_plus_idle_deposit"], "K_lots_held": a["K_lots_held"],
                "avg_lots_held_rest_deposit": a["avg_lots_held_rest_deposit"], "beats_K_held_pct": a["beats"]["all"].get("beats_K_held_pct")}
    for y in sorted({r["start"][:4] for r in recs}):
        out["by_start_year"][y] = small([r for r in recs if r["start"][:4] == y])
    out["seasons_with_a_corporate_action_night"] = int(sum(r["ca"] for r in recs))
    out["without_those"] = small([r for r in recs if not r["ca"]])
    out["stock_on_todays_list"] = small([r for r in recs if r["cyc"]])
    out["stock_not_on_todays_list"] = small([r for r in recs if not r["cyc"]])
    return out


def reweighted(h, outside):
    """The minute data hold every stock on today's list but only some of the others. Averages with the `outside` seasons of the
    missing stocks counted at the average of the not-on-the-list seasons we do have. An estimate: those are picked by size."""
    a, b = h.get("stock_on_todays_list"), h.get("stock_not_on_todays_list")
    if not a or not b:
        return None
    na, nb = a["seasons"], b["seasons"] + outside
    out = {"seasons_on_todays_list": na, "seasons_not_on_it": b["seasons"], "seasons_of_stocks_outside_the_minute_data": int(outside)}
    for k in ("core_hold_pct", "trade_pct_of_lot", "touch", "daily_bars", "trade_plus_idle_deposit", "K_lots_held"):
        out[k] = None if a[k] is None or b[k] is None else round((na * a[k] + nb * b[k]) / (na + nb), 2)
    return out


# ── inputs ───────────────────────────────────────────────────────────────────────────────────────────────────
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def then_tests(folder, syms):
    """{symbol: [(entry, year, hold, fit_to)]} from the per-stock cycle files, and counts."""
    spec, cnt = {}, {"cycle_files": 0, "tests_strong_or_moderate_then": 0, "of_them_stock_not_in_minute_data": 0, "unreadable": 0, "pending_or_other_grade": 0}
    want = None if syms is None else set(syms)                       # None = every stock
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return spec, cnt
    for f in names:
        if not f.endswith(".json") or f == "summary.json":
            continue
        try:
            with open(os.path.join(folder, f)) as fh:
                d_ = json.load(fh)
            tests = (d_.get("out_of_sample") or {}).get("tests") or []
            sym = d_.get("symbol") or f[:-5]
        except Exception:
            cnt["unreadable"] += 1; continue
        cnt["cycle_files"] += 1
        for t in tests:
            try:
                if t.get("pending") or t.get("grade_then") not in ("STRONG", "MODERATE"):
                    cnt["pending_or_other_grade"] += 1; continue
                w = str(t.get("season") or "").split()
                year = int(re.search(r"\d{4}", t["season"]).group(0))
                entry = int(t.get("entry") or MON.index(w[0]) + 1)
                item = (entry, year, int(t["hold"]), str(t.get("fit_to") or ""))
            except Exception:
                cnt["unreadable"] += 1; continue
            cnt["tests_strong_or_moderate_then"] += 1
            if want is None or sym in want:
                spec.setdefault(sym, []).append(item)
            else:
                cnt["of_them_stock_not_in_minute_data"] += 1
    return spec, cnt


# ── main ─────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    root = os.environ.get("CT_LOCAL_ROOT")
    if root:
        rel = sd.LocalRel(root)
    else:
        rel = isd.Rel()
        if not rel.priv.ok:
            print("::error::no private-repo access"); return 1
    spath = os.environ.get("CT_SUMMARY", "data/cycles/summary.json")
    with open(spath) as f:
        summary = json.load(f)
    cyc, ctl = sd.universe(summary)                               # research-08's stock list: the same list gives the same cache files
    syms = sorted(set(cyc) | set(ctl))
    print(f"Stocks: {len(cyc)} cycle, {len(ctl)} other.")
    if not syms:
        print("::error::no stocks to study"); return 1
    # the set "then" needs every stock graded then: today's list keeps all that stayed good and few of those that did not.
    # The rest get their own cache files, so research-08's stay valid
    folder = os.path.dirname(os.path.abspath(spath))
    more = [] if sd.only_symbols() else sorted(set(then_tests(folder, None)[0]) - set(syms))
    print(f"{len(more)} more stocks for the no-hindsight set.")
    everyone = syms + more
    then, tcnt = then_tests(folder, everyone)
    spec, bad_rows = {}, 0
    for s in everyone:
        x = cyc.get(s)
        c = None
        if x is not None:
            try:
                c = (int(x["entry"]), int(x["hold"]) if x.get("hold") else (int(x["exit"]) - int(x["entry"])) % 12)
                if not (1 <= c[0] <= 12 and 1 <= c[1] <= 11):
                    c = None; bad_rows += 1
            except Exception:
                bad_rows += 1
        spec[s] = {"cyc": c, "then": then.get(s, [])}
    print(f"No-hindsight tests in the cycle files: {tcnt['tests_strong_or_moderate_then']}, of them {tcnt['of_them_stock_not_in_minute_data']} for stocks outside the minute data.")
    _, cal_df = sd.load_daily(rel)
    calendar = np.array(sorted(set(cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]").tolist())), dtype="datetime64[D]")
    del cal_df
    minutes, t1 = float(os.environ.get("CT_EXTRACT_MIN") or 170), time.time()
    os.environ["SD_EXTRACT_MIN"] = str(minutes)
    paths, srcs = sd.extract(syms, rel)
    unread = sd.EXTRACT.get("left_out_unreadable", 0)
    if paths is not None and more:                                # one reading-time budget for both
        os.environ["SD_EXTRACT_MIN"] = str(max(0.0, minutes - (time.time() - t1) / 60))
        p2, srcs = sd.extract(more, rel)
        paths = None if p2 is None else paths + p2
        sd.EXTRACT["left_out_unreadable"] = max(unread, sd.EXTRACT.get("left_out_unreadable", 0))
    if paths is None:
        print("::warning::NO RESULTS. The reading time ran out; the cache is saved. Run again with refresh = false to continue.")
        print("NO RESULTS")
        return 0
    dl = sorted(s[7:17] for s in srcs if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
    unadj = dl[0] if dl else None
    CTX.update(calendar=calendar, unadj=unadj, spec=spec)
    print(f"Calendar: {len(calendar)} regular sessions; {len(CONFIGS)} rows x {len(MODES)} columns; {time.time() - t0:.0f}s")

    recs, drops, used, short, errs = run_pool(paths, t0)
    absent = len(everyone) - used - short - len(errs)
    print(f"{used} stocks used, {short} too short, {absent} without candles, {len(errs)} failed {sorted(set(errs)) if errs else ''}")
    if len(errs) > 0.02 * max(1, len(everyone)):
        print("::error::too many stocks failed: nothing written"); return 1
    if not recs:
        print("::error::no season to study"); return 1
    by_set = {s: [r for r in recs if r["set"] == s] for s in SETS}
    left_out = {}
    for dr in drops:
        for st, w in dr.items():
            for k, v in w.items():
                left_out.setdefault(st, {})[k] = left_out.setdefault(st, {}).get(k, 0) + v
    counts = {s: {"seasons": len(v), "stocks": len({r["sym"] for r in v}), "start_months": len({r["start"] for r in v}),
                  "first_start": min((r["start"] for r in v), default=None), "last_end": max((r["end"] for r in v), default=None)} for s, v in by_set.items()}
    print("Seasons: " + ", ".join(f"{s} {c['seasons']} ({c['stocks']} stocks)" for s, c in counts.items()))

    res, head_rows = {}, {}
    hk = CK.index(HEADLINE)
    for s, rs in by_set.items():
        res[s] = {}
        if not rs:
            continue
        for k, c in enumerate(CONFIGS):
            res[s][c["key"]] = row_stats(rs, k, c["K"])
        head_rows[s] = dict(res[s][HEADLINE], **headline_extra(rs, hk, CONFIGS[hk]["K"]))
    if "then" in head_rows and not sd.only_symbols():
        head_rows["then"]["reweighted"] = reweighted(head_rows["then"], tcnt["of_them_stock_not_in_minute_data"])
    print(f"statistics done, {time.time() - t0:.0f}s")

    gen = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    info = {"generated_at": gen, "data_to": str(calendar[-1]), "sessions": int(len(calendar)), "stocks_used": used, "cycle_stocks": len(cyc), "other_stocks": len(ctl),
            "no_hindsight_only_stocks": len(more), "stocks_too_short": short, "stocks_without_candles": absent, "stocks_failed": len(errs), "cycle_rows_unusable": bad_rows, "sets": counts, "seasons_left_out": left_out, "no_hindsight_tests": tcnt,
            "headline_row": HEADLINE, "costs_pct": {"same_day_charges": pct(C_INTRA, 3), "carried_charges": pct(C_DEL, 3), "plus": "slippage a side by turnover, both sides"},
            "deposit_pct_a_year": pct(isd.FD_RATE, 1), "source_files": dict(sd.EXTRACT),
            "units": "P&L figures are % of ONE lot's money, summed over a season. K lots of money are kept ready. Shares are % of seasons.",
            "set_meaning": {"new": "today's STRONG and MODERATE stocks, their window, 2024 on (hindsight)", "old": "the same, before 2024 (hindsight)",
                            "off_new": "the same stocks outside their window, 2024 on", "then": "grade and months fixed on earlier data, the season after (no hindsight in either)"},
            "columns": {"strict": "1-minute order, price must trade through the limit", "touch": "1-minute order, a touch fills",
                        "daily_bars": "the daily-bar strict rule on daily bars built from the same minutes"}}
    results = dict(info, rows={c["key"]: {k: c[k] for k in ("d", "g", "K", "stop", "tlim", "fresh")} for c in CONFIGS}, results=res)
    head = dict(info, headline=head_rows,
                grid={s: {c["key"]: {"trade": v["trade_pct_of_lot"], "touch": v["touch"]["trade_pct_of_lot"], "daily_bars": v["daily_bars"]["trade_pct_of_lot"],
                                     "trade_plus_idle_deposit": v["against_the_same_money"]["trade_plus_idle_deposit"], "K_lots_held": v["against_the_same_money"]["K_lots_held"],
                                     "avg_lots_held_rest_deposit": v["against_the_same_money"]["avg_lots_held_rest_deposit"], "worst_5pct_seasons_avg": v["worst_5pct_seasons_avg"]}
                          for c in CONFIGS for v in [res[s].get(c["key"])] if v} for s in SETS})
    cols = ["set", "stock", "start", "end", "sessions", "core_hold_pct", "corporate_action", "on_todays_list"] + [f"{m}_{f}" for m in MODES for f in ("trade_pct", "trades", "lot_sessions", "peak", "left")]
    srows = [[r["set"], r["sym"], r["start"], r["end"], r["n"], pct(r["hold"]), r["ca"], r["cyc"]]
             + [v for m in range(len(MODES)) for v in (pct(r["R"][hk, m, 0]), int(r["R"][hk, m, FI["ntr"]]), int(r["R"][hk, m, FI["lotdays"]]), int(r["R"][hk, m, FI["peak"]]), int(r["R"][hk, m, FI["left"]]))]
             for r in sorted(recs, key=lambda r: (r["set"], r["sym"], r["start"]))]
    files = {"results.json": isd.to_json(results), "seasons.json": isd.to_json({"generated_at": gen, "row": HEADLINE, "columns": cols, "seasons": srows}),
             "summary.md": summary_md(head).encode(), "headline.json": isd.to_json(head)}          # headline.json last
    lost, local = 0, os.environ.get("CT_OUT")
    out_dir = OUT_DIR + ("-subset" if sd.only_symbols() else "")     # a trial on a few stocks never replaces the full result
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
        for att in range(4):                                         # one failed write must not lose the others
            try:
                rel.priv.put_bytes(f"{out_dir}/{k}", v, f"research-09: {k}")
                break
            except Exception as ex_:
                if att == 3:
                    lost += 1
                    print(f"::error::{k} not written ({type(ex_).__name__})")
                else:
                    time.sleep(5 * (att + 1))
    print(f"{len(files) - lost} of {len(files)} files written: {', '.join(f'{k} {len(v)} bytes' for k, v in files.items())}; {time.time() - t0:.0f}s")
    return 1 if lost else 0


# ── the summary ──────────────────────────────────────────────────────────────────────────────────────────────
def _f(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}"


def _r(ci):
    return "n/a" if not ci else f"{ci[0]:.1f} to {ci[1]:.1f}"


def summary_md(h):
    hd, sets = h["headline"], h["sets"]
    L = ["# research-09 on 1-minute data: a core holding with trading lots around it", "",
         f"Generated {h['generated_at']}. Data to {h['data_to']}. {h['stocks_used']} stocks used, of {h['cycle_stocks']} cycle, {h['other_stocks']} other and {h['no_hindsight_only_stocks']} more for `then`; "
         f"{h['stocks_failed']} failed, {h['stocks_too_short']} too short, {h['stocks_without_candles']} without candles.", "",
         "**Not financial advice. Nothing here trades.**", "",
         "## What was tested",
         "- The core lot is held for the whole season and never traded.",
         "- Trading lots, all of the same rupee size: buy one when the price is d% below the highest close of the last 10 sessions; buy another each further d% down, up to K lots; "
         "sell each lot g% above its own buy price; repeat. Once every lot is sold, the next first buy needs a new d% fall from the higher of that sale price and the closes since (the `nofresh` rows drop this).",
         "- Every buy and sale follows the real order of 1-minute prices. The daily-bar test had to guess that order.",
         f"- Headline row, fixed before the run: fall 3%, gain 1.5%, up to 5 lots (`{h['headline_row']}`). No stop, no time limit.",
         "- All figures are **% of one lot's money, added up over a season**. With Rs 1 lakh lots, 10 means Rs 10,000. K lots of money must be kept ready.", "",
         "## Seasons in each set", "", "| Set | Meaning | Seasons | Stocks | Start months | From | To |", "|---|---|---|---|---|---|---|"]
    for s in SETS:
        c = sets[s]
        L.append(f"| {s} | {h['set_meaning'][s]} | {c['seasons']} | {c['stocks']} | {c['start_months']} | {c['first_start'] or ''} | {c['last_end'] or ''} |")
    t = h["no_hindsight_tests"]
    L += ["", f"The cycle files hold {t['tests_strong_or_moderate_then']} no-hindsight tests; {t['of_them_stock_not_in_minute_data']} are for stocks outside the minute data and are not in `then`.",
          "", "## Headline row: trading lots alone", "",
          "| Set | Core held | Trading, strict | 95% range | Median | Seasons positive | Touch fills | Daily bars, same seasons | Strict less daily (95% range) | Touch less daily |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        m = v["minute_less_daily_bars"]
        L.append(f"| {s} | {_f(v['core_hold_pct'])} | **{_f(v['trade_pct_of_lot'])}** | {_r(v['trade_ci95'])} | {_f(v['trade_median'])} | {_f(v['seasons_trade_positive_pct'], 0)}% | {_f(v['touch']['trade_pct_of_lot'])} | "
                 f"{_f(v['daily_bars']['trade_pct_of_lot'])} | {_f(m['trade_pct_of_lot'])} ({_r(m['ci95'])}) | {_f(m['touch_less_daily_bars'])} |")
    L += ["", "| Set | Trades a season | Won | Net a trade | Lots in use, average | Peak | Lots left at the end | Their P&L | Worst season | Worst 5% of seasons | Deepest paper loss, average | Worst |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        L.append(f"| {s} | {_f(v['trades_a_season'])} | {_f(v['won_pct'], 0)}% | {_f(v['net_per_trade_pct'], 2)} | {_f(v['avg_lots_in_use'], 2)} | {_f(v['peak_lots_avg'], 2)} | {_f(v['left_open_lots'], 2)} | "
                 f"{_f(v['left_open_pnl_pct'])} | {_f(v['worst_season_pct'])} | {_f(v['worst_5pct_seasons_avg'])} | {_f(v['deepest_paper_loss_avg_pct'])} | {_f(v['deepest_paper_loss_worst_pct'])} |")
    L += ["", "## Headline row against the same money used another way", "",
          "The money is 5 lots. \"Trading + deposit\" is the trading profit plus 7% a year on the lots not in use.", "",
          "| Set | Trading + deposit | 95% range | 5 lots held all season | Average lots in use held, rest in deposit | All in deposit | Core + trading | 6 lots held |", "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        a = v["against_the_same_money"]
        L.append(f"| {s} | **{_f(a['trade_plus_idle_deposit'])}** | {_r(a['trade_plus_idle_deposit_ci95'])} | {_f(a['K_lots_held'])} | {_f(a['avg_lots_held_rest_deposit'])} ({_f(a['avg_lots_used_for_it'], 2)} lots) | "
                 f"{_f(a['all_deposit'])} | {_f(a['core_plus_trading'])} | {_f(a['K_plus_1_lots_held'])} |")
    L += ["", "The difference a season: trading + deposit less each alternative. **A range that includes 0 means no difference was shown.**", "",
          "| Set | Less 5 lots held | 95% range | Less average lots held | 95% range | Less all in deposit | 95% range | Medians: trading + deposit / 5 held / average lots held |", "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        a = v["against_the_same_money"]
        x = a["trade_plus_idle_deposit"]
        L.append(f"| {s} | {_f(x - a['K_lots_held'])} | {_r(a['less_K_held_ci95'])} | {_f(x - a['avg_lots_held_rest_deposit'])} | {_r(a['less_avg_lots_held_ci95'])} | {_f(x - a['all_deposit'])} | {_r(a['less_all_deposit_ci95'])} | "
                 f"{_f(a['trade_plus_idle_deposit_median'])} / {_f(a['K_lots_held_median'])} / {_f(a['avg_lots_held_rest_deposit_median'])} |")
    L += ["", "Share of seasons in which trading + deposit came out ahead. Read each share beside the two averages: a high share with a lower average means small wins and large misses.", "",
          "| Set | Seasons | n | Trading + deposit | 5 lots held | Beats 5 held | Beats average lots held | Beats all-deposit |", "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        for nm, lab in (("all", "all"), ("core_rose", "core rose"), ("core_fell", "core fell"), ("core_above_20pct", "core above +20%")):
            b = v["against_the_same_money"]["beats"][nm]
            if b["seasons"]:
                L.append(f"| {s} | {lab} | {b['seasons']} | {_f(b['trade_plus_idle_deposit'])} | {_f(b['K_lots_held'])} | {_f(b['beats_K_held_pct'], 0)}% | {_f(b['beats_avg_lots_held_pct'], 0)}% | {_f(b['beats_all_deposit_pct'], 0)}% |")
    L += ["", "## Every row: trading lots alone (strict / touch / daily bars)", "",
          "Rows are named d(fall %)_g(gain %)_K(lots), then stop %, t(time limit in sessions) or nofresh. Nothing here was chosen by its result. With this many rows the best one looks good partly by luck: do not pick a row from this table.", "",
          "| Row | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for k in CK:
        cells = []
        for s in SETS:
            v = h["grid"].get(s, {}).get(k)
            cells.append("" if not v else f"{_f(v['trade'])} / {_f(v['touch'])} / {_f(v['daily_bars'])}")
        L.append(f"| {k}{' **(headline)**' if k == HEADLINE else ''} | " + " | ".join(cells) + " |")
    L += ["", "Trading + deposit / K lots held / worst 5% of seasons (strict):", "", "| Row | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for k in CK:
        cells = []
        for s in SETS:
            v = h["grid"].get(s, {}).get(k)
            cells.append("" if not v else f"{_f(v['trade_plus_idle_deposit'])} / {_f(v['K_lots_held'])} / {_f(v['worst_5pct_seasons_avg'])}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Headline row by start year (strict; touch; daily bars)", ""]
    for s in SETS:
        v = hd.get(s)
        if not v:
            continue
        L.append(f"- **{s}**: " + "; ".join(f"{y}: {_f(b['trade_pct_of_lot'])} ({b['seasons']} seasons, core {_f(b['core_hold_pct'])})" for y, b in v["by_start_year"].items() if b))
        w = v.get("without_those")
        if v.get("seasons_with_a_corporate_action_night") and w:
            L.append(f"  - {v['seasons_with_a_corporate_action_night']} seasons contain a split or bonus night (prices adjusted). Without them: {_f(w['trade_pct_of_lot'])} over {w['seasons']} seasons.")
        a, b = v.get("stock_on_todays_list"), v.get("stock_not_on_todays_list")
        if s == "then" and a and b:
            L.append(f"  - Stocks also on today's list: {_f(a['trade_pct_of_lot'])} ({a['seasons']} seasons). The rest: {_f(b['trade_pct_of_lot'])} ({b['seasons']} seasons).")
        w = v.get("reweighted")
        if w:
            L.append(f"  - **Reweighted for the {w['seasons_of_stocks_outside_the_minute_data']} seasons of stocks missing from the minute data: trading {_f(w['trade_pct_of_lot'])} (touch {_f(w['touch'])}, daily bars {_f(w['daily_bars'])}), "
                     f"core {_f(w['core_hold_pct'])}, trading + deposit {_f(w['trade_plus_idle_deposit'])}, {CONFIGS[CK.index(HEADLINE)]['K']} lots held {_f(w['K_lots_held'])}.** Quote this beside the plain figure.")
    L += ["", "## How to read it",
          "- **`then` is the fair test.** Its grades and months were fixed beforehand, and it includes stocks that have since lost their grade; delisted stocks are still missing. `new`, `old` and `off_new` use grades and months fitted with hindsight. `old` starts in 2015, earlier than the daily-bar test did.",
          "- **Trading profit is not the test.** The money for K lots could simply have been held in the stock, or kept in a deposit. The comparison tables answer whether trading used that money better.",
          "- **Strict and touch are two fill rules.** Strict needs the price to trade through the order; touch fills on a print at the price. Real fills are probably between them, but neither is a firm limit.",
          "- **The daily-bars column** is the earlier test's rule on the same seasons and costs. Daily bars fill on a touch, so \"touch less daily\" is nearest to the effect of the true price order alone; \"strict less daily\" also holds the harder fill rule.",
          "- **Ranges** treat seasons that start in the same month, or the same quarter, as one group; the wider range is shown. Seasons last several months, so quarters still overlap and the true ranges are wider.",
          "- **Tails matter more than the average here.** Losers are held, not cut: see the worst season, the worst 5% and the deepest paper loss, and size a lot from those.",
          "- Stop and time-limit rows change the tail and the average together; judge them on both.",
          "", "## Limits",
          "- The stock list is today's; delisted stocks are missing. Seasons a stock did not finish are left out.",
          "- Charges are today's, applied to all years. Dividends and tax are left out.",
          "- One-minute bars show that a price traded, not that an order in the queue was filled.",
          "- After a sale, if the price is still more than d% under the next lot up, the rule buys again at once at the market. `buys_at_an_opening_or_market_price_pct` in results.json shows how often buys were at an opening or market price.",
          "- A lot sold by the time limit while the stock is stuck at the lower circuit frees its slot that day, though the sale is priced at the next open.",
          "- Lots in use are counted at each day's end, plus one for each lot bought and sold inside a day.",
          "- Splits and bonuses are adjusted by research-08's detector; a wrong factor would show as a false move. Seasons with such a night are counted above.",
          "", f"Seasons left out, by reason: `{json.dumps(h['seasons_left_out'], sort_keys=True)}`", ""]
    return "\n".join(L)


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
