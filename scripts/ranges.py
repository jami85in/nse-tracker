#!/usr/bin/env python3
"""
ranges.py — how far each stock typically moves in a day and in a week, and
TESTED short-term (1-3 day) and weekly plans for trading around a holding to
bring its cost down.

OUTPUT
  data/ranges/summary.json   your holdings + watch.txt: daily/weekly range stats,
                             the next orders' levels, and the best-tested plans
  data/ranges/more.json      the same for the scan / Cycles stocks (loaded by the
                             dashboard only when you ask for them)

THE TWO WEEKLY PLANS (both tested on every week of the stock's history)
  Buy the dip  — needs spare cash. Before the week starts, place a buy order
                 b% below last week's close. If it fills, place a sell order t%
                 above the fill price. Not sold by Friday -> sold at Friday's
                 close (so a trade never runs into the next week).
  Sell the rise — uses shares you already hold, no new money. Place a sell
                 order s% above last week's close. If it fills, place a buy-back
                 order t% below the sale price. Not bought back by Friday ->
                 bought back at Friday's close (you end the week with the same
                 number of shares, sometimes at a loss).
  Every trade pays ROUND_TRIP_COST (STT, exchange charges, stamp duty, GST, DP).
  Tax on the gain (short-term, 20%) is not deducted.

  Fills use daily bars, so the order of the high and the low WITHIN a day is
  unknown. To stay honest the exit is only checked from the NEXT day on (a
  same-day round trip would need intraday data), and a day that opens beyond
  the order price fills at the open.

  SHORT-TERM PLANS (refreshed every evening, trades last 1-3 days)
  The same two plans, but the order goes in for the next session relative to
  the latest close, and an unfilled target is closed out after HOLD days
  (1, 2 or 3 sessions after the fill) instead of on Friday. One trade at a
  time: a new order is only placed after the previous trade has closed.

  For each plan a grid of (entry %, target %) pairs is tested; the pair with
  the best expected return per week counts only if it also worked over the
  last 52 weeks (score = the lower of the two), so a level that only paid off
  years ago isn't recommended.

DATA
  data/backtest/raw_ohlc/<SYMBOL>.json (from Sep 2020), cleaned and adjusted
  for splits/bonuses with the same code as the Cycles tab (cycles.py).
  Holdings that archive doesn't cover (NSE SME "-SM" stocks such as FLYSBS)
  come from data/ranges/extra_ohlc/, filled from Kite by kite_history.py,
  with the lot size and traded volume in data/ranges/extra_meta.json.

RECENTLY LISTED STOCKS
  The first 20 sessions after a listing (IPO-day circuits) are left out. A
  stock with one to two years of trading gets plans tested on what it has,
  with the "lately" check on its last 6 months (26 weeks) instead of a year,
  and a note saying the numbers rest on fewer trades.

UNIVERSE
  Your holdings (data/zerodha_holdings.json), data/ranges/watch.txt (one
  symbol per line, optional), the latest scan's squeeze / countertrend /
  watchlist stocks, and Cycles stocks graded STRONG or MODERATE.
"""
import datetime as dt
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cycles import clean_bars, adjust_corporate_actions, load_history, load_json  # noqa: E402

RAW_DIR = os.environ.get("RANGES_RAW_DIR", "data/backtest/raw_ohlc")
EXTRA_DIR = os.environ.get("RANGES_EXTRA_DIR", "data/ranges/extra_ohlc")
SME_DIR = os.environ.get("RANGES_SME_DIR", "data/sme/raw_ohlc")   # public NSE SME bhavcopy
EXTRA_META = os.environ.get("RANGES_EXTRA_META", "data/ranges/extra_meta.json")
OUT = os.environ.get("RANGES_OUT", "data/ranges/summary.json")
OUT_MORE = os.environ.get("RANGES_OUT_MORE", "data/ranges/more.json")
WATCH = os.environ.get("RANGES_WATCH", "data/ranges/watch.txt")
HOLDINGS = os.environ.get("RANGES_HOLDINGS", "data/zerodha_holdings.json")
FAMILY_HOLDINGS = os.environ.get("RANGES_FAMILY_HOLDINGS", "data/family_holdings.json")
SCAN = os.environ.get("RANGES_SCAN", "data/scan_latest.json")
CYCLES = os.environ.get("RANGES_CYCLES", "data/cycles/summary.json")

ROUND_TRIP_COST = float(os.environ.get("RANGES_COST", "0.003"))   # 0.3% per buy+sell
ENTRY_GRID = [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08]
TARGET_GRID = [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06]
MIN_WEEKS = 100             # about two years of weekly history
RECENT = 52                 # "still works lately" check
MIN_FILLS, MIN_FILLS_RECENT = 15, 5
# A level is only worth showing if each trade earns enough to matter after
# charges: at least 0.25% on average over the whole history (and not a loss
# lately). Without this, levels with a tiny average and an occasional -40%
# trade (a stock that hit upper circuits after you sold) can look "positive".
MIN_AVG = float(os.environ.get("RANGES_MIN_AVG", "0.0025"))
PCTS = (10, 25, 50, 75, 90)


# ── helpers ────────────────────────────────────────────────────────────────
def pct(values, p):
    """Linear-interpolated percentile of a non-empty list (p in 0-100)."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def r4(x):
    return None if x is None else round(x, 4)


def pct_block(values):
    return {f"p{p}": r4(pct(values, p)) for p in PCTS} if values else None


try:
    import market_session as _MS                 # NSE holidays: is anything left of this week?
except Exception:                                # noqa: BLE001 - no calendar: Friday rule only
    _MS = None


def week_over(day_iso):
    """True when no NSE session is left in that Monday-Friday week after `day_iso`: it is a Friday
    (or later), or every weekday after it is an exchange holiday (Thu 24 Dec 2026: Friday is
    Christmas). Before L24 only "Friday or later" counted, so after such a week the weekend's
    weekly levels were still set from the close of the Friday BEFORE and labelled "this week"."""
    d = dt.date.fromisoformat(day_iso)
    if d.weekday() >= 4:
        return True
    if _MS is None:
        return False
    nxt = d + dt.timedelta(days=1)
    while nxt.weekday() < 5:
        try:
            if _MS.session(nxt) is not None:
                return False
        except Exception:                        # noqa: BLE001 - calendar unusable: the old rule
            return False
        nxt += dt.timedelta(days=1)
    return True


def build_weeks(bars):
    """[{start, ref (the previous week's last close), days}] per ISO week."""
    groups = []
    for b in bars:
        y, w, _ = dt.date.fromisoformat(b["date"]).isocalendar()
        if not groups or groups[-1][0] != (y, w):
            groups.append(((y, w), []))
        groups[-1][1].append(b)
    out = []
    for (key_a, days_a), (key_b, days_b) in zip(groups, groups[1:]):
        gap = (dt.date.fromisoformat(days_b[0]["date"]) - dt.date.fromisoformat(days_a[-1]["date"])).days
        if gap > 10:            # a data hole, not consecutive weeks
            continue
        if any("brk" in d for d in days_b):     # a price reset in the week: not a week anyone could trade
            continue
        out.append({"start": days_b[0]["date"], "ref": days_a[-1]["c"], "days": days_b})
    # the latest week is still running unless it has reached Friday — leave it
    # out so a half week isn't scored as if Friday's close had come
    if out and not week_over(out[-1]["days"][-1]["date"]):
        out.pop()
    return out


# ── the two weekly plans ───────────────────────────────────────────────────
def sim_buy_dip(weeks, entry, target):
    """Per week: None (no fill) or (return, ended_by_friday_close)."""
    res = []
    for w in weeks:
        buy_at = w["ref"] * (1 - entry)
        days = w["days"]
        fill_i = fill = None
        for i, d in enumerate(days):
            if d["l"] <= buy_at:
                fill_i, fill = i, min(d["o"], buy_at)
                break
        if fill_i is None:
            res.append(None)
            continue
        sell_at = fill * (1 + target)
        exit_px, timed_out = None, False
        for d in days[fill_i + 1:]:
            if d["h"] >= sell_at:
                exit_px = max(d["o"], sell_at)
                break
        if exit_px is None:
            exit_px, timed_out = days[-1]["c"], True
        res.append((exit_px / fill - 1 - ROUND_TRIP_COST, timed_out))
    return res


def sim_sell_rise(weeks, entry, target):
    """Sell held shares on a rise, buy them back lower. Return = cash made as a
    fraction of the sale value (positive = cost of the holding goes down)."""
    res = []
    for w in weeks:
        sell_at = w["ref"] * (1 + entry)
        days = w["days"]
        fill_i = fill = None
        for i, d in enumerate(days):
            if d["h"] >= sell_at:
                fill_i, fill = i, max(d["o"], sell_at)
                break
        if fill_i is None:
            res.append(None)
            continue
        buy_at = fill * (1 - target)
        back, timed_out = None, False
        for d in days[fill_i + 1:]:
            if d["l"] <= buy_at:
                back = min(d["o"], buy_at)
                break
        if back is None:
            back, timed_out = days[-1]["c"], True
        res.append(((fill - back) / fill - ROUND_TRIP_COST, timed_out))
    return res


def score(res, n_weeks):
    fills = [r for r in res if r is not None]
    if not fills:
        return {"fills": 0}
    rets = [r[0] for r in fills]
    return {
        "fills": len(fills),
        "fill_rate": r4(len(fills) / n_weeks),
        "win_rate": r4(sum(1 for x in rets if x > 0) / len(rets)),
        "avg": r4(sum(rets) / len(rets)),                     # per filled trade
        "per_week": r4(sum(rets) / n_weeks),                   # expected, counting weeks with no fill
        "target_hit": r4(sum(1 for r in fills if not r[1]) / len(fills)),
        "worst": r4(min(rets)),
    }


TOP_N = 3                       # plans kept per stock and plan type


def _brief(sc):
    return {k: sc.get(k) for k in ("fills", "win_rate", "avg", "per_week", "worst")}


def best_plan(weeks, sim, recent_n=RECENT, keep=None):
    recent = weeks[-recent_n:]
    rows = []
    for e in ENTRY_GRID:
        for t in TARGET_GRID:
            res_all = sim(weeks, e, t)
            if keep is not None:            # L36: week-by-week results, reused by the walk-forward check
                keep[(e, t)] = res_all
            full = score(res_all, len(weeks))
            rec = score(sim(recent, e, t), len(recent))
            if full["fills"] < MIN_FILLS or rec["fills"] < MIN_FILLS_RECENT:
                continue
            if full["avg"] < MIN_AVG or rec["avg"] < 0:
                continue
            s = min(full["per_week"], rec["per_week"])
            rows.append({"entry": e, "target": t, "score": r4(s), "all": full, "last52": _brief(rec)})
    rows.sort(key=lambda r: (r["score"], r["all"]["win_rate"]), reverse=True)
    return rows[:TOP_N]


# ── short-term plans: next session's order, out within 1-3 sessions ───────
D_ENTRY_GRID = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
D_TARGET_GRID = [0.005, 0.01, 0.015, 0.02, 0.03]
D_HOLD_GRID = [1, 2, 3]
D_RECENT = 250                  # about a year of sessions
D_MIN_FILLS, D_MIN_FILLS_RECENT = 30, 10

# Recently listed stocks: tested on what they have, with a shorter "lately" window.
ARCHIVE_START = "2020-10-15"    # history starting after this means the stock listed later
LISTING_SKIP = 20               # IPO-day circuits and the first weeks' frenzy are left out
SHORT_MIN_SESSIONS, SHORT_RECENT_YOUNG = 250, 125
WEEK_MIN_YOUNG, WEEK_RECENT_YOUNG = 52, 26


STALE_DAYS = 7                  # a stock whose last bar is this many days behind the newest is flagged
MAX_SESSION_GAP = 5             # calendar days; a longer gap is a data hole (suspension,
                                # trade-to-trade weeks), never a tradable overnight move

# Price resets (L36, owner 17 Dec 2026): a session that OPENS below the lowest price the exchange
# allows is not a move anyone could trade: it is the price being reset by a demerger / spin-off /
# capital reduction, or a split/bonus whose ratio the adjuster above does not know (SKFINDIA
# 15 Oct 2025 opened 54% down on its demerger; the "sell the rise" test booked +53.7% on it).
# NSE's widest band is 20% a session, so the floor is 0.8 x the previous close for each weekday
# since that close (a missing bar may hide a session: two lower circuits can reach 0.64). The
# repo has no demerger table for these stocks (cycles.KNOWN_CA lists bonuses, already adjusted
# before this runs, so nothing is handled twice). Falls only: on the upside the same test flags
# ETF bad prints and two-session moves, never a corporate action. A reset day is treated exactly
# like a data hole: no order is priced off the close before it, a trade open across it is left
# out, its week is left out, and it is not in the daily/weekly range figures.
RESET_FLOOR = 0.80
RESET_GAP = 999                 # what _gap() reports into a reset day: longer than any hole limit


def mark_resets(bars):
    """Flag (bar["brk"] = True) every bar that opens below the circuit floor; return
    [{date, open_vs_prev}]. Run on bars already adjusted for known splits and bonuses."""
    found = []
    for a, b in zip(bars, bars[1:]):
        d0, d1 = dt.date.fromisoformat(a["date"]), dt.date.fromisoformat(b["date"])
        if (d1 - d0).days > MAX_SESSION_GAP:
            continue                            # a data hole: already left out everywhere
        wd = sum(1 for k in range(1, (d1 - d0).days + 1) if (d0 + dt.timedelta(days=k)).weekday() < 5)
        floor = a["c"] * RESET_FLOOR ** max(1, wd)
        if b["o"] < floor - max(0.05, floor * 0.0005):      # one tick of rounding in the circuit price
            b["brk"] = True
            found.append({"date": b["date"], "open_vs_prev": r4(b["o"] / a["c"] - 1)})
    return found


def _gap(a, b):
    if "brk" in b:              # a price reset: handled as a data hole
        return RESET_GAP
    k = (a["date"], b["date"])      # L36: every level re-walks the same bars, so each pair of
    g = _GAPS.get(k)                # dates is worked out once (see _GAPS)
    if g is None:
        if len(_GAPS) > 200000:     # bounded: one stock adds about 1,600 pairs
            _GAPS.clear()
        g = _GAPS[k] = (dt.date.fromisoformat(k[1]) - dt.date.fromisoformat(k[0])).days
    return g


def sim_short(bars, entry, target, hold, side, ends=None):
    """side 'buy': buy entry% below the previous close, sell target% above the
    fill; 'sell': sell entry% above, buy back target% below. Unfilled targets
    close at the close of the hold-th session after the fill. Returns
    (list of (return, timed_out), sessions covered)."""
    res, i, n = [], 1, len(bars)
    while i < n:
        if _gap(bars[i - 1], bars[i]) > MAX_SESSION_GAP:
            i += 1
            continue
        ref = bars[i - 1]["c"]
        d = bars[i]
        if side == "buy":
            px = ref * (1 - entry)
            hit = d["l"] <= px
            fill = min(d["o"], px) if hit else None
        else:
            px = ref * (1 + entry)
            hit = d["h"] >= px
            fill = max(d["o"], px) if hit else None
        if not hit:
            i += 1
            continue
        exit_px, timed_out, j, hole = None, False, i, False
        goal = fill * (1 + target) if side == "buy" else fill * (1 - target)
        for j in range(i + 1, min(i + hold, n - 1) + 1):
            b = bars[j]
            if _gap(bars[j - 1], b) > MAX_SESSION_GAP:
                hole = True
                break
            if side == "buy" and b["h"] >= goal:
                exit_px = max(b["o"], goal)
                break
            if side == "sell" and b["l"] <= goal:
                exit_px = min(b["o"], goal)
                break
        else:
            if i + hold > n - 1:    # the hold runs past the latest bar: outcome unknown yet
                break
            j = i + hold
            exit_px, timed_out = bars[j]["c"], True
        if hole:                    # the trade would straddle a data hole: leave it out
            i = j
            continue
        r = (exit_px / fill - 1) if side == "buy" else (fill - exit_px) / fill
        res.append((r - ROUND_TRIP_COST, timed_out))
        if ends is not None:        # L36: the bar each trade closed on (walk-forward check)
            ends.append(j)
        i = j + 1
    return res, max(1, n - 1)


def score_short(res, sessions):
    if not res:
        return {"fills": 0}
    rets = [r[0] for r in res]
    return {
        "fills": len(res),
        "fills_per_week": r4(len(res) / sessions * 5),
        "win_rate": r4(sum(1 for x in rets if x > 0) / len(rets)),
        "avg": r4(sum(rets) / len(rets)),
        "per_week": r4(sum(rets) / sessions * 5),          # expected, per 5 sessions
        "target_hit": r4(sum(1 for r in res if not r[1]) / len(res)),
        "worst": r4(min(rets)),
    }


def best_short(bars, side, recent_n=D_RECENT, keep=None):
    recent = bars[-(recent_n + 1):]
    rows = []
    for e in D_ENTRY_GRID:
        for t in D_TARGET_GRID:
            for h in D_HOLD_GRID:
                ends = [] if keep is not None else None
                res_all, sess_all = sim_short(bars, e, t, h, side, ends)
                if keep is not None:    # L36: every trade and the bar it closed on, for the walk-forward check
                    keep[(e, t, h)] = (res_all, ends)
                full = score_short(res_all, sess_all)
                rec = score_short(*sim_short(recent, e, t, h, side))
                if full["fills"] < D_MIN_FILLS or rec["fills"] < D_MIN_FILLS_RECENT:
                    continue
                if full["avg"] < MIN_AVG or rec["avg"] < 0:
                    continue
                s = min(full["per_week"], rec["per_week"])
                rows.append({"entry": e, "target": t, "hold": h, "score": r4(s), "all": full, "last250": _brief(rec)})
    rows.sort(key=lambda r: (r["score"], r["all"]["win_rate"]), reverse=True)
    return rows[:TOP_N]


# ── walk-forward check of the "Per week" figure (L36, owner 17 Dec 2026) ──
# The plan on the card is the best of 90 levels (63 for the weekly plans) on the very history
# it is scored on, so its "Per week" flatters. Here the level is picked again, by the same rule,
# on prices up to one, two and three years ago, and each pick is followed for the year after
# it (OOS_TEST_SESSIONS sessions / OOS_TEST_WEEKS weeks), which the pick never saw. The three
# test years do not overlap. Charges are deducted exactly as in the main figure; tax is not.
# History starts Sep 2020 (about 1,550 sessions): three test years leave the earliest pick
# about three years to choose from; a fourth would leave it barely the 500 sessions the
# main rule needs. Shown only with OOS_MIN_WEEKS test weeks (two test years) and
# OOS_MIN_TRADES trades: on one year the figure's own sampling error (about 0.15% a week)
# is as large as the typical figure. Adds fields only; nothing above reads them.
OOS_CUTS = 3
_GAPS = {}                      # _gap()'s memo: (earlier date, later date) -> calendar days apart
OOS_TEST_SESSIONS, OOS_TEST_WEEKS = 250, 52
OOS_MIN_WEEKS, OOS_MIN_TRADES = 100, 10


def _oos_pack(tests, now, weeks_per_unit):
    """tests: [(fit_to, row picked then or None, [returns after], units tested)], oldest first."""
    rets, units, picks, same, shown, out_tests = [], 0, 0, 0, 0.0, []
    for fit_to, row, r, u in tests:
        t = {"fit_to": fit_to}
        if row is None:
            t["pick"] = None                # no level passed the rule then: the card would have shown none
        else:
            picks += 1
            units += u
            rets += r
            shown += row["all"]["per_week"] * u
            is_now = bool(now) and all(row.get(k) == now.get(k) for k in ("entry", "target", "hold"))
            same += is_now
            t.update({"entry": row["entry"], "target": row["target"], "shown": row["all"]["per_week"],
                      "trades": len(r), "per_week": r4(sum(r) / u / weeks_per_unit), "same_as_now": is_now})
            if "hold" in row:
                t["hold"] = row["hold"]
        out_tests.append(t)
    weeks = int(round(units * weeks_per_unit))
    o = {"cuts": len(tests), "picks": picks, "weeks": weeks, "trades": len(rets), "same_as_now": same,
         "per_week": r4(sum(rets) / units / weeks_per_unit) if units else None,
         "shown_then": r4(shown / units) if units else None, "tests": out_tests}
    total = sum(rets)
    # share of the figure that the single biggest trade supplies (a demerger-type day shows here)
    o["top_trade"] = r4(max(rets)) if rets else None
    o["top_trade_share"] = r4(max(rets) / total) if rets and total > 0 else None
    o["enough"] = weeks >= OOS_MIN_WEEKS and len(rets) >= OOS_MIN_TRADES
    if not o["enough"]:
        o["why"] = ("no test year yet" if not tests else "no level passed the rule at the earlier dates" if not picks
                    else f"only {weeks} test weeks" if weeks < OOS_MIN_WEEKS else f"only {len(rets)} trades in the test weeks")
    return o


def oos_short(bars, side, kept, listed, now):
    """Walk-forward for a 1-3 day plan. `kept` = best_short's per-level trades on the full history.
    A level's trades on bars[:k] are exactly its full-history trades that closed by bar k-1 (one
    trade at a time, in order), so only the "lately" window is simulated again for each date."""
    n, tests = len(bars), []
    for f in range(OOS_CUTS, 0, -1):
        k = n - OOS_TEST_SESSIONS * f                       # bars[:k] is all the pick may see
        if not (k >= 2 * D_RECENT or (listed and k >= SHORT_MIN_SESSIONS)):
            continue
        rec_n = D_RECENT if k >= 2 * D_RECENT else SHORT_RECENT_YOUNG
        recent, rows = bars[k - (rec_n + 1):k], []
        for e in D_ENTRY_GRID:
            for t in D_TARGET_GRID:
                for h in D_HOLD_GRID:
                    res_all, ends = kept[(e, t, h)]
                    m = 0
                    while m < len(ends) and ends[m] <= k - 1:
                        m += 1
                    full = score_short(res_all[:m], max(1, k - 1))
                    if full["fills"] < D_MIN_FILLS:
                        continue
                    rec = score_short(*sim_short(recent, e, t, h, side))
                    if rec["fills"] < D_MIN_FILLS_RECENT or full["avg"] < MIN_AVG or rec["avg"] < 0:
                        continue
                    rows.append({"entry": e, "target": t, "hold": h, "all": full,
                                 "score": r4(min(full["per_week"], rec["per_week"]))})
        rows.sort(key=lambda r: (r["score"], r["all"]["win_rate"]), reverse=True)
        if not rows:
            tests.append((bars[k - 1]["date"], None, [], 0))
            continue
        b = rows[0]
        after = bars[k - 1:k + OOS_TEST_SESSIONS]           # the last bar seen gives the first order's price
        res, _ = sim_short(after, b["entry"], b["target"], b["hold"], side)
        tests.append((bars[k - 1]["date"], b, [r[0] for r in res], len(after) - 1))
    return _oos_pack(tests, now, 1 / 5)


def oos_weekly(weeks, kept, listed, now):
    """Walk-forward for a weekly plan. Each week is tested on its own, so a level's results on
    weeks[:k] are the first k of its full-history results (`kept`, from best_plan)."""
    n, tests = len(weeks), []
    for f in range(OOS_CUTS, 0, -1):
        k = n - OOS_TEST_WEEKS * f
        if not (k >= MIN_WEEKS or (listed and k >= WEEK_MIN_YOUNG)):
            continue
        rec_n = RECENT if k >= MIN_WEEKS else WEEK_RECENT_YOUNG
        rows = []
        for e in ENTRY_GRID:
            for t in TARGET_GRID:
                res_all = kept[(e, t)]
                full = score(res_all[:k], k)
                rec = score(res_all[max(0, k - rec_n):k], min(k, rec_n))
                if full["fills"] < MIN_FILLS or rec["fills"] < MIN_FILLS_RECENT:
                    continue
                if full["avg"] < MIN_AVG or rec["avg"] < 0:
                    continue
                rows.append({"entry": e, "target": t, "all": full, "score": r4(min(full["per_week"], rec["per_week"]))})
        rows.sort(key=lambda r: (r["score"], r["all"]["win_rate"]), reverse=True)
        fit_to = weeks[k - 1]["days"][-1]["date"]
        if not rows:
            tests.append((fit_to, None, [], 0))
            continue
        b = rows[0]
        after = kept[(b["entry"], b["target"])][k:k + OOS_TEST_WEEKS]
        tests.append((fit_to, b, [r[0] for r in after if r is not None], len(after)))
    return _oos_pack(tests, now, 1)


def oos_pooled(stocks):
    """For the page header: across every stock with enough test weeks, the figure the pick showed
    when it was made against what it earned in the unseen year(s) after."""
    out = {}
    for key in ("short_buy", "short_sell", "buy_dip", "sell_rise"):
        rows = [v["oos"][key] for v in stocks.values() if (v.get("oos") or {}).get(key)]
        ok = sorted((o["shown_then"], o["per_week"]) for o in rows if o["enough"])
        if not ok:
            out[key] = {"stocks": 0, "not_enough": len(rows)}
            continue
        after = [a for _, a in ok]
        out[key] = {"stocks": len(ok), "not_enough": len(rows) - len(ok),
                    "median_in_sample": r4(pct([s for s, _ in ok], 50)), "median_oos": r4(pct(after, 50)),
                    "share_negative": r4(sum(1 for a in after if a < 0) / len(ok)),
                    "share_below_in_sample": r4(sum(1 for s, a in ok if a < s) / len(ok))}
    return out


# ── per stock ──────────────────────────────────────────────────────────────
def analyse(sym, raw):
    bars = clean_bars(raw)
    listed = bars[0]["date"] if bars and bars[0]["date"] > ARCHIVE_START else None
    if listed:
        bars = bars[LISTING_SKIP:]
    if len(bars) < 60:
        return None
    bars, events, warnings = adjust_corporate_actions(bars, sym)   # R13: with the symbol, so KNOWN_CA (BRIGADE 1:3) applies
    resets = mark_resets(bars)
    last = bars[-1]
    out = {"symbol": sym, "as_of": last["date"], "close": round(last["c"], 2),
           "history_from": bars[0]["date"], "days": len(bars)}
    if listed:
        out["listed"] = listed

    # daily ranges vs the previous close
    dd = [(b["l"], b["h"], a["c"]) for a, b in zip(bars, bars[1:]) if _gap(a, b) <= MAX_SESSION_GAP]
    def daily(rows):
        return {"down": pct_block([1 - l / pc for l, h, pc in rows]),
                "up": pct_block([h / pc - 1 for l, h, pc in rows]),
                "range": pct_block([(h - l) / pc for l, h, pc in rows])}
    out["daily"] = {"all": daily(dd), "last250": daily(dd[-250:])}
    trs = [max(b["h"], a["c"]) - min(b["l"], a["c"]) for a, b in zip(bars[-15:], bars[-14:]) if "brk" not in b]
    out["atr14_pct"] = r4(sum(trs) / len(trs) / last["c"]) if trs else None

    weeks = build_weeks(bars)
    out["weeks"] = len(weeks)
    def weekly(ws):
        return {"down": pct_block([1 - min(d["l"] for d in w["days"]) / w["ref"] for w in ws]),
                "up": pct_block([max(d["h"] for d in w["days"]) / w["ref"] - 1 for w in ws]),
                "range": pct_block([(max(d["h"] for d in w["days"]) - min(d["l"] for d in w["days"])) / w["ref"] for w in ws]),
                "change": pct_block([w["days"][-1]["c"] / w["ref"] - 1 for w in ws])}
    if weeks:
        out["weekly"] = {"all": weekly(weeks), "last52": weekly(weeks[-RECENT:])}
        drift = [w["days"][-1]["c"] / w["ref"] - 1 for w in weeks]
        out["avg_week_change"] = r4(sum(drift) / len(drift))
    # Short-term orders are for the next session, so they're set from the latest
    # close. Weekly orders go in before the week starts, so they're set from the
    # last COMPLETED week's close: on Friday (or later) that's today's close and
    # the levels are for next week; Monday-Thursday it's last Friday's close and
    # the levels are for the week already under way.
    c = last["c"]
    if week_over(last["date"]):
        wref = {"close": round(c, 2), "date": last["date"], "for": "next week"}
    else:
        this_wk = dt.date.fromisoformat(last["date"]).isocalendar()[:2]
        prev = [b for b in bars if dt.date.fromisoformat(b["date"]).isocalendar()[:2] != this_wk]
        wref = {"close": round(prev[-1]["c"], 2), "date": prev[-1]["date"], "for": "this week"} if prev else None
    out["week_ref"] = wref
    wc = wref["close"] if wref else c
    young, oos = None, {}
    if len(weeks) >= MIN_WEEKS or (listed and len(weeks) >= WEEK_MIN_YOUNG):
        wrec = RECENT if len(weeks) >= MIN_WEEKS else WEEK_RECENT_YOUNG
        if wrec != RECENT:
            out["week_recent_label"], young = f"last {wrec} weeks", True
        kd, ks = {}, {}
        out["buy_dip"] = best_plan(weeks, sim_buy_dip, wrec, kd)
        out["sell_rise"] = best_plan(weeks, sim_sell_rise, wrec, ks)
        oos["buy_dip"] = oos_weekly(weeks, kd, listed, (out["buy_dip"] or [None])[0])
        oos["sell_rise"] = oos_weekly(weeks, ks, listed, (out["sell_rise"] or [None])[0])
        for key in ("buy_dip", "sell_rise"):
            for p in out[key]:
                if key == "buy_dip":
                    p["order"] = round(wc * (1 - p["entry"]), 2)
                    p["exit"] = round(p["order"] * (1 + p["target"]), 2)
                else:
                    p["order"] = round(wc * (1 + p["entry"]), 2)
                    p["exit"] = round(p["order"] * (1 - p["target"]), 2)
    else:
        need = WEEK_MIN_YOUNG if listed else MIN_WEEKS
        out["note"] = f"only {len(weeks)} weeks of history — at least {need} needed to test a weekly plan"
    if len(bars) >= 2 * D_RECENT or (listed and len(bars) >= SHORT_MIN_SESSIONS):
        drec = D_RECENT if len(bars) >= 2 * D_RECENT else SHORT_RECENT_YOUNG
        if drec != D_RECENT:
            out["short_recent_label"], young = "last 6 months", True
        kb, kl = {}, {}
        out["short_buy"] = best_short(bars, "buy", drec, kb)
        out["short_sell"] = best_short(bars, "sell", drec, kl)
        oos["short_buy"] = oos_short(bars, "buy", kb, listed, (out["short_buy"] or [None])[0])
        oos["short_sell"] = oos_short(bars, "sell", kl, listed, (out["short_sell"] or [None])[0])
        for key, sign in (("short_buy", -1), ("short_sell", 1)):
            for p in out[key]:
                p["order"] = round(c * (1 + sign * p["entry"]), 2)
                p["exit"] = round(p["order"] * (1 - sign * p["target"]), 2)
    if young:
        out["young_note"] = (f"Price history starts {listed} (listing or move to the main board); the first "
                             f"{LISTING_SKIP} sessions are left out, leaving about {len(bars)} to test on. These numbers "
                             "rest on fewer trades than for older stocks — a rough guide, not a track record.")
    if resets:                  # new field + a plain warning in place of the "unexplained gap" one for that day
        out["resets"] = resets
        warnings = [f"The price was reset on {r['date']} (it opened {round(-r['open_vs_prev'] * 100)}% lower: a demerger, "
                    "spin-off, a split/bonus not on file or a wrong price in the data, not a fall anyone could trade). That day is left out of "
                    "every test and range figure here." for r in resets[-2:]] + \
                   [w for w in warnings if not any(f"gap on {r['date']} " in w for r in resets)]
    out["warnings"] = warnings[:3]
    if events:
        out["adjusted_for"] = events[-3:]
    if oos:
        out["oos"] = oos                    # L36: new field; everything above is unchanged
    return out


def add_kite_details(out, raw, m):
    """Lot size, tick and liquidity for a stock whose history came from Kite."""
    out["source"] = "kite"
    if m.get("tradingsymbol"):
        out["exchange_symbol"] = f'{m.get("exchange", "NSE")}:{m["tradingsymbol"]}'
    lot = int(m.get("lot_size") or 1)
    if lot > 1:
        out["lot"] = lot
    if m.get("tick_size"):
        out["tick"] = float(m["tick_size"])
    tail = [b for b in raw if b.get("close")][-60:]
    if tail and any("volume" in b for b in tail):
        turnover = sorted(b["close"] * (b.get("volume") or 0) for b in tail)
        out["liquidity"] = {"median_turnover": round(pct(turnover, 50)), "sessions": len(tail),
                            "no_trade_days": sum(1 for b in tail if not b.get("volume"))}
    if lot > 1 or str(m.get("tradingsymbol", "")).endswith(("-SM", "-ST")):
        out["warnings"] = ([f"SME stock: it trades only in lots of {lot} shares, and with fewer buyers and sellers "
                            "a limit order can sit unfilled even when the price touches it."] + out.get("warnings", []))[:3]


def universe():
    syms, why = [], {}

    def add(s, reason):
        s = re.sub(r"-(SM|ST|BE|BZ|EQ)$", "", str(s or "").strip().upper())
        if s and re.fullmatch(r"[A-Z0-9&\-]+", s):
            if s not in why:
                syms.append(s)
                why[s] = []
            if reason not in why[s]:
                why[s].append(reason)

    for hp in (HOLDINGS, FAMILY_HOLDINGS):   # the family accounts' stocks too (review R03-2)
        h = load_json(hp, {}) or {}
        hold = h.get("holdings") or {}
        for s in (hold.keys() if isinstance(hold, dict) else
                  [x.get("tradingsymbol") or x.get("symbol") if isinstance(x, dict) else x for x in hold]):
            add(s, "holding")
    if os.path.exists(WATCH):
        for line in open(WATCH, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if line:
                add(line, "watch")
    scan = load_json(SCAN, {}) or {}
    for key, label in (("squeeze_stocks", "squeeze"), ("countertrend_stocks", "countertrend"), ("watchlist_stocks", "watchlist")):
        for x in scan.get(key) or []:
            add(x.get("symbol"), label)
    cyc = load_json(CYCLES, {}) or {}
    for x in cyc.get("stocks") or []:
        if x.get("grade") in ("STRONG", "MODERATE"):
            add(x.get("symbol"), "cycles")
    return syms, why


def main():
    syms, why = universe()
    stocks, missing = {}, []
    meta = load_json(EXTRA_META, {}) or {}
    for s in syms:
        path = os.path.join(RAW_DIR, f"{s}.json")
        extra = not os.path.exists(path)
        if extra:   # public NSE SME bhavcopy first; Kite bars (must stay private) only as a fallback (review R03-6)
            path = os.path.join(SME_DIR, f"{s}.json")
            if not os.path.exists(path):
                path = os.path.join(EXTRA_DIR, f"{s}.json")
        if not os.path.exists(path):
            missing.append(s)
            continue
        try:
            raw = load_json(path, []) if extra else load_history(s, path)
            r = analyse(s, raw)
            if r and extra:
                add_kite_details(r, raw, meta.get(s) or {})
        except Exception as e:                      # one bad file must not stop the rest
            print(f"  one stock skipped ({type(e).__name__})")   # public log: no name, it may be a holding
            continue
        if r:
            r["why"] = why.get(s, [])
            stocks[s] = r
        else:
            missing.append(s)               # fewer than 60 sessions of history
    as_of = max((v["as_of"] for v in stocks.values()), default=None)
    for v in stocks.values():                   # bars stopped (suspended, renamed, feed hole): the levels are old
        if as_of and (dt.date.fromisoformat(as_of) - dt.date.fromisoformat(v["as_of"])).days > STALE_DAYS:
            v["stale"] = True
            v["warnings"] = ([f"The last price here is from {v['as_of']}; the newest prices are from {as_of}. "
                              "The order levels below are out of date: do not place them."]
                             + (v.get("warnings") or []))[:3]
    mine = {s: v for s, v in stocks.items() if {"holding", "watch"} & set(v["why"])}
    more = {s: v for s, v in stocks.items() if s not in mine}
    out = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": as_of,
        "params": {"round_trip_cost": ROUND_TRIP_COST, "entry_grid": ENTRY_GRID, "target_grid": TARGET_GRID,
                   "short_entry_grid": D_ENTRY_GRID, "short_target_grid": D_TARGET_GRID, "short_hold_grid": D_HOLD_GRID,
                   "short_recent_sessions": D_RECENT,
                   "min_weeks": MIN_WEEKS, "min_avg": MIN_AVG, "recent_weeks": RECENT, "min_fills": MIN_FILLS,
                   "min_fills_recent": MIN_FILLS_RECENT},
        "missing": [{"symbol": s, "why": why.get(s, [])} for s in missing
                    if {"holding", "watch"} & set(why.get(s, []))],
        "more_count": len(more),
        "stocks": mine,
    }
    out["out_of_sample"] = {                    # L36: new field, for the page header
        "cuts": OOS_CUTS, "test_sessions": OOS_TEST_SESSIONS, "test_weeks": OOS_TEST_WEEKS,
        "min_weeks": OOS_MIN_WEEKS, "min_trades": OOS_MIN_TRADES,
        "levels_tested": {"short": len(D_ENTRY_GRID) * len(D_TARGET_GRID) * len(D_HOLD_GRID),
                          "week": len(ENTRY_GRID) * len(TARGET_GRID)},
        "after_charges": True, "pooled": oos_pooled(stocks)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(OUT_MORE, "w") as f:
        json.dump({"generated_at": out["generated_at"], "as_of": as_of, "stocks": more}, f, separators=(",", ":"))
    held = [s for s in stocks if "holding" in stocks[s]["why"]]
    print(f"ranges: {len(stocks)} stocks ({len(held)} holdings), {len(missing)} without price history, as of {as_of}")


if __name__ == "__main__":
    main()
