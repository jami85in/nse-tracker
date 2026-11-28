#!/usr/bin/env python3
"""
season_study.py — the owner's "season" plan, tested walk-forward on the private 1-minute archive.

THE PLAN (owner's idea): trade a stock only while it is in its yearly cycle season (Cycles tab, scripts/cycles.py).
Per stock-season:
  * CORE    Rs 1,00,000 bought at the start of the cycle's entry (buy) month, held to the end of its exit month.
  * SLEEVE  another Rs 1,00,000 that repeatedly runs the big-fall rule on that stock while it is in season: limit buy
            at the previous close -X% (X = 3/4/5%), sell at +T% (T = 2/3%), else at 15:20 on session H (H = 1/3/5),
            no stop, one sleeve trade at a time (a new signal only from the session after the previous exit).
The owner expects > 100% on the Rs 1 lakh base (core Rs + sleeve Rs) per season.

NO LOOK-AHEAD (the main variants "WF-S" / "WF-SM"): for each test year Y = 2019..2026 the cycle is fitted on the
stock's monthly data up to the end of Y-1 only, with cycles.py's own functions (analyse_windows, peak_trough_timing,
select_best, grade; MIN_YEARS, HOLD_MIN/MAX and the >= 250*MIN_YEARS daily-bar history rule of prepare_symbol). The
fit date is 1 Jan Y (every month up to Dec Y-1 is complete); the season is the fitted entry month in Y through the
fitted exit month (it may end in Y+1), so it never starts before its fit date. Eligible: grade STRONG ("S") or
STRONG/MODERATE ("SM"). A season that would start before the same stock's previous season has ended is skipped
(counted). "LA-S" / "LA-SM" use today's data/cycles/<SYM>.json best window and grade for every year: LOOK-AHEAD,
shown only for contrast.

Engine: everything per minute comes from scripts/intraday_study.py (grid, ca_events, KNOWN_CA, first_hit/run_hold,
charges_pct, THROUGH, SLIP, liq_slip, calendar via market_moves). The sleeve is exactly its "D-fall" rule (no filter).
Daily bars for the cycle fit and the core are the adjusted minute grid's day open / max high / min low / 15:29 close.

Stocks: the union of the three intraday-study caches (STUDY_UNIVERSE = cycle, control, broad; symbol lists from
intraday_study's own functions so the cache keys match), ~300 stocks. Output (PRIVATE repo): analysis/season_study/
results.json, headline.json, summary.md. Logs print counts only.

Local test run: SEASON_LOCAL_PARQUETS="a.parquet,b.parquet" SEASON_OUT=/tmp/out [SEASON_CYCLES_DIR=...]
"""
import datetime as dt, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402  (the reviewed 1-minute engine, study 6bb54a5b)
import cycles as cy                   # noqa: E402  (the Cycles tab's fit)

OUT_DIR = "analysis/season_study"
UNIVERSES = tuple((os.environ.get("SEASON_UNIVERSES") or "cycle control broad").strip().lower().split())
if not UNIVERSES or set(UNIVERSES) - {"cycle", "control", "broad"} or len(set(UNIVERSES)) < len(UNIVERSES):
    # as intraday_study does for STUDY_UNIVERSE: an unknown name would silently fetch the cycle list again
    sys.exit("SEASON_UNIVERSES must be one or more of cycle, control, broad (space separated, no repeats)")
CYCLES_DIR = os.environ.get("SEASON_CYCLES_DIR", "data/cycles")
YEARS = list(range(int(os.environ.get("SEASON_Y0", "2019")), int(os.environ.get("SEASON_Y1", "2026")) + 1))
SPLIT_YEAR = 2022                      # report 2019-2022 vs 2023-2026 separately
MIN_BARS = int(os.environ.get("SEASON_MIN_BARS", str(250 * cy.MIN_YEARS)))   # cycles.prepare_symbol's history rule
CAP = 100000.0                         # Rs 1 lakh core; Rs 1 lakh sleeve
SLEEVE_X, SLEEVE_T, SLEEVE_H = (0.03, 0.04, 0.05), (0.02, 0.03), (1, 3, 5)
MAIN_SLEEVE = "D-fall5 | +3% / no stop | hold ≤5 days"   # declared before the run: research-01's in-sample-ranked edge rule
CORE_ENTRIES = {"open1": "open of the first session of the entry month (owner's plan; main)",
                "close1": "close of the first session of the entry month",
                "cyc": "close of the last session of the entry month (cycles.py's own window definition)"}
FIT_VARIANTS = {"WF-S": ("walk-forward fit, grade STRONG", False), "WF-SM": ("walk-forward fit, grade STRONG or MODERATE", False),
                "LA-S (look-ahead)": ("today's data/cycles fit, grade STRONG, applied to every year: LOOK-AHEAD", True),
                "LA-SM (look-ahead)": ("today's data/cycles fit, grade STRONG or MODERATE, every year: LOOK-AHEAD", True)}
FD_RATE = isd.FD_RATE
BOOT_REPS, BOOT_SEED = 2000, 20261129
Y_START = np.datetime64(f"{YEARS[0]}-01-01", "D")


def sleeve_name(X, T, H):
    return f"D-fall{X*100:g} | +{T*100:g}% / no stop | hold ≤{H} day{'s' if H > 1 else ''}"


SLEEVES = [sleeve_name(X, T, H) for X in SLEEVE_X for T in SLEEVE_T for H in SLEEVE_H]


# ── charges for a delivery round trip of unequal buy/sell value (core and buy-and-hold legs) ────────────────────
def delivery_charges(buy, sell):
    """Rs, Zerodha delivery (CNC), same schedule as intraday_study.charges_pct('delivery') but with the sell-side
    STT and fees on the actual sell value: STT 0.1% each side, stamp 0.015% of the buy, exchange 0.00307% and SEBI
    0.0001% each side, GST 18% on those fees (brokerage 0), DP Rs 15.34 on the sell day."""
    exch, sebi = 0.0000307, 0.000001
    fees = (buy + sell) * (exch + sebi)
    return 0.001 * buy + 0.001 * sell + 0.00015 * buy + fees + 0.18 * fees + 15.34


# ── universe and data ─────────────────────────────────────────────────────────
def universe_lists():
    """symbol list per intraday-study universe, from its own functions (so subset-<sha256>[:10] keys match)."""
    saved = os.environ.pop("STUDY_SYMBOLS", None)
    out = {}
    try:
        for u in UNIVERSES:
            isd.UNIVERSE = u
            out[u] = isd.study_symbols()
    finally:
        isd.UNIVERSE = "cycle"
        isd.CONTROL_PAIRS.clear()
        if saved is not None:
            os.environ["STUDY_SYMBOLS"] = saved
    return out


def caches():
    """Local paths of the subset parquet files (one row group per symbol)."""
    local = os.environ.get("SEASON_LOCAL_PARQUETS")
    if local:
        return [p for p in local.replace(",", " ").split() if p], None
    rel = isd.Rel()
    if not rel.priv.ok:
        return None, None
    paths = []
    for u, syms in universe_lists().items():
        print(f"Universe {u}: {len(syms)} symbols")
        p = isd.extract(syms, rel)                 # same cache asset as intraday_study (adds new source files if any)
        if p is None:
            raise RuntimeError("cache incomplete (extract time budget): run again")
        paths.append(p)
    return paths, rel


def calendar_and_unadj(paths):
    """Market calendar = intraday_study.market_moves' regular sessions; a date is a session if it is regular in any
    cache (each cache alone has enough stocks). unadj_from = the first unadjusted daily file in any cache."""
    import re, pyarrow.parquet as pq
    ok, dl = {}, []
    for p in paths:
        pf = pq.ParquetFile(p)
        cal = {}
        isd.market_moves(pf, cal)
        for d, v in cal.items():
            ok[d] = ok.get(d, False) or v
        srcs = json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]"))
        dl += sorted(s[7:17] for s in srcs if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
    cal = np.array(sorted(d for d, v in ok.items() if v), dtype="datetime64[D]")
    return cal, (os.environ.get("STUDY_UNADJ_FROM") or (min(dl) if dl else None))


def load_stock(t, sym, calendar, unadj_from):
    """Adjusted minute grid -> daily bars, liquidity slippage and every sleeve candidate trade (from YEARS[0] on).
    The grid / calendar / corporate-action steps are intraday_study.study()'s lines, unchanged."""
    g = isd.grid(t)
    if g is None:
        return None
    kd = np.isin(g["days"], calendar)
    if not kd.any():
        return None
    g = {k: (v[kd] if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    if len(g["days"]) < 120:
        return None
    days = g["days"]
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, g["O"][:, 0], g["C"][:, -1], prev_ok, unadj_from)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
            ev[j_] = True; fct[j_] = float(g["O"][j_, 0] / g["C"][j_ - 1, -1])
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        for k_ in ("O", "H", "L", "C"):
            g[k_] = g[k_] * mult[:, None]
    prev_ok &= ~ev
    O, H, L, C = g["O"], g["H"], g["L"], g["C"]
    close = C[:, -1]
    prevC = np.where(prev_ok, np.r_[np.nan, close[:-1]], np.nan)
    nxt_ok = np.r_[prev_ok[1:], False]
    slip = isd.liq_slip(g["turnover"])
    years = days.astype("datetime64[Y]").astype(int) + 1970
    st = {"sym": sym, "days": days, "ci": ci, "dO": O[:, 0].copy(), "dH": H.max(1), "dL": L.min(1), "dC": close.copy(),
          "slip": slip, "ca_events": int(ev.sum()), "cand": {}}
    # ---- sleeve candidates: intraday_study D-fall<X> (no filter), lines 902-910 / 927-944 of study() ----
    for X in SLEEVE_X:
        lvl = prevC * (1 - X)
        hit = L[:, :isd.M1525 + 1] <= lvl[:, None] * (1 - isd.THROUGH)
        any_ = hit.any(1) & ~np.isnan(prevC)
        kk = hit.argmax(1)
        fill = np.where(kk == 0, np.minimum(lvl, O[:, 0]), lvl)
        for Hh in SLEEVE_H:
            okH = np.ones(len(days), bool)
            for k_ in range(Hh):
                okH &= np.r_[nxt_ok[k_:], np.zeros(k_, bool)]
            rows = np.where(any_ & okH & ~np.isnan(fill) & ~np.isnan(prevC) & (years >= YEARS[0]))[0]
            for T in SLEEVE_T:
                v = sleeve_name(X, T, Hh)
                if not len(rows):
                    st["cand"][v] = None
                    continue
                ret, kind, same, dheld = isd.run_hold(g, rows, fill[rows], kk[rows], T, None, Hh)
                cost = np.where(same, isd.COST["intraday"], isd.COST["btst"])
                ok = np.isfinite(ret)
                r_ = rows[ok]
                st["cand"][v] = {"row": r_, "dh": dheld[ok].astype(np.int64), "epx": fill[r_], "gross": ret[ok],
                                 "net": ret[ok] - cost[ok] - 2 * isd.SLIP, "net_liq": ret[ok] - cost[ok] - 2 * slip[r_],
                                 "kind": kind[ok].astype(np.int8), "same": same[ok]}
    return st


def months_of(st):
    """cycles.build_months on the adjusted daily bars."""
    ds = st["days"].astype(str)
    bars = [{"date": d, "o": float(o), "h": float(h), "l": float(l), "c": float(c)}
            for d, o, h, l, c in zip(ds, st["dO"], st["dH"], st["dL"], st["dC"])]
    return cy.build_months(bars)


# ── cycle fit (walk-forward) ──────────────────────────────────────────────────
def fit_cycle(months_all, nbars_before, Y, bench):
    """cycles.analyse_symbol's window choice on data up to Dec Y-1 only. Returns None if cycles.py would not
    fit the stock then (too little history / no window with MIN_YEARS years)."""
    if nbars_before < MIN_BARS:
        return None
    lim = f"{Y - 1:04d}-12"
    months = {ym: m for ym, m in months_all.items() if ym <= lim}
    complete = set(months)                 # fit date 1 Jan Y: every month to Dec Y-1 is complete
    best, table = cy.analyse_windows(months, complete, bench)
    if not best:
        return None
    years = sorted({int(ym[:4]) for ym in complete})
    full_years = [y for y in years if all(f"{y:04d}-{m:02d}" in complete for m in range(1, 13))]
    _, timing = cy.peak_trough_timing(months, full_years)
    best, _ = cy.select_best(table, timing)
    return {"grade": cy.grade(best), "entry": best["entry"], "exit": best["exit"], "hold": best["hold"],
            "n": best["n"], "hit": best["hit"], "median": best["median"], "edge": best["edge"], "score": best["score"],
            "off_median": best["off_median"], "fit_to": lim}


def lookahead_fit(sym):
    try:
        d = json.load(open(os.path.join(CYCLES_DIR, f"{sym}.json")))
        b = d["best"]
        return {"grade": d.get("grade"), "entry": int(b["entry"]), "exit": int(b["exit"]), "hold": int(b["hold"]),
                "n": b.get("n"), "hit": b.get("hit"), "median": b.get("median"), "edge": b.get("edge"),
                "score": b.get("score"), "fit_to": d.get("as_of")}
    except Exception:
        return None


def eligible(fit, which):
    if not fit:
        return False
    return fit["grade"] == "STRONG" if which == "S" else fit["grade"] in ("STRONG", "MODERATE")


# ── per-season evaluation ─────────────────────────────────────────────────────
def month_start(ym):
    return np.datetime64(ym + "-01", "D")


def season_rows(st, Y, E, L, cal_end):
    """(i0, i1, iE, status): stock rows of the first session of the entry month, the last session of the exit month
    and the last session of the entry month; status 'closed' / 'open' (exit month not finished at the data end) or
    None (no session in the entry month yet / no data)."""
    days = st["days"]
    e_ym = f"{Y:04d}-{E:02d}"
    x_ym = cy.next_month(e_ym, L)
    a = month_start(e_ym)
    i0 = int(np.searchsorted(days, a))
    if i0 >= len(days) or days[i0] >= month_start(cy.next_month(e_ym, 1)):
        return None
    iE = int(np.searchsorted(days, month_start(cy.next_month(e_ym, 1)))) - 1
    i1 = int(np.searchsorted(days, month_start(cy.next_month(x_ym, 1)))) - 1
    closed = cy.next_month(x_ym, 1) <= str(cal_end)[:7]
    if i1 < i0:
        return None
    status = "open" if not closed else ("closed" if days[i1] >= month_start(x_ym) else "no_exit_data")
    return i0, i1, iE, status, e_ym, x_ym


def core_leg(st, ib, ix, px_buy, px_sell):
    """Net return (fraction) of a delivery buy at px_buy (row ib) and sale at px_sell (row ix): flat 0.05% slippage
    a side, and liquidity-scaled (per side, on that day's trailing turnover)."""
    g = px_sell / px_buy - 1
    ch = delivery_charges(CAP, CAP * (1 + g)) / CAP
    net = g - ch - isd.SLIP * (2 + g)
    net_liq = g - ch - st["slip"][ib] - st["slip"][ix] * (1 + g)
    return g, net, net_liq


def sequential(cand, a, b):
    """Indices of the candidate trades taken one at a time with entry rows in [a, b]: a new signal only from the
    session after the previous exit (the sleeve has one Rs 1 lakh position at a time)."""
    if cand is None:
        return np.zeros(0, int)
    rows, dh = cand["row"], cand["dh"]
    j = int(np.searchsorted(rows, a))
    out, nxt = [], a
    while j < len(rows) and rows[j] <= b:
        if rows[j] >= nxt:
            out.append(j)
            nxt = rows[j] + dh[j] + 1
        j += 1
    return np.array(out, int)


def sleeve_summary(cand, idx):
    if not len(idx):
        return [0, 0.0, 0.0, 0, 0, None, 0]
    n = cand["net"][idx]
    return [int(len(idx)), round(float(n.sum() * CAP), 2), round(float(cand["net_liq"][idx].sum() * CAP), 2),
            int((n > 0).sum()), int((cand["kind"][idx] == 1).sum()), round(float(n.min() * 100), 3),
            int((cand["dh"][idx] + 1).sum())]


SLEEVE_COLS = ["trades", "pnl_rs", "pnl_rs_liq", "wins", "targets", "worst_trade_pct", "sessions_busy"]


# ── statistics ────────────────────────────────────────────────────────────────
def dist(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "median": round(float(np.median(x)), 3),
            "p10": round(float(np.percentile(x, 10)), 3), "p90": round(float(np.percentile(x, 90)), 3),
            "worst": round(float(x.min()), 3), "best": round(float(x.max()), 3),
            "share_gt_100": round(float((x > 100).mean()), 4), "share_pos": round(float((x > 0).mean()), 4)}


def boot_ci(x, clusters=None, stat="mean", reps=BOOT_REPS, seed=BOOT_SEED):
    """95% bootstrap CI (seeded) of the mean (or share > 100) of x; resampling whole clusters if given."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return None
    rng = np.random.default_rng(seed)
    f = (lambda v: v.mean()) if stat == "mean" else (lambda v: (v > 100).mean())
    if clusters is None:
        vals = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(reps)]
    else:
        cl = np.asarray(clusters)
        u, inv = np.unique(cl, return_inverse=True)
        if len(u) < 3:
            return None
        groups = [np.where(inv == k)[0] for k in range(len(u))]
        vals = []
        for _ in range(reps):
            pick = rng.integers(0, len(u), len(u))
            vals.append(f(x[np.concatenate([groups[k] for k in pick])]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def trade_stats(net, clusters):
    """Per-trade net mean % with a CI resampling entry months (crash days cluster)."""
    net = np.asarray(net, float) * 100
    if not len(net):
        return {"n": 0}
    return {"n": int(len(net)), "mean": round(float(net.mean()), 4), "win": round(float((net > 0).mean()), 4),
            "worst": round(float(net.min()), 3), "ci95_month_cluster": boot_ci(net, clusters)}


# ── portfolio (all eligible seasons at once, Rs 2 lakh each) ──────────────────
class Book:
    """Daily P&L (Rs) on the market calendar; paths are marked to market daily, final values stay realised."""
    def __init__(self, n):
        self.n = n
        self.open = np.zeros(n); self.real = np.zeros(n + 2); self.act = np.zeros(n + 2); self.final = 0.0

    def add(self, start, path):
        k = len(path)
        self.open[start:start + k] += path
        self.real[start + k] += path[-1]
        self.act[start] += 1; self.act[start + k] -= 1
        self.final += float(path[-1])

    def stats(self, cal, per=2 * CAP):
        pnl = self.open + np.cumsum(self.real)[:self.n]
        act = np.cumsum(self.act)[:self.n]
        if not act.any():
            return None
        need = float(act.max() * per)
        yrs = (cal[-1] - cal[0]).astype(int) / 365.25
        nav = need + pnl
        dd = nav - np.maximum.accumulate(nav)
        avg_dep = float(act.mean() * per)
        ys = cal.astype("datetime64[Y]").astype(int) + 1970
        by = {}
        prev = 0.0
        for y in np.unique(ys):
            last = pnl[ys == y][-1]
            by[int(y)] = round(float(last - prev), 0); prev = last
        return {"from": str(cal[0]), "to": str(cal[-1]), "years": round(float(yrs), 2),
                "max_concurrent_seasons": int(act.max()), "capital_needed_rs": round(need),
                "avg_deployed_rs": round(avg_dep), "avg_concurrent_seasons": round(float(act.mean()), 2),
                "total_pnl_rs": round(float(pnl[-1])), "check_sum_of_seasons_rs": round(self.final),
                "ann_return_on_avg_deployed_pct": round(float(pnl[-1] / yrs / avg_dep * 100), 2) if avg_dep else None,
                "ann_return_on_capital_needed_pct": round(float(pnl[-1] / yrs / need * 100), 2),
                "cagr_on_capital_needed_pct": round(float(((nav[-1] / need) ** (1 / yrs) - 1) * 100), 2) if nav[-1] > 0 else -100.0,
                "fd_ann_pct": round(FD_RATE * 100, 2),
                "max_drawdown_rs": round(float(-dd.min())), "max_drawdown_pct_of_capital": round(float(-dd.min() / need * 100), 2),
                "worst_day_rs": round(float(np.diff(np.r_[0, pnl]).min())),
                "pnl_by_year_rs": by}


# ── main study ────────────────────────────────────────────────────────────────
def load_all(paths, calendar, unadj_from):
    import pyarrow.parquet as pq
    stocks, failed = {}, 0
    for p in paths:
        pf = pq.ParquetFile(p)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            if not t.num_rows:
                continue
            sym = t.column("symbol")[0].as_py()
            if sym in stocks:
                continue
            try:
                st = load_stock(t, sym, calendar, unadj_from)
            except Exception as e:
                failed += 1
                import traceback
                print(f"::warning::a stock could not be processed ({type(e).__name__} at line "
                      f"{traceback.extract_tb(e.__traceback__)[-1].lineno}); left out ({failed} so far)")
                if failed > max(2, 0.10 * pf.num_row_groups):
                    raise RuntimeError("too many stocks failed") from e
                continue
            del t
            if st is not None:
                st["months"] = months_of(st)
                stocks[sym] = st
            if (i + 1) % 25 == 0:
                print(f"  {len(stocks)} stocks loaded", flush=True)
    return stocks, failed


def calendar_close(st, cal):
    """The stock's 15:29 close on every calendar session (carried over days without data; NaN before listing)."""
    j = np.searchsorted(st["days"], cal, side="right") - 1
    out = np.where(j >= 0, st["dC"][np.maximum(j, 0)], np.nan)
    return out


def build_seasons(stocks, cal_end, bench):
    """fit variant -> list of (sym, Y, fit, rows tuple); plus the walk-forward fit table and skip counts."""
    fits = {}
    seasons = {v: [] for v in FIT_VARIANTS}
    skipped = {v: {"overlap": 0, "no_session_in_entry_month": 0} for v in FIT_VARIANTS}
    for sym, st in stocks.items():
        la = lookahead_fit(sym)
        for Y in YEARS:
            nb = int((st["days"] < np.datetime64(f"{Y}-01-01", "D")).sum())
            f = fit_cycle(st["months"], nb, Y, bench)
            fits.setdefault(sym, {})[Y] = f
        for v in FIT_VARIANTS:
            which = "S" if v.split()[0].endswith("-S") else "SM"
            last_i1 = -1
            for Y in YEARS:
                f = la if v.startswith("LA") else fits[sym][Y]
                if not eligible(f, which):
                    continue
                r = season_rows(st, Y, f["entry"], f["hold"], cal_end)
                if r is None:
                    skipped[v]["no_session_in_entry_month"] += 1
                    continue
                if r[0] <= last_i1:              # previous season of this stock still running
                    skipped[v]["overlap"] += 1
                    continue
                if not v.startswith("LA"):
                    assert st["days"][r[0]] >= np.datetime64(f"{Y}-01-01", "D") > np.datetime64(f["fit_to"] + "-28", "D")
                seasons[v].append((sym, Y, f, r))
                last_i1 = r[1]
    return seasons, fits, skipped


def evaluate(stocks, seasons, cal):
    """Per stock-season numbers, in/out-of-season sleeve trades, whole-pool sleeve and portfolio books."""
    ncal = len(cal)
    cal_ix = {s: np.searchsorted(cal, st["days"]) for s, st in stocks.items()}
    ccache = {}
    def ccl(sym):
        if sym not in ccache:
            ccache[sym] = calendar_close(stocks[sym], cal)
        return ccache[sym]
    out = {}
    for v, lst in seasons.items():
        recs = []
        tr_in = {s: ([], []) for s in SLEEVES}
        books = {"core_only": Book(ncal), "bh12": Book(ncal)}
        for s in SLEEVES:
            books[s] = Book(ncal)
        in_ranges = {}
        for sym, Y, f, (i0, i1, iE, status, e_ym, x_ym) in lst:
            st = stocks[sym]
            days, dO, dC = st["days"], st["dO"], st["dC"]
            in_ranges.setdefault(sym, []).append((i0, i1))
            rec = {"sym": sym, "year": Y, "status": status, "entry_month": e_ym, "exit_month": x_ym,
                   "fit": {k: f.get(k) for k in ("grade", "entry", "exit", "hold", "n", "hit", "median", "edge", "fit_to")},
                   "from": str(days[i0]), "to": str(days[i1]), "sessions": int(i1 - i0 + 1), "core": {}}
            for ck, (ib, pb) in {"open1": (i0, dO[i0]), "close1": (i0, dC[i0]), "cyc": (iE, dC[iE])}.items():
                if ib > i1 or (ck == "cyc" and ib == i1):
                    rec["core"][ck] = None
                    continue
                g, n, nl = core_leg(st, ib, i1, pb, dC[i1])
                rec["core"][ck] = [round(g * 100, 3), round(n * 100, 3), round(nl * 100, 3)]
            # buy-and-hold of the same stock: 12 months from the same entry, and the calendar year Y
            j12 = int(np.searchsorted(days, month_start(cy.next_month(e_ym, 12)))) - 1
            g, n, _ = core_leg(st, i0, j12, dO[i0], dC[j12])
            rec["bh12"] = [round(n * 100, 3), str(days[j12]), bool(cy.next_month(e_ym, 12) <= str(cal[-1])[:7])]
            a = int(np.searchsorted(days, np.datetime64(f"{Y}-01-01", "D")))
            b = int(np.searchsorted(days, np.datetime64(f"{Y + 1}-01-01", "D"))) - 1
            rec["bh_cal"] = round(core_leg(st, a, b, dO[a], dC[b])[1] * 100, 3) if b > a else None
            dd = int((days[i1] - days[i0]).astype(int)) + 1
            rec["fd_pct"] = round(((1 + FD_RATE) ** (dd / 365.25) - 1) * 100, 3)
            # sleeve: one trade at a time, entries in season
            rec["sleeve"] = {}
            ci = cal_ix[sym]
            c0, c1 = int(ci[i0]), int(ci[i1])
            cc = ccl(sym)
            core_net_rs = (rec["core"]["open1"][1] / 100 * CAP) if rec["core"]["open1"] else 0.0
            buy_cost = delivery_charges(CAP, 0) - 15.34 + CAP * isd.SLIP     # buy-side charges + slippage, booked at entry
            core_path = CAP * (cc[c0:c1 + 1] / dO[i0] - 1) - buy_cost
            core_path[-1] = core_net_rs
            books["core_only"].add(c0, core_path)
            j12c = int(ci[j12])
            bh_path = CAP * (cc[c0:j12c + 1] / dO[i0] - 1) - buy_cost
            bh_path[-1] = rec["bh12"][0] / 100 * CAP
            books["bh12"].add(c0, bh_path)
            mon = (days.astype("datetime64[M]").astype(int))
            for s in SLEEVES:
                cand = st["cand"].get(s)
                idx = sequential(cand, i0, i1)
                rec["sleeve"][s] = sleeve_summary(cand, idx)
                if len(idx):
                    tr_in[s][0].append(cand["net"][idx]); tr_in[s][1].append(mon[cand["row"][idx]])
                end = c1
                if len(idx):
                    end = max(end, int(ci[cand["row"][idx[-1]] + cand["dh"][idx[-1]]]))
                path = np.zeros(end - c0 + 1)
                path[:c1 - c0 + 1] += core_path
                path[c1 - c0 + 1:] += core_net_rs
                for j in idx:
                    e_, x_ = int(ci[cand["row"][j]]), int(ci[cand["row"][j] + cand["dh"][j]])
                    if x_ > e_:
                        path[e_ - c0:x_ - c0] += CAP * (cc[e_:x_] / cand["epx"][j] - 1)
                    path[x_ - c0:] += cand["net"][j] * CAP
                books[s].add(c0, path)
            recs.append(rec)
        # sleeve out of season on the same stocks (sessions from YEARS[0] not inside any of this variant's seasons)
        tr_out = {s: ([], []) for s in SLEEVES}
        exposure = {"in_sessions": 0, "out_sessions": 0}
        for sym, rngs in in_ranges.items():
            st = stocks[sym]
            a0 = int(np.searchsorted(st["days"], Y_START))
            n = len(st["days"])
            gaps, prev = [], a0
            for i0, i1 in sorted(rngs):
                if i0 > prev:
                    gaps.append((prev, i0 - 1))
                prev = max(prev, i1 + 1)
                exposure["in_sessions"] += i1 - i0 + 1
            if prev <= n - 1:
                gaps.append((prev, n - 1))
            exposure["out_sessions"] += sum(b - a + 1 for a, b in gaps)
            mon = st["days"].astype("datetime64[M]").astype(int)
            for s in SLEEVES:
                cand = st["cand"].get(s)
                for a, b in gaps:
                    idx = sequential(cand, a, b)
                    if len(idx):
                        tr_out[s][0].append(cand["net"][idx]); tr_out[s][1].append(mon[cand["row"][idx]])
        out[v] = {"recs": recs, "tr_in": tr_in, "tr_out": tr_out, "books": books, "exposure": exposure}
    return out


def pool_no_filter(stocks):
    """The same sequential sleeve on every stock, every session from YEARS[0] (no season filter)."""
    out = {}
    sess = 0
    for st in stocks.values():
        sess += int((st["days"] >= Y_START).sum())
    for s in SLEEVES:
        nets, mons, rs = [], [], 0.0
        for st in stocks.values():
            cand = st["cand"].get(s)
            a0 = int(np.searchsorted(st["days"], Y_START))
            idx = sequential(cand, a0, len(st["days"]) - 1)
            if len(idx):
                nets.append(cand["net"][idx]); mons.append(st["days"].astype("datetime64[M]").astype(int)[cand["row"][idx]])
        net = np.concatenate(nets) if nets else np.zeros(0)
        mon = np.concatenate(mons) if mons else np.zeros(0)
        out[s] = dict(trade_stats(net, mon), rs_per_250_sessions=round(float(net.sum() * CAP / max(1, sess) * 250), 1))
    return out, sess


def aggregate(v, ev, cal):
    recs = [r for r in ev["recs"] if r["status"] == "closed"]
    opn = [r for r in ev["recs"] if r["status"] == "open"]
    la = FIT_VARIANTS[v][1]
    A = {"label": FIT_VARIANTS[v][0], "look_ahead": la, "seasons_closed": len(recs), "seasons_open": len(opn),
         "seasons_no_exit_data": sum(1 for r in ev["recs"] if r["status"] == "no_exit_data"),
         "stocks": len({r["sym"] for r in recs}),
         "seasons_by_year": {y: sum(1 for r in recs if r["year"] == y) for y in YEARS},
         "season_months": dist([r["sessions"] / 21 for r in recs])}
    if not recs:
        return A
    yrs = np.array([r["year"] for r in recs])
    A["core"] = {ck: {"net_pct": dist([r["core"][ck][1] if r["core"][ck] else None for r in recs]),
                      "net_liq_pct": dist([r["core"][ck][2] if r["core"][ck] else None for r in recs]),
                      "gross_pct": dist([r["core"][ck][0] if r["core"][ck] else None for r in recs])} for ck in CORE_ENTRIES}
    core = np.array([r["core"]["open1"][1] for r in recs])
    core_liq = np.array([r["core"]["open1"][2] for r in recs])
    A["core"]["open1"]["ci95_mean_season"] = boot_ci(core)
    A["core"]["open1"]["ci95_mean_year_cluster"] = boot_ci(core, yrs)
    A["bh12_pct"] = dist([r["bh12"][0] for r in recs if r["bh12"][2]])
    A["bh_calendar_year_pct"] = dist([r["bh_cal"] for r in recs])
    A["fd_pct"] = dist([r["fd_pct"] for r in recs])
    A["core_minus_bh12_pct"] = dist([r["core"]["open1"][1] - r["bh12"][0] for r in recs if r["bh12"][2]])
    A["combined"] = {}
    for s in SLEEVES:
        sl = np.array([r["sleeve"][s][1] for r in recs]) / CAP * 100
        sl_liq = np.array([r["sleeve"][s][2] for r in recs]) / CAP * 100
        base = core + sl
        base_liq = core_liq + sl_liq
        e = {"sleeve_pct": dist(sl), "sleeve_trades_per_season": round(float(np.mean([r["sleeve"][s][0] for r in recs])), 2),
             "seasons_without_sleeve_trade": round(float(np.mean([r["sleeve"][s][0] == 0 for r in recs])), 3),
             "base_1L_pct": dist(base), "base_1L_liq_pct": dist(base_liq), "on_2L_pct": dist(base / 2),
             "ci95_mean_base_season": boot_ci(base), "ci95_mean_base_year_cluster": boot_ci(base, yrs),
             "ci95_share_gt_100_season": boot_ci(base, stat="share"),
             "ci95_mean_sleeve_season": boot_ci(sl),
             "by_year": {int(y): [int((yrs == y).sum()), round(float(base[yrs == y].mean()), 2), round(float(np.median(base[yrs == y])), 2),
                                  round(float((base[yrs == y] > 100).mean()), 3)] for y in np.unique(yrs)},
             "split": {"2019-2022": dist(base[yrs <= SPLIT_YEAR]), "2023-2026": dist(base[yrs > SPLIT_YEAR])}}
        A["combined"][s] = e
    A["by_year_cols"] = ["seasons", "mean_base_pct", "median_base_pct", "share_gt_100"]
    A["core_split"] = {"2019-2022": dist(core[yrs <= SPLIT_YEAR]), "2023-2026": dist(core[yrs > SPLIT_YEAR])}
    A["core_by_year"] = {int(y): [int((yrs == y).sum()), round(float(core[yrs == y].mean()), 2)] for y in np.unique(yrs)}
    # sleeve per trade: in season vs out of season on the same stocks (all seasons incl. open ones)
    ex = ev["exposure"]
    A["sleeve_in_vs_out"] = {}
    for s in SLEEVES:
        ni = np.concatenate(ev["tr_in"][s][0]) if ev["tr_in"][s][0] else np.zeros(0)
        mi = np.concatenate(ev["tr_in"][s][1]) if ev["tr_in"][s][1] else np.zeros(0)
        no = np.concatenate(ev["tr_out"][s][0]) if ev["tr_out"][s][0] else np.zeros(0)
        mo = np.concatenate(ev["tr_out"][s][1]) if ev["tr_out"][s][1] else np.zeros(0)
        A["sleeve_in_vs_out"][s] = {
            "in": dict(trade_stats(ni, mi), rs_per_250_sessions=round(float(ni.sum() * CAP / max(1, ex["in_sessions"]) * 250), 1)),
            "out": dict(trade_stats(no, mo), rs_per_250_sessions=round(float(no.sum() * CAP / max(1, ex["out_sessions"]) * 250), 1))}
    A["exposure_sessions"] = ex
    A["portfolio"] = {k: b.stats(cal, per=(CAP if k in ("core_only", "bh12") else 2 * CAP)) for k, b in ev["books"].items()}
    A["table_cols"] = TABLE_COLS
    A["table"] = {s: table_row(A, s) for s in SLEEVES}
    A["portfolio_note"] = ("Every eligible season (closed and open; open ones marked to the last close) runs at once with Rs 2 lakh "
                           "(core Rs 1 lakh + sleeve Rs 1 lakh; core_only and bh12 books use Rs 1 lakh a season). Core and open "
                           "sleeve trades are marked to market at each 15:29 close; costs are booked at exit (buy-side costs at "
                           "entry for the core). Capital needed = max concurrent seasons x capital per season; idle cash earns 0.")
    return A


TABLE_COLS = ["mean_base_pct", "median_base_pct", "share_gt_100", "mean_sleeve_pct", "trades_per_season",
              "in_season_trade_mean_pct", "out_season_trade_mean_pct", "port_ann_on_avg_deployed_pct", "port_cagr_on_capital_pct",
              "port_max_dd_pct"]


def table_row(A, s):
    c, io_, p = A["combined"][s], A["sleeve_in_vs_out"][s], A["portfolio"].get(s) or {}
    return [c["base_1L_pct"]["mean"], c["base_1L_pct"]["median"], c["base_1L_pct"]["share_gt_100"], c["sleeve_pct"]["mean"],
            c["sleeve_trades_per_season"], io_["in"].get("mean"), io_["out"].get("mean"), p.get("ann_return_on_avg_deployed_pct"),
            p.get("cagr_on_capital_needed_pct"), p.get("max_drawdown_pct_of_capital")]


def headline_lines(H):
    L = [f"# Season study ({H['generated_at']})", "",
         f"Stocks: {H['n_stocks']} (union of the cycle / control / broad intraday-study caches). Test years {YEARS[0]}-{YEARS[-1]}. "
         f"Main sleeve rule (declared before the run): {MAIN_SLEEVE}. Core bought at the {CORE_ENTRIES['open1']}.", ""]
    for v, A in H["variants"].items():
        L.append(f"## {v}: {A['label']}")
        if not A.get("combined"):
            L += [f"No closed seasons ({A.get('seasons_open', 0)} open).", ""]
            continue
        c = A["combined"][MAIN_SLEEVE]
        cr = A["core"]["open1"]["net_pct"]
        L += [f"Closed seasons {A['seasons_closed']} ({A['stocks']} stocks; by year {A['seasons_by_year']}); open {A['seasons_open']}.",
              f"Core net % per season: mean {cr['mean']}, median {cr['median']}, p10 {cr['p10']}, p90 {cr['p90']}, worst {cr['worst']} "
              f"(CI of mean, by season {A['core']['open1']['ci95_mean_season']}, by year {A['core']['open1']['ci95_mean_year_cluster']}).",
              f"Sleeve % on its Rs 1 lakh: mean {c['sleeve_pct']['mean']}, median {c['sleeve_pct']['median']}; "
              f"{c['sleeve_trades_per_season']} trades a season.",
              f"Combined on the Rs 1 lakh base: mean {c['base_1L_pct']['mean']}%, median {c['base_1L_pct']['median']}%, "
              f"p10 {c['base_1L_pct']['p10']}%, p90 {c['base_1L_pct']['p90']}%, worst {c['base_1L_pct']['worst']}%; "
              f"share > 100%: {c['base_1L_pct']['share_gt_100']:.1%} (CI {c['ci95_share_gt_100_season']}). On Rs 2 lakh: mean "
              f"{c['on_2L_pct']['mean']}%.",
              f"2019-2022: {c['split']['2019-2022']}", f"2023-2026: {c['split']['2023-2026']}",
              f"Same stock, 12 months from the same entry (buy-and-hold): mean {A['bh12_pct'] and A['bh12_pct']['mean']}%; "
              f"7% FD over the season: mean {A['fd_pct']['mean']}%.",
              f"Sleeve per trade, in season {A['sleeve_in_vs_out'][MAIN_SLEEVE]['in']} vs out of season "
              f"{A['sleeve_in_vs_out'][MAIN_SLEEVE]['out']}; whole pool, no season filter: {H['pool_no_filter'][MAIN_SLEEVE]}.",
              f"Portfolio (main): {A['portfolio'].get(MAIN_SLEEVE)}", f"Portfolio (core only): {A['portfolio'].get('core_only')}",
              f"Portfolio (12-month buy-and-hold of the same stock-years): {A['portfolio'].get('bh12')}", "",
              "| sleeve rule | " + " | ".join(TABLE_COLS) + " | pool trade mean % |", "|---" * (len(TABLE_COLS) + 2) + "|"]
        L += [f"| {s.replace('|', '/')} | " + " | ".join(str(x) for x in A["table"][s]) + f" | {H['pool_no_filter'][s].get('mean')} |" for s in SLEEVES]
        L.append("")
    L += ["## Assumptions and limits", ""] + [f"- {a}" for a in H["assumptions"]]
    return "\n".join(L)


ASSUMPTIONS = [
    "WF-* variants have no look-ahead: each year's fit uses monthly closes to Dec Y-1 only (cycles.py functions, MIN_YEARS "
    f"{cy.MIN_YEARS}, >= {MIN_BARS} daily bars before the fit date as in prepare_symbol). LA-* variants use today's Cycles fit: LOOK-AHEAD.",
    "cycles.py grade STRONG needs n >= 5 seasons of history; with minute data from Feb 2015 the first STRONG fit is possible in 2020; "
    "the 1,000-bar rule also removes most 2019 fits.",
    "The cycle benchmark (beat rate / excess) is the equal-weight monthly return of the study's ~300 stocks (cycles.py uses its own "
    ">= Rs 3,000 cr universe); only months up to Dec Y-1 enter a fit.",
    "Prices: Kite 1-minute candles, split/bonus-adjusted, demergers and out-of-band opens adjusted by intraday_study.ca_events; "
    "dividends are not included (core and buy-and-hold returns are price-only, understated by the dividend yield).",
    "Core: delivery charges on actual buy/sell values + 0.05% slippage a side (liq column: intraday_study's liquidity-scaled "
    "slippage on the entry and exit days). Sleeve: intraday_study D-fall fills, exits, charges and slippage unchanged, Rs 1 lakh a "
    "trade (no compounding); a trade entered in season may finish after the season ends.",
    "A walk-forward season that would start before the same stock's previous season ends is skipped (counted in skipped).",
    "Stock list = stocks listed today (survivorship: delisted / collapsed stocks are missing; research-01 L16 measured this bias "
    "as large for fall rules).",
    "All figures pre-tax. Seasons are 3-9 months, so core gains are short-term (STCG 20%); same-day sleeve exits are speculative "
    "income; FIFO means sleeve sales are taxed against the oldest (core) lot.",
    "Open seasons (exit month not finished at the data end) are excluded from the season distributions and kept in the portfolio "
    "(marked to the last close).",
]


def main():
    t0 = time.monotonic()
    paths, rel = caches()
    if paths is None:
        print("No private-repo access: nothing to do."); return 0
    calendar, unadj_from = calendar_and_unadj(paths)
    print(f"Calendar: {len(calendar)} sessions")
    stocks, failed = load_all(paths, calendar, unadj_from)
    print(f"Stocks loaded: {len(stocks)} ({failed} failed) in {time.monotonic() - t0:.0f}s", flush=True)
    if not stocks:
        raise RuntimeError("no stock data")
    bench = cy.build_benchmark({s: {"months": st["months"]} for s, st in stocks.items()})
    cal = calendar[calendar >= Y_START]
    seasons, fits, skipped = build_seasons(stocks, cal[-1], bench)
    print("Seasons: " + ", ".join(f"{v.split()[0]} {len(x)}" for v, x in seasons.items()), flush=True)
    ev = evaluate(stocks, seasons, cal)
    pool, pool_sess = pool_no_filter(stocks)
    H = {"generated_at": dt.datetime.now(isd.IST).strftime("%Y-%m-%d %H:%M IST"), "n_stocks": len(stocks), "stocks_failed": failed,
         "years": YEARS, "fit_variants": {v: x[0] for v, x in FIT_VARIANTS.items()}, "core_entries": CORE_ENTRIES,
         "main_sleeve": MAIN_SLEEVE, "sleeves": SLEEVES, "capital_per_leg_rs": CAP, "fd_rate_pct": FD_RATE * 100,
         "costs_pct": {k: round(x * 100, 4) for k, x in isd.COST.items()}, "slippage_pct_side": isd.SLIP * 100,
         "limit_through_pct": isd.THROUGH * 100, "min_bars_for_fit": MIN_BARS, "min_years": cy.MIN_YEARS,
         "skipped": skipped, "units": "All *_pct and dist values are % (12.5 = 12.5%); share_* are fractions; *_rs are rupees.",
         "dist_keys": "n, mean, median, p10, p90, worst, best, share_gt_100 (fraction of seasons > 100%), share_pos",
         "assumptions": ASSUMPTIONS, "pool_no_filter": pool, "pool_sessions": pool_sess,
         "fits_per_year": {y: {g: sum(1 for s in fits if (fits[s][y] or {}).get("grade") == g) for g in ("STRONG", "MODERATE", "WEAK", "NONE")}
                           | {"no_fit": sum(1 for s in fits if not fits[s][y])} for y in YEARS},
         "variants": {}}
    for v in FIT_VARIANTS:
        H["variants"][v] = aggregate(v, ev[v], cal)
    res = dict(H, seasons={v: ev[v]["recs"] for v in FIT_VARIANTS}, sleeve_cols=SLEEVE_COLS,
               core_cols=["gross_pct", "net_pct", "net_liq_pct"], bh12_cols=["net_pct", "until", "complete"],
               fits={s: {y: f for y, f in d.items()} for s, d in fits.items()},
               stocks={s: {"from": str(st["days"][0]), "to": str(st["days"][-1]), "days": int(len(st["days"])),
                           "ca_events": st["ca_events"]} for s, st in stocks.items()})
    md = headline_lines(H)
    out_local = os.environ.get("SEASON_OUT")
    def put(name, data, msg):
        if out_local:
            os.makedirs(out_local, exist_ok=True)
            with open(os.path.join(out_local, name), "wb") as f:
                f.write(data)
        if rel is not None:
            rel.priv.put_bytes(f"{OUT_DIR}/{name}", data, msg)
    rj, hj = isd.to_json(res), isd.to_json(H)
    put("results.json", rj, "season study: results")
    put("headline.json", hj, "season study: headline")
    put("summary.md", md.encode(), "season study: summary")
    print(f"results.json {len(rj) / 1e6:.1f} MB, headline.json {len(hj) / 1e3:.0f} KB; done in {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        cause = f" (caused by {type(e.__cause__).__name__})" if e.__cause__ is not None else ""
        print(f"::error::{type(e).__name__}{cause}; message withheld from the public log")
        sys.exit(1)
