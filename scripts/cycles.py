"""
cycles.py — find stocks with a repeating yearly price cycle (e.g. "bottoms in
March, rallies into September, slides into the next March") and write the
data behind the dashboard's Cycles tab.

OUTPUT
  data/cycles/summary.json    one row per qualifying stock (market cap filter)
  data/cycles/<SYMBOL>.json   per-stock detail: monthly returns by year,
                              month-of-year stats, cycle history, window table

HOW A "CYCLE" IS FOUND
  1. Daily bars are cleaned: phantom holiday bars (identical OHLC to the
     previous bar) are dropped, and splits/bonuses are back-adjusted by
     detecting overnight gaps that match a standard ratio (1:1 bonus = 0.5,
     1:2 split = 0.5, 1:5 = 0.2 ...). Unexplained big gaps are reported as
     warnings rather than silently "fixed". A ratio alone cannot tell a 1:4
     bonus (0.8) from a real -20% lower-circuit day, so a gap only counts as
     a corporate action when the market could not have produced it: the
     open is below the 20% band of the previous close (F&O opens are capped
     at 10%), or, for 0.8 alone, the stock opened at the ex-price and then
     traded below the old band on a normal day (see adjust_corporate_actions).
  2. Month-end closes give a year x month table of returns.
  3. Every seasonal window "buy at the end of month E, sell at the end of
     month X" (hold 3-9 months, may cross the year end) is tested across all
     years. A window is scored on how often it worked (hit rate), its median
     return, and its EDGE: median return minus the stock's median return over
     ANY window of the same length. Edge is what separates a real seasonal
     cycle from a stock that simply went up every year.
  4. The off-season (end of X -> next end of E) is checked too: a genuine
     cycle has a down leg, not just an up leg.
  5. For each season the actual trough/peak around the windows are recorded,
     so the dashboard can show "2024: low 19 Mar at 972 -> high 10 Oct at
     1,826 (+88%), then fell 37% to the next low".

THE SEASON IS THE UNIT
  A season is one trough/entry month -> peak/exit month span, e.g. Nov 2024 -
  May 2025 for a stock that bottoms in November and tops in May. It is counted
  once, wherever January (calendar year) or April (fiscal year) falls. Window
  returns, hit rates, grades ("n" = seasons), the walk-forward test (latest
  complete season held back), the cycle history and the chart timing all
  count seasons. Rows keep their "year" field (the year the season's entry
  month, or for chart-timing rows its trough stretch, falls in) and add a
  "season" label such as "Nov 2024 - May 2025".

CAVEATS (also surfaced in the UI)
  The OHLC history starts Sep 2020, so each stock has only ~5-6 seasons. With
  that few, some windows will look perfect by chance — the grade thresholds
  below require both consistency AND edge AND a down leg, but treat the
  output as a shortlist to research, not a signal to trade blindly.

OUT-OF-SAMPLE CHECK (display only, never changes a grade, window or level)
  "hit" and "median" are measured on the same seasons the window was chosen from, so they
  flatter it. out_of_sample() redoes the choice on prices up to one and two years back, then
  reads off the next season of the window chosen then (see OOS_YEARS_BACK).

MARKET CAP
  Read from data/market_caps.json (fetch_market_caps.py), then
  data/symbols_meta.json market_cap_cr, then data/market_cap_cr.csv.
  If none of those has any data, falls back to a liquidity proxy (top N by
  average daily traded value) and marks summary.mcap_source = "proxy".
"""
import os, sys, json, csv, glob, math, datetime, statistics as st

RAW_DIR = os.environ.get("CYCLES_RAW_DIR", "data/backtest/raw_ohlc")
# Older history (pre-Sep-2020) collected separately by ohlc_extend_history.yml.
# Merged in by date when present; harmless when the folder doesn't exist.
HIST_DIR = os.environ.get("CYCLES_HIST_DIR", "data/backtest/raw_ohlc_hist")
OUT_DIR = os.environ.get("CYCLES_OUT_DIR", "data/cycles")
MIN_MCAP_CR = float(os.environ.get("CYCLES_MIN_MCAP_CR", "10000"))
PROXY_TOP_N = int(os.environ.get("CYCLES_PROXY_TOP_N", "450"))
MIN_YEARS = int(os.environ.get("CYCLES_MIN_YEARS", "4"))
HOLD_MIN, HOLD_MAX = 3, 9
WINDOW_RULE = os.environ.get("CYCLES_WINDOW_RULE", "A")   # A live (timing swap); B, C for comparison: see select_best

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Overnight price ratios produced by common corporate actions.
#   bonus a:b  -> b/(a+b)   (1:1 0.5, 2:1 0.333, 1:2 0.667, 3:1 0.25, 4:1 0.2)
#   split 1:k  -> 1/k       (2, 2.5, 4, 5, 10)
CA_FACTORS = [1/2, 1/3, 2/3, 1/4, 1/5, 2/5, 1/10, 1/6, 1/8, 3/4, 4/5]
CA_TOL = 0.035          # |observed/expected - 1| must be within 3.5% ...
CA_TOL_DEEP = 0.08      # ... or 8% for ratios <= 0.5: NSE circuit limits make a
                        # genuine one-day fall of 50%+ effectively impossible, so a
                        # gap that deep near 1/2, 1/3, 1/4 ... is a bonus/split even
                        # if the stock also moved a few % that day (AARTIDRUGS 3:1, 2020)
CA_MAX_RATIO = 0.82     # only gaps deeper than -18% are considered
MAX_ADJ_GAP_DAYS = 7    # bars further apart than this are a DATA HOLE (e.g. weeks in
                        # the trade-to-trade segment), not consecutive sessions — a price
                        # change across a hole must never be mistaken for a split
# A gap is only a corporate action if the market could not have made it. NSE's widest
# price band is 20% of the previous official close (= the bhavcopy close) and F&O stocks
# cannot open more than 10% away, so an OPEN below the 20% floor is an ex-date. A real
# crash (IIFL / PAYTM 2024, 4 Jun 2024, 7 Apr 2025) opens inside the band, often exactly
# on the floor (0.8 = the 1:4 bonus ratio) or closes there after a normal open.
BAND_FLOOR = 0.80
BAND_SLACK = 0.0005     # circuit price is rounded to one tick (0.01-5 rupees, ~0.05% at most)
PERSIST = (0.79, 1.21)  # close / factor: within one 20% band of the new base (bad open prints)
BONUS_IN_BAND = 4 / 5   # the one factor whose genuine ex-open lies inside the band ...
BONUS_OPEN_TOL = 0.015  # ... it counts only if the open is within 1.5% of it, the stock
BONUS_DIP = 0.90        # then trades below the old floor (but not >10% under the new base),
CRASH_NEXT = 0.90       # the sessions either side don't fall 10%+ (circuit runs), and
FNO_OPEN_CAP = 0.88     # F&O pre-open opens <= 10% down; margin: ZEEL 2026-08-03 opened 0.8992, PAYTM 2023-12-07 0.8964 x the data close
MARKET_DROP = -0.025    # it is not a market-wide day (Nifty 50 close <= -2.5% or breadth)
NIFTY_FILE = os.environ.get("CYCLES_NIFTY_FILE", "data/backtest/raw_indices/Nifty_50.json")
BREADTH_MIN = 10        # >= this many stocks (and 3% of the universe) down 12%+ the same day
MARKET_DAYS = None      # filled lazily from NIFTY_FILE; main() adds breadth days
# Genuine corporate actions the price rules cannot see or size (ratio not in CA_FACTORS, gap
# inside the band, or > CA_MAX_RATIO), each checked against exchange filings / news (review r1,
# F1). symbol -> ((first ex-date session, factor), ...); bonus a:b = b/(a+b). Applied with the
# symbol only (cycles.py); replaces detection on that bar, so never adjusted twice.
KNOWN_CA = {
    "ASTRAL": (("2021-03-18", 3 / 4),),       # 1:3 bonus
    "AXITA": (("2024-09-20", 3 / 4),),        # 1:3 bonus
    "BOSCHLTD": (("2026-12-23", 1 / 20),),    # 1:5 split + 3:1 bonus
    "BRIGADE": (("2026-06-17", 3 / 4),),      # 1:3 bonus
    "CUPID": (("2024-04-04", 1 / 20),),       # 1:10 split + 1:1 bonus (no bar on the ex-date; opened 0.052 next day)
    "ECLERX": (("2022-09-21", 2 / 3),),       # 1:2 bonus
    "GPTINFRA": (("2022-11-11", 1 / 2),),     # 1:1 bonus (opened 0.572 x the prior close)
    "HATSUN": (("2020-12-09", 3 / 4),),       # 1:3 bonus
    "KANSAINER": (("2023-07-04", 2 / 3),),    # 1:2 bonus
    "KARURVYSYA": (("2025-08-26", 5 / 6),),   # 1:5 bonus
    "KPIGREEN": (("2024-02-15", 2 / 3),),     # 1:2 bonus (ex-day at the 5% upper circuit, 0.700)
    "MANINFRA": (("2021-11-17", 2 / 3),),     # 1:2 bonus
    "MBAPL": (("2022-10-18", 1 / 2),),        # 1:1 bonus (no bar 18-Oct; 19-Oct at 0.551 after two 5% upper circuits)
    "MHRIL": (("2021-09-08", 2 / 3),),        # 1:2 bonus (opened 0.709 x the prior close)
    "MSUMI": (("2022-11-16", 5 / 7),),        # 2:5 bonus
    "NAZARA": (("2022-06-24", 1 / 2),),       # 1:1 bonus (opened 0.553, closed 0.595 x the prior close)
    "PILANIINVS": (("2020-12-31", 5 / 7),),   # 2:5 bonus
    "PRECWIRE": (("2022-12-22", 2 / 3),),     # 1:2 bonus (record date = ex-date; opened 0.722)
    "SAKSOFT": (("2024-09-19", 4 / 5),),      # 1:4 bonus
    "SBC": (("2022-02-22", 1 / 20),           # 1:10 split + 1:1 bonus (circuit-locked at 0.053)
            ("2024-01-19", 2 / 3)),           # 1:2 bonus
    "SBCL": (("2022-10-12", 2 / 3),),         # 1:2 bonus
    "SONATSOFTW": (("2022-09-08", 3 / 4),),   # 1:3 bonus
}


# ── data loading / cleaning ─────────────────────────────────────────────────
def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def clean_bars(raw):
    """Drop malformed and phantom (repeated) bars; return list of dicts."""
    out = []
    for b in raw or []:
        try:
            o, h, l, c = (float(b[k]) for k in ("open", "high", "low", "close"))
        except (KeyError, TypeError, ValueError):
            continue
        if min(o, h, l, c) <= 0:
            continue
        bar = {"date": b["date"], "o": o, "h": h, "l": l, "c": c}
        if out and all(bar[k] == out[-1][k] for k in ("o", "h", "l", "c")):
            continue  # phantom holiday bar = copy of the previous session
        if out and bar["date"] <= out[-1]["date"]:
            continue
        out.append(bar)
    return out


def match_factor(ratio):
    best = None
    for f in CA_FACTORS:
        tol = CA_TOL_DEEP if f <= 0.5 else CA_TOL
        err = abs(ratio / f - 1)
        if err <= tol and (best is None or err < best[1]):
            best = (f, err)
    return best[0] if best else None


def day_gap(d1, d2):
    return (datetime.date.fromisoformat(d2) - datetime.date.fromisoformat(d1)).days


def market_days():
    """Dates the whole market fell hard: Nifty 50 close-to-close <= MARKET_DROP
    (4 Jun 2024 -5.9%, 7 Apr 2025 -3.2%), plus any breadth days main() adds."""
    global MARKET_DAYS
    if MARKET_DAYS is None:
        MARKET_DAYS = set()
        try:
            idx = sorted((b for b in (load_json(NIFTY_FILE, []) or []) if b.get("date") and b.get("close")),
                         key=lambda b: b["date"])
            for a, b in zip(idx, idx[1:]):
                if float(b["close"]) / float(a["close"]) - 1 <= MARKET_DROP:
                    MARKET_DAYS.add(b["date"])
        except Exception as e:                # a bad index file must never break notify.py / ranges.py
            MARKET_DAYS = set()
            print(f"  cycles: {NIFTY_FILE} unusable ({e}) - market-day check off", file=sys.stderr)
        if not os.path.exists(NIFTY_FILE):
            print(f"  cycles: {NIFTY_FILE} missing - market-day check off", file=sys.stderr)
    return MARKET_DAYS


SESSIONS = None
# Weekend sessions: in neither the Nifty file nor raw_ohlc, so the next bar spans two sessions
# (HINDCOPPER, an F&O stock, 'opened' 0.86 on 2026-02-02 after the Sunday budget session).
WEEKEND_SESSIONS = ("2020-11-14", "2023-11-12", "2024-01-20", "2024-03-02", "2024-05-18",
                    "2025-02-01", "2026-02-01", "2026-11-08")


def skipped_session(d1, d2):
    """True if the Nifty calendar has a trading session strictly between d1 and d2."""
    global SESSIONS
    if SESSIONS is None:
        try:
            days = {b["date"] for b in (load_json(NIFTY_FILE, []) or []) if b.get("date")}
        except Exception:
            days = set()                      # no Nifty calendar: only the known special sessions count
        days |= set(WEEKEND_SESSIONS)
        try:
            from market_session import SPECIAL_SESSIONS
            days |= set(SPECIAL_SESSIONS)
        except Exception:
            pass
        SESSIONS = sorted(days)
    import bisect
    return bisect.bisect_right(SESSIONS, d1) < bisect.bisect_left(SESSIONS, d2)


def below_band(px, prev_c):
    """px is under the 20% lower circuit of prev_c: no market move can print it."""
    floor = prev_c * BAND_FLOOR
    return px < floor - max(0.05, floor * BAND_SLACK)


def session_ratio(bars, i):
    """Close-to-close ratio into bars[i]; 1.0 if there is no consecutive session."""
    if i < 1 or i >= len(bars) or day_gap(bars[i - 1]["date"], bars[i]["date"]) > MAX_ADJ_GAP_DAYS:
        return 1.0
    return bars[i]["c"] / bars[i - 1]["c"]


def classify_gap(bars, i, mkt):
    """(factor or None, warning or None) for the overnight gap into bars[i]."""
    a, b = bars[i - 1], bars[i]
    prev_c = a["c"]
    r_open, r_close = b["o"] / prev_c, b["c"] / prev_c
    f = match_factor(r_open) or match_factor(r_close)
    if not f:
        return None, None
    persists = PERSIST[0] <= r_close / f <= PERSIST[1]
    if below_band(b["o"], prev_c):
        if not persists:
            return None, None                             # a bad opening print
        if f > 0.5 and b["date"] in mkt:                  # shallow ratio on a crash day: ambiguous
            return None, (f"{round((r_close - 1) * 100)}% on {b['date']}, a market-wide fall day: "
                          f"not treated as a split/bonus — left unadjusted, check it")
        return f, None
    # Opened inside the band: the market can do this. Only a 1:4 bonus opening at its
    # ex-price is still possible, and only with evidence a fall cannot produce.
    if not persists:
        return None, None                                 # bad print
    blocked = (b["date"] in mkt or min(session_ratio(bars, i - 1), session_ratio(bars, i + 1)) < CRASH_NEXT
               or skipped_session(a["date"], b["date"]))   # market-wide day / circuit run / 2-session gap
    # Traded under the old 20% floor (impossible for a non-F&O stock) after opening more than
    # 10% down (impossible for an F&O stock): an ex-date that opened above its ex-price.
    if below_band(b["l"], prev_c) and b["l"] >= prev_c * f * BONUS_DIP and r_open < FNO_OPEN_CAP:
        if not blocked:
            return f, None
        return None, (f"{round((r_close - 1) * 100)}% on {b['date']} traded below the old 20% band (split/bonus sign) "
                      f"next to a market-wide fall, circuit run or missing session — left unadjusted, check it")
    if blocked or f != BONUS_IN_BAND or abs(r_open / f - 1) > BONUS_OPEN_TOL:
        return None, None                                 # e.g. opened -2%, closed -20%
    return None, (f"Opened at the 20% lower circuit on {b['date']} (closed {round((r_close - 1) * 100)}%): "
                  f"a real fall or a 1:4 bonus — left unadjusted, check it")


def adjust_corporate_actions(bars, symbol=None):
    """Back-adjust prices before split/bonus gaps. Returns (bars, events, warnings).
    With a symbol, its KNOWN_CA actions are applied on the first bar on/after each ex-date
    (if that bar's low and close confirm the new base) and detection is skipped on that bar."""
    n = len(bars)
    factor_at = [1.0] * n
    events, warnings = [], []
    mkt = market_days()
    known = {}
    for d, f in KNOWN_CA.get(symbol, ()) if symbol else ():
        i = next((k for k in range(1, n) if bars[k]["date"] >= d), None)
        if i is None or bars[i - 1]["date"] >= d:
            continue                                      # ex-date outside the data
        pc = bars[i - 1]["c"]                             # the new base must show: traded near it, closed within a band
        if 0.85 <= bars[i]["l"] / pc / f <= 1.12 and PERSIST[0] <= bars[i]["c"] / pc / f <= PERSIST[1]:
            known[i] = f
        else:                                             # prices already adjusted, or a wrong entry
            warnings.append(f"Listed corporate action {d} (x{round(f, 4)}) not seen in the prices — not applied")
    for i in range(1, n):
        if i in known:
            factor_at[i] = known[i]
            events.append({"date": bars[i]["date"], "factor": round(known[i], 4)})
            continue
        prev_c = bars[i - 1]["c"]
        r_open = bars[i]["o"] / prev_c
        r_close = bars[i]["c"] / prev_c
        gap = day_gap(bars[i - 1]["date"], bars[i]["date"])
        if gap > MAX_ADJ_GAP_DAYS:
            if gap > 20:
                warnings.append(f"No price data from {bars[i - 1]['date']} to {bars[i]['date']} "
                                f"({gap} days, likely trade-to-trade/suspended) — windows spanning it are less reliable")
            continue
        if r_open > CA_MAX_RATIO and r_close > CA_MAX_RATIO:
            continue
        f, why = classify_gap(bars, i, mkt)
        if why:
            warnings.append(why)
        elif f:
            factor_at[i] = f
            events.append({"date": bars[i]["date"], "factor": round(f, 4)})
        elif r_close < 0.7:
            warnings.append(f"Unexplained {round((r_close - 1) * 100)}% gap on "
                            f"{bars[i]['date']} (demerger or crash?) — cycles "
                            f"spanning this date may be distorted")
    # cumulative factor applied to all bars BEFORE each event
    mult = 1.0
    adj = [None] * n
    for i in range(n - 1, -1, -1):
        b = bars[i]
        adj[i] = {"date": b["date"], "o": b["o"] * mult, "h": b["h"] * mult,
                  "l": b["l"] * mult, "c": b["c"] * mult}
        mult *= factor_at[i]
    return adj, events, warnings


# ── monthly structure ───────────────────────────────────────────────────────
def month_key(d):
    return d[:7]


def next_month(ym, k=1):
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def build_months(bars):
    """Return ordered dict ym -> {close, high, low, high_date, low_date, last_date}."""
    months = {}
    for b in bars:
        ym = month_key(b["date"])
        m = months.get(ym)
        if m is None:
            m = months[ym] = {"close": b["c"], "high": b["h"], "low": b["l"],
                              "high_date": b["date"], "low_date": b["date"],
                              "first_date": b["date"], "last_date": b["date"]}
        m["close"] = b["c"]
        m["last_date"] = b["date"]
        if b["h"] > m["high"]:
            m["high"], m["high_date"] = b["h"], b["date"]
        if b["l"] < m["low"]:
            m["low"], m["low_date"] = b["l"], b["date"]
    return months


def month_complete(ym, last_date):
    """A month counts as complete once the data has moved past it."""
    return month_key(last_date) > ym


def window_return(months, end_entry_ym, length):
    """Close at end of entry month -> close at end of entry+length."""
    a = months.get(end_entry_ym)
    b = months.get(next_month(end_entry_ym, length))
    if not a or not b:
        return None
    return b["close"] / a["close"] - 1


def season_label(start_ym, end_ym):
    """'Nov 2024 – May 2025': one season, from its entry/trough month to its exit/peak month."""
    return (f"{MONTHS[int(start_ym[5:7]) - 1]} {start_ym[:4]} – "
            f"{MONTHS[int(end_ym[5:7]) - 1]} {end_ym[:4]}")


# ── window search ───────────────────────────────────────────────────────────
def pct(x):
    return None if x is None else round(x * 100, 1)


def bench_window(bench, end_entry_ym, length):
    """Compounded equal-weight universe return over the same window."""
    if not bench:
        return None
    acc = 1.0
    for k in range(1, length + 1):
        r = bench.get(next_month(end_entry_ym, k))
        if r is None:
            return None
        acc *= 1 + r
    return acc - 1


def analyse_windows(months, complete, bench=None):
    """Test every (entry month, hold length). Return best window + table."""
    yms = [ym for ym in months if ym in complete]
    if not yms:
        return None, []
    # baseline: median return of ANY window of each length (drift)
    base = {}
    for L in range(HOLD_MIN, HOLD_MAX + 1):
        rs = [window_return(months, ym, L) for ym in yms
              if next_month(ym, L) in complete]
        rs = [r for r in rs if r is not None]
        base[L] = st.median(rs) if len(rs) >= 12 else None

    table = []
    for E in range(1, 13):
        for L in range(HOLD_MIN, HOLD_MAX + 1):
            per_year = []
            for ym in yms:
                if int(ym[5:7]) != E:
                    continue
                if next_month(ym, L) not in complete:
                    continue
                r = window_return(months, ym, L)
                if r is not None:
                    per_year.append((int(ym[:4]), r, bench_window(bench, ym, L)))
            n = len(per_year)
            if n < MIN_YEARS or base.get(L) is None:
                continue
            rets = [r for _, r, _ in per_year]
            exc = [r - b for _, r, b in per_year if b is not None]
            hit = sum(r > 0 for r in rets) / n
            beat = sum(x > 0 for x in exc) / len(exc) if exc else None
            exc_med = st.median(exc) if exc else None
            med = st.median(rets)
            edge = med - base[L]
            # off-season: end of exit month -> end of next entry month
            off = []
            for y, _, _ in per_year:
                ex = next_month(f"{y:04d}-{E:02d}", L)
                if next_month(ex, 12 - L) in complete:
                    r = window_return(months, ex, 12 - L)
                    if r is not None:
                        off.append(r)
            off_med = st.median(off) if len(off) >= 3 else None
            off_down = (sum(r < 0 for r in off) / len(off)) if len(off) >= 3 else None
            # rank on what the stock did BEYOND the market and its own drift
            core = min(edge, exc_med) if exc_med is not None else edge
            consistency = min(hit, beat) if beat is not None else hit
            score = core * max(0.0, (consistency - 0.5) * 2)
            if off_med is not None and off_med < 0:
                score *= 1.25          # reward a genuine down leg
            table.append({
                "entry": E, "exit": (E + L - 1) % 12 + 1, "hold": L, "n": n,
                "hit": round(hit, 3), "median": pct(med), "mean": pct(st.mean(rets)),
                "worst": pct(min(rets)), "best": pct(max(rets)),
                "edge": pct(edge), "baseline": pct(base[L]),
                "off_median": pct(off_med), "off_down_rate": None if off_down is None else round(off_down, 3),
                "beat_rate": None if beat is None else round(beat, 3),
                "excess_median": pct(exc_med),
                "score": round(score * 100, 2),
                # one row per season, keyed by the year it starts (its entry month)
                "by_year": [{"year": y, "ret": pct(r), "market": pct(b),
                             "season": season_label(f"{y:04d}-{E:02d}", next_month(f"{y:04d}-{E:02d}", L))}
                            for y, r, b in per_year],
            })
    if not table:
        return None, []
    table.sort(key=lambda w: w["score"], reverse=True)
    return table[0], table


def circ(a, b):
    return min((a - b) % 12, (b - a) % 12)


def select_best(table, timing, rule=None):
    """Pick the buy/exit window from the table (sorted by score). Grade is
    never changed: every rule picks among windows of the top window's grade.
      A (default, live): the top-scoring window can sit a month or two off
        the turning points you'd see on a chart (because part of the move is
        market-wide). If a window scores within 25% of the best, earns the
        same grade, AND lines up better with the usual low/high months,
        prefer it — it's the one you can actually act on.
      B: no timing. Among windows of the same grade, scoring >= 75% of the
        top and losing at most one more season, the least-bad worst season.
      C: no timing: the top-scoring window.
    rule defaults to CYCLES_WINDOW_RULE (A); B and C are for comparison
    (e.g. walk-forward in the season study), not the live tab."""
    rule = (rule or WINDOW_RULE).upper()
    best = table[0]
    top_grade = grade(best)
    if rule == "B":
        near = [w for w in table if grade(w) == top_grade and w["score"] > 0 and w["score"] >= 0.75 * best["score"]
                and w["hit"] >= best["hit"] - 1 / best["n"] - 1e-9]
        if near:
            best = max(near, key=lambda w: (w["worst"], w["score"]))
    elif rule != "C" and timing and timing["low"]["within_1m"] >= 3 and timing["high"]["within_1m"] >= 3:
        lo, hi = timing["low"]["month"], timing["high"]["month"]
        close_enough = [w for w in table if w["score"] >= 0.75 * best["score"] and w["score"] > 0
                        and grade(w) == top_grade]
        close_enough.sort(key=lambda w: (circ(w["entry"], lo) + circ(w["exit"], hi), -w["score"]))
        if close_enough:
            best = close_enough[0]
    best["walk_forward"] = walk_forward(table)
    alts = [w for w in table if w is not best][:5]
    return best, alts


def walk_forward(table):
    """Honesty check: for every window, hold back its most recent complete
    season, pick the best window using only the earlier seasons, then report
    how that window did in the held-back season. With only ~6 seasons of
    history this is the closest thing to an out-of-sample test. test_year is
    the year the held-back season starts; test_season labels it in full."""
    best, best_score = None, None
    for w in table:
        yrs = sorted(w["by_year"], key=lambda r: r["year"])
        if len(yrs) < MIN_YEARS:
            continue
        prior, test = yrs[:-1], yrs[-1]
        rets = [r["ret"] for r in prior]
        exc = [r["ret"] - r["market"] for r in prior if r.get("market") is not None]
        hit = sum(x > 0 for x in rets) / len(rets)
        beat = sum(x > 0 for x in exc) / len(exc) if exc else hit
        core = st.median(exc) if exc else st.median(rets)
        sc = core * max(0.0, (min(hit, beat) - 0.5) * 2)
        if best_score is None or sc > best_score:
            best, best_score = (w, test, prior[-1]), sc
    if not best:
        return None
    w, test, last_fit = best
    return {"fit_years": f"to {last_fit.get('season') or last_fit['year']}", "test_year": test["year"],
            "test_season": test.get("season"),
            "entry": w["entry"], "exit": w["exit"], "hold": w["hold"],
            "ret": test["ret"], "market": test.get("market"),
            "worked": test["ret"] > 0 and (test.get("market") is None or test["ret"] > test["market"])}


def grade(w):
    if not w:
        return "NONE"
    n, hit, med, edge = w["n"], w["hit"], w["median"], w["edge"]
    off = w["off_median"]
    beat = w.get("beat_rate") if w.get("beat_rate") is not None else hit
    exc = w.get("excess_median") if w.get("excess_median") is not None else edge
    if (n >= 5 and hit >= 0.83 and beat >= 0.8 and med >= 12 and edge >= 8
            and exc >= 8 and off is not None and off <= 0):
        return "STRONG"
    if hit >= 0.75 and beat >= 0.67 and med >= 8 and edge >= 4 and exc >= 4:
        return "MODERATE"
    if hit >= 0.6 and edge > 0 and exc > 0:
        return "WEAK"
    return "NONE"


# ── per-season cycle history (actual troughs / peaks) ───────────────────────
def max_drawdown(months, start_date, end_date):
    """Deepest fall (%, <= 0) inside a season: from a running high to a later
    low, between its low (start_date) and its peak (end_date). Built from each
    month's high and low in date order (a low and a high on the same day count
    low first), so a swing inside one month can be missed. Display only: it
    does not split the season or change any grade."""
    run, worst, ym = None, 0.0, start_date[:7]
    while ym <= end_date[:7]:
        r = months.get(ym)
        if r:
            for d, k, v in sorted([(r["low_date"], 0, r["low"]), (r["high_date"], 1, r["high"])]):
                if start_date <= d <= end_date:
                    if k:
                        run = v if run is None else max(run, v)
                    elif run is not None:
                        worst = min(worst, v / run - 1)
        ym = next_month(ym)
    return pct(worst)


def extreme_over(months, yms, kind, after_date=None, before_date=None):
    """Lowest low / highest high over the given months (in order, so ties
    keep the earliest), ignoring extremes dated before after_date (and highs
    dated on/after before_date)."""
    best = None
    for ym in yms:
        rec = months.get(ym)
        if not rec:
            continue
        if kind == "low":
            if after_date and rec["low_date"] < after_date:
                continue
            if best is None or rec["low"] < best[0]:
                best = (rec["low"], rec["low_date"])
        else:
            if after_date and rec["high_date"] < after_date:
                continue
            if before_date and rec["high_date"] >= before_date:
                continue
            if best is None or rec["high"] > best[0]:
                best = (rec["high"], rec["high_date"])
    return best


def cycle_history(months, w, last_date, low_month=None, high_month=None):
    """One row per season of the window w (entry month E of each year): the
    trough around the usual low month nearest that entry (the entry month
    itself if that low falls at/after the season's exit), the peak after it
    (at most 11 months after the trough and before the next season's
    trough, as in the chart timing), the rally between them, then the
    decline into the next season's trough. Uses the chart timing (what you see on a chart) when it is available,
    otherwise the best window's entry/exit months. "year" is the year the
    season's entry month falls in, the same key as the window's by_year rows,
    so a Nov -> May season is one row whichever side of January the low is."""
    if not w:
        return []
    E, L = w["entry"], w["hold"]
    lo_c = low_month or E
    hi_c = high_month or w["exit"]
    span_len = (hi_c - lo_c) % 12 or 12
    off = (lo_c - E) % 12              # the usual low month nearest the entry month
    if off > 6:
        off -= 12
    if off >= L:                       # ... unless it falls at/after the exit month: that
        off = 0                        # low is the next season's, so use the entry month
    years = sorted({int(ym[:4]) for ym in months})
    rows = []
    for y in range(years[0] - 1, years[-1] + 1):
        entry_ym = f"{y:04d}-{E:02d}"
        exit_ym = next_month(entry_ym, L)
        centre = next_month(entry_ym, off)
        trough_band = [next_month(centre, k) for k in (-1, 0, 1)]
        tr = extreme_over(months, trough_band, "low")
        if not tr:
            continue
        last_pk = next_month(month_key(tr[1]), 11)
        peak_months = [ym for ym in (next_month(trough_band[0], k) for k in range(span_len + 3)) if ym <= last_pk]
        nxt_tr = extreme_over(months, [next_month(ym, 12) for ym in trough_band], "low")
        pk = extreme_over(months, peak_months, "high", after_date=tr[1],
                          before_date=nxt_tr[1] if nxt_tr else None)
        row = {"year": y, "season": season_label(entry_ym, exit_ym),
               "trough_date": tr[1], "trough": round(tr[0], 2)}
        if pk and pk[1] > tr[1]:
            row.update({"peak_date": pk[1], "peak": round(pk[0], 2),
                        "rally": pct(pk[0] / tr[0] - 1),
                        "max_drawdown_pct": max_drawdown(months, tr[1], pk[1])})
            ntr = extreme_over(months, [next_month(ym, 12) for ym in trough_band], "low", after_date=pk[1])
            if ntr:
                row.update({"next_trough_date": ntr[1], "next_trough": round(ntr[0], 2),
                            "decline": pct(ntr[0] / pk[0] - 1)})
        wr = window_return(months, entry_ym, L)
        if wr is not None and month_complete(exit_ym, last_date):
            row["window_return"] = pct(wr)
        rows.append(row)
    return rows


def month_consistency(month_list):
    """(usual month, how many are within +/-1 month of it), circular."""
    best = None
    for c in range(1, 13):
        near = sum(1 for m in month_list if min((m - c) % 12, (c - m) % 12) <= 1)
        if best is None or near > best[1]:
            best = (c, near)
    return best


def season_troughs(months, complete, split):
    """One trough per 12-month stretch starting in month `split`: the lowest
    low (earliest on ties). Only fully complete stretches count."""
    years = sorted({int(ym[:4]) for ym in complete})
    out = []
    for y in range(years[0] - 1, years[-1] + 1):
        frame = [next_month(f"{y:04d}-{split:02d}", k) for k in range(12)]
        if not all(ym in complete and ym in months for ym in frame):
            continue
        out.append((min(frame, key=lambda ym: months[ym]["low"]), frame))
    return out


def split_seasons(troughs):
    """How many seasons the stretch boundary cut in two: back-to-back
    stretches whose troughs sit in the two months either side of it (one
    trough region counted as two seasons)."""
    return sum(1 for (a, fa), (b, fb) in zip(troughs, troughs[1:])
               if fb[0] == next_month(fa[0], 12) and a == fa[-1] and b == fb[0])


def peak_end(months, tm):
    """Last month a season's peak may sit in when the next season's trough is
    in month tm: tm itself if its high came before its low, else the month
    before."""
    rec = months[tm]
    return tm if rec["high_date"] < rec["low_date"] else next_month(tm, -1)


def season_low(months, band, have):
    """The next season's trough month, or None: the lowest low in `band` (the
    usual low month +-1, next season), or one month past the band's edge if
    the lows keep falling there. It counts only if it is a real trough, lower
    than the months either side: in an uptrend the band's first month is
    merely its lowest, not a low."""
    known = [ym for ym in band if have(ym)]
    if not known:
        return None
    low = lambda ym: months[ym]["low"]
    tm = min(known, key=low)
    for edge, out in ((band[0], next_month(band[0], -1)), (band[-1], next_month(band[-1]))):
        if tm == edge and have(out) and low(out) < low(tm):
            tm = out
            break
    return tm if all(low(tm) < low(n) for n in (next_month(tm, -1), next_month(tm)) if have(n)) else None


def peak_trough_timing(months, complete):
    """Season view of what the user sees on a chart: the month of each
    season's low and of the highest high AFTER that low. The peak is searched
    forward from the trough, up to 12 months (trough month + 11) and never
    into the next season's trough, so a trough in Nov and a peak in May are
    one season even though January falls between them. The next season's
    trough is the earlier of (a) the next stretch's lowest low (the next
    row's low) and (b) the next season's low near the usual low month (see
    season_low); the peak must come before it (see peak_end). (b) stops a
    rally from being read across a seasonal fall (SCHAEFFLER: Apr 2025 low,
    Oct 2025 high, Jan 2026 low 20% down; the Mar 2026 high is the NEXT
    season's). One trough is taken per 12-month stretch. The stretches start in January (the same troughs
    as the old calendar view) unless that cuts a season in two (troughs of
    back-to-back stretches in Dec and Jan: one low counted twice); then they
    are centred on the usual trough month (-6 .. +5 months) if that cuts
    fewer. "year" is the stretch's year (January start) or the year of its
    centre month, so it is unique per season; "season" gives the actual
    low -> high months. A season counts once its peak can no longer change
    (its months, and the next lows that bound it, are complete).
    `complete` is the set of complete "YYYY-MM" months; a list of complete
    calendar years (the old signature, still used by season_study.py) is
    accepted and expanded to their months."""
    if complete and all(isinstance(x, int) for x in complete):
        complete = {f"{y:04d}-{m:02d}" for y in complete for m in range(1, 13)}
    tr = season_troughs(months, complete, 1)
    if not tr:
        return [], None
    split = 1
    cut = split_seasons(tr)
    if cut:
        c = month_consistency([int(lo[5:7]) for lo, _ in tr])[0]
        alt_split = (c - 7) % 12 + 1                    # stretch = c-6 .. c+5
        alt = season_troughs(months, complete, alt_split)
        if alt and split_seasons(alt) < cut:
            tr, split = alt, alt_split
    usual = month_consistency([int(lo[5:7]) for lo, _ in tr])[0]
    have = lambda ym: ym in complete and ym in months
    lowest = lambda yms: min(yms, key=lambda ym: months[ym]["low"])     # earliest on ties

    def peak_month(lo_ym, end):
        """Highest-high month from the trough to `end`; None while any month is not complete."""
        cands, ym = [], lo_ym
        while ym <= end:
            if ym not in complete:
                return None                                # season still running
            if ym in months:
                cands.append(ym)
            ym = next_month(ym)
        return max(cands, key=lambda c: months[c]["high"])

    rows = []
    for lo_ym, frame in tr:
        end = next_month(lo_ym, 11)
        early = None          # earliest the bound could still turn out to be, while data runs
        # (a) never into the next stretch's trough (the next row's low). A low
        # within 2 months of this trough is the same low (Nov, then Jan), not
        # the next season's. While that stretch runs its low so far can only
        # move later, so it gives the earliest the bound can still be
        nxt = [ym for ym in (next_month(frame[0], 12 + k) for k in range(12)) if ym > next_month(lo_ym, 2)]
        if all(have(ym) for ym in nxt):
            end = min(end, peak_end(months, lowest(nxt)))
        else:
            seen = [ym for ym in nxt if have(ym)]
            early = peak_end(months, lowest(seen)) if seen else next_month(nxt[0], -1)
        # (b) never into the next season's low (see season_low)
        d = (int(lo_ym[5:7]) - usual) % 12
        d = d - 12 if d > 6 else d                         # this trough vs its usual month: -5 .. +6
        centre = next_month(lo_ym, 12 - d)
        band = [next_month(centre, k) for k in (-1, 0, 1)]
        if next_month(band[-1], 2) in complete:            # the band and the months around it are known
            tm = season_low(months, band, have)
            if tm:
                end = min(end, peak_end(months, tm))
        else:
            e = next_month(band[0], -2)                    # the earliest its trough could turn out to be
            early = e if early is None else min(early, e)
        # count the season only when its peak can no longer change
        hi_ym = peak_month(lo_ym, end)
        if hi_ym is not None and early is not None and early < end and peak_month(lo_ym, early) != hi_ym:
            hi_ym = None
        if hi_ym is None:
            continue                                       # season still running
        lo, hi = months[lo_ym], months[hi_ym]
        if rows and lo["low_date"] <= rows[-1]["high_date"]:
            continue                                       # low inside the previous season's rise (Nov, then Jan): one season
        year = int(frame[0][:4]) if split == 1 else int(frame[6][:4])
        rows.append({"year": year, "season": season_label(lo_ym, hi_ym),
                     "low_month": int(lo_ym[5:7]), "low_date": lo["low_date"],
                     "low": round(lo["low"], 2), "high_month": int(hi_ym[5:7]),
                     "high_date": hi["high_date"], "high": round(hi["high"], 2),
                     "rise": pct(hi["high"] / lo["low"] - 1),
                     "max_drawdown_pct": max_drawdown(months, lo["low_date"], hi["high_date"])})
    if not rows:
        return rows, None

    def consistency(key):
        c, near = month_consistency([r[key] for r in rows])
        return {"month": c, "within_1m": near, "years": len(rows)}

    return rows, {"low": consistency("low_month"), "high": consistency("high_month"),
                  "split_month": split}


# ── current status ──────────────────────────────────────────────────────────
def current_status(w, months, bars):
    if not w:
        return {"phase": "NONE"}
    last = bars[-1]
    cur_m = int(last["date"][5:7])
    E, X, L = w["entry"], w["exit"], w["hold"]
    to_entry = (E - cur_m) % 12
    since_entry = (cur_m - E) % 12  # months after the entry month
    if to_entry == 0:
        phase, note = "BUY_WINDOW", f"Entry month — typically buy by end-{MONTHS[E-1]}"
    elif to_entry == 1:
        phase, note = "BUY_SOON", f"Buy window opens next month ({MONTHS[E-1]})"
    elif 1 <= since_entry < L:
        phase, note = "IN_SEASON", f"Seasonal up-leg — usually sell by end-{MONTHS[X-1]}"
    elif since_entry == L:
        phase, note = "SELL_WINDOW", f"Exit month — seasonal up-leg usually ends in {MONTHS[X-1]}"
    else:
        phase, note = "OFF_SEASON", f"Seasonal down-leg — buy window in {to_entry} month(s) ({MONTHS[E-1]})"
    # this cycle's return since the entry month close
    entry_ym = None
    y, m = int(last["date"][:4]), cur_m
    for k in range(0, 12):
        ym = next_month(f"{y:04d}-{m:02d}", -k)
        if int(ym[5:7]) == E and ym != month_key(last["date"]):
            entry_ym = ym
            break
    cyc_ret = None
    if entry_ym and months.get(entry_ym) and phase in ("IN_SEASON", "SELL_WINDOW"):
        cyc_ret = pct(last["c"] / months[entry_ym]["close"] - 1)
    # the season this phase belongs to: the running one in/at the end of the
    # up-leg, otherwise the next one (whichever side of January it falls)
    cur_ym = month_key(last["date"])
    season_entry = (entry_ym if phase in ("IN_SEASON", "SELL_WINDOW") and entry_ym
                    else next_month(cur_ym, to_entry))
    return {"phase": phase, "note": note, "months_to_entry": to_entry,
            "cycle_return": cyc_ret,
            "season": season_label(season_entry, next_month(season_entry, L))}


# ── market cap ──────────────────────────────────────────────────────────────
def load_market_caps(meta):
    caps, source = {}, None
    mc = load_json("data/market_caps.json", {}) or {}
    for s, v in (mc.get("caps") or {}).items():
        if isinstance(v, dict) and v.get("mcap_cr"):
            caps[s] = float(v["mcap_cr"])
    if caps:
        source = "market_caps.json"
    for s, v in (meta or {}).items():
        if s not in caps and isinstance(v, dict) and v.get("market_cap_cr"):
            caps[s] = float(v["market_cap_cr"])
            source = source or "symbols_meta.json"
    if os.path.exists("data/market_cap_cr.csv"):
        with open("data/market_cap_cr.csv") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip().upper() != "SYMBOL":
                    try:
                        caps.setdefault(row[0].strip(), float(row[1]))
                        source = source or "market_cap_cr.csv"
                    except ValueError:
                        pass
    return caps, source


# ── main ────────────────────────────────────────────────────────────────────
def load_history(sym, path):
    """Current bars plus any older bars from HIST_DIR, merged by date."""
    raw = load_json(path, []) or []
    hp = os.path.join(HIST_DIR, f"{sym}.json")
    if os.path.exists(hp):
        by_date = {b.get("date"): b for b in (load_json(hp, []) or []) if b.get("date")}
        for b in raw:
            if b.get("date"):
                by_date[b["date"]] = b
        raw = [by_date[d] for d in sorted(by_date)]
    return raw


def prepare_symbol(raw, symbol=None):
    bars = clean_bars(raw)
    if len(bars) < 250 * MIN_YEARS:
        return None
    bars, events, warnings = adjust_corporate_actions(bars, symbol)
    months = build_months(bars)
    return {"bars": bars, "events": events, "warnings": warnings, "months": months}


def build_benchmark(prepared):
    """Equal-weight average monthly return of the whole universe (each
    stock's move capped at +/-50% so one outlier can't swing it)."""
    acc = {}
    for p in prepared.values():
        m = p["months"]
        keys = sorted(m)
        for a, b in zip(keys, keys[1:]):
            if next_month(a) != b:
                continue
            r = max(-0.5, min(0.5, m[b]["close"] / m[a]["close"] - 1))
            acc.setdefault(b, []).append(r)
    return {ym: sum(v) / len(v) for ym, v in acc.items() if len(v) >= 20}


def analyse_symbol(sym, prep, bench):
    bars, events, warnings, months = prep["bars"], prep["events"], prep["warnings"], prep["months"]
    last_date = bars[-1]["date"]
    complete = {ym for ym in months if month_complete(ym, last_date)}
    best, table = analyse_windows(months, complete, bench)
    if not best:
        return None
    timing_rows, timing = peak_trough_timing(months, complete)
    best, alternatives = select_best(table, timing)
    g = grade(best)

    # month-of-year stats
    month_rets = {}
    ordered = sorted(months)
    for a, b in zip(ordered, ordered[1:]):
        if b not in complete or next_month(a) != b:
            continue
        month_rets.setdefault(int(b[5:7]), []).append((int(b[:4]), months[b]["close"] / months[a]["close"] - 1))
    month_stats = []
    for m in range(1, 13):
        rs = [r for _, r in month_rets.get(m, [])]
        month_stats.append({
            "month": m, "n": len(rs),
            "avg": pct(st.mean(rs)) if rs else None,
            "median": pct(st.median(rs)) if rs else None,
            "up_rate": round(sum(r > 0 for r in rs) / len(rs), 3) if rs else None,
        })
    heat = {}
    for m, lst in month_rets.items():
        for y, r in lst:
            heat.setdefault(str(y), [None] * 12)[m - 1] = pct(r)
    # current (partial) month
    cur = month_key(last_date)
    prev = next_month(cur, -1)
    if cur in months and prev in months:
        heat.setdefault(cur[:4], [None] * 12)[int(cur[5:7]) - 1] = pct(months[cur]["close"] / months[prev]["close"] - 1)

    status = current_status(best, months, bars)
    cycles = cycle_history(months, best, last_date,
                           timing["low"]["month"] if timing and timing["low"]["within_1m"] >= 3 else None,
                           timing["high"]["month"] if timing and timing["high"]["within_1m"] >= 3 else None)
    last_close = bars[-1]["c"]
    hi52 = max(b["h"] for b in bars[-250:])
    lo52 = min(b["l"] for b in bars[-250:])

    # indicative zone if the usual decline repeats from the latest peak
    declines = [c["decline"] for c in cycles if c.get("decline") is not None]
    rallies = [c["rally"] for c in cycles if c.get("rally") is not None]
    last_peak = next((c for c in reversed(cycles) if c.get("peak")), None)
    zone = None
    if declines and last_peak and status["phase"] in ("OFF_SEASON", "BUY_SOON", "BUY_WINDOW"):
        md = st.median(declines) / 100
        zone = round(last_peak["peak"] * (1 + md), 2)

    detail = {
        "symbol": sym, "as_of": last_date, "last_close": round(last_close, 2),
        "grade": g, "best": best,
        "alternatives": alternatives,
        "status": status, "cycles": cycles,
        "median_rally": pct(st.median(rallies) / 100) if rallies else None,
        "median_decline": pct(st.median(declines) / 100) if declines else None,
        "indicative_buy_level": zone,
        "timing": timing, "timing_rows": timing_rows,
        "month_stats": month_stats, "heatmap": heat,
        "corporate_actions": events, "warnings": warnings,
        "hi_52w": round(hi52, 2), "lo_52w": round(lo52, 2),
        "first_date": bars[0]["date"],
    }
    summary = {
        "symbol": sym, "grade": g, "score": best["score"],
        "entry": best["entry"], "exit": best["exit"], "hold": best["hold"],
        "n": best["n"], "hit": best["hit"], "median": best["median"],
        "worst": best["worst"], "edge": best["edge"], "off_median": best["off_median"],
        "beat_rate": best.get("beat_rate"), "excess_median": best.get("excess_median"),
        "wf_worked": (best.get("walk_forward") or {}).get("worked"),
        "wf_ret": (best.get("walk_forward") or {}).get("ret"),
        # R13: the walk-forward tests the window the method would have picked on earlier seasons, which is NOT the
        # shown window for most stocks (103 of 141 STRONG on 4 Dec 2026). Say which it is.
        "wf_same_window": (lambda wf: None if not wf else (wf.get("entry"), wf.get("hold")) == (best["entry"], best["hold"]))(best.get("walk_forward")),
        "phase": status["phase"], "months_to_entry": status["months_to_entry"],
        "cycle_return": status.get("cycle_return"),
        "last_close": round(last_close, 2), "as_of": last_date,
        "pct_from_52w_high": pct(last_close / hi52 - 1),
        "median_rally": detail["median_rally"], "median_decline": detail["median_decline"],
        "indicative_buy_level": zone,
        "low_month": timing["low"]["month"] if timing else None,
        "low_consistency": f'{timing["low"]["within_1m"]}/{timing["low"]["years"]}' if timing else None,
        "high_month": timing["high"]["month"] if timing else None,
        "high_consistency": f'{timing["high"]["within_1m"]}/{timing["high"]["years"]}' if timing else None,
        "warn": bool(warnings),
    }
    return summary, detail


# ── out-of-sample check ─────────────────────────────────────────────────────
# Walk-forward, anchored to the latest month: for k in OOS_YEARS_BACK the window is chosen again
# with the same code (analyse_windows, chart timing, select_best) on months that ended at least
# 12*k months ago, and the first season of THAT window starting after those months is the test.
# The cut-offs are 12 months apart, so the tests are different seasons. The history starts
# Sep 2020 and a fit needs 250*MIN_YEARS bars, so two cut-offs are all it can support; a fixed
# split would leave the same one or two seasons and go stale. Below OOS_MIN_SEASONS finished
# test seasons the dashboard says "not enough history" instead of a rate.
OOS_YEARS_BACK = (2, 1)
OOS_MIN_SEASONS = 2


def bars_before(bars, cut):
    return sum(1 for b in bars if b["date"] < cut)


def bench_asof(prepared, cut, cache):
    """The equal-weight market built only from stocks that had enough history before month `cut`
    and only from months before it (market caps of that date are not known: today's universe)."""
    if cut not in cache:
        cache[cut] = build_benchmark({s: {"months": {ym: v for ym, v in p["months"].items() if ym < cut}}
                                      for s, p in prepared.items()
                                      if bars_before(p["bars"], cut) >= 250 * MIN_YEARS})
    return cache[cut]


def out_of_sample(prep, bench, prepared, cache, shown):
    """Tests of the method on seasons it had not seen. `shown` is the window on the card."""
    bars, months = prep["bars"], prep["months"]
    cur = month_key(bars[-1]["date"])
    complete = {ym for ym in months if ym < cur}
    tests = []
    for k in OOS_YEARS_BACK:
        cut = next_month(cur, -12 * k)                    # the fit sees months before `cut` only
        if bars_before(bars, cut) < 250 * MIN_YEARS:
            continue
        mk = {ym: v for ym, v in months.items() if ym < cut}
        _, table = analyse_windows(mk, set(mk), bench_asof(prepared, cut, cache))
        if not table:
            continue
        w, _ = select_best(table, peak_trough_timing(mk, set(mk))[1])
        last_fit = next_month(cut, -1)
        entry = next(ym for ym in (next_month(last_fit, j) for j in range(12)) if int(ym[5:7]) == w["entry"])
        exit_ym = next_month(entry, w["hold"])
        r = window_return(months, entry, w["hold"]) if exit_ym in complete else None
        m = bench_window(bench, entry, w["hold"]) if r is not None else None
        tests.append({"fit_to": last_fit, "entry": w["entry"], "exit": w["exit"], "hold": w["hold"],
                      "grade_then": grade(w), "season": season_label(entry, exit_ym),
                      "same_window": (w["entry"], w["hold"]) == (shown["entry"], shown["hold"]),
                      "pending": exit_ym not in complete, "ret": pct(r), "market": pct(m)})
    done = [t for t in tests if t["ret"] is not None]
    mk_done = [t for t in done if t["market"] is not None]
    return {"tests": tests, "n": len(done), "up": sum(t["ret"] > 0 for t in done),
            "beat": sum(t["ret"] > t["market"] for t in mk_done), "beat_of": len(mk_done),
            "median": round(st.median(t["ret"] for t in done), 1) if done else None,
            "enough": len(done) >= OOS_MIN_SEASONS}


def oos_by_grade(tests):
    """Every finished test pooled by the grade the stock had WHEN the window was chosen (pooling
    by today's grade would count the test seasons that earned that grade)."""
    out = {}
    for g in ("STRONG", "MODERATE", "WEAK", "NONE"):
        done = [t for t in tests if t["grade_then"] == g and t["ret"] is not None]
        mk = [t for t in done if t["market"] is not None]
        out[g] = {"n": len(done), "up": sum(t["ret"] > 0 for t in done),
                  "beat": sum(t["ret"] > t["market"] for t in mk), "beat_of": len(mk),
                  "median": round(st.median(t["ret"] for t in done), 1) if done else None,
                  "market_median": round(st.median(t["market"] for t in mk), 1) if mk else None}
    return out


def main():
    meta = load_json("data/symbols_meta.json", {}) or {}
    caps, cap_source = load_market_caps(meta)
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.json")))
    print(f"{len(files)} OHLC files; market caps from {cap_source or 'NONE'} ({len(caps)} symbols)")

    # universe
    universe, mcap_used = [], {}
    if caps:
        for p in files:
            s = os.path.basename(p)[:-5]
            if meta.get(s, {}).get("is_etf"):
                continue
            if caps.get(s, 0) >= MIN_MCAP_CR:
                universe.append(p)
                mcap_used[s] = caps[s]
        mcap_source = cap_source
    else:
        # liquidity proxy: avg volume x last close, top N
        ranked = []
        for p in files:
            s = os.path.basename(p)[:-5]
            m = meta.get(s, {})
            if m.get("is_etf") or not m.get("avg_volume"):
                continue
            raw = load_json(p, [])
            if not raw:
                continue
            ranked.append((m["avg_volume"] * float(raw[-1]["close"]), p, s))
        ranked.sort(reverse=True)
        universe = [p for _, p, _ in ranked[:PROXY_TOP_N]]
        mcap_source = "proxy"
        print(f"  no market-cap data — using top {PROXY_TOP_N} by traded value as a proxy")

    os.makedirs(OUT_DIR, exist_ok=True)
    # Breadth: a day on which many stocks fell 12%+ is a market event, never a 1:4 bonus.
    histories, falls = {}, {}
    for p in universe:
        s = os.path.basename(p)[:-5]
        try:                                  # one malformed file must not stop the whole run
            histories[s] = load_history(s, p)
            cb = clean_bars(histories[s])
            down = [cb[k]["date"] for k in range(1, len(cb)) if session_ratio(cb, k) < 0.88]
        except Exception as e:
            print(f"  {s}: breadth skipped ({e})")
            continue
        for d in down:
            falls[d] = falls.get(d, 0) + 1
    market_days().update(d for d, k in falls.items() if k >= max(BREADTH_MIN, 0.03 * len(histories)))
    prepared = {}
    for p in universe:
        s = os.path.basename(p)[:-5]
        try:
            prep = prepare_symbol(histories[s] if s in histories else load_history(s, p), s)
        except Exception as e:
            print(f"  {s}: prepare error {e}")
            continue
        if prep:
            prepared[s] = prep
    bench = build_benchmark(prepared)
    print(f"  {len(prepared)} stocks with >= {MIN_YEARS}y history; benchmark months: {len(bench)}")
    rows, written = [], set()
    oos_cache, oos_tests = {}, {}
    for s, prep in prepared.items():
        try:
            res = analyse_symbol(s, prep, bench)
        except Exception as e:
            print(f"  {s}: error {e}")
            continue
        if not res:
            continue
        summary, detail = res
        summary["mcap_cr"] = round(mcap_used[s]) if s in mcap_used else None
        detail["mcap_cr"] = summary["mcap_cr"]
        try:                                  # display only: a failure here must not cost the card
            oos = out_of_sample(prep, bench, prepared, oos_cache, detail["best"])
        except Exception as e:
            print(f"  {s}: out-of-sample check skipped ({e})")
            oos = None
        detail["out_of_sample"] = oos
        oos_tests[s] = oos["tests"] if oos else []
        summary.update({"oos_n": oos["n"] if oos else None, "oos_up": oos["up"] if oos else None,
                        "oos_beat": oos["beat"] if oos else None, "oos_beat_of": oos["beat_of"] if oos else None,
                        "oos_median": oos["median"] if oos else None})
        with open(os.path.join(OUT_DIR, f"{s}.json"), "w") as f:
            json.dump(detail, f, separators=(",", ":"))
        written.add(f"{s}.json")
        rows.append(summary)

    # remove stale detail files for stocks that dropped out
    for p in glob.glob(os.path.join(OUT_DIR, "*.json")):
        b = os.path.basename(p)
        if b != "summary.json" and b not in written:
            os.remove(p)

    # A stock whose bars stopped (renamed / suspended / delisted: HEG, JBCHEPHARM) must
    # not keep a grade, phase and buy level on the tab or feed Ranges (review-20 R03-5;
    # 16 Dec 2026: HEG still STRONG on bars that end 21 Sep).
    newest = max((r["as_of"] for r in rows), default=None)
    stale = sorted(r["symbol"] for r in rows if newest and day_gap(r["as_of"], newest) > 7)
    if stale:
        print(f"::warning::{len(stale)} stock(s) with no bars for over 7 days left out: {', '.join(stale)}")
        rows = [r for r in rows if r["symbol"] not in stale]
        for s in stale:
            try:
                os.remove(os.path.join(OUT_DIR, f"{s}.json"))
            except OSError:
                pass

    order = {"STRONG": 0, "MODERATE": 1, "WEAK": 2, "NONE": 3}
    rows.sort(key=lambda r: (order[r["grade"]], -r["score"]))
    out = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": max((r["as_of"] for r in rows), default=None),
        "min_mcap_cr": MIN_MCAP_CR, "mcap_source": mcap_source,
        "history_from": min((p["bars"][0]["date"] for p in prepared.values()), default=None),
        "benchmark": "equal-weight average of all stocks in this universe",
        "counts": {g: sum(r["grade"] == g for r in rows) for g in order},
        # How often the window picked from earlier years also worked in the
        # latest year, by grade — the honest measure of how much to trust a grade.
        "validation": {g: {"held": sum(1 for r in rows if r["grade"] == g and r["wf_worked"] is True),
                           "tested": sum(1 for r in rows if r["grade"] == g and r["wf_worked"] is not None)}
                       for g in order},
        # Display only (no grade uses it): the window chosen again on prices up to 1 and 2 years
        # back, scored on its next season. Rows: oos_n finished test seasons, oos_up rose,
        # oos_beat of oos_beat_of beat the market, oos_median their median %.
        "out_of_sample": {"min_seasons": OOS_MIN_SEASONS, "years_back": list(OOS_YEARS_BACK),
                          "by_grade_then": oos_by_grade([t for r in rows for t in oos_tests.get(r["symbol"], [])])},
        "stocks": rows,
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {len(rows)} stocks -> {OUT_DIR}/summary.json  {out['counts']}")


if __name__ == "__main__":
    main()
