#!/usr/bin/env python3
"""cycle_signals.py — level and volume breakout signals for the STRONG seasonal-cycle stocks.

Two parts, one set of definitions:

1. NIGHTLY (python scripts/cycle_signals.py; .github/workflows/cycle_signals.yml, after the daily OHLC refresh and the
   index collector):
   for EVERY STRONG stock in data/cycles/summary.json it writes the PRIVATE file market/cycle_signals.json
   (Kite-derived volumes, so private; statistics only, no bars):
     levels for the next session (prior-day high, prior 20/55/250-session highs, tested resistance, tight-base top)
     and the last close's distance to each; Bollinger width and its 6-month percentile (squeeze), RSI14, EMA20/50
     position, 5/20-session relative strength vs Nifty 50 (scripts/stock_snapshot.py does these; sessions the index file
     lacks are filled from NIFTYBEES, nifty_with_proxy()); the last 3
     sessions' volume vs their 20-session average (daily-kite volume where present, else 1-minute sums) with the day
     return and close vs VWAP; the accumulation flag; level breaks of the last 10 sessions (gap or cross, held or
     failed); the season status; and a time-of-day volume profile (median cumulative 1-minute volume at the end of
     each 15-minute bucket over the last 20 sessions, closing-auction aware); plus research-04's per-stock break counts (in the private repo since 2 Dec 2026);
     and the range map (range_state(): the range the stock trades in, a description, never an alert).
   A missing input does not stop the run: what can be computed is written, data_status says what is missing.

2. INTRADAY (live_alerts(), called by scripts/notify.py every price-loop round): for the alert universe (STRONG
   stocks in their buy window or season: the month before the buy month through the sell month) the FIRST crossing
   today of the 20-day, 55-day and 52-week highs and tested resistance (a gap open counts at the open), volume running
   >= 3x the stock's profile for the time of day, and "level + 2x volume". notify.py sends at most one ntfy alert per
   stock per signal per day (its private state file) and one ping per stock per round. Levels come from the public
   daily bars in the checkout (data/backtest/raw_ohlc, split/bonus-adjusted as cycles.py); the day's open/high/volume
   from the same Kite quote call as the prices (scripts/prices_kite.py writes them to a runner-local file, never to
   the repo), so this adds no Kite requests. Today's signals and volume pace go to the PRIVATE file
   market/cycle_signals_today.json for the dashboard's Cycles tab.

Definitions (fixed)
  * Levels use sessions BEFORE the day only, on cycles.py-adjusted bars. 20/55/52-week high = highest high of the prior
    20 / 55 / 250 sessions (needs that many). Tested resistance = the lowest prior-60-session high that was touched
    (another session's high within 1%) on 2+ sessions at least 5 sessions apart, with no close above it in those 60
    sessions and above the previous close (research-04 RES). Tight-base top = prior 10-session high when that
    10-session range <= 1.5x ATR14 (Wilder, research-04 BASE). Prior-day high is shown, not alerted.
  * A break = today's high above the level; gap = today's open above it.
  * Volume pace = today's cumulative volume (Kite quote) / the profile's expected cumulative volume at that time
    (linear between 15-minute bucket ends); no verdict in the first 15 minutes, nor after the stock's continuous
    trading ends (F&O stocks: 15:15 from 3 Aug to 4 Dec 2026, scripts/market_session.py). Profile buckets use only
    sessions whose continuous trading reached the bucket's end, and need 10 such sessions. Kite's day volume also
    holds the pre-open trades, which the 1-minute candles may not: the pace reads slightly high early in the day.
  * Accumulation = any of the last 3 sessions with volume >= 3x its 20-session average, |day return| < 1% and the
    close above the day's VWAP (1-minute data).
  * A recent break is the first session of a run of sessions above that level; held = closed above it that day and on
    every session since; failed = a close back below.
  * Season: buy window = the month before the buy month, the buy month and the first 10 days after (research-04);
    in season = after that to the month before the sell month; sell month; else out of season (panel, no alerts).
  * research-04 (PRIVATE analysis/research-04/per_stock.csv[.gz], breakouts.csv): decision B (enter after the first
    cross of the level), +5% target / -3% stop within 5 sessions, min 8 trades, refitS > refit > tab seasons.
    Shown as past counts only: research-04 (2 Dec 2026) found no break rule that beat random on 2023-26 after
    costs, so every alert and the panel stay "WATCH (untested)".

Alert texts carry no quantity or cost. Logs print counts only (no symbols, prices or volumes).
Env: SECRETS_REPO_PAT, SECRETS_REPO, CS_WORK (default /tmp/cycle_signals), CS_DATA (default data), CS_END (YYYY-MM-DD).
Local test: python scripts/cycle_signals.py --local <minute dir> <data dir> <out dir> [prev json|-] [research dir|-]
"""
import csv, datetime as dt, gzip, io, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OUT_PATH = "market/cycle_signals.json"
TODAY_PATH = "market/cycle_signals_today.json"
R04_DIR = "analysis/research-04"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ALERT_LEVELS = ("h52w", "h55", "res", "h20")          # most significant first
ALL_LEVELS = ("pdh", "h20", "h55", "h52w", "res", "base")
BREAK_LEVELS = ("h20", "h55", "h52w", "res", "base")
LEVEL_NAME = {"pdh": "prior-day high", "h20": "20-day high", "h55": "55-day high", "h52w": "52-week high",
              "res": "tested resistance", "base": "tight-base top"}
LEVEL_WIN = {"h20": 20, "h55": 55, "h52w": 250}
RES_WIN, RES_TOL, RES_SEP = 60, 0.01, 5
BASE_WIN, BASE_ATR_X, ATR_N = 10, 1.5, 14
BUCKET, NB = 15, 25                                   # 25 buckets of 15 minutes, 09:15-15:30
PROFILE_N, PROFILE_MIN = 20, 10
PACE_X, COMBO_X, PACE_FROM_MIN = 3.0, 2.0, 15
ACC_X, ACC_RET = 3.0, 1.0
PREV_TOL = 0.003                                      # last daily close vs Kite's previous close
BREAK_DAYS = 10
R04_LEVEL = {"h20": "H20", "h55": "H55", "h52w": "52W", "res": "RES"}
R04_SRC = ("refitS", "refit", "tab")
R04_EXIT, R04_MIN = "T5S3", "8"
SIGNALS = ALERT_LEVELS + ("vol", "combo")
WORK = os.environ.get("CS_WORK", "/tmp/cycle_signals")
DATA = os.environ.get("CS_DATA", "data")
RECORD_EVERY = 600                                    # seconds between pace-only writes of the today file


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def rnd(x, n=2):
    return round(float(x), n) + 0.0 if _num(x) else None


def rupees(v):
    return f"₹{v:,.2f}" if v < 1000 else f"₹{v:,.0f}" if v >= 10000 else f"₹{v:,.1f}"


# ── season ───────────────────────────────────────────────────────────────────
def season(s, day):
    """{status, window, label} of a summary row on `day`; None if its entry/hold are unusable.
    status: buy_window | in_season | sell_month | out; window: "W" (buy window) / "S" (season) / None."""
    e, hold = s.get("entry"), s.get("hold")
    if not isinstance(e, int) or isinstance(e, bool) or not 1 <= e <= 12 or not isinstance(hold, int) or hold < 1:
        return None
    x = s.get("exit") if isinstance(s.get("exit"), int) and 1 <= s.get("exit") <= 12 else (e - 1 + hold) % 12 + 1
    span = f"{MONTHS[e - 1]}–{MONTHS[x - 1]}"
    since = (day.month - e) % 12
    if since == 11 or since == 0 or (since == 1 and day.day <= 10):
        return {"status": "buy_window", "window": "W", "label": f"in buy window ({span})"}
    if since < hold:
        return {"status": "in_season", "window": "S", "label": f"in season ({span})"}
    if since == hold:
        return {"status": "sell_month", "window": "S", "label": f"in its sell month ({span})"}
    return {"status": "out", "window": None, "label": f"out of season (buy window {MONTHS[(e - 2) % 12]}–{MONTHS[e - 1]})"}


def strong_rows(summary):
    return [s for s in (summary or []) if isinstance(s, dict) and s.get("grade") == "STRONG"
            and isinstance(s.get("symbol"), str) and s["symbol"]]


def universe(summary, day):
    """STRONG stocks that get alerts on `day`: buy window, in season or sell month."""
    out = []
    for s in strong_rows(summary):
        se = season(s, day)
        if se and se["status"] != "out":
            out.append(s["symbol"])
    return out


# ── daily bars and levels (pure Python: the price loop has no numpy) ─────────
CA_DATES = {}                 # symbol -> split/bonus ex-dates found by daily_bars (1-minute volumes are not adjusted)


def daily_bars(sym, data_dir=None):
    """Public daily bars of a symbol, cycles.py-cleaned and split/bonus-adjusted; [] if missing."""
    import cycles as C
    raw = C.load_json(os.path.join(data_dir or DATA, "backtest", "raw_ohlc", f"{sym}.json"), []) or []
    bars = C.clean_bars(raw)
    if not bars:
        return []
    bars, ev, _ = C.adjust_corporate_actions(bars, sym)
    CA_DATES[sym] = [e["date"] for e in ev]
    return bars


def _atr_last(bars, n=ATR_N):
    """Wilder-style ATR (ewm alpha 1/n, seeded with the first true range, as research-04) at the last bar."""
    a = None
    for i, b in enumerate(bars):
        tr = b["h"] - b["l"] if i == 0 else max(b["h"] - b["l"], abs(b["h"] - bars[i - 1]["c"]), abs(b["l"] - bars[i - 1]["c"]))
        a = tr if a is None else a + (tr - a) / n
    return a


def levels(bars):
    """Levels for the session after `bars` (all bars are before it). Missing ones are None."""
    out = {k: None for k in ALL_LEVELS}
    if not bars:
        return out
    out["pdh"] = bars[-1]["h"]
    for k, w in LEVEL_WIN.items():
        if len(bars) >= w:
            out[k] = max(b["h"] for b in bars[-w:])
    if len(bars) >= RES_WIN:
        win = bars[-RES_WIN:]
        H = [b["h"] for b in win]
        cmax = max(b["c"] for b in win)
        pc = bars[-1]["c"]
        best = None
        for hj in H:
            if hj < cmax or hj <= pc or (best is not None and hj >= best):
                continue
            near = [k for k, hk in enumerate(H) if abs(hk / hj - 1) <= RES_TOL]
            if len(near) >= 2 and near[-1] - near[0] >= RES_SEP:
                best = hj
        out["res"] = best
    if len(bars) > ATR_N + 1 and len(bars) >= BASE_WIN:
        w = bars[-BASE_WIN:]
        top, bot = max(b["h"] for b in w), min(b["l"] for b in w)
        atr = _atr_last(bars)
        if atr and top - bot <= BASE_ATR_X * atr:
            out["base"] = top
    return out


def recent_breaks(bars, n=BREAK_DAYS):
    """Level breaks of the last n sessions of `bars` (oldest first): the first session of each run above a level."""
    out = []
    if len(bars) < 2:
        return out
    start = max(1, len(bars) - n)
    lv_prev = levels(bars[:start - 1]) if start >= 2 else {k: None for k in ALL_LEVELS}
    for i in range(start, len(bars)):
        lv = levels(bars[:i])
        b = bars[i]
        for k in BREAK_LEVELS:
            L = lv.get(k)
            if L is None or not b["h"] > L:
                continue
            Lp = lv_prev.get(k)
            if Lp is not None and bars[i - 1]["h"] > Lp:
                continue                                  # a continuation of yesterday's break
            later = [x["c"] for x in bars[i:]]
            held = all(c > L for c in later)
            out.append({"date": b["date"], "level": k, "price": rnd(L), "style": "gap" if b["o"] > L else "cross",
                        "close_above": bool(b["c"] > L), "held": held,
                        "status": "held" if held else ("failed the same day" if not b["c"] > L else "failed later")})
        lv_prev = lv
    return out


def dist_pct(level, price):
    return rnd((level / price - 1) * 100, 2) if _num(level) and _num(price) and price > 0 else None


# ── volume profile and pace ──────────────────────────────────────────────────
def _minute_index(day, t):
    import market_session as M
    s = M.session(day)
    return int(round((t - s[0]).total_seconds() / 60)) if s else None


def pace_expected(cum, minutes):
    """Expected cumulative volume `minutes` after the open from 25 bucket-end values (None where unknown)."""
    if not cum or len(cum) != NB or minutes is None:
        return None
    e = max(0.0, min(float(minutes), NB * BUCKET))
    b = int(e // BUCKET)
    if b >= NB:
        return cum[-1] if _num(cum[-1]) else None
    lo = 0.0 if b == 0 else cum[b - 1]
    hi = cum[b]
    if not _num(lo) or not _num(hi):
        return None
    return lo + (hi - lo) * (e - b * BUCKET) / BUCKET


def pace_now(profile, volume, now, fo):
    """Today's volume pace (x the profile at this time), or None (no profile / volume, too early, or after the stock's
    continuous trading)."""
    import market_session as M
    if not profile or not _num(volume) or volume < 0:
        return None
    day = now.date()
    s = M.session(day)
    if not s:
        return None
    end = M.continuous_end(day, bool(fo))
    if now > end:
        return None
    e = (now - s[0]).total_seconds() / 60
    if e < PACE_FROM_MIN:
        return None
    exp = pace_expected(profile.get("cum"), e)
    if not exp or exp <= 0:
        return None
    return volume / exp


# ── research-04 stats ────────────────────────────────────────────────────────
def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def r04_seasons(summary_doc):
    """{symbol: (entry, hold)} of the STRONG rows, as research-04 writes season_entry / season_hold."""
    return {s["symbol"]: (str(s.get("entry")), str(s.get("hold"))) for s in strong_rows((summary_doc or {}).get("stocks"))}


def load_research(get_bytes, seasons=None):
    """research-04 per-stock and pooled breakout stats, or None when neither file exists.
    get_bytes(relative path) -> bytes or None. Returns {"files": [...], "per_stock": {sym: {sig: {win: stats}}},
    "pooled": {sig: {win: stats}}}."""
    files, per, pooled = [], {}, {}
    raw = None
    for name in ("per_stock.csv", "per_stock.csv.gz"):
        try:
            raw = get_bytes(f"{R04_DIR}/{name}")
        except Exception:
            raw = None
        if raw:
            if name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            files.append(name)
            break
    inv = {v: k for k, v in R04_LEVEL.items()}
    if raw:
        best = {}
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8", "replace"))):
            parts = (row.get("variant") or "").split("|")
            if len(parts) != 4 or parts[3] != R04_EXIT or str(row.get("min_trades", "")).strip() != R04_MIN:
                continue
            src, win, dec = parts[0], parts[1], parts[2]
            if src not in R04_SRC or win not in ("W", "S") or not dec.startswith("B-") or dec[2:] not in inv:
                continue
            sym, sig = (row.get("symbol") or "").strip(), inv[dec[2:]]
            isn, oon = _f(row.get("is_n")) or 0, _f(row.get("oos_n")) or 0
            if not sym or not (row.get("pick") or "").strip() or isn + oon <= 0:
                continue
            if seasons is not None and (str(row.get("season_entry") or "").strip(),
                                        str(row.get("season_hold") or "").strip()) != seasons.get(sym):
                continue                                  # another season's window: not this stock's buy window / season
            k = (sym, sig, win)
            rank = R04_SRC.index(src)
            if k in best and best[k] <= rank:
                continue
            best[k] = rank
            isw, oow = _f(row.get("is_win")) or 0, _f(row.get("oos_win")) or 0
            isr, oor = _f(row.get("is_net_pct")), _f(row.get("oos_net_pct"))
            n = int(round(isn + oon))
            nets = [(v, m) for v, m in ((isr, isn), (oor, oon)) if v is not None and m]
            per.setdefault(sym, {}).setdefault(sig, {})[win] = {
                "source": src, "pick": row["pick"].strip(), "n": n, "won": int(round(isw * isn + oow * oon)),
                "net_pct": rnd(sum(v * m for v, m in nets) / sum(m for _, m in nets), 2) if nets else None,
                "oos_n": int(round(oon)), "oos_won": int(round(oow * oon)), "oos_net_pct": rnd(oor, 2),
                "held_oos": str(row.get("held", "")).strip().lower() == "true"}
    try:
        braw = get_bytes(f"{R04_DIR}/breakouts.csv")
    except Exception:
        braw = None
    if braw:
        files.append("breakouts.csv")
        best = {}
        for row in csv.DictReader(io.StringIO(braw.decode("utf-8", "replace"))):
            sw = (row.get("season_window") or "").split("|")
            if len(sw) != 2 or sw[0] not in R04_SRC or sw[1] not in ("W", "S") or row.get("level") not in inv:
                continue
            if (row.get("group") or "") != "all" or (row.get("period") or "").lower() != "oos":
                continue
            sig, win, rank = inv[row["level"]], sw[1], R04_SRC.index(sw[0])
            if best.get((sig, win), 99) <= rank:
                continue
            best[(sig, win)] = rank
            n = _f(row.get("n"))
            pooled.setdefault(sig, {})[win] = {
                "source": sw[0], "n": int(n) if n else 0, "win": rnd(_f(row.get("win")), 3),
                "net_pct": rnd(_f(row.get("net_pct")), 2), "stocks": int(_f(row.get("stocks")) or 0),
                "beats_random": str(row.get("beats_random", "")).strip().lower() == "true"}
    if not files:
        return None
    return {"files": files, "per_stock": per, "pooled": pooled}


def research_line(st, sig, window):
    """One alert line from a stock's research block, or None."""
    r = (((st or {}).get("research") or {}).get(sig) or {}).get(window)
    if not r or not r.get("n"):
        return None
    where = "buy-window" if window == "W" else "in-season"
    what = LEVEL_NAME.get(sig, sig).replace(" ", "-")
    rule = "" if r.get("pick") in (None, "", "ALL") else f" with {r['pick']}"
    s = f"past {where} {what} breaks{rule}: {r['n']}, won {r['won']} (+5% before −3%)"
    if r.get("oos_n"):
        s += f"; since 2023: {r['oos_n']}, won {r['oos_won']}"
    return s


# ── intraday: alerts ─────────────────────────────────────────────────────────
INFO = {}                     # alert key -> details, for merge_round() (same process as live_alerts)
LOCAL_TODAY = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "cycle-signals-today.json")
QUOTES_FILE = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "nse-live-quotes.json")


def _prev_session(day):
    import market_session as M
    d = day - dt.timedelta(days=1)
    for _ in range(15):
        if d.weekday() < 5 and d.isoformat() not in M.HOLIDAYS:
            return d
        d -= dt.timedelta(days=1)
    return None


def read_quotes(updated_at, path=None):
    """Today's open/high/volume per symbol from prices_kite.py's runner-local file, only if it belongs to the same
    price round as prices_live.json; {} otherwise."""
    try:
        q = json.load(open(path or QUOTES_FILE))
    except (OSError, ValueError):
        return {}
    if not isinstance(q, dict) or q.get("updated_at") != updated_at or not isinstance(q.get("q"), dict):
        return {}
    return q["q"]


# ── Stoch RSI dip (owner, 23 Dec 2026: "a separate indicator for cycle stocks in season strong and stoch rsi going
# below 2") ──────────────────────────────────────────────────────────────────
# The chart pair of scripts/scan.py / the owner's TradingView: RSI 40 (Wilder) -> Stochastic 60 -> K 3 -> D 3, on the
# cycles.py-adjusted daily closes. Two triggers on a STRONG stock in its season (cycles.py IN_SEASON: the month
# after the buy month to the month before the sell month):
#   close  the last session closed with K below the line and the one before did not (told at the next session's
#          first round: the tested entry is that session's open)
#   live   K worked out with the live price as today's close is below the line and the last close was not
# Pure Python (the price loop has no numpy). Tested in research "stoch-dip" (23 Dec 2026): STOCH_NOTE says what it found.
ST_RSI, ST_LEN, ST_K, ST_D, ST_LINE = 40, 60, 3, 3, 2.0
ST_WARM = 3 * ST_RSI + ST_LEN + ST_K                  # closes needed before a reading is trusted
STOCH_NOTE = "In tests (Oct 2024 to Dec 2026, after costs) buying such dips made about +0.5% a trade, no better than other in-season stocks: not proven."


def _k1(v):
    """K for a sentence: one decimal, two where one would read as the line itself (1.97 is not "2.0, below 2")."""
    t = f"{v:.1f}"
    return f"{v:.2f}" if t == f"{ST_LINE:.1f}" else t


def _rsi_of(ag, al):
    if al == 0:
        return 100.0 if ag > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def _k2(v, n=2):
    """K rounded for the files and texts, never up onto the line: 1.997 is below it and must not be stored or read as 2."""
    return min(rnd(v, n), round(ST_LINE - 10 ** -n, n)) if v < ST_LINE else max(rnd(v, n), ST_LINE)


def _raw_of(win):
    lo, hi = min(win), max(win)
    return 100.0 if hi == lo else (win[-1] - lo) / (hi - lo) * 100.0


def stoch_state(closes):
    """K / D at the last close and what is needed to value a live price as the next close; None if too short."""
    n = len(closes)
    if n <= ST_WARM:
        return None
    a = 1.0 / ST_RSI
    ag = al = None
    rsi = []
    for i in range(1, n):
        d = closes[i] - closes[i - 1]
        g, l = (d if d > 0 else 0.0), (-d if d < 0 else 0.0)
        if ag is None:
            ag, al = g, l
        else:
            ag, al = ag * (1 - a) + g * a, al * (1 - a) + l * a
        rsi.append(_rsi_of(ag, al))
    raw = [_raw_of(rsi[i - ST_LEN + 1:i + 1]) for i in range(len(rsi) - 6, len(rsi))]     # the last 6 raw values
    ks = [sum(raw[i - ST_K + 1:i + 1]) / ST_K for i in range(2, 6)]                       # the last 4 K values
    return {"k": ks[-1], "d": sum(ks[-ST_D:]) / ST_D, "k_prev": ks[-2], "ag": ag, "al": al, "last": closes[-1],
            "rsi_tail": rsi[-(ST_LEN - 1):], "raw_tail": raw[-(ST_K - 1):], "k_tail": ks[-(ST_D - 1):]}


def stoch_live(state, price):
    """(K, D) with `price` as the close of the session after the state's last one."""
    a = 1.0 / ST_RSI
    d = price - state["last"]
    ag = state["ag"] * (1 - a) + (d if d > 0 else 0.0) * a
    al = state["al"] * (1 - a) + (-d if d < 0 else 0.0) * a
    raw = _raw_of(state["rsi_tail"] + [_rsi_of(ag, al)])
    k = (sum(state["raw_tail"]) + raw) / ST_K
    return k, (sum(state["k_tail"]) + k) / ST_D


def stoch_k_series(closes):
    """K for every close (None until the warm-up is over): the same arithmetic as stoch_state, kept for the history."""
    n = len(closes)
    ks = [None] * n
    if n <= ST_WARM:
        return ks
    a = 1.0 / ST_RSI
    ag = al = None
    rsi = [None]
    for i in range(1, n):
        d = closes[i] - closes[i - 1]
        g, l = (d if d > 0 else 0.0), (-d if d < 0 else 0.0)
        if ag is None:
            ag, al = g, l
        else:
            ag, al = ag * (1 - a) + g * a, al * (1 - a) + l * a
        rsi.append(_rsi_of(ag, al))
    raw = [None] * n
    for i in range(ST_LEN, n):                         # a full window of ST_LEN RSI values (the first close has none)
        raw[i] = _raw_of(rsi[i - ST_LEN + 1:i + 1])
    for i in range(ST_WARM, n):
        ks[i] = (raw[i] + raw[i - 1] + raw[i - 2]) / ST_K
    return ks


ST_HIST_DAYS, ST_HIST_COST, ST_HIST_MIN = 10, 0.34, 5      # sessions held; % costs a round trip; events before a label


def _wilson_lo(w, n, z=1.2816):
    """Lower end of an 80% interval for a share w/n: a small sample pulls it down."""
    if not n:
        return 0.0
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def stoch_history(bars, row=None):
    """The stock's own record: every earlier close with K below the line for the first time in a dip, bought at the
    next session's open and sold at the close ST_HIST_DAYS sessions later, after ST_HIST_COST% costs. Research
    "stoch-dip" (23 Dec 2026) found this record a WEAK guide to the next dip (see STOCH_NOTE): it is shown as a
    record, with a score that only says how good and how long the record is."""
    if not bars or len(bars) <= ST_WARM + ST_HIST_DAYS + 1:
        return None
    ks = stoch_k_series([b["c"] for b in bars])
    ev, busy = [], 0
    for i in range(ST_WARM + 1, len(bars) - ST_HIST_DAYS):
        if ks[i] is None or ks[i - 1] is None or not (ks[i] < ST_LINE and ks[i - 1] >= ST_LINE):
            continue
        if i < busy or _gap_recent(bars, i):
            continue                                   # the dip before is still inside its 10 sessions: one event, not two
        px = bars[i + 1]["o"]
        if not px or px <= 0:
            continue
        busy = i + ST_HIST_DAYS + 1
        ret = (bars[i + ST_HIST_DAYS]["c"] / px - 1) * 100 - ST_HIST_COST
        low = (min(b["l"] for b in bars[i + 1:i + ST_HIST_DAYS + 1]) / px - 1) * 100
        mon = int(bars[i]["date"][5:7])
        ins = bool(row) and in_season(row, dt.date(2000, mon, 1))
        ev.append({"date": bars[i]["date"], "ret": round(ret, 2), "low": round(low, 2), "in_season": ins})
    def stats(L):
        if not L:
            return {"n": 0}
        r = sorted(x["ret"] for x in L)
        med = lambda v: (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)
        up = sum(x > 0 for x in r)
        return {"n": len(r), "up": up, "median": round(med(r), 2), "mean": round(sum(r) / len(r), 2), "worst": r[0], "best": r[-1],
                "low_median": round(med(sorted(x["low"] for x in L)), 2), "score": round(100 * _wilson_lo(up, len(r)))}
    out = stats(ev)
    out.update({"days": ST_HIST_DAYS, "cost_pct": ST_HIST_COST, "from": bars[0]["date"], "last": ev[-5:],
                "in_season": stats([x for x in ev if x["in_season"]])})
    n, up = out["n"], out.get("up", 0)
    out["label"] = ("too few to judge" if n < ST_HIST_MIN else "good record" if up / n >= 0.7 and out["median"] > 0
                    else "mixed record" if up / n >= 0.5 and out["median"] > 0 else "poor record")
    return out


def stoch_hist_text(h):
    """One sentence on the stock's own record, for the alert; "" when there is none."""
    if not isinstance(h, dict) or not h.get("n"):
        return ""
    if h["n"] < ST_HIST_MIN:
        return f"Its own record: only {h['n']} earlier such close{'s' if h['n'] != 1 else ''}, too few to judge."
    pct = lambda v: f"{round(v, 1) + 0.0:+.1f}%"                  # no "-0.0%"
    return (f"Its own record: after {h['n']} earlier closes below {ST_LINE:g}, {h['up']} {'was' if h['up'] == 1 else 'were'} higher "
            f"{h.get('days', ST_HIST_DAYS)} sessions later (median {pct(h['median'])}, worst {pct(h['worst'])}, after costs). Past dips have not predicted the next one.")


def in_season(s, day):
    """cycles.py IN_SEASON (the dashboard's "IN SEASON" phase): the month after the buy month up to the month before
    the sell month."""
    e, hold = s.get("entry"), s.get("hold")
    if not isinstance(e, int) or isinstance(e, bool) or not 1 <= e <= 12 or not isinstance(hold, int) or hold < 1:
        return False
    return 1 <= (day.month - e) % 12 < hold


ST_GAP_DAYS, ST_GAP_RATIO = 63, 0.7                   # review L02: a demerger-size gap cycles.py could not adjust


def _gap_recent(bars, i=None):
    """True when one of the ST_GAP_DAYS sessions up to bar i (default the last) closed more than 30% below the close
    before it on the adjusted bars: an unadjusted demerger or a crash. Either way the reading means nothing for a
    while, so the indicator stays silent on the stock."""
    i = len(bars) - 1 if i is None else i
    return any(bars[j]["c"] < ST_GAP_RATIO * bars[j - 1]["c"] for j in range(max(1, i - ST_GAP_DAYS + 1), i + 1))


def stoch_nightly(bars):
    """The nightly file's stoch block for one stock: K / D at the last close, and since when K has been below the line."""
    st = stoch_state([b["c"] for b in bars]) if bars and not _gap_recent(bars) else None
    if not st:
        return None
    out = {"k": _k2(st["k"]), "d": rnd(st["d"]), "k_prev": _k2(st["k_prev"]), "date": bars[-1]["date"],
           "below": st["k"] < ST_LINE, "line": ST_LINE}
    if out["below"]:                                   # first session of this run below the line (20 back at most)
        since = bars[-1]["date"]
        for back in range(1, 21):
            prev = stoch_state([b["c"] for b in bars[:-back]])
            if not prev or prev["k"] >= ST_LINE:
                break
            since = bars[-back - 1]["date"]
        out["since"] = since
    return out


def stoch_signals(summary, live, now, bars_fn):
    """This round's Stoch RSI readings for STRONG stocks in season: ({symbol: {"k","d","k_close","price","at",
    "signal": "live" | "close" | None}}, counts). Needs the daily history up to the previous session at Kite's previous
    close, like the levels; nothing once continuous trading has ended."""
    import market_session as M
    day = now.date()
    s_ = M.session(day)
    st = {"stoch_universe": 0, "stoch_ok": 0, "stoch_below": 0}
    if not s_ or s_[2] != "regular session":
        return {}, st
    prices, prev = live.get("prices") or {}, live.get("prev_close") or {}
    at = str(live.get("updated_at") or "")[11:16] or now.strftime("%H:%M")
    traded = set(live["traded_today"]) if isinstance(live.get("traded_today"), list) else None
    want = _prev_session(day)
    out = {}
    for s in strong_rows(summary):
        sym = s["symbol"]
        if not in_season(s, day):
            continue
        st["stoch_universe"] += 1
        p, pc = prices.get(sym), prev.get(sym)
        if not _num(p) or p <= 0 or not _num(pc) or pc <= 0 or not want:
            continue
        try:
            bars = [b for b in bars_fn(sym) if b["date"] < day.isoformat()]
        except Exception:
            bars = []
        if not bars or bars[-1]["date"] < want.isoformat() or abs(bars[-1]["c"] / pc - 1) > PREV_TOL:
            continue                                   # history not up to the last session (or a split/bonus today)
        if _gap_recent(bars):
            continue                                   # an unadjusted demerger-size gap in the last quarter: stay silent
        state = stoch_state([b["c"] for b in bars])
        if not state:
            continue
        st["stoch_ok"] += 1
        # no trade yet today: Kite's last_price is yesterday's last trade. Valued as a new close it still rolls the K
        # window on and can read below the line on its own, so the last close's reading stands until the stock trades.
        k, d = stoch_live(state, p) if traded is None or sym in traded else (state["k"], state["d"])
        sig = None
        if state["k"] < ST_LINE and state["k_prev"] >= ST_LINE:
            sig = "close"                              # yesterday's close went below the line
        elif k < ST_LINE and state["k"] >= ST_LINE and now <= M.continuous_end(day, False):
            sig = "live"
        if k < ST_LINE or state["k"] < ST_LINE:
            st["stoch_below"] += 1
        out[sym] = {"k": _k2(k), "d": rnd(d), "k_close": _k2(state["k"]), "close_date": bars[-1]["date"], "price": p,
                    "at": at, "signal": sig}
    return out, st


def _stoch_alert(sym, x, label, hist=None):
    """(key, title, body, priority, tags) for one Stoch RSI dip. No quantity, no cost."""
    if x["signal"] == "close":
        title = f"📉 {sym} Stoch RSI closed below {ST_LINE:g} · dip watch"
        what = (f"{sym} closed on {x['close_date'][8:10]}/{x['close_date'][5:7]} with Stoch RSI K at {_k1(_k2(x['k_close']))}. "
                f"At {x['at']} it is {rupees(x['price'])} with K {_k1(_k2(x['k']))}, "
                f"{'still below' if x['k'] < ST_LINE else 'back above'} {ST_LINE:g}.")
    else:
        title = f"📉 {sym} Stoch RSI below {ST_LINE:g} now · dip watch"
        what = (f"{sym} is {rupees(x['price'])} at {x['at']} with Stoch RSI K {_k1(_k2(x['k']))}. "
                f"It was {_k1(_k2(x['k_close']))} at the last close and can change until the close.")
    try:                                               # an incomplete record costs its sentence, not the round's alerts
        rec = stoch_hist_text(hist)
    except Exception:
        rec = ""
    body = (f"{what} Next: check the chart and the news. STRONG, {label}. {rec + ' ' if rec else ''}{STOCH_NOTE} "
            f"Not a buy signal on its own.")
    return (f"stk:{sym}:{x['signal']}", title, body, 3, "chart_with_downwards_trend")


def live_signals(summary, live, quotes, nightly, now, data_dir=None, bars_fn=None):
    """Detections for this round: ({symbol: [signal dict]}, {symbol: live dict}, status counts).
    Only regular sessions; levels need the daily history up to the previous session at Kite's previous close."""
    import market_session as M
    day = now.date()
    s_ = M.session(day)
    st = {"universe": 0, "priced": 0, "levels_ok": 0, "levels_stale": 0, "profiles": 0, "quotes": 0}
    if not s_ or s_[2] != "regular session":
        return {}, {}, st
    prices, prev = live.get("prices") or {}, live.get("prev_close") or {}
    upd = str(live.get("updated_at") or "")
    at = upd[11:16] or now.strftime("%H:%M")
    want = _prev_session(day)
    nst = (nightly or {}).get("stocks") or {}
    bars_fn = bars_fn or (lambda sym: daily_bars(sym, data_dir))
    found, livemap = {}, {}
    for s in strong_rows(summary):
        sym = s["symbol"]
        se = season(s, day)
        if not se:
            continue
        p = prices.get(sym)
        q = quotes.get(sym) if isinstance(quotes, dict) else None
        ns = nst.get(sym) or {}
        fo = ns.get("fo")
        vol = q.get("volume") if isinstance(q, dict) else None
        pace = pace_now(ns.get("profile"), vol, now, fo)
        if _num(p):
            livemap[sym] = {"price": p, "pace": rnd(pace, 2), "at": at}
        if se["status"] == "out":
            continue
        st["universe"] += 1
        if not _num(p) or p <= 0:
            continue
        st["priced"] += 1
        st["quotes"] += 1 if q else 0
        st["profiles"] += 1 if ns.get("profile") else 0
        if now > M.continuous_end(day, bool(fo)):
            continue                                       # auction / after the close: nothing new to call
        sigs = []
        try:
            bars = [b for b in bars_fn(sym) if b["date"] < day.isoformat()]
        except Exception:
            bars = []
        pc = prev.get(sym)
        lv = None
        if bars and want and bars[-1]["date"] >= want.isoformat() and _num(pc) and pc > 0 \
                and abs(bars[-1]["c"] / pc - 1) <= PREV_TOL:
            lv = levels(bars)
            st["levels_ok"] += 1
        else:
            st["levels_stale"] += 1
            if bars and want and bars[-1]["date"] >= want.isoformat() and _num(pc) and pc > 0 \
                    and abs(bars[-1]["c"] / pc - 1) > 0.15:
                pace = None                                # a split/bonus today: no volume verdict on old share counts
        hi = max(p, q["high"]) if isinstance(q, dict) and _num(q.get("high")) else p
        op = q.get("open") if isinstance(q, dict) and _num(q.get("open")) and q["open"] > 0 else None
        broke = []
        for k in ALERT_LEVELS:
            L = (lv or {}).get(k)
            if _num(L) and hi > L:
                gap = op is not None and op > L
                broke.append(k)
                sigs.append({"signal": k, "level": rnd(L), "gap": gap, "at": "open" if gap else at})
        if pace is not None and pace >= PACE_X:
            sigs.append({"signal": "vol", "at": at})
        if broke and pace is not None and pace >= COMBO_X:
            sigs.append({"signal": "combo", "at": at, "levels": broke})
        if sigs:
            for x in sigs:
                x.update({"price": p, "pace": rnd(pace, 2)})
            found[sym] = sigs
            livemap[sym]["levels"] = {k: rnd(v) for k, v in (lv or {}).items() if v is not None}
    return found, livemap, st


def _alert_texts(sym, sigs, ctx):
    """(title, body) for one stock's signals of this round (one or several)."""
    se, ns, p, at = ctx["season"], ctx["nightly"], ctx["price"], ctx["at"]
    pace = next((x.get("pace") for x in sigs if x.get("pace") is not None), None)
    lv = [x for x in sigs if x["signal"] in ALERT_LEVELS]
    lv.sort(key=lambda x: ALERT_LEVELS.index(x["signal"]))
    kinds = {x["signal"] for x in sigs}
    stats = [research_line(ns, x["signal"], se["window"]) for x in lv]
    stats = [x for x in stats if x]
    # research-04 (2 Dec 2026) found no break rule that beat random on 2023-26 after costs: every alert stays
    # "untested", with or without a stock's past break counts (facts, not a tested edge).
    tag = "WATCH (untested)"
    parts = []
    if lv:
        groups = []                                    # levels at the same price are named together
        for x in lv:
            g = next((g for g in groups if abs(g[1] - x["level"]) < 1e-6), None)   # same price, even if not adjacent
            if g:
                g[0].append(LEVEL_NAME[x["signal"]])
            else:
                groups.append(([LEVEL_NAME[x["signal"]]], x["level"]))
        names = [(", ".join(g[0][:-1]) + " and " + g[0][-1] if len(g[0]) > 1 else g[0][0]) + f" {rupees(g[1])}" for g in groups]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        gap_all = all(x["gap"] for x in lv)
        parts.append(f"{sym} {'opened above' if gap_all else 'broke'} its {joined}" + (" (gap)" if gap_all else f" at {at}"))
        first = lv[0]
        rel = (p / first["level"] - 1) * 100
        now_txt = (f"now {rupees(p)} ({rel:+.1f}% vs the {LEVEL_NAME[first['signal']]})" if p > first["level"]
                   else f"back below it now at {rupees(p)}")
    else:
        parts.append(f"{sym} volume running {pace:.1f}x normal for this time ({at})")
        now_txt = None
    if lv and pace is not None:
        parts.append(f"volume {pace:.1f}x normal for this time")
    elif lv and "combo" in kinds:
        pass
    parts.append(se["label"])
    if (ctx.get("wf_worked") is False):
        parts.append("✗ failed its latest cycle test" if ctx.get("wf_same_window") is not False
                     else "✗ the cycle method failed its latest test here (on a different window)")
    body = f"{tag} · " + " · ".join(parts) + "."
    if now_txt:
        body += f" {now_txt[0].upper() + now_txt[1:]}."
    if "combo" in kinds and not lv:
        body = (f"{tag} · {sym} volume now {pace:.1f}x normal for this time ({at}) after breaking a level earlier today "
                f"({', '.join(LEVEL_NAME[k] for k in next(x for x in sigs if x['signal'] == 'combo')['levels'])}) · "
                f"{se['label']}.")
    if stats:
        body += " " + "; ".join(s_[0].upper() + s_[1:] for s_ in stats) + "."
    body += " Not a buy signal on its own."
    if lv:
        extra = f" (+{len(lv) - 1} more)" if len(lv) > 1 else ""
        hot = " + volume" if pace is not None and pace >= COMBO_X else ""
        title = f"👀 {sym} {'opened above' if all(x['gap'] for x in lv) else 'broke'} its {LEVEL_NAME[lv[0]['signal']]}{extra}{hot} · {tag.replace(' (untested)', ', untested')}"
    elif "vol" in kinds:
        title = f"👀 {sym} volume {pace:.1f}x normal · {tag.replace(' (untested)', ', untested')}"
    else:
        title = f"👀 {sym} level + volume {pace:.1f}x · {tag.replace(' (untested)', ', untested')}"
    return title, body


def live_alerts(summary, live, nightly, now, quotes=None, data_dir=None, bars_fn=None):
    """notify.py entry point: ([(key, title, body, priority, tags)], detections, livemap, status).
    One alert per stock and signal; notify.py drops those already sent today and merge_round() joins one stock's
    new ones into a single ping."""
    if quotes is None:
        quotes = read_quotes(str(live.get("updated_at") or ""))
    _base_fn, _memo = bars_fn or (lambda sym: daily_bars(sym, data_dir)), {}
    def bars_fn(sym):                                  # one read per stock per round (levels and Stoch RSI share it)
        if sym not in _memo:
            _memo[sym] = _base_fn(sym)
        return _memo[sym]
    found, livemap, st = live_signals(summary, live, quotes, nightly, now, data_dir, bars_fn)
    rows = {s["symbol"]: s for s in strong_rows(summary)}
    nst = (nightly or {}).get("stocks") or {}
    at = str(live.get("updated_at") or "")[11:16] or now.strftime("%H:%M")
    out = []
    INFO.clear()
    for sym, sigs in found.items():
        ctx = {"season": season(rows[sym], now.date()), "nightly": nst.get(sym) or {}, "price": sigs[0]["price"],
               "at": at, "wf_worked": rows[sym].get("wf_worked"),
               "wf_same_window": rows[sym].get("wf_same_window")}
        for x in sigs:
            key = f"sig:{sym}:{x['signal']}"
            INFO[key] = (sym, x, ctx)
            title, body = _alert_texts(sym, [x], ctx)
            out.append((key, title, body, 3, "eyes"))
    try:                                               # Stoch RSI dips: their own alerts, a fault costs only these
        sk, st2 = stoch_signals(summary, live, now, bars_fn)
        st.update(st2)
        for sym, x in sk.items():
            livemap.setdefault(sym, {"price": x["price"], "at": x["at"]})["stoch"] = x
            if x["signal"]:
                r_ = rows[sym]
                x_ = r_.get("exit") if isinstance(r_.get("exit"), int) and 1 <= r_.get("exit") <= 12 else (r_["entry"] - 1 + r_["hold"]) % 12 + 1
                lab_ = f"in season ({MONTHS[r_['entry'] - 1]}–{MONTHS[x_ - 1]})"
                try:                                   # a bad nightly record costs its sentence, not every stock's alert
                    a_ = _stoch_alert(sym, x, lab_, ((nst.get(sym) or {}).get("stoch") or {}).get("hist"))
                except Exception:
                    a_ = _stoch_alert(sym, x, lab_)
                out.append(a_)
    except Exception as e:
        st["stoch_failed"] = True                      # notify.py counts it like any other check that raised
        print(f"::warning::Stoch RSI dip check skipped this round ({type(e).__name__})")
    return out, found, livemap, st


def merge_round(new):
    """One ping per stock per round: a stock's new sig:* alerts become one alert whose key lists them; returns
    (alerts, {merged key: member keys}) for notify.py's delivered-members bookkeeping."""
    by = {}
    for a in new:
        if a[0].startswith("sig:") and a[0] in INFO:
            by.setdefault(INFO[a[0]][0], []).append(a)
    members, first = {}, {}
    for sym, group in by.items():
        if len(group) < 2:
            continue
        sigs = [INFO[a[0]][1] for a in group]
        ctx = INFO[group[0][0]][2]
        title, body = _alert_texts(sym, sigs, ctx)
        key = f"sig:{sym}:" + "+".join(x["signal"] for x in sigs)
        members[key] = [a[0] for a in group]
        first[group[0][0]] = (key, title, body, 3, "eyes")
    gone = {k for v in members.values() for k in v}
    out = []
    for a in new:                                    # the merged alert takes its first member's place
        if a[0] in first:
            out.append(first[a[0]])
        elif a[0] not in gone:
            out.append(a)
    return out, members


# ── intraday: today's record (private) ───────────────────────────────────────
def _merge_today(old, today, found, livemap, st, now):
    doc = old if isinstance(old, dict) and old.get("date") == today else {"date": today, "signals": [], "live": {}}
    have = {(x.get("symbol"), x.get("signal")) for x in doc.get("signals") or [] if isinstance(x, dict)}
    sigs = [x for x in doc.get("signals") or [] if isinstance(x, dict)]
    for sym, lst in found.items():
        for x in lst:
            if (sym, x["signal"]) not in have:
                sigs.append(dict(x, symbol=sym, first_seen=now.strftime("%H:%M")))
                have.add((sym, x["signal"]))
    doc["signals"] = sigs
    sk = [x for x in doc.get("stoch") or [] if isinstance(x, dict)]          # Stoch RSI dips: first sighting kept
    have_k = {(x.get("symbol"), x.get("signal")) for x in sk}
    for sym, lm in livemap.items():
        x = lm.get("stoch") if isinstance(lm, dict) else None
        if isinstance(x, dict) and x.get("signal") and (sym, x["signal"]) not in have_k:
            sk.append(dict(x, symbol=sym, first_seen=now.strftime("%H:%M")))
            have_k.add((sym, x["signal"]))
    doc["stoch"] = sk
    lv = doc.get("live") if isinstance(doc.get("live"), dict) else {}
    lv.update(livemap)
    doc["live"] = lv
    doc["status"] = st
    doc["updated_at"] = now.strftime("%Y-%m-%d %H:%M IST")
    doc["note"] = ("WATCH signals, untested (research-04 found no break rule that beat random); not buy signals. "
                   "pace = today's volume / the "
                   "stock's usual volume by this time of day.")
    return doc


def record_today(priv, found, livemap, st, now):
    """Keep today's detections (first-seen times) on the runner and in the private repo: written when a new signal
    appears, else at most every RECORD_EVERY seconds. Never raises."""
    today = now.date().isoformat()
    try:
        loc = json.load(open(LOCAL_TODAY))
    except (OSError, ValueError):
        loc = {}
    if not isinstance(loc, dict) or loc.get("date") != today:
        loc = {"date": today, "signals": [], "live": {}, "_written": 0}
    n0 = len(loc.get("signals") or []) + len(loc.get("stoch") or [])
    loc = _merge_today(loc, today, found, livemap, st, now)
    new_sig = len(loc["signals"]) + len(loc.get("stoch") or []) > n0
    due = new_sig or now.timestamp() - float(loc.get("_written") or 0) >= RECORD_EVERY
    wrote = False
    if due and priv is not None and getattr(priv, "ok", False):
        try:
            old, sha = priv.get_json(TODAY_PATH, None)
            doc = _merge_today(old if isinstance(old, dict) else None, today, {}, {}, st, now)
            have = {(x.get("symbol"), x.get("signal")) for x in doc["signals"]}
            doc["signals"] += [x for x in loc["signals"] if (x.get("symbol"), x.get("signal")) not in have]
            have_k = {(x.get("symbol"), x.get("signal")) for x in doc.get("stoch") or []}
            doc["stoch"] = (doc.get("stoch") or []) + [x for x in loc.get("stoch") or [] if (x.get("symbol"), x.get("signal")) not in have_k]
            doc["live"].update(loc.get("live") or {})
            priv.put_json(TODAY_PATH, doc, f"cycle signals {today}", sha, retries=1)
            loc["signals"] = doc["signals"]
            loc["stoch"] = doc["stoch"]
            loc["_written"] = now.timestamp()
            wrote = True
        except Exception as e:
            print(f"::warning::cycle signals record not saved ({type(e).__name__})")
    try:
        with open(LOCAL_TODAY + ".tmp", "w") as f:
            json.dump(loc, f)
        os.replace(LOCAL_TODAY + ".tmp", LOCAL_TODAY)
    except OSError:
        pass
    return wrote


NIGHTLY_CACHE = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "cycle-signals-nightly.json")


def nightly_doc(priv, now, max_age=1800):
    """The nightly market/cycle_signals.json, cached on the runner for max_age seconds; None if unavailable."""
    try:
        c = json.load(open(NIGHTLY_CACHE))
        # today's file (levels_for = today) is built once a night: keep it for the runner's day; refetch only a
        # failed or older read, every max_age (no routine private read in the 15:10-15:30 buy-at-close rounds)
        if c.get("_day") == now.date().isoformat() and (now.timestamp() - float(c.get("_fetched", 0)) < max_age
                                                        or (c.get("doc") or {}).get("levels_for") == c.get("_day")):
            return c.get("doc")
    except (OSError, ValueError, AttributeError):
        pass
    doc, box = None, {}

    def _get():
        try:
            box["doc"] = priv.get_json(OUT_PATH, None)[0]
        except Exception as e:
            box["err"] = type(e).__name__
    import threading   # a time limit: this read comes before the round's alerts are sent (review: live)
    th = threading.Thread(target=_get, daemon=True)
    th.start()
    th.join(20)
    if "doc" in box:
        doc = box["doc"]
    else:
        print(f"::warning::cycle signals file not readable ({box.get('err', 'no answer in 20 s')})")
    if not isinstance(doc, dict):
        doc = None
    try:
        with open(NIGHTLY_CACHE, "w") as f:
            json.dump({"_fetched": now.timestamp(), "_day": now.date().isoformat(), "doc": doc}, f)
    except OSError:
        pass
    return doc


# ── nightly build ────────────────────────────────────────────────────────────
def profile_from_minutes(days, fo):
    """days: [(date, cleaned minute day)] newest last. -> {cum: 25 values or None, sessions, fo}."""
    import numpy as np
    import market_session as M
    cols = [[] for _ in range(NB)]
    used = 0
    for d, A in days[-PROFILE_N:]:
        day = dt.date.fromisoformat(d)
        s = M.session(day)
        if not s or s[2] != "regular session" or A is None or A.get("n", 0) < 60 or A.get("last") is None:
            continue
        end_i = _minute_index(day, M.continuous_end(day, bool(fo)))
        if end_i is None or A["last"] < end_i - 16:
            continue                                       # stopped trading well before its close: incomplete
        cs = np.cumsum(np.asarray(A["volume"], float))
        used += 1
        for b in range(NB):
            if BUCKET * (b + 1) <= end_i:
                cols[b].append(float(cs[BUCKET * (b + 1) - 1]))
    cum = [rnd(float(np.median(c)), 0) if len(c) >= PROFILE_MIN else None for c in cols]
    return {"cum": cum, "sessions": used, "bucket_min": BUCKET} if any(v is not None for v in cum) else None


def detect_fo(days, prev_fo=None):
    """F&O-eligible? From closing-auction days (3 Aug - 4 Dec 2026): the last candle 15:14 on most of them. Falls back
    to the previous file's flag when the window has fewer than 3 such days."""
    import market_session as M
    a = b = 0
    for d, A in days:
        day = dt.date.fromisoformat(d)
        e_fo, e_all = M.continuous_end(day, True), M.continuous_end(day, False)
        if not e_fo or not e_all or e_fo >= e_all or not A or A.get("n", 0) < 60 or A.get("last") is None:
            continue
        i = _minute_index(day, e_fo) - 1
        if A["last"] == i:
            a += 1
        elif A["last"] >= i + 6:
            b += 1
    if a + b >= 3:
        return a > b
    return prev_fo if isinstance(prev_fo, bool) else None


def build_stock(sym, row, as_of, public, nifty, minutes, dh, dk, bars, prev, research, next_day):
    import stock_snapshot as SS
    status = {}
    rep = SS.analyse_symbol(sym, as_of, 3, public, nifty, minutes, dh, status, dk)
    out = {"symbol": sym, "grade": row.get("grade"), "entry": row.get("entry"), "exit": row.get("exit"),
           "hold": row.get("hold"), "wf_worked": row.get("wf_worked"),
           "notes": [x["text"][:200] for x in status.get(sym, [])][:6]}
    se = season(row, next_day)
    out["season"] = se
    bars = [b for b in bars if b["date"] <= as_of]
    out["levels_as_of"] = bars[-1]["date"] if bars else None
    out["levels_for"] = next_day.isoformat()
    lv = levels(bars)
    close = bars[-1]["c"] if bars else None
    out["close"] = rnd(close)
    out["levels"] = {k: rnd(v) for k, v in lv.items()}
    out["dist_pct"] = {k: dist_pct(v, close) for k, v in lv.items()}
    out["breaks"] = recent_breaks(bars)
    try:                                               # Stoch RSI (40/60) at the last close, and whether the stock is in season
        out["stoch"] = stoch_nightly(bars)
        if out["stoch"]:
            out["stoch"]["in_season"] = in_season(row, next_day)
            out["stoch"]["hist"] = stoch_history(bars, row)
    except Exception:
        out["stoch"] = None
    try:                                               # range map: a fault costs only this stock's block
        out["range"] = range_state(bars)
    except Exception:
        out["range"] = None
    sess = rep.get("sessions") or []
    if sess:
        c = sess[-1].get("context") or {}
        out["ind"] = {k: c.get(k) for k in ("rsi14", "bb_width_pct", "bb_width_pctile_6m", "bb_squeeze", "ema20", "ema50",
                                            "close_vs_ema20_pct", "close_vs_ema50_pct", "above_ema20", "above_ema50",
                                            "ema20_above_ema50", "ret_5d_pct", "rs_vs_nifty_5d_pp", "rs_vs_nifty_20d_pp")}
        out["ind"]["date"] = sess[-1]["date"]
    else:
        out["ind"] = None
    vdays = []
    for x in sess:
        m = x.get("minute") or {}
        vdays.append({"date": x["date"], "ratio": x.get("volume_vs_avg20"), "ret_pct": x.get("pct_change"),
                      "close_vs_vwap_pct": m.get("close_vs_vwap_pct"), "source": x.get("volume_source"),
                      "baseline": x.get("volume_baseline_source")})
    out["volume"] = {"days": vdays, "last_ratio": vdays[-1]["ratio"] if vdays else None}
    acc = [v for v in vdays if _num(v["ratio"]) and v["ratio"] >= ACC_X and _num(v["ret_pct"]) and abs(v["ret_pct"]) < ACC_RET
           and _num(v["close_vs_vwap_pct"]) and v["close_vs_vwap_pct"] > 0 and not rep.get("ca_events_recent")]
    out["accumulation"] = {"flag": bool(acc), "date": acc[-1]["date"] if acc else None,
                           "ratio": acc[-1]["ratio"] if acc else None} if vdays else {"flag": None}
    ca = max(CA_DATES.get(sym) or [""])           # share counts change at a split/bonus: no profile across it
    days = sorted((d, A) for d, A in minutes.items() if ca <= d <= as_of)
    fo = detect_fo(days, (prev or {}).get("fo"))
    out["fo"] = fo
    out["profile"] = profile_from_minutes(days, fo)
    r = (research or {}).get("per_stock", {}).get(sym)
    out["research"] = r or None
    return out


NIFTY_PROXY = "NIFTYBEES"   # Nifty 50 ETF: its daily bar comes with the stocks' in the same OHLC refresh


def nifty_with_proxy(nifty, etf):
    """The Nifty 50 series with the sessions the index file lacks (index_collect runs hours late or skips a day)
    filled from the ETF's change: close[d] = close[prev] x etf[d] / etf[prev], prev = the session before with both.
    1-day tracking gap 2020-2026: median 0.08 pp, p95 0.3 pp. -> (series, filled dates); the input if nothing to fill."""
    if not nifty or not etf or not nifty["dates"]:
        return nifty, []
    import numpy as np
    have = {d: float(c) for d, c in zip(nifty["dates"], nifty["C"])}
    ec = {d: float(c) for d, c in zip(etf["dates"], etf["C"])}
    first, filled, prev = nifty["dates"][0], [], None
    for d in sorted(set(have) | {x for x in ec if x > first}):
        if d not in have and prev is not None and d in ec and ec.get(prev, 0) > 0:
            have[d] = have[prev] * ec[d] / ec[prev]
            filled.append(d)
        if d in have and d in ec:
            prev = d
    if not filled:
        return nifty, []
    ds = sorted(have)
    c = np.array([have[d] for d in ds])
    return {"dates": ds, "O": c, "H": c, "L": c, "C": c}, filled


# ── Turning-point watch (research-06, 24 Dec 2026). The owner: "add volume analysis along with Stoch rsi or more
# indicators as deemed fit to find the turning point for any stock". 2,560 combinations of 26 price and turnover
# conditions were tested on every liquid main-board stock (picked on 2015-2022, judged on 2023-2026, after costs).
# Nothing was proven. The best survivor, shown here with that record, is: RSI 14 below 30, close 30% or more below
# the 60-session high, and a hammer candle. Display only: no alert, no buy signal. The public bars carry no
# turnover, so "liquid" is a market value of TURN_MIN_MCAP crore or more (the study used turnover): an approximation.
TURN_MIN_MCAP = 1000.0
TURN_MAX = 400                                        # a crash day had about 310: keep them all, so a stock the owner holds is never cut
TURN_RECORD = {"study": "research-06", "tested_to": "2026-12-18", "rule": "+10% target / -7% stop within 20 sessions",
               "oos_trades": 459, "oos_net_pct": 1.05, "oos_win_pct": 51.6, "oos_net_each_day_once_pct": 0.05,
               "oos_net_without_two_best_days_pct": 0.0, "proven": False}


def turn_state(bars):
    """bars = daily_bars() rows [{date, o, h, l, c}] oldest first -> the three research-06 conditions at the last close
    (the same arithmetic as scripts/turn_study.py: Wilder RSI 14; highest high of 60 sessions with today; hammer =
    lower wick at least twice the body, close in the top 40% of a range at least 0.8x the 14-session average true
    range of the sessions before). None when there are too few bars or a price is missing."""
    try:
        o = [float(b["o"]) for b in bars]; h = [float(b["h"]) for b in bars]
        l = [float(b["l"]) for b in bars]; c = [float(b["c"]) for b in bars]
    except (KeyError, TypeError, ValueError):
        return None
    n = len(c)
    if n < 251 or min(min(o[-80:]), min(l[-80:]), min(c[-80:])) <= 0:      # 250 sessions before today, as the study
        return None
    ag = al = None
    for i in range(1, n):                              # Wilder smoothing from the first change (as ewm, adjust=False)
        d = c[i] - c[i - 1]
        g, ls = (d if d > 0 else 0.0), (-d if d < 0 else 0.0)
        ag, al = (g, ls) if ag is None else (ag + (g - ag) / 14.0, al + (ls - al) / 14.0)
    rsi = (100.0 if ag > 0 else 50.0) if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    hi60 = max(h[-60:])
    trs = [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(n - 15, n - 1)]
    atr = sum(trs) / 14.0
    rng = h[-1] - l[-1]
    pos = (c[-1] - l[-1]) / rng if rng > 0 else 0.5
    ham = rng > 0 and (min(o[-1], c[-1]) - l[-1]) >= 2 * abs(c[-1] - o[-1]) and pos >= 0.6 and rng >= 0.8 * atr
    return {"date": bars[-1]["date"], "close": c[-1], "rsi14": rsi, "below_high_pct": (1 - c[-1] / hi60) * 100.0,
            "sold": rsi < 30 and c[-1] <= 0.7 * hi60, "hammer": bool(ham)}


def turn_watch(data_dir, as_of):
    """Every public daily-bar file -> the stocks that are heavily sold at the as_of close (RSI 14 under 30 and 30% or
    more under the 60-session high), those with the hammer first. Counts say how many were looked at."""
    out = {"as_of": as_of, "record": TURN_RECORD, "min_mcap_cr": TURN_MIN_MCAP, "checked": 0, "stale": 0,
           "no_mcap": 0, "gap_skipped": 0, "signal": [], "sold": [], "more": 0}
    try:
        import cycles as C
        caps = (C.load_json(os.path.join(data_dir, "market_caps.json"), {}) or {}).get("caps") or {}
        meta = C.load_json(os.path.join(data_dir, "symbols_meta.json"), {}) or {}
        folder = os.path.join(data_dir, "backtest", "raw_ohlc")
        names = sorted(f[:-5] for f in os.listdir(folder) if f.endswith(".json"))
    except Exception:
        out["failed"] = True
        return out
    keep = dict(CA_DATES)                              # daily_bars notes ex-dates there: leave the cycle stocks' as they were
    for sym in names:
        m = meta.get(sym) if isinstance(meta.get(sym), dict) else {}
        if m.get("is_etf") or m.get("is_etf_nse"):
            continue
        cap = caps.get(sym) if isinstance(caps.get(sym), dict) else {}
        mc = cap.get("mcap_cr")
        if not isinstance(mc, (int, float)):
            out["no_mcap"] += 1
            continue
        if mc < TURN_MIN_MCAP:
            continue
        try:
            bars = [b for b in daily_bars(sym, data_dir) if b["date"] <= as_of]       # cleaned, split/bonus-adjusted
            if not bars or bars[-1]["date"] != as_of:
                out["stale"] += 1
                continue
            st = turn_state(bars)
        except Exception:
            st = None
        if not st or st["close"] < 20:
            continue
        if any(bars[i]["o"] < 0.785 * bars[i - 1]["c"] for i in range(max(1, len(bars) - 60), len(bars))):
            out["gap_skipped"] += 1                    # a one-night fall past the circuit limits: a split, bonus or demerger
            continue                                   # the adjuster missed, not a sold-off stock (the study adjusted such nights instead)
        out["checked"] += 1
        if st["sold"]:
            row = {"symbol": sym, "close": rnd(st["close"]), "rsi14": rnd(st["rsi14"], 1), "below_high_pct": rnd(st["below_high_pct"], 1)}
            out["signal" if st["hammer"] else "sold"].append(row)
    CA_DATES.clear(); CA_DATES.update(keep)
    for k in ("signal", "sold"):
        out[k].sort(key=lambda x: -x["below_high_pct"])
    out["more"] = max(0, len(out["sold"]) - TURN_MAX)
    out["sold"] = out["sold"][:TURN_MAX]
    return out


# ── Range map (research-07, owner 26 Dec 2026: "build the range map for all in-season stocks and add it to the Cycles
# tab"). It DESCRIBES the range a stock is trading in and the closes that would end it. No signal, no alert: the study
# found no edge in it (RANGE_RECORD). Settings frozen on five stocks' 2020-2023 seasons; run from the first bar on.
#   A range is recognised on a session when, over the last RG_N sessions (all after the last break day: that day's jump
#   is not part of the range), neither the highest high nor the lowest low was made in the last RG_K sessions and the
#   height is at most RG_CAP x ATR. Top and bottom then stay fixed.
#   It ends on the first close more than RG_BUF x ATR (of the day it was recognised) outside: a step-up or a step-down.
# A one-day fall of more than 30% on the adjusted bars (a demerger the adjuster could not see, or a crash) ends a range
# without counting as a step-down, and everything restarts there.
RG_N, RG_K, RG_CAP, RG_BUF, RG_BACK, RG_MIN = 15, 3, 5.0, 0.25, 20, 20


def range_boxes(bars):
    """Every range of daily_bars() rows, oldest first. Uses no later bar at any point.
    {start, known: bar indexes; lo, hi, up, dn, atr; dir: 1 / -1 / 0 still open / None ended by a >30% fall; brk: index or None}
    -> (ranges, ATR at the last bar)"""
    out, cur, s, a, k = [], None, -1, None, 0          # s = the last bar that can not be part of the next range
    for t, b in enumerate(bars):
        pc = bars[t - 1]["c"] if t else None
        if t and b["c"] < ST_GAP_RATIO * pc:
            if cur:
                cur["dir"], cur["brk"], cur = None, t, None
            s, a, k = t - 1, None, 0
        k += 1
        tr = b["h"] - b["l"] if a is None else max(b["h"], pc) - min(b["l"], pc)
        a = tr if a is None else a + (tr - a) / min(ATR_N, k)
        if cur:
            if b["c"] > cur["up"] or b["c"] < cur["dn"]:
                cur["dir"], cur["brk"], cur, s = (1 if b["c"] > cur["up"] else -1), t, None, t
            continue
        i = t - RG_N + 1
        if i <= s:
            continue
        H, L = [x["h"] for x in bars[i:t + 1]], [x["l"] for x in bars[i:t + 1]]
        hi, lo = max(H), min(L)
        if RG_N - 1 - H.index(hi) < RG_K or RG_N - 1 - L.index(lo) < RG_K or hi <= lo or hi - lo > RG_CAP * a:
            continue
        while i - 1 > s and lo <= bars[i - 1]["c"] <= hi:
            i -= 1
        cur = {"start": i, "known": t, "lo": lo, "hi": hi, "up": hi + RG_BUF * a, "dn": lo - RG_BUF * a, "atr": a, "dir": 0, "brk": None}
        out.append(cur)
    return out, a


def _range_back(bars, q):
    """Index of the first close back past the edge the price broke out of (any time since), or None."""
    e = q["hi"] if q["dir"] > 0 else q["lo"]
    return next((i for i in range(q["brk"] + 1, len(bars)) if (bars[i]["c"] < e if q["dir"] > 0 else bars[i]["c"] > e)), None)


def range_state(bars):
    """Where the last close stands. None under RG_MIN bars. state: "inside" | "up" | "down" (low/high are then the range
    it left; n its sessions) | "none" (no range recognised yet, or none since the gap day)."""
    if not bars or len(bars) < RG_MIN:
        return None
    B, atr = range_boxes(bars)
    n, c, w = len(bars), bars[-1]["c"], bars[-10:]
    out = {"date": bars[-1]["date"], "close": rnd(c), "atr_pct": rnd(atr / c * 100), "lo10": rnd(min(b["l"] for b in w)), "hi10": rnd(max(b["h"] for b in w)),
           "state": "none"}
    q = B[-1] if B else None
    g = next((i for i in range(n - 1, 0, -1) if bars[i]["c"] < ST_GAP_RATIO * bars[i - 1]["c"]), None)
    if g is not None and (q is None or q["known"] < g):
        out["gap"] = bars[g]["date"]
        return out
    if q:
        end = n if q["dir"] == 0 else q["brk"]
        out.update({"low": rnd(q["lo"]), "high": rnd(q["hi"]), "n": end - q["start"], "since": bars[q["start"]]["date"]})
        if q["dir"] == 0:
            out.update({"state": "inside", "pos": rnd((c - q["lo"]) / (q["hi"] - q["lo"])), "up": rnd(q["up"]), "dn": rnd(q["dn"])})
        else:
            j, e = _range_back(bars, q), q["hi"] if q["dir"] > 0 else q["lo"]
            out.update({"state": "up" if q["dir"] > 0 else "down", "brk": bars[q["brk"]]["date"], "ago": n - 1 - q["brk"],
                        "pct": rnd((bars[q["brk"]]["c"] / e - 1) * 100, 1), "back": bars[j]["date"] if j is not None else None})
    m = next((i for i in range(len(B) - 1, -1, -1) if B[i]["dir"] == 1 and (g is None or B[i]["brk"] > g)), None)
    if m is not None:                                  # the last step-up, which may be older than the current range
        u = B[m]
        j, x = _range_back(bars, u), B[m + 1] if m + 1 < len(B) else None
        out["step"] = {"date": bars[u["brk"]]["date"], "top": rnd(u["hi"]), "pct": rnd((bars[u["brk"]]["c"] / u["hi"] - 1) * 100, 1),
                       "back": bars[j]["date"] if j is not None else None,
                       "next": rnd(((x["lo"] + x["hi"]) / (u["lo"] + u["hi"]) - 1) * 100, 1) if x else None}   # middle to middle
    return out


# The tested record, computed 26 Dec 2026 (build-rm/record.py) on daily bars to 23 Dec 2026 (four stocks: 24 Dec) with this detector: the 143
# STRONG stocks of that day, sessions of their season (entry month to sell month), seasons starting 2024 or later (421
# stock-seasons; the settings never saw them). 1,652 ranges, 1,632 breaks, 998 step-ups with RG_BACK sessions after them.
# NOT unseen: which stocks are STRONG and which months are their season were chosen on history that includes these years,
# which favours breaks up (62% up in season, 35% up in the same stocks' other months). In the five study stocks: 30 up, 24 down.
# chance_*: the same seasons with their own days in random order (100 shuffles, so the season's rise is kept): 62.8% up (middle 95%:
# 61.3 to 64.6), 63.4% of step-ups back (60.7 to 66.0); 5-day blocks 62.0% and 62.7%. So 61.8% and 60.9% are what chance gives.
# then_*: no hindsight: the 68 stocks the method graded STRONG on prices to Nov 2025 (cycles.py out_of_sample), next season, months fixed then.
RANGE_RECORD = {"study": "research-07", "tested_to": "2026-12-23", "seasons_from": 2024, "stocks": 143, "seasons": 421,
                "up": 1009, "down": 623, "off_up": 381, "off_down": 709,             # off_: the same stocks out of season
                "step_ups": 998, "back": 608, "back_days": RG_BACK,                   # closed back below the old top within 20 sessions
                "width_atr": 3.86, "late": 16, "left": 9,                             # medians: height in ATR; sessions old when recognised; sessions it then lasted
                "chance_up": 63, "chance_back": 63, "then_stocks": 68, "then_fit": "2025-11", "then_up": 125, "then_down": 123,
                "low_days": 7889, "low_under": 60.8, "proven": False}                 # % of days in a range's bottom third followed by a price below its low within 10 sessions


def range_moderate(summary_doc, as_of, data_dir):
    """{symbol: range_state} for the MODERATE cycle stocks, which are not in doc["stocks"] (levels and alerts are for
    STRONG only): the owner holds some. A stock that fails is left out."""
    out, keep = {}, dict(CA_DATES)                     # daily_bars notes ex-dates there: leave the STRONG stocks' as they were
    for s in (summary_doc or {}).get("stocks") or []:
        if not isinstance(s, dict) or s.get("grade") != "MODERATE" or not isinstance(s.get("symbol"), str):
            continue
        try:
            st = range_state([b for b in daily_bars(s["symbol"], data_dir) if b["date"] <= as_of])
        except Exception:
            st = None
        if st:
            out[s["symbol"]] = st
    CA_DATES.clear(); CA_DATES.update(keep)
    return out


def build(summary_doc, as_of, src, data_dir, prev_doc=None, research=None):
    import stock_snapshot as SS
    rows = strong_rows((summary_doc or {}).get("stocks"))
    syms = [s["symbol"] for s in rows]
    publics = {s: SS.load_public(os.path.join(data_dir, "backtest", "raw_ohlc", f"{s}.json")) for s in syms}
    nifty_raw = SS.load_public(os.path.join(data_dir, "backtest", "raw_indices", "Nifty_50.json"))
    nifty, proxied = nifty_with_proxy(nifty_raw, SS.load_public(os.path.join(data_dir, "backtest", "raw_ohlc",
                                                                              f"{NIFTY_PROXY}.json")))
    counts = {"minute_day_files": 0, "minute_month_files": 0, "daily_history_rows": 0, "minute_days_missing": 0,
              "daily_kite_files": 0, "daily_kite_rows": 0}
    general = []
    if as_of in proxied:
        general.append({"level": "note", "text": f"Nifty 50 for {as_of} not in the index file yet: relative strength "
                                                 f"uses {NIFTY_PROXY}'s change for {sum(1 for d in proxied if d > nifty_raw['dates'][-1])} "
                                                 "session(s); rebuilt when the index lands"})
    have = [s for s in syms if publics.get(s) is not None]
    minutes, dh, dk = SS.collect(src, have, publics, as_of, 3, True, counts, general) if have else ({}, {}, {})
    import market_session as M
    nxt = dt.date.fromisoformat(as_of) + dt.timedelta(days=1)
    for _ in range(15):
        if M.session(nxt) and nxt.weekday() < 5:
            break
        nxt += dt.timedelta(days=1)
    prev_st = (prev_doc or {}).get("stocks") or {}
    stocks, missing = {}, []
    for row in rows:
        sym = row["symbol"]
        if publics.get(sym) is None:
            missing.append(sym)
            stocks[sym] = {"symbol": sym, "grade": "STRONG", "season": season(row, nxt), "notes": ["no public daily bars"]}
            continue
        try:
            stocks[sym] = build_stock(sym, row, as_of, publics[sym], nifty, minutes.get(sym, {}), dh.get(sym, {}),
                                      dk.get(sym, {}), daily_bars(sym, data_dir), prev_st.get(sym), research, nxt)
        except Exception as e:
            missing.append(sym)
            stocks[sym] = {"symbol": sym, "grade": "STRONG", "season": season(row, nxt), "notes": [f"failed ({type(e).__name__})"]}
    pooled = (research or {}).get("pooled") or None
    n_min = sum(1 for s in have if as_of in (minutes.get(s) or {}))
    doc = {"generated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "as_of": as_of,
           "levels_for": nxt.isoformat(), "version": 1,
           "minute_as_of_ok": bool(have) and n_min >= 0.8 * len(have),
           "nifty_as_of_ok": bool(nifty_raw) and as_of in nifty_raw["dates"],   # the index itself (the skip needs it)
           "nifty_proxy_dates": [d for d in proxied if d <= as_of][-5:],
           "research": {"available": bool(research), "files": (research or {}).get("files") or [], "pooled": pooled},
           "data_status": {"general": general, "stocks_failed": len(missing), "counts": counts},
           "definitions": {"levels": "sessions before the day, split/bonus-adjusted (cycles.py); h20/h55/h52w = highest high "
                                     "of 20/55/250 sessions; res = tested resistance (research-04 RES); base = tight-base top",
                           "pace": "today's cumulative volume / profile.cum interpolated at the time; profile.cum = median "
                                   "cumulative 1-minute volume at each 15-minute bucket end (09:30 .. 15:30) over the last 20 "
                                   "sessions that reached it",
                           "accumulation": "any of the last 3 sessions: volume >= 3x 20-session average, |return| < 1%, "
                                           "close above VWAP",
                           "breaks": "last 10 sessions, first day of each run above a level; held = every close since above it",
                           "season": "buy window = month before the buy month, the buy month, first 10 days after"},
           "stocks": stocks}
    try:                                               # research-06: heavily sold stocks and the hammer among them
        doc["turn"] = turn_watch(data_dir, as_of)
    except Exception as e:
        doc["turn"] = {"as_of": as_of, "failed": True}
        print(f"::warning::turning-point watch not built ({type(e).__name__})")
    doc["range_record"] = RANGE_RECORD
    try:                                               # range map of the MODERATE stocks (the STRONG ones carry theirs above)
        doc["range_moderate"] = range_moderate(summary_doc, as_of, data_dir)
    except Exception as e:
        doc["range_moderate"] = {}
        print(f"::warning::range map of the MODERATE stocks not built ({type(e).__name__})")
    return doc, counts, len(missing)


def as_of_date(summary_doc, data_dir, end=None):
    """The last session with daily bars for most STRONG stocks (<= end)."""
    import collections
    import cycles as C
    cnt = collections.Counter()
    for s in strong_rows((summary_doc or {}).get("stocks"))[:40]:
        raw = C.load_json(os.path.join(data_dir, "backtest", "raw_ohlc", f"{s['symbol']}.json"), []) or []
        ds = [str(b.get("date"))[:10] for b in raw if isinstance(b, dict) and b.get("date")]
        ds = [d for d in ds if not end or d <= end]
        if ds:
            cnt[max(ds)] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def research_shas(priv):
    """{file name: blob sha} of the research-04 outputs in the private repo ({} if none / unreadable)."""
    import urllib.error, urllib.request
    from private_repo import PrivateRepo
    try:   # _req: the key never follows a redirect to another address
        with urllib.request.urlopen(PrivateRepo._req(priv.base + R04_DIR, priv.hdr), timeout=60) as r:
            got = json.load(r)
    except (urllib.error.URLError, ValueError, OSError):
        return {}
    return {x["name"]: x.get("sha") for x in got if isinstance(x, dict)
            and x.get("name") in ("per_stock.csv", "per_stock.csv.gz", "breakouts.csv")} if isinstance(got, list) else {}


# ── alert track record (owner, 23 Dec 2026: "a track record for every alert type") ─────────────────────────────
# Every phone alert about a cycle stock is already kept by notify.py, one key a day, in the private
# notify/state-YYYY-MM.json. The nightly run reads those keys back and writes, per alert type, what the stock did
# next: from the close of the alert's day to the close 5 and 10 sessions later, after REC_COST% costs, beside the
# average STRONG stock that could get alerts that day (universe(): buy window to sell month). A repeat of the same
# alert on the same stock inside a counted window is left out: one move, not several. The alert's own time and price are
# not on record, so the day's close stands in for the entry: a record of what followed, not a tested trading rule.
REC_PATH = "market/alert_record.json"
REC_FROM = "2026-11"                                  # the first month notify.py kept its state
REC_COST = 0.34
REC_LABEL = {"sig:h20": "Broke its 20-day high", "sig:h55": "Broke its 55-day high", "sig:h52w": "Broke its 52-week high",
             "sig:res": "Broke tested resistance", "sig:vol": "Volume 3x+ its usual", "sig:combo": "Level break with 2x volume",
             "dip-early": "Down 3%+ in the day (heads-up)", "dip-close": "Down 3%+ near the close",
             "dip3-close": "Down 5-12% over 3 days", "stk:live": "Stoch RSI below 2 in the day", "stk:close": "Stoch RSI closed below 2 (sent next session)"}


def alert_events(states):
    """{(day, type, symbol)} from notify.py's monthly state files (each {"YYYY-MM-DD": [alert keys], ...})."""
    out = set()
    for doc in states:
        if not isinstance(doc, dict):
            continue
        for day, keys in doc.items():
            if not (isinstance(day, str) and len(day) == 10 and day[4] == "-" and isinstance(keys, list)):
                continue
            for k in keys:
                p = str(k).split(":")
                if len(p) < 2 or p[1] == "batch" or not p[1]:
                    continue
                if p[0] == "sig" and len(p) >= 3:
                    for g in p[2].split("+"):
                        if f"sig:{g}" in REC_LABEL:
                            out.add((day, f"sig:{g}", p[1]))
                elif p[0] == "stk" and len(p) >= 3 and f"stk:{p[2]}" in REC_LABEL:
                    out.add((day, f"stk:{p[2]}", p[1]))
                elif p[0] in REC_LABEL:
                    out.add((day, p[0], p[1]))
    return out


def alert_record(states, summary, bars_fn, as_of):
    """The private market/alert_record.json. Counts and returns only; symbols appear in the last few events of a type."""
    ev = sorted(alert_events(states))
    cache = {}
    def series(sym):
        if sym not in cache:
            try:
                b = [x for x in bars_fn(sym) if x["date"] <= as_of]
            except Exception:
                b = []
            cache[sym] = ({x["date"]: i for i, x in enumerate(b)}, [x["c"] for x in b])
        return cache[sym]
    def fwd(sym, day, n):
        idx, c = series(sym)
        i = idx.get(day)
        if i is None or i + n >= len(c) or not c[i] or gap(c, i, n):
            return None
        return (c[i + n] / c[i] - 1) * 100
    def gap(c, i, n):                                  # a demerger-size gap cycles.py could not adjust: not a return
        return any(c[j] < ST_GAP_RATIO * c[j - 1] for j in range(i + 1, min(i + n + 1, len(c))))
    def split(mine, n):                                # (alerts that count, repeats left out, alerts without usable prices)
        keep, rep, bad, busy = [], 0, 0, {}
        for d, s in mine:
            idx, c = series(s)
            i = idx.get(d)
            if i is None or gap(c, i, n):
                bad += 1
            elif i < busy.get(s, 0):
                rep += 1
            else:
                busy[s] = i + n
                keep.append((d, s))
        return keep, rep, bad
    mkt = {}
    def market(day, n):                                # the average STRONG stock that could get alerts that day
        if (day, n) not in mkt:
            v = [x for x in (fwd(s, day, n) for s in universe(summary, dt.date.fromisoformat(day))) if x is not None]
            mkt[(day, n)] = sum(v) / len(v) if len(v) >= 20 else None
        return mkt[(day, n)]
    med = lambda v: (sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2)
    types = []
    for key, label in REC_LABEL.items():
        mine = [(d, s) for d, k, s in ev if k == key]
        if not mine:
            continue
        row = {"key": key, "label": label, "n": len(mine), "first": mine[0][0], "latest": mine[-1][0]}
        for n in (5, 10):
            keep, rep, bad = split(mine, n)
            r = [(d, s, fwd(s, d, n)) for d, s in keep]
            done = [(d, s, x - REC_COST) for d, s, x in r if x is not None]
            ex = [x + REC_COST - market(d, n) for d, s, x in done if market(d, n) is not None]
            row[f"s{n}"] = ({"done": len(done), "up": sum(x > 0 for _, _, x in done), "mean": rnd(sum(x for _, _, x in done) / len(done)),
                             "median": rnd(med([x for _, _, x in done])), "worst": rnd(min(x for _, _, x in done)),
                             "best": rnd(max(x for _, _, x in done)), "days": len({d for d, _, _ in done}),
                             "vs_strong": rnd(sum(ex) / len(ex)) if ex else None} if done else {"done": 0})
            row[f"s{n}"].update({"repeats": rep, "no_price": bad})
            if n == 5:
                row["last"] = [{"d": d, "s": s, "r": rnd(x)} for d, s, x in done[-6:]]
        types.append(row)
    return {"as_of": as_of, "generated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "from": ev[0][0] if ev else None,
            "cost_pct": REC_COST, "events": len(ev), "types": types,
            "note": ("From the close of the alert's day to the close 5 and 10 sessions later, after costs; vs_strong is the "
                     "gap to the average STRONG stock in its buy window, season or sell month that day (today's STRONG list; "
                     "before costs on both sides). A repeat on the same stock inside a counted window is left out. The alert's "
                     "own time and price are not on record. A record of what followed, not a tested rule.")}


def main():
    import stock_snapshot as SS
    import intraday_study as isd
    data_dir = DATA
    local = len(sys.argv) >= 5 and sys.argv[1] == "--local"
    if local:
        data_dir = sys.argv[3]
    try:
        summary_doc = json.load(open(os.path.join(data_dir, "cycles", "summary.json")))
    except (OSError, ValueError):
        print("::error::data/cycles/summary.json missing or unreadable")
        return 1
    end = (os.environ.get("CS_END") or "").strip() or None
    if end:
        try:
            end = dt.date.fromisoformat(end).isoformat()
        except ValueError:
            print("::error::CS_END must be YYYY-MM-DD")
            return 1
    as_of = as_of_date(summary_doc, data_dir, end)
    if not as_of:
        print("::error::no daily bars for the STRONG stocks")
        return 1
    if local:
        src = SS.Source(local_dir=sys.argv[2])
        prev = json.load(open(sys.argv[5])) if len(sys.argv) > 5 and sys.argv[5] != "-" and os.path.exists(sys.argv[5]) else None
        rdir = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None

        def gb(p):
            fp = os.path.join(rdir, os.path.basename(p)) if rdir else None
            return open(fp, "rb").read() if fp and os.path.exists(fp) else None
        research = load_research(gb, r04_seasons(summary_doc)) if rdir else None
        doc, counts, failed = build(summary_doc, as_of, src, data_dir, prev, research)
        os.makedirs(sys.argv[4], exist_ok=True)
        with open(os.path.join(sys.argv[4], "cycle_signals.json"), "wb") as f:
            f.write(isd.to_json(doc))
    else:
        rel = isd.Rel()
        if not rel.priv.ok:
            print("::error::no private-repo access (SECRETS_REPO / SECRETS_REPO_PAT); nothing written")
            return 1
        try:
            prev, _ = rel.priv.get_json(OUT_PATH, None)
        except Exception:
            prev = None
        prev = prev if isinstance(prev, dict) else None
        rsh = research_shas(rel.priv)
        # The OHLC refresh's backups and this workflow's own schedules start it several times a night: a file already
        # built for this session with its 1-minute data and the same research-04 files is kept (CS_FORCE=1 rebuilds).
        if (os.environ.get("CS_FORCE") != "1" and prev and prev.get("as_of") == as_of and prev.get("minute_as_of_ok")
                and prev.get("nifty_as_of_ok")
                and any(isinstance(x, dict) and "stoch" in x for x in (prev.get("stocks") or {}).values())   # built before the Stoch RSI block: rebuild
                and isinstance(prev.get("turn"), dict)   # built before the turning-point watch: rebuild once (a failed block waits for the next session)
                and isinstance(prev.get("range_record"), dict)   # built before the range map: rebuild once (always written, so a failed block can't loop)
                and (prev.get("research_shas") or {}) == rsh):
            print(f"Already built for the {as_of} session with its 1-minute data - nothing to do.")
            return 0
        research = load_research(lambda p: rel.priv.get_bytes(p)[0], r04_seasons(summary_doc)) if rsh else None
        doc, counts, failed = build(summary_doc, as_of, SS.Source(rel=rel), data_dir, prev, research)
        doc["research_shas"] = rsh
        rel.priv.put_bytes(OUT_PATH, isd.to_json(doc), f"cycle signals: {as_of}")
        print("Written: 1 file to the private repo.")
        try:                                           # alert track record: an add-on, never fails the build
            y, m = int(REC_FROM[:4]), int(REC_FROM[5:7])
            states = []
            while f"{y:04d}-{m:02d}" <= as_of[:7]:
                # a month that is missing reads as None; one that can't be read raises: yesterday's record stays
                states.append(rel.priv.get_json(f"notify/state-{y:04d}-{m:02d}.json", None)[0])
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
            rec = alert_record(states, summary_doc.get("stocks") or [], lambda sym: daily_bars(sym, data_dir), as_of)
            rel.priv.put_bytes(REC_PATH, isd.to_json(rec), f"alert record: {as_of}")
            print(f"Alert record: {rec['events']} alerts in {len(rec['types'])} types.")
        except Exception as e:
            print(f"::warning::alert record not written ({type(e).__name__})")
    st = doc["stocks"].values()
    print(f"STRONG stocks: {len(doc['stocks'])}; failed: {failed}; with profile: {sum(1 for x in st if x.get('profile'))}; "
          f"with indicators: {sum(1 for x in st if x.get('ind'))}; breaks (10 sessions): "
          f"{sum(len(x.get('breaks') or []) for x in st)}; accumulation flags: "
          f"{sum(1 for x in st if (x.get('accumulation') or {}).get('flag'))}; F&O detected: "
          f"{sum(1 for x in st if x.get('fo') is True)}; research-04 files: {len(doc['research']['files'])}; "
          f"minute files: {counts['minute_day_files']} daily + {counts['minute_month_files']} monthly; "
          f"daily-kite rows: {counts['daily_kite_rows']}; data notes: {len(doc['data_status']['general'])}.")
    return 0 if failed * 2 < max(1, len(doc["stocks"])) else 1          # half or more failed: a red run


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages (they can carry data or URLs)
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        print(f"::error::{type(e).__name__}; message withheld from the public log")
        sys.exit(1)
