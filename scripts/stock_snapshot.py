#!/usr/bin/env python3
"""stock_snapshot.py — what did a stock's last few sessions look like, minute by minute, around a price surge?

For each symbol and each of the last `days` sessions up to `end_date` it reports the day's price action
(OHLC, % change, gap, range vs ATR14, close position in the range), the volume picture from the PRIVATE
1-minute archive (shares, ÷ 20-session average, turnover, VWAP, first-30 / last-60 minute shares, the three
biggest 5-minute bursts, where the move above the prior day's high happened and on what volume) and daily
context indicators as of that close (RSI14, Bollinger width (20,2) and its 6-month percentile, EMA20/EMA50,
20-day and 52-week highs, 5-day return, relative strength vs Nifty 50).

Data
  * public  data/backtest/raw_ohlc/<SYM>.json        official daily OHLC (no volume), Sep 2020 on
  * public  data/backtest/raw_indices/Nifty_50.json  Nifty 50 daily OHLC
  * PRIVATE release "minute-YYYY-MM"  minute-YYYY-MM-DD.parquet  one file per day (from 23 Nov 2026)
  * PRIVATE release "minute-history"  minute-hist-YYYY-MM.parquet one file per month (Feb 2015 on; adjusted to
            their fetch date for splits/bonuses, daily files are not)
  * PRIVATE release "daily-kite"      daily-kite-YYYY.parquet (symbol,date,open,high,low,close,volume,fetched_on):
            Kite day candles (scripts/minute_bars.py daily): the official close and the WHOLE day's volume incl. the
            closing auction. Used, when present, for the day's volume, the volume ratio and its baseline, and the
            close that the minute fields compare with; a row whose close is > 0.5% off the public close (Kite adjusted
            it for a later split/bonus as of fetched_on) is ignored and noted.
  * PRIVATE release "daily-history"   daily-from-minute.parquet (symbol,date,open,high,low,close,nbars,turnover,...)
            used only for the 20-session volume baseline where a session has neither daily-kite nor a minute file
            (volume ≈ turnover/close)
Columns of the minute files: symbol, time (IST, minute start), open, high, low, close, volume (scripts/minute_bars.py).

Definitions (fixed; see also the "definitions" block written into the JSON)
  * OHLC, % change, gap, ATR, range, close position and every daily indicator use the public daily bars (official
    prices incl. the closing price). Indicators use those bars adjusted for out-of-band opening jumps
    (intraday_study.ca_events); the window's OHLC is shown as traded.
  * Minute fields use candles 09:15-15:29 IST with finite positive prices; a minute whose close is >10% from its
    11-minute median is a bad print (its prices are ignored, its volume kept), as intraday_study.grid().
  * Closing auction (scripts/market_session.py): from 3 Aug 2026 to 4 Dec 2026 F&O stocks stop continuous trading at
    15:15 and their close comes from the 15:15-15:35 auction, so their last minute candle is 15:14. Such a day (last
    candle exactly the stock's F&O continuous-trading end minus one minute) is a closing-auction day, not incomplete.
    auction_volume = daily-kite volume - sum of minute volumes on those days (it also holds any post-close-session
    trades); volume_not_in_minutes is the same difference on every day with both.
  * volume = daily-kite volume when present, else the sum of minute volumes (minute.volume always the latter); turnover = sum(volume x minute close) (as daily-history); VWAP = sum(volume x
    (high+low+close)/3) / volume.
  * ATR14 (Wilder) and the 20-session volume average are taken over the sessions BEFORE the day (not inflated by it).
  * 5-minute and 15-minute buckets are aligned to 09:15. Breakout = first minute whose high trades above the prior
    session's official high; its 15-minute bucket's volume is compared with the day's median 15-minute volume.
  * Bollinger width = 4 x stdev20 (population) / SMA20; percentile = share of the last 126 sessions' widths
    (incl. the day) that are <= the day's; squeeze = percentile <= 20%.
  * 20-day / 52-week high = highest high of the 20 / 252 sessions before the day; breakout = close above it.
  * Relative strength = stock return minus Nifty 50 return over the same 5 / 20 sessions (percentage points).

Output (PRIVATE repo): analysis/stock_snapshot/<end_date>.json and analysis/stock_snapshot/summary.md.
A needed file that is missing (e.g. today's minute file not archived yet) does not stop the run: everything that can
be computed is written, data_status says what is missing, and the job then exits 1. No Kite calls.
Logs print counts only (no prices, volumes or symbols' figures).

Env: SNAP_SYMBOLS (default "ABB,SCHAEFFLER"), SNAP_END (YYYY-MM-DD, default today IST), SNAP_DAYS (default 6),
     SNAP_HISTORY ("1" default: read minute-history month files for baseline sessions before the daily files),
     SECRETS_REPO_PAT, SECRETS_REPO, SNAP_WORK (default /tmp/snapshot), SNAP_DATA (default data).
Local test: python scripts/stock_snapshot.py --local <minute dir> <daily-from-minute.parquet | -> <data dir> <out dir>
"""
import datetime as dt, json, math, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402  (private-release download helper, ca_events, to_json)

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OUT_DIR = "analysis/stock_snapshot"
WORK = os.environ.get("SNAP_WORK", "/tmp/snapshot")
DATA = os.environ.get("SNAP_DATA", "data")
NMIN = 375                            # 09:15 .. 15:29
FIRST_N, LAST_N = 30, 60              # first 30 minutes (09:15-09:44), last 60 minutes (14:30-15:29)
BASE_N, BASE_MIN = 20, 15             # volume baseline: 20 prior sessions, at least 15 with data
ATR_N, RSI_N, BB_N, BB_K = 14, 14, 20, 2.0
PCT_WIN, SQUEEZE_PCT = 126, 0.20      # 6 months of sessions; squeeze = width in its lowest 20%
HI20, HI52 = 20, 252
SPIKE = isd.SPIKE
MIN_BARS, LATE_LAST = 60, 360         # a full day: >= 60 candles and the last candle at/after 15:15
SYM_RE = re.compile(r"^[A-Z0-9][A-Z0-9&\-_.]{0,29}$")
DAILY_TAG, DAILY_BARS = "daily-history", "daily-from-minute.parquet"
DK_TAG, DK_TOL = "daily-kite", 0.005  # Kite day candles; a close > 0.5% off the public close = adjusted later, ignored


# ── small helpers ────────────────────────────────────────────────────────────
def r(x, n=2):
    """Round a finite number; None for missing / non-finite."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) + 0.0 if math.isfinite(x) else None     # + 0.0: no "-0.0"


def pct(a, b, n=2):
    """(a / b - 1) in percent."""
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return None
    return round((a / b - 1) * 100, n) + 0.0


def hhmm(m):
    """Minute index (0 = 09:15) -> 'HH:MM'."""
    if m is None:
        return None
    t = 9 * 60 + 15 + int(m)
    return f"{t // 60:02d}:{t % 60:02d}"


def closing_auction_day(day, A):
    """True when the stock's last minute candle is the last minute of F&O continuous trading on a day when F&O
    stocks stop before the market close (closing auction, 3 Aug - 4 Dec 2026): the day is complete, its close and
    the rest of its volume come from the auction."""
    import market_session as ms
    if A is None or A.get("last") is None:
        return False
    d = dt.date.fromisoformat(day)
    end_fo, end_all = ms.continuous_end(d, True), ms.continuous_end(d, False)
    if end_fo is None or end_fo >= end_all:
        return False
    return A["last"] == end_fo.hour * 60 + end_fo.minute - (9 * 60 + 15) - 1


def parse_config(env=None):
    env = os.environ if env is None else env
    raw = (env.get("SNAP_SYMBOLS") or "ABB,SCHAEFFLER").replace(",", " ").split()
    syms, bad = [], []
    for s in raw:
        s = s.strip().upper()
        (syms if SYM_RE.match(s) else bad).append(s)
    syms = list(dict.fromkeys(syms))
    if bad or not syms:
        raise ValueError(f"{len(bad)} symbol(s) are not valid NSE symbols" if bad else "no symbols given")
    end = (env.get("SNAP_END") or "").strip() or dt.datetime.now(IST).date().isoformat()
    try:
        end = dt.date.fromisoformat(end).isoformat()
    except ValueError:
        raise ValueError("SNAP_END must be YYYY-MM-DD")
    days = int((env.get("SNAP_DAYS") or "6").strip())
    if not 1 <= days <= 30:
        raise ValueError("SNAP_DAYS must be between 1 and 30")
    hist = (env.get("SNAP_HISTORY") or "1").strip() != "0"
    return syms, end, days, hist


# ── daily series (public) and indicators ─────────────────────────────────────
def load_public(path):
    """[{date, open, high, low, close}] sorted, de-duplicated by date; None if the file is missing."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = json.load(f)
    by = {}
    for x in rows:
        try:
            o, h, l, c = (float(x[k]) for k in ("open", "high", "low", "close"))
        except (KeyError, TypeError, ValueError):
            continue
        if all(np.isfinite(v) and v > 0 for v in (o, h, l, c)):
            by[str(x["date"])[:10]] = (o, max(o, h, l, c), min(o, h, l, c), c)
    ds = sorted(by)
    return {"dates": ds, "O": np.array([by[d][0] for d in ds]), "H": np.array([by[d][1] for d in ds]),
            "L": np.array([by[d][2] for d in ds]), "C": np.array([by[d][3] for d in ds])}


def adjust(s):
    """Copy of a public daily series with earlier rows scaled for out-of-band opening jumps (corporate actions).
    Returns (adjusted series, event row indices)."""
    days = np.array(s["dates"], dtype="datetime64[D]")
    fct, ev = isd.ca_events(days, s["O"], s["C"], np.ones(len(days), bool))
    a = dict(s)
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        for k in ("O", "H", "L", "C"):
            a[k] = s[k] * mult
    return a, np.where(ev)[0]


def wilder(x, n):
    """Wilder smoothing (seed = mean of the first n values); NaN before."""
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.mean(x[:n])
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def atr(H, L, C, n=ATR_N):
    pc = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.vstack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    tr[0] = H[0] - L[0]
    return wilder(tr, n)


def rsi(C, n=RSI_N):
    d = np.diff(C)
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    au, ad = wilder(up, n), wilder(dn, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(ad == 0, np.inf, au / ad)
        v = np.where(ad == 0, np.where(au == 0, 50.0, 100.0), 100 - 100 / (1 + rs))
    v = np.where(np.isnan(au), np.nan, v)
    return np.r_[np.nan, v]


def ema(C, n):
    out = np.full(len(C), np.nan)
    if not len(C):
        return out
    a = 2.0 / (n + 1)
    out[0] = C[0]
    for i in range(1, len(C)):
        out[i] = a * C[i] + (1 - a) * out[i - 1]
    out[: n - 1] = np.nan                 # not meaningful before n sessions
    return out


def indicators(a, nifty):
    """Arrays over the adjusted daily series: everything 'context' needs, by row."""
    H, L, C = a["H"], a["L"], a["C"]
    n = len(C)
    ind = {"atr": atr(H, L, C), "rsi": rsi(C), "ema20": ema(C, 20), "ema50": ema(C, 50)}
    bw = np.full(n, np.nan)
    for i in range(BB_N - 1, n):
        w = C[i - BB_N + 1:i + 1]
        m = w.mean()
        bw[i] = 2 * BB_K * w.std() / m if m > 0 else np.nan
    ind["bbw"] = bw
    ind["nifty"] = None
    if nifty is not None:
        nm = dict(zip(nifty["dates"], nifty["C"]))
        ind["nifty"] = np.array([nm.get(d, np.nan) for d in a["dates"]])
    return ind


def context(a, ind, i, nifty_series):
    """Context indicators as of row i's close."""
    C, H = a["C"], a["H"]
    c = C[i]
    out = {"rsi14": r(ind["rsi"][i], 1)}
    bw = ind["bbw"][i]
    out["bb_width_pct"] = r(bw * 100, 2)
    w = ind["bbw"][max(0, i - PCT_WIN + 1):i + 1]
    w = w[np.isfinite(w)]
    if np.isfinite(bw) and len(w) >= 60:
        p = float((w <= bw).mean())
        out["bb_width_pctile_6m"] = r(p * 100, 0)
        out["bb_squeeze"] = bool(p <= SQUEEZE_PCT)
        out["bb_pctile_sessions"] = int(len(w))
    else:
        out["bb_width_pctile_6m"], out["bb_squeeze"], out["bb_pctile_sessions"] = None, None, int(len(w))
    for k in ("ema20", "ema50"):
        e = ind[k][i]
        out[k] = r(e)
        out[f"close_vs_{k}_pct"] = pct(c, e)
        out[f"above_{k}"] = bool(c > e) if np.isfinite(e) else None
    e20, e50 = ind["ema20"][i], ind["ema50"][i]
    out["ema20_above_ema50"] = bool(e20 > e50) if np.isfinite(e20) and np.isfinite(e50) else None
    for nm, nwin in (("20d", HI20), ("52w", HI52)):
        if i >= nwin:
            hi = float(H[i - nwin:i].max())
            out[f"high_{nm}_prior"] = r(hi)
            out[f"close_vs_high_{nm}_pct"] = pct(c, hi)
            out[f"breakout_{nm}"] = bool(c > hi)
            out[f"intraday_above_high_{nm}"] = bool(H[i] > hi)
        else:
            out[f"high_{nm}_prior"] = out[f"close_vs_high_{nm}_pct"] = None
            out[f"breakout_{nm}"] = out[f"intraday_above_high_{nm}"] = None
    out["ret_5d_pct"] = pct(c, C[i - 5]) if i >= 5 else None
    nf = ind["nifty"]
    for k in (5, 20):
        v = None
        if nf is not None and i >= k and np.isfinite(nf[i]) and np.isfinite(nf[i - k]):
            v = r(pct(c, C[i - k]) - pct(nf[i], nf[i - k]), 2)
        out[f"rs_vs_nifty_{k}d_pp"] = v
    out["nifty_pct"] = None
    if nifty_series is not None:
        d = a["dates"][i]
        try:
            j = nifty_series["dates"].index(d)
            if j > 0:
                out["nifty_pct"] = pct(nifty_series["C"][j], nifty_series["C"][j - 1])
        except ValueError:
            pass
    return out


# ── minute data ──────────────────────────────────────────────────────────────
def read_minutes(path, syms):
    """{(symbol, 'YYYY-MM-DD'): DataFrame[m, open, high, low, close, volume]} for the wanted symbols in one file."""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    want = pa.array(sorted(syms), type=pa.string())
    pf = pq.ParquetFile(path)
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["symbol", "time", "open", "high", "low", "close", "volume"])
        sym = pc.cast(t.column("symbol"), pa.string())
        t = t.set_column(0, "symbol", sym)
        t = t.filter(pc.is_in(sym, value_set=want))
        if t.num_rows:
            parts.append(t.to_pandas())
    out = {}
    if not parts:
        return out
    import pandas as pd
    df = pd.concat(parts, ignore_index=True)
    df["symbol"] = df["symbol"].astype(str)
    tm = df["time"]
    tm = tm.dt.tz_localize("Asia/Kolkata") if tm.dt.tz is None else tm.dt.tz_convert("Asia/Kolkata")
    df["d"] = tm.dt.strftime("%Y-%m-%d")
    df["m"] = tm.dt.hour * 60 + tm.dt.minute - (9 * 60 + 15)
    for (s, d), g in df.groupby(["symbol", "d"]):
        out[(s, d)] = g[["m", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    return out


def clean_day(g):
    """Minute frame -> dict of 375-long arrays (NaN where no candle) + quality counts, as intraday_study.grid()."""
    import pandas as pd
    g = g[(g["m"] >= 0) & (g["m"] < NMIN)]
    px = g[["open", "high", "low", "close"]].astype(float)
    ok = np.isfinite(px).all(axis=1) & (px > 0).all(axis=1)
    g = g[ok].drop_duplicates("m", keep="last")
    A = {f: np.full(NMIN, np.nan) for f in ("open", "high", "low", "close")}
    V = np.zeros(NMIN)
    mi = g["m"].values.astype(int)
    for f in A:
        A[f][mi] = g[f].values.astype(float)
    A["high"] = np.fmax.reduce([A["open"], A["high"], A["low"], A["close"]])
    A["low"] = np.fmin.reduce([A["open"], A["high"], A["low"], A["close"]])
    V[mi] = pd.to_numeric(g["volume"], errors="coerce").fillna(0).clip(lower=0).values.astype(float)
    med = pd.Series(A["close"]).rolling(11, center=True, min_periods=3).median().values
    with np.errstate(invalid="ignore"):
        bad = np.abs(A["close"] / med - 1) > SPIKE
        hi_cap, lo_cap = med * (1 + SPIKE), med * (1 - SPIKE)
        oc_hi, oc_lo = np.fmax(A["open"], A["close"]), np.fmin(A["open"], A["close"])
        A["high"] = np.where(A["high"] > np.fmax(hi_cap, oc_hi), np.fmax(hi_cap, oc_hi), A["high"])
        A["low"] = np.where(A["low"] < np.fmin(lo_cap, oc_lo), np.fmin(lo_cap, oc_lo), A["low"])
    A["close_raw"] = A["close"].copy()          # turnover uses every candle's close, as daily-history
    for f in ("open", "high", "low", "close"):
        A[f][bad] = np.nan
    has = np.isfinite(A["close"])
    A["volume"] = V
    A["n"] = int(len(mi))
    A["spikes"] = int(bad.sum())
    A["first"] = int(mi.min()) if len(mi) else None
    A["last"] = int(mi.max()) if len(mi) else None
    A["has"] = has
    return A


def day_volume(A):
    return float(A["volume"].sum())


def minute_metrics(A, prev_high, close_official):
    """Every minute-derived field for one session."""
    V, H, L, C = A["volume"], A["high"], A["low"], A["close"]
    vol = float(V.sum())
    out = {"candles": A["n"], "bad_prints": A["spikes"], "first_candle": hhmm(A["first"]), "last_candle": hhmm(A["last"]),
           "full_day": bool(A["n"] >= MIN_BARS and A["last"] is not None and A["last"] >= LATE_LAST)}
    Cr = A.get("close_raw", C)
    Cv = np.where(np.isfinite(Cr), Cr, 0.0)
    typ = (H + L + C) / 3
    vt = np.isfinite(typ) & (V > 0)
    out["volume"] = int(round(vol))
    out["turnover"] = r(float((V * Cv).sum()), 0)
    out["turnover_cr"] = r(float((V * Cv).sum()) / 1e7, 2)
    vwap = float((V[vt] * typ[vt]).sum() / V[vt].sum()) if V[vt].sum() > 0 else None
    out["vwap"] = r(vwap)
    out["close_vs_vwap_pct"] = pct(close_official, vwap) if vwap else None
    f30, l60 = float(V[:FIRST_N].sum()), float(V[NMIN - LAST_N:].sum())
    out["first30_volume"] = int(round(f30))
    out["first30_share_pct"] = r(f30 / vol * 100, 1) if vol > 0 else None
    out["last60_volume"] = int(round(l60))
    out["last60_share_pct"] = r(l60 / vol * 100, 1) if vol > 0 else None
    hok, lok = np.isfinite(H), np.isfinite(L)
    out["time_of_high"] = hhmm(int(np.nanargmax(np.where(hok, H, -np.inf)))) if hok.any() else None
    out["time_of_low"] = hhmm(int(np.nanargmin(np.where(lok, L, np.inf)))) if lok.any() else None
    out["minute_high"] = r(np.nanmax(H)) if hok.any() else None
    out["minute_low"] = r(np.nanmin(L)) if lok.any() else None
    # carried close (last traded price at each minute) for bucket price moves
    cf = C.copy()
    first_open = A["open"][np.isfinite(A["open"])][0] if np.isfinite(A["open"]).any() else np.nan
    last = first_open
    for k in range(NMIN):
        if np.isfinite(cf[k]):
            last = cf[k]
        else:
            cf[k] = last
    # 5-minute bursts
    nb5 = NMIN // 5
    v5 = V.reshape(nb5, 5).sum(1)
    med5 = float(np.median(v5))
    bursts = []
    for b in np.argsort(-v5, kind="stable")[:3]:
        if v5[b] <= 0:
            continue
        start = int(b) * 5
        p0 = cf[start - 1] if start > 0 else first_open
        p1 = cf[start + 4]
        bursts.append({"time": hhmm(start), "volume": int(round(v5[b])),
                       "share_pct": r(v5[b] / vol * 100, 1) if vol > 0 else None,
                       "x_median_5min": r(v5[b] / med5, 1) if med5 > 0 else None,
                       "price_move_pct": pct(p1, p0)})
    out["top_5min_bursts"] = bursts
    out["median_5min_volume"] = int(round(med5))
    # breakout above the prior session's high
    v15 = V.reshape(NMIN // 15, 15).sum(1)
    med15 = float(np.median(v15))
    bo = {"prior_high": r(prev_high), "median_15min_volume": int(round(med15))}
    if prev_high is None or not hok.any():
        bo.update({"broke_out": None})
    else:
        above = np.where(hok & (H > prev_high))[0]
        if not len(above):
            bo.update({"broke_out": False})
        else:
            k = int(above[0])
            o0 = A["open"][k]
            b15 = k // 15
            bo.update({"broke_out": True, "time": hhmm(k),
                       "gap_open_above": bool(k == (A["first"] or 0) and np.isfinite(o0) and o0 > prev_high),
                       "price": r(max(prev_high, o0) if np.isfinite(o0) and o0 > prev_high else prev_high),
                       "bucket_15min": hhmm(b15 * 15), "bucket_volume": int(round(v15[b15])),
                       "x_median_15min": r(v15[b15] / med15, 1) if med15 > 0 else None,
                       "volume_before_pct": r(V[:k].sum() / vol * 100, 1) if vol > 0 else None,
                       "close_above_prior_high": bool(close_official > prev_high) if close_official else None})
    out["breakout"] = bo
    return out


# ── the analysis ─────────────────────────────────────────────────────────────
def window_rows(series, end, days):
    """Row indices of the last `days` public sessions on/before end."""
    idx = [i for i, d in enumerate(series["dates"]) if d <= end]
    return idx[-days:]


def needed_dates(series, rows):
    """Dates whose minute data is wanted: the window and the BASE_N sessions before its first day."""
    if not rows:
        return []
    lo = max(0, rows[0] - BASE_N)
    return series["dates"][lo:rows[-1] + 1]


def baseline(series, i, days_min, dh_vol, dk_vol=None):
    """Average volume of the BASE_N sessions before row i: daily-kite volume (whole day) where available, else
    minute volume, else daily-history turnover/close. Returns (avg, n_daily_kite, n_minute, n_dh, n_missing)."""
    vals, nk, nm, nd, nx = [], 0, 0, 0, 0
    dk_vol = dk_vol or {}
    for d in series["dates"][max(0, i - BASE_N):i]:
        if d in dk_vol:
            vals.append(dk_vol[d]); nk += 1
        elif d in days_min:
            vals.append(days_min[d]); nm += 1
        elif d in dh_vol:
            vals.append(dh_vol[d]); nd += 1
        else:
            nx += 1
    avg = float(np.mean(vals)) if len(vals) >= BASE_MIN else None
    return avg, nk, nm, nd, nx


def base_source(nm, nd, nk=0):
    parts = [(nk, "daily-kite"), (nm, "minute"), (nd, "daily-history turnover/close")]
    used = [(n, lbl) for n, lbl in parts if n]
    if not used:
        return None
    if len(used) == 1:
        return used[0][1]
    return "mixed (" + ", ".join(f"{n} {lbl}" for n, lbl in used) + ")"


def analyse_symbol(sym, end, days, public, nifty, minutes, dh, status, dk=None):
    """One symbol's report. `minutes`: {date: cleaned day}, `dh`: {date: approx volume} (daily-history),
    `dk`: {date: {close, volume, fetched_on}} (daily-kite)."""
    status.setdefault(sym, [])

    def add(text, level="error"):
        status[sym].append({"level": level, "text": text})
    if public is None:
        add("public daily OHLC file missing")
        return {"symbol": sym, "sessions": []}
    rows = window_rows(public, end, days)
    if not rows:
        add("no public daily bar on or before end_date")
        return {"symbol": sym, "sessions": []}
    if public["dates"][rows[-1]] != end:
        add(f"end_date has no public daily bar (last public session {public['dates'][rows[-1]]})")
    a, ev = adjust(public)
    ind = indicators(a, nifty)
    lo = max(0, rows[0] - BASE_N - 1)
    ca_recent = [public["dates"][j] for j in ev if j >= lo]
    if ca_recent:
        add("corporate-action jump in the window or its baseline: earlier prices adjusted for indicators; "
                      "minute-history volumes are adjusted to their fetch date, daily files are not", "note")
    vol_by_day = {d: day_volume(A) for d, A in minutes.items() if A["n"] >= MIN_BARS}
    # daily-kite rows that agree with the official (as-traded) public close; others were adjusted by Kite later
    pub_close = dict(zip(public["dates"], public["C"]))
    dk_ok, dk_bad = {}, 0
    for d, K in (dk or {}).items():
        c = pub_close.get(d)
        if c is None or K.get("close") is None or not K["close"] > 0 or K.get("volume") is None:
            continue
        if abs(K["close"] / c - 1) > DK_TOL:
            dk_bad += 1
        else:
            dk_ok[d] = K
    if dk_bad:
        add(f"daily-kite close differs from the official close by more than {DK_TOL:.1%} on {dk_bad} day(s) (Kite adjusted "
            "them for a later split/bonus): those days use minute volumes", "note")
    dk_vol = {d: float(K["volume"]) for d, K in dk_ok.items()}
    nifty_days = set(nifty["dates"]) if nifty is not None else set()
    sessions = []
    for i in rows:
        d = public["dates"][i]
        O, H, L, C = (float(public[k][i]) for k in ("O", "H", "L", "C"))
        pc = float(public["C"][i - 1]) if i > 0 else None
        ph = float(public["H"][i - 1]) if i > 0 else None
        atr_prev = float(ind["atr"][i - 1]) if i > 0 and np.isfinite(ind["atr"][i - 1]) else None
        # ATR is on the adjusted series; the day's own range is unaffected by adjustment of EARLIER rows only if
        # the factor ends before i — scale the prior ATR into the day's (as-traded) price units
        if atr_prev is not None and a["C"][i] > 0:
            atr_prev *= public["C"][i] / a["C"][i]
        s = {"date": d, "open": r(O), "high": r(H), "low": r(L), "close": r(C), "prev_close": r(pc),
             "pct_change": pct(C, pc), "gap_pct": pct(O, pc),
             "range_pct": r((H - L) / pc * 100, 2) if pc else None,
             "atr14_prior": r(atr_prev), "range_vs_atr14": r((H - L) / atr_prev, 2) if atr_prev else None,
             "close_position": r((C - L) / (H - L), 2) if H > L else None}
        A = minutes.get(d)
        K = dk_ok.get(d)
        close_day = float(K["close"]) if K else C          # official close (daily-kite when present)
        s["closing_auction_day"] = False
        if A is None or A["n"] == 0:
            add(f"{d}: no 1-minute data (file not archived or symbol absent)")
            s["minute"] = None
        else:
            full = A["n"] >= MIN_BARS and A["last"] is not None and A["last"] >= LATE_LAST
            cas = A["n"] >= MIN_BARS and closing_auction_day(d, A)
            s["minute"] = minute_metrics(A, ph, close_day)
            if cas:
                s["closing_auction_day"] = True
                s["minute"]["full_day"] = True
                add(f"{d}: closing-auction day (last candle {hhmm(A['last'])}: F&O continuous trading ends 15:15, the "
                    f"official close and the rest of the volume come from the auction)"
                    + ("" if K else "; no daily-kite row, so the volume misses the auction"), "note")
            elif not full:
                add(f"{d}: 1-minute data incomplete ({A['n']} candles)")
        mvol = s["minute"]["volume"] if s["minute"] else None
        s["minute_volume"] = mvol
        if K:
            s["volume"], s["volume_source"] = int(K["volume"]), "daily-kite"
            s["daily_kite"] = {"close": r(K["close"]), "volume": int(K["volume"]), "fetched_on": K.get("fetched_on")}
        else:
            s["volume"], s["volume_source"] = mvol, ("minute" if mvol is not None else None)
            s["daily_kite"] = None
        diff = int(K["volume"]) - mvol if K and mvol is not None else None
        s["volume_not_in_minutes"] = diff
        s["auction_volume"] = diff if s["closing_auction_day"] else None
        avg, nk, nm, nd, nx = baseline(public, i, vol_by_day, dh, dk_vol)
        vol = s["volume"]
        s["volume_avg20"] = r(avg, 0)
        s["volume_vs_avg20"] = r(vol / avg, 2) if vol is not None and avg else None
        s["volume_baseline_source"] = base_source(nm, nd, nk)
        s["volume_baseline_sessions"] = {"daily_kite": nk, "minute": nm, "daily_history": nd, "missing": nx}
        if avg is None:
            add(f"{d}: volume baseline has fewer than {BASE_MIN} of {BASE_N} sessions", "note")
        s["context"] = context(a, ind, i, nifty)
        if nifty is not None and d not in nifty_days:
            add(f"{d}: no Nifty 50 bar (public index file not refreshed yet): Nifty % and relative strength left empty", "note")
        sessions.append(s)
    up = [x for x in sessions if x["pct_change"] is not None]
    focus = max(up, key=lambda x: x["pct_change"])["date"] if up else None
    return {"symbol": sym, "public_first": public["dates"][0], "public_last": public["dates"][-1],
            "ca_events_recent": len(ca_recent), "focus_day": focus, "sessions": sessions}


def signals(s):
    """Plain-language indicator list for one session (summary.md)."""
    out = []
    m = s.get("minute") or {}
    c = s.get("context") or {}
    if s.get("volume_vs_avg20") is not None:
        out.append(f"volume {s['volume_vs_avg20']}x its 20-session average ({s['volume_baseline_source']})")
    if s.get("gap_pct") is not None:
        out.append(f"gap {s['gap_pct']:+.2f}%")
    if s.get("range_vs_atr14") is not None:
        out.append(f"range {s['range_vs_atr14']}x ATR14")
    if s.get("close_position") is not None:
        out.append(f"closed at {round(s['close_position'] * 100)}% of the day's range")
    if m.get("close_vs_vwap_pct") is not None:
        out.append(f"close {m['close_vs_vwap_pct']:+.2f}% vs VWAP")
    bo = m.get("breakout") or {}
    if bo.get("broke_out"):
        out.append(f"crossed the prior high at {bo['time']}{' (gap open)' if bo.get('gap_open_above') else ''} on "
                   f"{bo.get('x_median_15min')}x the median 15-min volume; "
                   f"{'held' if bo.get('close_above_prior_high') else 'did not hold'} above it at the close")
    elif bo.get("broke_out") is False:
        out.append("no trade above the prior day's high")
    if m.get("top_5min_bursts"):
        b = m["top_5min_bursts"][0]
        out.append(f"biggest 5-min burst {b['time']} ({b['share_pct']}% of the day, {b['x_median_5min']}x median, "
                   f"price {b['price_move_pct']:+.2f}%)" if b.get("price_move_pct") is not None else
                   f"biggest 5-min burst {b['time']} ({b['share_pct']}% of the day)")
    if m.get("last60_share_pct") is not None:
        out.append(f"first 30 min {m['first30_share_pct']}% / last 60 min {m['last60_share_pct']}% of volume")
    if c.get("bb_squeeze") is not None:
        out.append(f"Bollinger width percentile {c['bb_width_pctile_6m']:.0f} of the last 6 months"
                   f"{' (squeeze)' if c['bb_squeeze'] else ''}")
    if c.get("rsi14") is not None:
        out.append(f"RSI14 {c['rsi14']}")
    if c.get("above_ema20") is not None and c.get("above_ema50") is not None:
        out.append(f"close {'above' if c['above_ema20'] else 'below'} EMA20 ({c['close_vs_ema20_pct']:+.2f}%), "
                   f"{'above' if c['above_ema50'] else 'below'} EMA50 ({c['close_vs_ema50_pct']:+.2f}%)")
    for nm, lbl in (("20d", "20-day"), ("52w", "52-week")):
        if c.get(f"breakout_{nm}"):
            out.append(f"closed above its {lbl} high")
    if c.get("rs_vs_nifty_5d_pp") is not None:
        out.append(f"vs Nifty: {c['rs_vs_nifty_5d_pp']:+.2f} pp (5d), "
                   f"{c['rs_vs_nifty_20d_pp']:+.2f} pp (20d)" if c.get("rs_vs_nifty_20d_pp") is not None else
                   f"vs Nifty: {c['rs_vs_nifty_5d_pp']:+.2f} pp (5d)")
    if c.get("nifty_pct") is not None:
        out.append(f"Nifty that day {c['nifty_pct']:+.2f}%")
    return out


def fmt(x, n=2, suffix=""):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}{suffix}"
    return f"{x:,.{n}f}{suffix}"


def markdown(doc):
    L = [f"# Stock snapshot — {', '.join(doc['symbols'])} — sessions up to {doc['end_date']}", "",
         f"Generated {doc['generated_at']}. Data status: **{doc['data_status']['overall']}**.", ""]
    for sym, iss in doc["data_status"]["by_symbol"].items():
        for x in iss:
            L.append(f"- {sym} ({x['level']}): {x['text']}")
    for x in doc["data_status"]["general"]:
        L.append(f"- ({x['level']}) {x['text']}")
    L.append("")
    for st in doc["stocks"]:
        sym = st["symbol"]
        L += [f"## {sym}", ""]
        if not st["sessions"]:
            L += ["No sessions could be analysed.", ""]
            continue
        L += ["| date | close | % chg | gap % | range/ATR | close pos | volume | auction vol | vol/avg20 | turnover ₹cr | VWAP | close vs VWAP % | 1st 30m % | last 60m % | high at | low at |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in st["sessions"]:
            m = s.get("minute") or {}
            L.append(f"| {s['date']} | {fmt(s['close'])} | {fmt(s['pct_change'])} | {fmt(s['gap_pct'])} | "
                     f"{fmt(s['range_vs_atr14'])} | {fmt(s['close_position'])} | {fmt(s.get('volume'))} | {fmt(s.get('auction_volume'))} | "
                     f"{fmt(s['volume_vs_avg20'])} | {fmt(m.get('turnover_cr'))} | {fmt(m.get('vwap'))} | "
                     f"{fmt(m.get('close_vs_vwap_pct'))} | {fmt(m.get('first30_share_pct'), 1)} | "
                     f"{fmt(m.get('last60_share_pct'), 1)} | {m.get('time_of_high') or '—'} | {m.get('time_of_low') or '—'} |")
        L += ["", "| date | RSI14 | BB width % | BB pctile 6m | squeeze | vs EMA20 % | vs EMA50 % | 20d brk | 52w brk | 5d ret % | RS 5d pp | RS 20d pp | Nifty % |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in st["sessions"]:
            c = s["context"]
            L.append(f"| {s['date']} | {fmt(c['rsi14'], 1)} | {fmt(c['bb_width_pct'])} | {fmt(c['bb_width_pctile_6m'], 0)} | "
                     f"{fmt(c['bb_squeeze'])} | {fmt(c['close_vs_ema20_pct'])} | {fmt(c['close_vs_ema50_pct'])} | "
                     f"{fmt(c['breakout_20d'])} | {fmt(c['breakout_52w'])} | {fmt(c['ret_5d_pct'])} | "
                     f"{fmt(c['rs_vs_nifty_5d_pp'])} | {fmt(c['rs_vs_nifty_20d_pp'])} | {fmt(c['nifty_pct'])} |")
        L.append("")
        for s in st["sessions"]:
            m = s.get("minute")
            if not m:
                continue
            bs = "; ".join(f"{b['time']} {fmt(b['volume'])} ({fmt(b['share_pct'], 1)}%, {fmt(b['price_move_pct'])}%)"
                           for b in m["top_5min_bursts"])
            L.append(f"- {s['date']} — top 5-min bursts: {bs or '—'}")
        L.append("")
        if st.get("focus_day"):
            s = next(x for x in st["sessions"] if x["date"] == st["focus_day"])
            L += [f"### Biggest up day in the window: {s['date']} ({fmt(s['pct_change'])}%)", ""]
            L += [f"- {x}" for x in signals(s)]
            L.append("")
    L += ["## Data on hand (answers 'do we have daily volume?')", ""]
    L += [f"- {x}" for x in doc["data_sources"].values()]
    L += ["", "Definitions are in the JSON (`definitions`). Not investment advice: indicators describe what happened, "
          "they do not predict.", ""]
    return "\n".join(L)


DEFINITIONS = {
    "ohlc_pct_gap": "public data/backtest/raw_ohlc (official daily bars, as traded); pct_change and gap vs the prior public close",
    "range_vs_atr14": "(high-low) / Wilder ATR14 of the 14 sessions before the day (adjusted series, scaled to the day's prices)",
    "close_position": "(close-low)/(high-low), public bar; 1 = closed at the high",
    "volume": "the day's whole volume from daily-kite (Kite day candle, incl. the closing auction) when present, else the sum "
              "of 1-minute volumes 09:15-15:29; minute.volume / minute_volume is always the minute sum; see volume_source",
    "volume_vs_avg20": "volume / mean volume of the 20 sessions before the day (>= 15 needed); per baseline session the daily-kite "
                       "volume, else the minute volume, else daily-history turnover / close (approximate shares); see "
                       "volume_baseline_source (a mixed baseline compares whole-day with minute-only volumes)",
    "closing_auction_day": "F&O stock on a day when F&O continuous trading ended at 15:15 (3 Aug - 4 Dec 2026) and its last minute "
                           "candle is 15:14: complete, the official close comes from the 15:15-15:35 auction; the last-60-minute "
                           "window then holds 45 minutes of trading",
    "auction_volume": "closing-auction days: daily-kite volume - sum of minute volumes (includes any post-close-session trades); "
                      "volume_not_in_minutes = the same difference on any day with both",
    "turnover": "sum(minute volume x minute close), rupees (same as daily-history)",
    "vwap": "sum(volume x (high+low+close)/3) / volume over the day's minutes; close_vs_vwap uses the official close "
            "(daily-kite close when present, else the public close)",
    "first30_last60": "volume 09:15-09:44 and 14:30-15:29, and their share of the day",
    "time_of_high_low": "minute of the day's highest high / lowest low in the 1-minute data (bad prints ignored)",
    "top_5min_bursts": "the three largest 5-minute volume buckets (aligned to 09:15); price_move_pct = last price at the bucket's end vs "
                       "the last price before it (first bucket: the day's first open)",
    "breakout": "first minute whose high is above the prior session's official high; bucket = its 15-minute bucket (aligned to 09:15) "
                "vs the median 15-minute bucket of the day",
    "rsi14": "Wilder RSI(14) on daily closes (adjusted)",
    "bollinger": "width = 4 x population stdev(20) / SMA(20), in %; percentile among the last 126 sessions' widths; squeeze = <= 20th",
    "ema": "EMA20 / EMA50 of daily closes (adjusted), close distance in %",
    "highs": "highest high of the 20 / 252 sessions before the day; breakout = close above it",
    "ret_5d_and_rs": "5-session return; relative strength = stock return minus Nifty 50 return over 5 / 20 sessions, percentage points",
    "nifty_pct": "Nifty 50 close-to-close change that day (public raw_indices/Nifty_50.json)",
    "adjustment": "indicators use public bars with earlier rows scaled for out-of-band opening jumps (intraday_study.ca_events)",
}


def assemble(syms, end, days, publics, nifty, minutes, dh, general, sources_note, dk=None):
    status = {}
    dk = dk or {}
    stocks = [analyse_symbol(s, end, days, publics.get(s), nifty, minutes.get(s, {}), dh.get(s, {}), status, dk.get(s, {}))
              for s in syms]
    if nifty is None:
        general.append({"level": "error", "text": "Nifty 50 file missing: relative strength and Nifty % not computed"})
    allx = [x for v in status.values() for x in v] + general
    hard = any(x["level"] == "error" for x in allx)
    overall = "incomplete" if hard else ("ok_with_notes" if allx else "ok")
    doc = {"generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "end_date": end, "days": days, "symbols": syms,
           "data_status": {"overall": overall, "by_symbol": status, "general": general},
           "data_sources": sources_note, "definitions": DEFINITIONS, "stocks": stocks}
    return doc


SOURCES_NOTE = {
    "public_daily": "Daily OHLC without volume: public data/backtest/raw_ohlc/<SYM>.json (Sep 2020 on).",
    "daily_kite": "Daily OHLC with the official close and whole-day share volume incl. the closing auction: private release "
                  "daily-kite, daily-kite-YYYY.parquet (Kite day candles, Feb 2015 on, updated after each session; adjusted "
                  "for splits/bonuses as of each row's fetched_on).",
    "daily_history": "Daily OHLC with turnover (rupees, from 1-minute data; volume ≈ turnover/close): private release daily-history, "
                     "daily-from-minute.parquet (Feb 2015 on; rebuilt weekly, so the latest days may be missing).",
    "minute": "Exact share volume per minute: private 1-minute archive (minute-history months Feb 2015 on; daily files from "
              "23 Nov 2026), so daily share volume = the day's minute volumes summed.",
}


# ── data access ──────────────────────────────────────────────────────────────
class Source:
    """Where minute files and daily-history come from: the private releases, or a local folder (tests)."""

    def __init__(self, rel=None, local_dir=None, local_daily=None):
        self.rel, self.local_dir, self.local_daily = rel, local_dir, local_daily
        self._tags, self.failed = {}, []

    def _assets(self, tag):
        if tag not in self._tags:
            import urllib.error
            try:
                rel_obj = self.rel._json(f"https://api.github.com/repos/{self.rel.repo}/releases/tags/{tag}")
                self._tags[tag] = {a["name"]: a for a in self.rel.assets(rel_obj)}
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                self._tags[tag] = {}
        return self._tags[tag]

    def minute_file(self, name, tag):
        """Local path of a minute file (downloaded if remote), or None if it does not exist."""
        if self.local_dir is not None:
            p = os.path.join(self.local_dir, name)
            return p if os.path.exists(p) else None
        a = self._assets(tag).get(name)
        if a is None:
            return None
        os.makedirs(WORK, exist_ok=True)
        p = os.path.join(WORK, name)
        try:
            self.rel.download(a, p)
        except Exception as e:
            self.failed.append(f"{name}: download failed ({type(e).__name__})")
            return None
        return p

    def daily_kite(self, year):
        """Local path of daily-kite-<year>.parquet (downloaded if remote), or None."""
        name = f"daily-kite-{year}.parquet"
        if self.local_dir is not None:
            p = os.path.join(self.local_dir, name)
            return p if os.path.exists(p) else None
        if self.rel is None:
            return None
        assets = self._assets(DK_TAG)
        a = assets.get(name) or assets.get("tmp-" + name)      # tmp-: a replace interrupted before its rename
        if a is None:
            return None
        os.makedirs(WORK, exist_ok=True)
        p = os.path.join(WORK, name)
        try:
            self.rel.download(a, p)
        except Exception:
            return None                     # optional source: the caller notes it, volumes fall back to minutes
        return p

    def daily_history(self):
        if self.local_dir is not None or self.rel is None:
            return self.local_daily if self.local_daily and os.path.exists(self.local_daily) else None
        a = self._assets(DAILY_TAG).get(DAILY_BARS)
        if a is None:
            return None
        os.makedirs(WORK, exist_ok=True)
        p = os.path.join(WORK, DAILY_BARS)
        self.rel.download(a, p)
        return p


def collect(src, syms, publics, end, days, use_hist, counts, general):
    """-> minutes {sym: {date: cleaned day}}, dh {sym: {date: approx volume}}, dk {sym: {date: daily-kite row}}."""
    want = {}
    for s in syms:
        p = publics.get(s)
        if p is None:
            continue
        for d in needed_dates(p, window_rows(p, end, days)):
            want.setdefault(d, set()).add(s)
    minutes = {s: {} for s in syms}

    def take(path, dates):
        got = read_minutes(path, syms)
        for (s, d), g in got.items():
            if d in dates and s in minutes and d not in minutes[s]:
                minutes[s][d] = clean_day(g)

    missing = []
    for d in sorted(want):
        p = src.minute_file(f"minute-{d}.parquet", f"minute-{d[:7]}")
        if p is None:
            missing.append(d)
            continue
        counts["minute_day_files"] += 1
        take(p, {d})
        if src.local_dir is None:
            os.remove(p)
    hist_needed = sorted({d[:7] for d in missing})
    if use_hist:
        for ym in hist_needed:
            p = src.minute_file(f"minute-hist-{ym}.parquet", "minute-history")
            if p is None:
                continue
            counts["minute_month_files"] += 1
            take(p, {d for d in missing if d[:7] == ym})
            if src.local_dir is None:
                os.remove(p)
    # daily-kite: official close + whole-day volume, one file per year
    dk = {s: {} for s in syms}
    if want:
        import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
        dates = sorted(want)
        for y in range(int(dates[0][:4]), int(dates[-1][:4]) + 1):
            p = src.daily_kite(y)
            if p is None:
                general.append({"level": "note", "text": f"daily-kite {y} not available: volumes from 1-minute candles "
                                                         "(they miss the closing auction of F&O stocks)"})
                continue
            t = pq.read_table(p, columns=["symbol", "date", "close", "volume", "fetched_on"])
            t = t.filter(pc.is_in(pc.cast(t.column("symbol"), pa.string()), value_set=pa.array(syms, type=pa.string())))
            counts["daily_kite_files"] += 1
            for row in t.to_pylist():
                d = str(row["date"])[:10]
                if row["symbol"] in dk and d in want and row["symbol"] in want[d]:
                    dk[row["symbol"]][d] = {"close": row["close"], "volume": row["volume"],
                                            "fetched_on": str(row["fetched_on"])[:10] if row["fetched_on"] else None}
                    counts["daily_kite_rows"] += 1
            if src.local_dir is None:
                os.remove(p)
    general.extend({"level": "error", "text": t} for t in src.failed)
    # sessions in a window still without minutes or daily-kite -> fall back for the baseline
    need_dh = False
    for s in syms:
        p = publics.get(s)
        if p is None:
            continue
        rows = window_rows(p, end, days)
        for d in needed_dates(p, rows):
            if d not in dk[s] and (d not in minutes[s] or minutes[s][d]["n"] < MIN_BARS):
                need_dh = True
    dh = {s: {} for s in syms}
    if need_dh:
        path = src.daily_history()
        if path is None:
            general.append({"level": "note", "text": "daily-history not available: baseline sessions without minute data are left out"})
        else:
            import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
            t = pq.read_table(path, columns=["symbol", "date", "close", "turnover"])
            t = t.filter(pc.is_in(pc.cast(t.column("symbol"), pa.string()), value_set=pa.array(syms, type=pa.string())))
            df = t.to_pandas()
            counts["daily_history_rows"] = int(len(df))
            for row in df.itertuples(index=False):
                d = str(row.date)[:10]
                if row.close and row.close > 0 and np.isfinite(row.turnover) and row.turnover > 0:
                    dh[str(row.symbol)][d] = float(row.turnover) / float(row.close)
    counts["minute_days_missing"] = sum(1 for s in syms for d in want if s in want[d] and d not in minutes[s])
    return minutes, dh, dk


def run(syms, end, days, use_hist, src, data_dir):
    counts = {"minute_day_files": 0, "minute_month_files": 0, "daily_history_rows": 0, "minute_days_missing": 0,
              "daily_kite_files": 0, "daily_kite_rows": 0}
    general = []
    publics = {s: load_public(os.path.join(data_dir, "backtest", "raw_ohlc", f"{s}.json")) for s in syms}
    nifty = load_public(os.path.join(data_dir, "backtest", "raw_indices", "Nifty_50.json"))
    minutes, dh, dk = collect(src, syms, publics, end, days, use_hist, counts, general)
    doc = assemble(syms, end, days, publics, nifty, minutes, dh, general, SOURCES_NOTE, dk)
    return doc, counts


def write_outputs(doc, rel=None, out_local=None):
    end = doc["end_date"]
    js = isd.to_json(doc)
    md = markdown(doc).encode()
    if out_local:
        os.makedirs(out_local, exist_ok=True)
        with open(os.path.join(out_local, f"{end}.json"), "wb") as f:
            f.write(js)
        with open(os.path.join(out_local, "summary.md"), "wb") as f:
            f.write(md)
    if rel is not None:
        rel.priv.put_bytes(f"{OUT_DIR}/{end}.json", js, f"stock snapshot: {end}")
        rel.priv.put_bytes(f"{OUT_DIR}/summary.md", md, f"stock snapshot: summary {end}")
    return js, md


def log_counts(doc, counts):
    n_sess = sum(len(s["sessions"]) for s in doc["stocks"])
    n_min = sum(1 for s in doc["stocks"] for x in s["sessions"] if x.get("minute"))
    n_cas = sum(1 for s in doc["stocks"] for x in s["sessions"] if x.get("closing_auction_day"))
    n_iss = sum(len(v) for v in doc["data_status"]["by_symbol"].values()) + len(doc["data_status"]["general"])
    print(f"Symbols: {len(doc['symbols'])}; sessions analysed: {n_sess} ({n_min} with 1-minute data); "
          f"minute files read: {counts['minute_day_files']} daily + {counts['minute_month_files']} monthly; "
          f"stock-days without minute data: {counts['minute_days_missing']}; "
          f"daily-history rows used: {counts['daily_history_rows']}; "
          f"daily-kite files read: {counts.get('daily_kite_files', 0)}, rows used: {counts.get('daily_kite_rows', 0)}; "
          f"closing-auction days: {n_cas}; data notes: {n_iss}.")


def main():
    try:
        syms, end, days, use_hist = parse_config()
    except ValueError as e:
        print(f"::error::{e}")
        return 1
    if len(sys.argv) == 6 and sys.argv[1] == "--local":
        src = Source(local_dir=sys.argv[2], local_daily=None if sys.argv[3] == "-" else sys.argv[3])
        doc, counts = run(syms, end, days, use_hist, src, sys.argv[4])
        write_outputs(doc, out_local=sys.argv[5])
    else:
        rel = isd.Rel()
        if not rel.priv.ok:
            print("::error::no private-repo access (SECRETS_REPO / SECRETS_REPO_PAT); nothing written")
            return 1
        doc, counts = run(syms, end, days, use_hist, Source(rel=rel), DATA)
        write_outputs(doc, rel=rel)
        print("Written: 2 files to the private repo.")
    log_counts(doc, counts)
    if doc["data_status"]["overall"] == "incomplete":
        print("::error::data incomplete (see data_status in the private output); everything available was written")
        return 1
    if doc["data_status"]["overall"] == "ok_with_notes":
        print("::warning::finished with data notes (see data_status in the private output)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages (they can carry data or URLs)
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        print(f"::error::{type(e).__name__}; message withheld from the public log")
        sys.exit(1)
