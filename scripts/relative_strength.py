#!/usr/bin/env python3
"""
Computes relative-strength stats for every stock we have OHLC data for:
  - N-day return vs its sector index's N-day return (is it beating its own sector?)
  - N-day return vs Nifty 50's N-day return (is it beating the broad market?)
  - trailing correlation between the stock's daily returns and its sector's
    daily returns (is it moving WITH the sector, or independently?)

This directly answers "is the stock moving with or against the tide" —
your original ask. Writes data/backtest/relative_strength.json, read by the
dashboard to show "vs Sector" / "vs Nifty" badges on squeeze/blast/short
cards, and feeds into the conviction score.

Requires: data/backtest/raw_ohlc/*.json (stock prices), 
          data/backtest/raw_indices/*.json (index prices),
          data/backtest/sector_membership.json (symbol -> sector mapping)
"""
import bisect, json, os, glob, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cycles import clean_bars, adjust_corporate_actions, day_gap  # noqa: E402  (same split/bonus fix as Cycles and Ranges)

OHLC_DIR = "data/backtest/raw_ohlc"
INDEX_DIR = "data/backtest/raw_indices"
SECTOR_MAP_PATH = "data/backtest/sector_membership.json"
OUT_PATH = "data/backtest/relative_strength.json"

LOOKBACK_DAYS = 20  # trading days used for both the return comparison and correlation
MAX_MISSING = 2     # sessions the stock may lack in (or after) the window before the figure is withheld


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def index_filename_for(sector_name):
    return sector_name.replace(" ", "_").replace("&", "and") + ".json"


def n_day_return(closes, n):
    if len(closes) < n + 1:
        return None
    return (closes[-1] - closes[-1 - n]) / closes[-1 - n] * 100


def daily_returns(closes):
    return [(closes[i] - closes[i-1]) / closes[i-1] * 100 for i in range(1, len(closes))]


def correlation(a, b):
    n = min(len(a), len(b))
    if n < 5:
        return None
    a, b = a[-n:], b[-n:]
    try:
        return round(statistics.correlation(a, b), 3)
    except (statistics.StatisticsError, AttributeError):
        # statistics.correlation needs Python 3.10+; fall back to manual calc
        mean_a, mean_b = statistics.mean(a), statistics.mean(b)
        cov = sum((x-mean_a)*(y-mean_b) for x, y in zip(a, b))
        std_a = (sum((x-mean_a)**2 for x in a)) ** 0.5
        std_b = (sum((y-mean_b)**2 for y in b)) ** 0.5
        if std_a == 0 or std_b == 0:
            return None
        return round(cov / (std_a * std_b), 3)


def aligned_stats(stock_by_date, index_by_date, n=LOOKBACK_DAYS):
    """(stock n-day return %, index n-day return %, correlation of daily returns) over the
    last n+1 dates on which BOTH traded. The lists used to be paired by position over the
    whole history, so every day missing on one side (16 Nifty days, 5 stock days since 2020)
    shifted them: HDFCBANK vs Nifty came out 0.06 instead of 0.86 (review 28 Nov 2026)."""
    common = sorted(set(stock_by_date) & set(index_by_date))[-(n + 1):]
    if len(common) < n + 1:
        return None, None, None
    # The window must be the index's own last n sessions (give or take MAX_MISSING). A stock with a hole in
    # its bars otherwise reaches back for its 21st bar: 173 stocks had a "20d" figure measured from Dec 2022
    # (INDOTECH "vs Nifty (20d) +1008.83%") and ICICILIFE's ran over 38 sessions (L24, 17 Dec 2026).
    sessions = sorted(index_by_date)
    if len(sessions) - 1 - bisect.bisect_left(sessions, common[0]) > n + MAX_MISSING:
        return None, None, None
    s = [stock_by_date[d] for d in common]
    m = [index_by_date[d] for d in common]
    return ((s[-1] - s[0]) / s[0] * 100, (m[-1] - m[0]) / m[0] * 100,
            correlation(daily_returns(s), daily_returns(m)))


def main():
    sector_data = load_json(SECTOR_MAP_PATH, {"symbol_to_sectors": {}})
    symbol_to_sectors = sector_data.get("symbol_to_sectors", {})

    # Load Nifty 50 as the market benchmark
    nifty_series = load_json(os.path.join(INDEX_DIR, "Nifty_50.json"), [])
    nifty_series = sorted(nifty_series, key=lambda p: p["date"])
    nifty_closes = [p["close"] for p in nifty_series]
    nifty_dates = [p["date"] for p in nifty_series]
    nifty_by_date = {p["date"]: p["close"] for p in nifty_series if p.get("close")}
    nifty_ret_20d = n_day_return(nifty_closes, LOOKBACK_DAYS)
    nifty_daily_rets = daily_returns(nifty_closes)
    print(f"Nifty 50: {len(nifty_series)} days loaded, 20d return {nifty_ret_20d}")

    # Pre-load all sector index series once
    sector_series_cache = {}

    def get_sector_series(sector_name):
        if sector_name not in sector_series_cache:
            path = os.path.join(INDEX_DIR, index_filename_for(sector_name))
            series = load_json(path, [])
            sector_series_cache[sector_name] = {p["date"]: p["close"] for p in series if p.get("close")}
        return sector_series_cache[sector_name]

    ohlc_files = sorted(glob.glob(os.path.join(OHLC_DIR, "*.json")))
    print(f"Found {len(ohlc_files)} stock OHLC files.")

    results = {}
    for path in ohlc_files:
        symbol = os.path.splitext(os.path.basename(path))[0]
        series = load_json(path, [])
        if not series or len(series) < LOOKBACK_DAYS + 5:
            continue
        bars = clean_bars(sorted(series, key=lambda p: p["date"]))
        if len(bars) < LOOKBACK_DAYS + 5 or not nifty_dates:
            continue
        if day_gap(bars[-1]["date"], nifty_dates[-1]) > 7:
            continue   # no bar for over a week: suspended, delisted or renamed - a frozen price isn't strength
        bars, _events, _warn = adjust_corporate_actions(bars, symbol)   # CONCORDBIO's 1:1 bonus read as -70% vs Nifty; R13: KNOWN_CA too
        by_date = {b["date"]: b["c"] for b in bars}

        stock_ret_20d, nifty_ret_20d, corr_nifty = aligned_stats(by_date, nifty_by_date)
        vs_nifty = round(stock_ret_20d - nifty_ret_20d, 2) if stock_ret_20d is not None else None

        sectors = symbol_to_sectors.get(symbol, [])
        sector_comparisons = []
        for sector_name in sectors:
            sec_by_date = get_sector_series(sector_name)
            if not sec_by_date:
                continue
            s_ret, sec_ret_20d, corr_sector = aligned_stats(by_date, sec_by_date)
            if sec_ret_20d is None:
                continue
            vs_sector = round(s_ret - sec_ret_20d, 2)
            sector_comparisons.append({
                "sector": sector_name,
                "sector_return_20d": round(sec_ret_20d, 2),
                "vs_sector_pct": vs_sector,
                "correlation_with_sector": corr_sector,
            })

        results[symbol] = {
            "stock_return_20d": round(stock_ret_20d, 2) if stock_ret_20d is not None else None,
            "nifty_return_20d": round(nifty_ret_20d, 2) if nifty_ret_20d is not None else None,
            "vs_nifty_pct": vs_nifty,
            "correlation_with_nifty": corr_nifty,
            "sectors": sector_comparisons,
        }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "lookback_days": LOOKBACK_DAYS,
            "as_of": nifty_dates[-1] if nifty_dates else None,
            "results": results,
        }, f)

    print(f"\nComputed relative strength for {len(results)} symbols.")
    print(f"Written to {OUT_PATH}")


if __name__ == "__main__":
    main()
