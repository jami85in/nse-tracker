#!/usr/bin/env python3
"""
Incremental historical backtest data collector — OHLC version.

Upgraded from close-only to full OHLC (open, high, low, close) per day per
symbol, now that the Cloudflare Worker exposes those fields from the
bhavcopy. This enables a proper (not close-proxy) stop-loss simulation
later, since real stops trigger on intraday low, not just the close.

Also supports the FULL NSE equity universe (not just Nifty 500) via the
Worker's /symbols?universe=all endpoint — set BACKTEST_UNIVERSE=all to
track every EQ-series stock (~2000+), covering names like WALCHANNAG that
aren't Nifty 500 members.

Same resumable, multi-chunk-per-run design as before. Existing close-only
raw_closes/*.json files are left in place (harmless, superseded going
forward) — new data lands in raw_ohlc/*.json.
"""
import json, os, sys, time, datetime, urllib.request, urllib.error, urllib.parse

WORKER_URL = os.environ.get("BACKTEST_WORKER_URL", "").rstrip("/")
CHUNK_DAYS = int(os.environ.get("BACKTEST_CHUNK_DAYS", "28"))
START_DATE = os.environ.get("BACKTEST_START_DATE", "2020-09-01")
UNIVERSE = os.environ.get("BACKTEST_UNIVERSE", "nifty500")  # "nifty500" or "all"

# Daily incremental refresh: keeps the OHLC frontier current every evening,
# independent of the historical backfill. The backfill sets done=True once it
# reaches the frontier and then stops forever, which froze the data at the last
# completed chunk (the stale-price root cause). Daily mode ignores that flag and
# just re-fetches a short trailing window, merging new trading days in.
DAILY_MODE = os.environ.get("BACKTEST_MODE", "").lower() == "daily"
DAILY_LOOKBACK_DAYS = int(os.environ.get("BACKTEST_DAILY_LOOKBACK_DAYS", "12"))

DATA_DIR = "data/backtest"
# Overridable so an older-history backfill (ohlc_extend_history.yml) can write
# to its own folder and progress file, leaving the live raw_ohlc/ that the
# scanner and daily refresh use completely untouched.
OHLC_DIR = os.environ.get("BACKTEST_OHLC_DIR", os.path.join(DATA_DIR, "raw_ohlc"))
PROGRESS_PATH = os.environ.get("BACKTEST_PROGRESS_PATH", os.path.join(DATA_DIR, "progress_ohlc.json"))
# Optional last date to collect (inclusive). Unset = up to yesterday.
END_DATE = os.environ.get("BACKTEST_END_DATE", "")
SYMBOLS_PATH = os.path.join(DATA_DIR, "symbols_all.json" if UNIVERSE == "all" else "symbols.json")

# Which bhavcopy series to ask the worker for. Empty = the worker's default
# (EQ only). The daily refresh asks for "EQ,BE,BZ": when NSE moves a small cap
# to trade-to-trade (BE/BZ, delivery only) while it is under surveillance, the
# stock leaves the EQ list, and with EQ alone its price file simply stopped —
# 227 stocks had gaps of more than two weeks in the last year (SILGO,
# WALCHANNAG ...). Bars come back in exactly the same format whatever the
# series, and if a stock shows up in two series on one day the EQ row wins.
SERIES = os.environ.get("BACKTEST_SERIES", "").replace(" ", "")

# "replace" (default): fetched bars overwrite stored ones for the same date.
# "fill": only dates a stock doesn't have yet are added, and only real trading
# days (dates present in the reference large caps below) — used by the one-off
# trade-to-trade gap fill, so it can never alter an existing bar or bring back
# a holiday copy.
MERGE_MODE = os.environ.get("BACKTEST_MERGE", "replace").lower()
CALENDAR_SYMBOLS = ("RELIANCE", "HDFCBANK", "TCS", "INFY")


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def get_symbol_universe():
    syms = load_json(SYMBOLS_PATH, None)
    if syms and DAILY_MODE and UNIVERSE == "all":
        # The saved list froze when the backfill ended: no stock listed after July 2026 has a price
        # file, and a renamed symbol's file just stops. Add the worker's current EQ names (only ever
        # added, never dropped, so one bad reply can't shrink the universe).
        try:
            req = urllib.request.Request(f"{WORKER_URL}/symbols?universe=all",
                                         headers={"User-Agent": "nse-tracker-backtest/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                live = json.loads(resp.read().decode()).get("symbols") or []
            new = sorted(set(live) - set(syms))
            if new and len(live) > len(syms) // 2:
                syms = sorted(set(syms) | set(new))
                save_json(SYMBOLS_PATH, syms)
                print(f"Universe: +{len(new)} symbol(s) from the worker's current list")
        except Exception as e:
            print(f"Universe refresh skipped ({type(e).__name__}); using the saved list.")
    if syms:
        return syms
    try:
        universe_param = "?universe=all&debug=1" if UNIVERSE == "all" else ""
        url = f"{WORKER_URL}/symbols{universe_param}"
        req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-backtest/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())
        if data.get("error"):
            print(f"Worker returned an error fetching symbols: {data['error']}")
            if data.get("debug"):
                print(f"Worker debug log: {data['debug']}")
            return []
        if data.get("symbols"):
            universe = sorted(data["symbols"])
            save_json(SYMBOLS_PATH, universe)
            print(f"Seeded {len(universe)} symbols ({UNIVERSE} universe) via Worker, as_of={data.get('as_of')}")
            return universe
        print(f"Worker responded but had no 'symbols' field. Raw response: {json.dumps(data)[:500]}")
    except urllib.error.HTTPError as e:
        body = e.read().decode() if hasattr(e, "read") else ""
        print(f"HTTP error fetching symbol list: {e.code} {e.reason}. Body: {body[:500]}")
    except Exception as e:
        print(f"Could not fetch symbol list via Worker: {type(e).__name__}: {e}")

    if UNIVERSE == "all":
        print("Falling back to the Nifty 500 list so collection can still proceed "
              "(full-universe expansion can be retried once the /symbols?universe=all "
              "endpoint issue is fixed).")
        try:
            url = f"{WORKER_URL}/symbols"
            req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-backtest/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
            if data.get("symbols"):
                universe = sorted(data["symbols"])
                save_json(SYMBOLS_PATH, universe)
                print(f"Fallback: seeded {len(universe)} Nifty 500 symbols.")
                return universe
        except Exception as e2:
            print(f"Fallback also failed: {e2}")
    return []


def fetch_chunk(start_str, end_str, symbols):
    symbols_param = ",".join(symbols)
    url = (f"{WORKER_URL}/backtest?start={start_str}&end={end_str}"
           f"&symbols={urllib.parse.quote(symbols_param)}")
    if SERIES:
        url += f"&series={urllib.parse.quote(SERIES)}"
    req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-backtest/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode())


_calendar = None


def trading_calendar():
    """Dates on which the reference large caps traded (holiday copies are
    already purged from their files). Used only in fill mode."""
    global _calendar
    if _calendar is None:
        days = set()
        for sym in CALENDAR_SYMBOLS:
            days.update(pt.get("date") for pt in load_json(os.path.join(OHLC_DIR, f"{sym}.json"), []))
        days.discard(None)
        _calendar = days
    return _calendar


def merge_ohlc(chunk_ohlc):
    updated = set()
    added = 0
    fill = MERGE_MODE == "fill"
    calendar = trading_calendar() if fill else None
    for sym, series in chunk_ohlc.items():
        path = os.path.join(OHLC_DIR, f"{sym}.json")
        existing = load_json(path, [])
        by_date = {pt["date"]: pt for pt in existing}
        changed = False
        for pt in series:
            d = pt.get("date")
            if not d:
                continue
            if fill:
                if d in by_date or d not in calendar:
                    continue
                added += 1
            by_date[d] = pt
            changed = True
        if fill and not changed:
            continue
        merged = [by_date[d] for d in sorted(by_date.keys())]
        save_json(path, merged)
        updated.add(sym)
    if fill:
        print(f"  fill mode: added {added} missing bars across {len(updated)} symbols")
    return updated


def process_one_chunk(symbols, progress):
    today = datetime.date.today()
    last_day = today - datetime.timedelta(days=1)
    if END_DATE:
        last_day = min(last_day, datetime.date.fromisoformat(END_DATE))
    chunk_start = datetime.date.fromisoformat(progress["next_chunk_start"])
    chunk_end = min(chunk_start + datetime.timedelta(days=CHUNK_DAYS - 1), last_day)

    if chunk_start > last_day:
        progress["done"] = True
        progress["last_run"] = datetime.datetime.now().isoformat()
        print(f"Reached {last_day}. OHLC collection complete.")
        return "done"

    cs, ce = chunk_start.isoformat(), chunk_end.isoformat()
    print(f"Fetching OHLC chunk {cs} -> {ce} for {len(symbols)} symbols...")

    try:
        result = fetch_chunk(cs, ce, symbols)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        print(f"  Chunk fetch FAILED: {e}. Will retry.")
        return "retry"

    if result.get("error"):
        print(f"  Worker error: {result['error']}. Will retry.")
        return "retry"

    ohlc = result.get("ohlc", {})
    trading_days_fetched = result.get("trading_days_fetched", 0)
    print(f"  fetched={trading_days_fetched}, failed={result.get('trading_days_failed',0)}, symbols_in_response={len(ohlc)}")

    if trading_days_fetched == 0:
        progress["current_chunk_failures"] = progress.get("current_chunk_failures", 0) + 1
        if progress["current_chunk_failures"] >= 4:
            print(f"  Chunk failed 4x — skipping past it (data likely doesn't exist for this range).")
            progress["next_chunk_start"] = (chunk_end + datetime.timedelta(days=1)).isoformat()
            progress["chunks_skipped"] = progress.get("chunks_skipped", 0) + 1
            progress["current_chunk_failures"] = 0
            return "skipped"
        return "retry"

    updated = merge_ohlc(ohlc)
    print(f"  merged OHLC for {len(updated)} symbols this chunk")

    progress["next_chunk_start"] = (chunk_end + datetime.timedelta(days=1)).isoformat()
    progress["chunks_completed"] = progress.get("chunks_completed", 0) + 1
    progress["current_chunk_failures"] = 0
    progress["last_run"] = datetime.datetime.now().isoformat()

    total_days_est = (last_day - datetime.date.fromisoformat(START_DATE)).days
    done_days = (chunk_end - datetime.date.fromisoformat(START_DATE)).days
    pct = round(done_days / total_days_est * 100, 1) if total_days_est > 0 else 100
    print(f"  Progress: {pct}% ({progress['chunks_completed']} chunks done)")
    return "advanced"


def fetch_batched(start_str, end_str, symbols, size=1500):
    """fetch_chunk in batches: 2,382 names already make a ~25 KB request URL."""
    out = {"ohlc": {}, "trading_days_fetched": None}
    for i in range(0, len(symbols), size):
        r = fetch_chunk(start_str, end_str, symbols[i:i + size])
        if r.get("error"):
            return r
        out["ohlc"].update(r.get("ohlc", {}))
        t = r.get("trading_days_fetched", 0)
        out["trading_days_fetched"] = t if out["trading_days_fetched"] is None else min(out["trading_days_fetched"], t)
    return out


def run_daily_refresh(symbols):
    """Incremental frontier refresh — the daily keep-current pass.

    Re-fetches the last DAILY_LOOKBACK_DAYS days for all symbols and merges.
    merge_ohlc dedupes by date, so overlapping days are harmless and the pass
    is fully idempotent (safe to run repeatedly / after holidays). Fetches
    through TODAY because it runs in the evening after the bhavcopy is
    published; if today's isn't available yet the worker simply returns
    nothing for it. Does NOT touch the historical-backfill chunk progress."""
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=DAILY_LOOKBACK_DAYS)).isoformat()
    end = today.isoformat()
    print(f"Daily OHLC refresh: {start} -> {end} for {len(symbols)} symbols...")
    for attempt in range(1, 4):
        try:
            result = fetch_batched(start, end, symbols)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            print(f"  attempt {attempt}: fetch failed ({e}); retrying...")
            time.sleep(6); continue
        if result.get("error"):
            print(f"  attempt {attempt}: worker error ({result['error']}); retrying...")
            time.sleep(6); continue
        ohlc = result.get("ohlc", {})
        tdf = result.get("trading_days_fetched", 0)
        print(f"  fetched days={tdf}, symbols_in_response={len(ohlc)}")
        if tdf == 0 or not ohlc:
            print(f"  attempt {attempt}: empty response; retrying...")
            time.sleep(6); continue
        updated = merge_ohlc(ohlc)
        # newest date now held across the fetched symbols (visibility only)
        newest = ""
        for series in ohlc.values():
            if series:
                d = series[-1].get("date", "")
                if d > newest:
                    newest = d
        prog = load_json(PROGRESS_PATH, {})
        prog["last_daily_refresh"] = datetime.datetime.now().isoformat()
        prog["last_daily_range"] = f"{start}..{end}"
        prog["last_daily_newest_date"] = newest
        save_json(PROGRESS_PATH, prog)
        print(f"  daily refresh merged {len(updated)} symbols; newest bar = {newest}.")
        return
    print("  Daily refresh FAILED after 3 attempts (last-known data preserved).")


def main():
    if not WORKER_URL:
        print("ERROR: BACKTEST_WORKER_URL not set.")
        sys.exit(1)

    symbols = get_symbol_universe()
    if not symbols:
        print("ERROR: no symbol universe found.")
        sys.exit(1)
    print(f"Tracking {len(symbols)} symbols (universe={UNIVERSE}, series={SERIES or 'EQ'}, merge={MERGE_MODE}).")
    if MERGE_MODE == "fill" and not trading_calendar():
        print("ERROR: fill mode needs the reference price files to build a trading calendar.")
        sys.exit(1)

    # Daily keep-current pass runs independently of the historical backfill.
    if DAILY_MODE:
        run_daily_refresh(symbols)
        return

    progress = load_json(PROGRESS_PATH, {
        "start_date": START_DATE, "next_chunk_start": START_DATE,
        "chunks_completed": 0, "chunks_skipped": 0,
        "current_chunk_failures": 0, "last_run": None, "done": False,
        "universe": UNIVERSE,
    })

    if progress.get("done"):
        print("OHLC collection already complete. Nothing to do.")
        return

    TIME_BUDGET_SECONDS = int(os.environ.get("BACKTEST_TIME_BUDGET_SECONDS", "480"))
    PAUSE_BETWEEN_CHUNKS_SECONDS = int(os.environ.get("BACKTEST_PAUSE_SECONDS", "5"))

    start_time = time.time()
    chunks_this_run = 0

    while True:
        if time.time() - start_time > TIME_BUDGET_SECONDS:
            print(f"\nTime budget reached after {chunks_this_run} chunk(s). Stopping — next run continues.")
            break
        status = process_one_chunk(symbols, progress)
        save_json(PROGRESS_PATH, progress)
        if status == "done":
            break
        elif status in ("advanced", "skipped"):
            chunks_this_run += 1
        time.sleep(PAUSE_BETWEEN_CHUNKS_SECONDS)

    print(f"\nRun summary: {chunks_this_run} chunk(s) processed in {time.time()-start_time:.0f}s.")


if __name__ == "__main__":
    main()
