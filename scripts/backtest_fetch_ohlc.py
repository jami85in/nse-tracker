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
import re, json, os, sys, time, datetime, http.client, urllib.request, urllib.error, urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from market_session import HOLIDAYS  # noqa: E402
except Exception:                        # the fetch must keep working if the calendar module moves
    HOLIDAYS = {}
try:
    from market_session import SPECIAL_SESSIONS  # noqa: E402
except Exception:
    SPECIAL_SESSIONS = {}

WORKER_URL = os.environ.get("BACKTEST_WORKER_URL", "").rstrip("/")

# Shared key of the price proxy (17 Dec 2026). When the BACKTEST_PROXY_KEY secret is set it goes out as the
# X-Proxy-Key header: only to the worker address, only over https, never on to a redirect target (urllib does
# not copy an "unredirected" header), never in the address and never printed. Not set = not sent, as before.
_PROXY_KEY = os.environ.get("BACKTEST_PROXY_KEY", "").strip()
if _PROXY_KEY and not re.fullmatch(r"[!-~]+", _PROXY_KEY):
    print("::warning::BACKTEST_PROXY_KEY holds a space or a character that cannot go in a header: key not sent.")
    _PROXY_KEY = ""


def _keyed(req):
    u = req.full_url
    if (_PROXY_KEY and WORKER_URL and u.startswith(WORKER_URL + "/")
            and u.startswith(("https://", "http://127.0.0.1:", "http://localhost:"))):
        req.add_unredirected_header("X-Proxy-Key", _PROXY_KEY)
    return req


class _KeyRefused(urllib.request.BaseHandler):
    """A 401 from the worker means the shared key is missing or wrong. Asking again cannot help, and the
    callers would count it as days without data, so the run stops at once: exit 78, nothing marked."""
    def http_error_401(self, req, fp, code, msg, hdrs):
        if WORKER_URL and req.full_url.startswith(WORKER_URL + "/"):
            print("::error::The price proxy refused this run (HTTP 401, "
                  + ("a key was sent" if _PROXY_KEY else "no key was sent")
                  + "): the GitHub secret BACKTEST_PROXY_KEY is missing or differs from the PROXY_KEY secret "
                  "of the Cloudflare worker. Stopped; no day was marked as failed. Enter the same value in "
                  "both, or delete PROXY_KEY on the worker to reopen it.", flush=True)
            raise SystemExit(78)


urllib.request.install_opener(urllib.request.build_opener(_KeyRefused()))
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

# --- Day-by-day fetching (16 Dec 2026) -----------------------------------------------------------
# The worker reads one NSE archive file per weekday. A file that fails (NSE answers slowly or refuses
# now and then) was only counted, and this script accepted whatever came back: on 16 Dec a 12-day
# window returned 4 of 9 days three times running and the log just said "fetched days=4". Now every
# day is tracked: a window is asked for a few days at a time, the days that did not come back are
# asked for again one by one (a bounded number of rounds, with a pause before each), and the log
# names any day still missing. Works with the old worker (days are judged by the bars returned) and
# with the new one (it reports a status per day, so "no file at NSE" is not retried).
DAYS_PER_REQUEST = max(1, int(os.environ.get("BACKTEST_DAYS_PER_REQUEST", "3")))
RETRY_ROUNDS = max(0, int(os.environ.get("BACKTEST_RETRY_ROUNDS", "2")))
RETRY_WAITS = [float(x) for x in os.environ.get("BACKTEST_RETRY_WAIT_SECONDS", "15,45").split(",") if x.strip()] or [15.0]
REQUEST_PAUSE = float(os.environ.get("BACKTEST_REQUEST_PAUSE_SECONDS", "2"))
# Wall-clock limit for one fetch_days call (L08). Without it a worker that hangs costs 90 s per request:
# 33 minutes for one daily pass and hours for one backfill chunk, far past the gap-fill job's 50-minute
# limit (a job killed there commits nothing). Days not asked for in time stay missing and are named.
FETCH_BUDGET_SECONDS = float(os.environ.get("BACKTEST_FETCH_BUDGET_SECONDS", "420"))
# "client": ask the worker for every stock of the series and keep the wanted ones here (one request
# per window instead of one per 1,500 names, so NSE's file is read once, and every stock gets the same
# days). "url": send the names in the address, as before. "auto": client for 400 names or more.
SYMBOL_FILTER = os.environ.get("BACKTEST_SYMBOL_FILTER", "auto").lower()
URL_BATCH = 1500
# Optional (backfill / fill runs): work only on stocks that hold fewer than this many bars when the
# pass starts. The chosen names are kept in the progress file so later runs of the pass use the same list.
ONLY_SHORT_BARS = int(os.environ.get("BACKTEST_ONLY_SHORT_BARS", "0") or 0)
# A day is settled (not asked for again) when its status is one of these.
SETTLED = ("ok", "no_file", "wrong_date", "copy", "not_served")
NET_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError)
INDEX_CALENDAR = os.path.join(DATA_DIR, "raw_indices", "Nifty_50.json")
# Optional one-off: fetch exactly these past dates (comma separated) and add them where a stock has no bar
# for them. For whole-market holes that the look-back window no longer reaches. Never changes a stored bar.
ONLY_DATES = [x.strip() for x in os.environ.get("BACKTEST_DATES", "").split(",") if x.strip()]
MISSING_KEEP_DAYS = 60        # a past day still missing is asked for again on later runs for this long...
MISSING_MAX_TRIES = 5         # ...on at most this many different dates
# Renamed stocks: {"OLD": {"to": "NEW", ...}} (scripts/stitch_renames.py joins the price files). A row
# that still comes under an old symbol is saved in the new symbol's file, and old symbols are never
# tracked. No file, or an empty or unreadable one: no mapping, exactly as before.
RENAMES_PATH = os.environ.get("BACKTEST_RENAMES_PATH", "data/symbol_renames.json")


def load_renames(path=None):
    try:
        with open(path or RENAMES_PATH) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out = {o: r["to"] for o, r in raw.items()
           if isinstance(o, str) and isinstance(r, dict) and isinstance(r.get("to"), str) and r["to"] and r["to"] != o}
    return {o: t for o, t in out.items() if t not in out}      # a chain (A->B, B->C) is not followed


RENAMES = load_renames()


def without_renamed(syms):
    return [s for s in syms if s not in RENAMES] if RENAMES else syms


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
            with urllib.request.urlopen(_keyed(req), timeout=60) as resp:
                live = json.loads(resp.read().decode()).get("symbols") or []
            new = sorted(set(live) - set(syms) - set(RENAMES))
            if new and len(live) > len(syms) // 2:
                syms = sorted(set(syms) | set(new))
                save_json(SYMBOLS_PATH, syms)
                print(f"Universe: +{len(new)} symbol(s) from the worker's current list")
        except Exception as e:
            print(f"Universe refresh skipped ({type(e).__name__}); using the saved list.")
    if syms:
        return without_renamed(syms)
    try:
        universe_param = "?universe=all&debug=1" if UNIVERSE == "all" else ""
        url = f"{WORKER_URL}/symbols{universe_param}"
        req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-backtest/1.0"})
        with urllib.request.urlopen(_keyed(req), timeout=60) as resp:
            data = json.loads(resp.read().decode())
        if data.get("error"):
            print(f"Worker returned an error fetching symbols: {data['error']}")
            if data.get("debug"):
                print(f"Worker debug log: {data['debug']}")
            return []
        if data.get("symbols"):
            universe = without_renamed(sorted(data["symbols"]))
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
            with urllib.request.urlopen(_keyed(req), timeout=60) as resp:
                data = json.loads(resp.read().decode())
            if data.get("symbols"):
                universe = without_renamed(sorted(data["symbols"]))
                save_json(SYMBOLS_PATH, universe)
                print(f"Fallback: seeded {len(universe)} Nifty 500 symbols.")
                return universe
        except Exception as e2:
            print(f"Fallback also failed: {e2}")
    return []


def fetch_chunk(start_str, end_str, symbols):
    """One worker call. symbols=None asks for every stock of the series."""
    url = f"{WORKER_URL}/backtest?start={start_str}&end={end_str}"
    if symbols:
        url += f"&symbols={urllib.parse.quote(','.join(symbols))}"
    if SERIES:
        url += f"&series={urllib.parse.quote(SERIES)}"
    also = weekend_sessions(start_str, end_str)
    if also:                              # the worker reads Saturday / Sunday files only when they are named (L13)
        url += f"&also={','.join(also)}"
    req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-backtest/1.0"})
    with urllib.request.urlopen(_keyed(req), timeout=90) as resp:
        return json.loads(resp.read().decode())


def is_session_day(d):
    """A weekday, or a Saturday / Sunday that market_session lists as a special session (Muhurat, budget day)."""
    return d.weekday() < 5 or d.isoformat() in SPECIAL_SESSIONS


def weekend_sessions(start_str, end_str):
    """Listed special sessions on a Saturday or Sunday from start to end, as ISO dates."""
    out = []
    for k in sorted(SPECIAL_SESSIONS):
        try:
            if start_str <= k <= end_str and datetime.date.fromisoformat(k).weekday() >= 5:
                out.append(k)
        except ValueError:
            pass
    return out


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


def merge_ohlc(chunk_ohlc, add_only=False):
    """add_only: like fill mode (never touch a stored bar) but without the calendar test, for dates named by hand."""
    updated = set()
    added = 0
    fill = MERGE_MODE == "fill" or add_only
    calendar = trading_calendar() if (fill and not add_only) else None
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
                if d in by_date or (calendar is not None and d not in calendar):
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
    # Days of this chunk that an earlier try could not get: only those are asked for again.
    pend = progress.get("chunk_pending_days") or []
    if progress.get("chunk_pending_for") == cs and pend:
        expected = [datetime.date.fromisoformat(k) for k in pend]
        print(f"Fetching OHLC chunk {cs} -> {ce}: {len(expected)} day(s) still missing, for {len(symbols)} symbols...")
    else:
        expected = expected_days(chunk_start, chunk_end, today, use_calendar=True)
        print(f"Fetching OHLC chunk {cs} -> {ce} ({len(expected)} trading days) for {len(symbols)} symbols...")
    progress.pop("chunk_pending_days", None); progress.pop("chunk_pending_for", None)

    by_date, status = fetch_days(expected, symbols)
    drop_copies(by_date, status)
    ohlc = by_symbol(by_date)
    missing = [k for k in sorted(status) if status[k] not in SETTLED]
    print(f"  fetched={len(by_date)}, failed={len(missing)}, symbols_in_response={len(ohlc)}")
    log_days(status)


    updated = merge_ohlc(ohlc)
    print(f"  merged OHLC for {len(updated)} symbols this chunk")

    if missing:
        # Some days did not come. The bars that came are saved, and the chunk is not left behind
        # until the rest arrive (it used to move on, and those days were never asked for again).
        partial = bool(by_date) or bool(progress.get("chunk_partial"))
        progress["current_chunk_failures"] = progress.get("current_chunk_failures", 0) + 1
        if progress["current_chunk_failures"] < 4:
            progress["chunk_pending_days"], progress["chunk_pending_for"] = missing, cs
            progress["chunk_partial"] = partial
            print(f"  {len(missing)} day(s) still missing: {', '.join(missing)} — this chunk is tried again.")
            return "retry"
        note_gaps(progress, missing)
        progress.pop("chunk_partial", None)
        if not partial:                   # nothing at all came back in 4 tries
            print(f"  Chunk failed 4x — skipping past it (data likely doesn't exist for this range).")
            progress["next_chunk_start"] = (chunk_end + datetime.timedelta(days=1)).isoformat()
            progress["chunks_skipped"] = progress.get("chunks_skipped", 0) + 1
            progress["current_chunk_failures"] = 0
            return "skipped"
        print(f"  Giving up on {len(missing)} day(s) after 4 tries (listed in the progress file): {', '.join(missing)}")
    progress.pop("chunk_partial", None)

    progress["next_chunk_start"] = (chunk_end + datetime.timedelta(days=1)).isoformat()
    progress["chunks_completed"] = progress.get("chunks_completed", 0) + 1
    progress["current_chunk_failures"] = 0
    progress["last_run"] = datetime.datetime.now().isoformat()

    total_days_est = (last_day - datetime.date.fromisoformat(START_DATE)).days
    done_days = (chunk_end - datetime.date.fromisoformat(START_DATE)).days
    pct = round(done_days / total_days_est * 100, 1) if total_days_est > 0 else 100
    print(f"  Progress: {pct}% ({progress['chunks_completed']} chunks done)")
    return "advanced"


def expected_days(first, last, today, use_calendar=False):
    """Days from first to last that should have a bar: weekdays, plus a Saturday or Sunday that
    market_session lists as a special session (L13: none of those was ever asked for, so 8 Nov 2026
    is in no file). Known holidays are left out; with use_calendar, so is an
    older day on which neither the Nifty 50 file nor the reference stocks have a bar (a holiday
    this year's list does not hold), so a real holiday is not chased as a missing day."""
    cal = session_calendar() if use_calendar else None
    lo, hi = (min(cal), max(cal)) if cal else ("", "")
    out = []
    d = first
    while d <= last:
        k = d.isoformat()
        if is_session_day(d) and k not in HOLIDAYS:
            if k in SPECIAL_SESSIONS or not (cal and lo <= k <= hi and k not in cal and d < today - datetime.timedelta(days=7)):
                out.append(d)
        d += datetime.timedelta(days=1)
    return out


_sessions = None


def session_calendar():
    """Dates known to be real sessions: the Nifty 50 file plus the reference stocks. Two separate
    archives, so a day one of them lost is still known from the other."""
    global _sessions
    if _sessions is None:
        days = set()
        raw_dir = os.path.join(DATA_DIR, "raw_ohlc")
        for path in [INDEX_CALENDAR] + [os.path.join(d_, f"{s_}.json") for s_ in CALENDAR_SYMBOLS
                                        for d_ in {OHLC_DIR, raw_dir}]:
            days.update(pt.get("date") for pt in load_json(path, []) if isinstance(pt, dict))
        days.discard(None)
        _sessions = days
    return _sessions


_worker_reports_days = False   # set once an answer carries the new worker's per-day status
_client_filter = None      # decided on first use; switched off if the worker refuses a request without names


def _use_client_filter(symbols):
    global _client_filter
    if _client_filter is None:
        _client_filter = SYMBOL_FILTER == "client" or (SYMBOL_FILTER == "auto" and len(symbols) >= 400)
    return _client_filter


def _describe(e):
    """Short reason for the log: never the request address (it is a secret)."""
    if isinstance(e, urllib.error.HTTPError):
        return f"http_{e.code}"
    if isinstance(e, (TimeoutError,)) or "timed out" in str(getattr(e, "reason", e)).lower():
        return "timeout"
    if isinstance(e, ValueError):
        return "bad_answer"
    return type(e).__name__


def request_days(start_str, end_str, symbols):
    """Ask the worker for start..end. Returns (bars, ok, status, error):
    bars   {date: {symbol: bar}} for the wanted symbols,
    ok     dates that came back complete,
    status {date: reason} for dates the worker says it could not serve (new worker only),
    error  a short reason if the request itself failed, else None."""
    global _client_filter, _worker_reports_days
    wanted = set(symbols)
    client = _use_client_filter(symbols)
    # names sent in the address: the old name of a wanted renamed stock is asked for too
    ask = list(symbols) + sorted(o for o, t in RENAMES.items() if t in wanted and o not in wanted)
    batches = [None] if client else [ask[i:i + URL_BATCH] for i in range(0, len(ask), URL_BATCH)]
    bars, ok, status = {}, None, {}
    for bi, batch in enumerate(batches):
        if bi:
            time.sleep(REQUEST_PAUSE)
        try:
            r = fetch_chunk(start_str, end_str, batch)
            if not isinstance(r, dict):
                raise ValueError("not an object")
        except NET_ERRORS as e:
            why = _describe(e)
            if batch is None and isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429:
                _client_filter = False
                print(f"  worker refused a request without names ({why}): sending the names from now on")
                return request_days(start_str, end_str, symbols)
            return {}, set(), {}, why
        if r.get("error"):
            if batch is None:
                _client_filter = False
                print("  worker error on a request without names: sending the names from now on")
                return request_days(start_str, end_str, symbols)
            return {}, set(), {}, "worker_error"
        ohlc = r.get("ohlc")
        if not isinstance(ohlc, dict):
            return {}, set(), {}, "bad_answer"
        seen = set()
        for sym, series in ohlc.items():
            to = RENAMES.get(sym, sym)        # a row under an old symbol belongs to the new symbol's file
            keep = to in wanted
            for pt in series or []:
                d = pt.get("date") if isinstance(pt, dict) else None
                if not d:
                    continue
                seen.add(d)
                if keep and (to == sym or to not in bars.get(d, {})):   # the new symbol's own row wins
                    bars.setdefault(d, {})[to] = pt
        days = r.get("days")
        if isinstance(days, dict):            # new worker: a status for every weekday it tried
            _worker_reports_days = True
            got = {d for d, st in days.items() if st == "ok"}
            for d, st in days.items():
                if st != "ok" and status.get(d) in (None, "no_file", "wrong_date"):
                    status[d] = str(st)[:40]
        else:                                 # old worker: a day counts if any bar came back for it
            got = seen
        ok = got if ok is None else (ok & got)
    ok = ok or set()
    return {d: v for d, v in bars.items() if d in ok}, ok, status, None


def _groups(days, per):
    """Split sorted days into requests of at most `per` days spanning at most a week."""
    out = []
    for d in days:
        if out and len(out[-1]) < per and (d - out[-1][0]).days <= 6:
            out[-1].append(d)
        else:
            out.append([d])
    return out


def fetch_days(expected, symbols, newest_first=False):
    """Get every day in `expected` (a list of dates). First in small windows, then the days that
    did not come back one by one, RETRY_ROUNDS more times with a pause before each round.
    Returns ({date: {symbol: bar}}, {date: status}); status "ok", or why the day is absent."""
    status = {d.isoformat(): "not_tried" for d in expected}
    by_date = {}
    pending = sorted(expected)
    began = time.time()
    for rnd in range(RETRY_ROUNDS + 1):
        if rnd and time.time() - began > FETCH_BUDGET_SECONDS:
            print(f"  time limit of {FETCH_BUDGET_SECONDS:.0f}s reached: {len(pending)} day(s) not asked for again in this run")
            break
        if rnd:
            wait = RETRY_WAITS[min(rnd - 1, len(RETRY_WAITS) - 1)]
            print(f"  {len(pending)} day(s) did not come back ({', '.join(d.isoformat() for d in pending)}); "
                  f"asking again one by one in {wait:.0f}s (retry {rnd} of {RETRY_ROUNDS})...")
            time.sleep(wait)
        groups = _groups(pending, DAYS_PER_REQUEST if rnd == 0 else 1)
        if newest_first:
            groups.reverse()
        for gi, g in enumerate(groups):
            if time.time() - began > FETCH_BUDGET_SECONDS:
                break                     # days not asked for keep their last status and count as missing
            if gi:
                time.sleep(REQUEST_PAUSE)
            bars, ok, st, err = request_days(g[0].isoformat(), g[-1].isoformat(), symbols)
            for d in g:
                k = d.isoformat()
                if k in ok:
                    by_date[k] = bars.get(k, {})
                    status[k] = "ok"
                else:
                    # an older worker skips every Saturday and Sunday and says nothing about them: asking again cannot help
                    status[k] = err or st.get(k) or ("not_served" if d.weekday() >= 5 and _worker_reports_days else "no_data")
        pending = [d for d in pending if status[d.isoformat()] not in SETTLED]
        if not pending:
            break
    return by_date, status


def _stored_previous(day, symbols, limit=300):
    """The bar before `day` already on disk, for up to `limit` symbols."""
    prev = {}
    for sym in sorted(symbols)[:limit]:
        older = [pt for pt in load_json(os.path.join(OHLC_DIR, f"{sym}.json"), [])
                 if isinstance(pt, dict) and pt.get("date", "") < day]
        if older:
            prev[sym] = older[-1]
    return prev


def drop_copies(by_date, status, min_symbols=50, share=0.9):
    """A day the exchange was closed (or has not published yet) can come back as a copy of the
    session before it. Same test as purge_holiday_bars.py, applied before anything is saved: at
    least 90% of the stocks (and at least 50) identical in open, high, low and close to their
    previous bar. Such a day is dropped and marked "copy". Known holidays are dropped too."""
    keys = ("open", "high", "low", "close")
    originals = dict(by_date)
    for k in sorted(originals):
        if k in HOLIDAYS:
            by_date.pop(k, None); status[k] = "copy"
            continue
        earlier = [p for p in originals if p < k]
        prev = originals[max(earlier)] if earlier else _stored_previous(k, originals[k])
        common = [s_ for s_ in originals[k] if s_ in prev]
        if len(common) < min_symbols:
            continue
        same = sum(all(originals[k][s_].get(x) == prev[s_].get(x) for x in keys) for s_ in common)
        if same >= share * len(common):
            by_date.pop(k, None); status[k] = "copy"


def by_symbol(by_date):
    out = {}
    for k in sorted(by_date):
        for sym, pt in by_date[k].items():
            out.setdefault(sym, []).append(pt)
    return out


def log_days(status, today_iso=""):
    missing = [k for k in sorted(status) if status[k] not in SETTLED]
    closed = [k for k in sorted(status) if status[k] in ("no_file", "wrong_date", "copy", "not_served")]
    words = {"no_file": "no file at NSE", "wrong_date": "another day's file", "copy": "copy of the previous session",
             "not_served": "weekend session the worker did not read: update the worker, then fetch it as a named date"}
    if closed:
        print("  no session data (holiday, or not published yet): "
              + ", ".join(f"{k} ({words[status[k]]})" for k in closed))
    if missing:
        print("  STILL MISSING after retries: "
              + ", ".join(f"{k} ({status[k]}{', today: may not be published yet' if k == today_iso else ''})"
                          for k in missing))
    return missing


def note_gaps(progress, missing):
    if missing:
        progress["missing_days"] = sorted(set(progress.get("missing_days") or []) | set(missing))[-400:]


def run_daily_refresh(symbols):
    """Incremental frontier refresh — the daily keep-current pass.

    Re-fetches the last DAILY_LOOKBACK_DAYS days for all symbols and merges.
    merge_ohlc dedupes by date, so overlapping days are harmless and the pass
    is fully idempotent (safe to run repeatedly / after holidays). Fetches
    through TODAY because it runs in the evening after the bhavcopy is
    published; if today's isn't available yet nothing is saved for it.
    Does NOT touch the historical-backfill chunk progress.

    Newest days are asked for first. A past day that stays missing is written to
    the progress file (daily_missing) and asked for again on later runs, even
    after it has left the look-back window. Returns 0 if any day was merged."""
    today = datetime.date.today()
    first = today - datetime.timedelta(days=DAILY_LOOKBACK_DAYS)
    start, end = first.isoformat(), today.isoformat()
    prog = load_json(PROGRESS_PATH, {})
    owed = prog.get("daily_missing") if isinstance(prog.get("daily_missing"), dict) else {}
    oldest = (today - datetime.timedelta(days=MISSING_KEEP_DAYS)).isoformat()
    owed = {k: v for k, v in owed.items() if isinstance(v, dict) and oldest <= k < end and k not in HOLIDAYS}
    expected = expected_days(first, today, today)
    extra = []                            # days owed from earlier runs that have left the look-back window
    for k in sorted(owed):
        try:
            day = datetime.date.fromisoformat(k)
        except ValueError:
            owed.pop(k); continue
        if k < start and is_session_day(day) and int(owed[k].get("tries", 0)) < MISSING_MAX_TRIES:
            extra.append(day)
    print(f"Daily OHLC refresh: {start} -> {end} for {len(symbols)} symbols "
          f"({len(expected)} weekdays{f', plus {len(extra)} earlier day(s) still owed' if extra else ''})...")

    by_date, status = fetch_days(sorted(expected + extra), symbols, newest_first=True)
    drop_copies(by_date, status)
    ohlc = by_symbol(by_date)
    print(f"  fetched days={len(by_date)} of {len(status)}, symbols_in_response={len(ohlc)}")
    missing = log_days(status, end)

    # remember past days that are still missing (dates and counts only)
    # (a day that was not asked for this run because it used up its tries stays on the list until it ages out)
    keep = {k: v for k, v in owed.items() if k not in status}
    for k in missing:
        if k >= end:
            continue                      # today: the workflow's own wait loop asks again
        rec = dict(owed.get(k) or {"tries": 0, "last": ""})
        # Counted once per date, and only after the day has left the look-back window (L08): counted inside
        # it, a day used up its 5 tries within a week and was never asked for again once outside.
        if rec.get("last") != end and k < start:
            rec["tries"] = int(rec.get("tries", 0)) + 1
            rec["last"] = end
            if rec["tries"] == MISSING_MAX_TRIES:
                print(f"  {k}: still missing {MISSING_MAX_TRIES} runs after it left the look-back window — "
                      f"it is no longer asked for (run a gap fill).")
        keep[k] = rec
    prog = load_json(PROGRESS_PATH, {})
    prog["daily_missing"] = keep
    if not ohlc:
        save_json(PROGRESS_PATH, prog)
        print("  Daily refresh FAILED: no day came back (last-known data preserved).")
        return 1
    updated = merge_ohlc(ohlc)
    newest = max(by_date)                 # newest date fetched in this run (visibility only)
    prog["last_daily_refresh"] = datetime.datetime.now().isoformat()
    prog["last_daily_range"] = f"{start}..{end}"
    prog["last_daily_newest_date"] = newest
    save_json(PROGRESS_PATH, prog)
    print(f"  daily refresh merged {len(updated)} symbols; newest bar = {newest}.")
    if [k for k in missing if k < end]:
        print(f"::warning::OHLC refresh: {len([k for k in missing if k < end])} past day(s) still missing after retries: "
              + ", ".join(k for k in missing if k < end))
    return 0


def run_dates(symbols):
    """Fetch the dates named in BACKTEST_DATES. Returns 0 when every one of them was settled."""
    today = datetime.date.today()
    days = []
    for x in ONLY_DATES:
        try:
            d = datetime.date.fromisoformat(x)
        except ValueError:
            print(f"  {x[:12]!r}: not a date (YYYY-MM-DD) — ignored"); continue
        if d >= today or not is_session_day(d) or x in HOLIDAYS:
            print(f"  {x}: today/future, a weekend that is not a listed special session, or a listed holiday — ignored"); continue
        days.append(d)
    if not days:
        print("No usable date."); return 1
    print(f"Fetching {len(days)} named day(s) for {len(symbols)} symbols (added only where a stock has no bar)...")
    by_date, status = fetch_days(sorted(set(days)), symbols)
    drop_copies(by_date, status)
    missing = log_days(status)
    if by_date and not _worker_reports_days:
        # The old worker cannot tell whether NSE sent the file of the day asked for; the daily refresh is
        # protected by its copy test and the purge, an old date named by hand is not.
        print("  The worker in use does not check the file's date (old version): nothing saved. Update the worker first.")
        return 1
    updated = merge_ohlc(by_symbol(by_date), add_only=True)
    print(f"  days fetched: {', '.join(sorted(by_date)) or 'none'}; {len(updated)} stock files gained bars.")
    return 1 if missing else 0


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
    if ONLY_DATES:
        sys.exit(run_dates(symbols))
    if DAILY_MODE:
        sys.exit(run_daily_refresh(symbols))

    progress = load_json(PROGRESS_PATH, {
        "start_date": START_DATE, "next_chunk_start": START_DATE,
        "chunks_completed": 0, "chunks_skipped": 0,
        "current_chunk_failures": 0, "last_run": None, "done": False,
        "universe": UNIVERSE,
    })

    if progress.get("done"):
        print("OHLC collection already complete. Nothing to do.")
        return

    if ONLY_SHORT_BARS > 0:
        if not isinstance(progress.get("only_symbols"), list):
            progress["only_symbols"] = [s_ for s_ in symbols
                                        if len(load_json(os.path.join(OHLC_DIR, f"{s_}.json"), [])) < ONLY_SHORT_BARS]
            save_json(PROGRESS_PATH, progress)
        only = set(progress["only_symbols"])
        symbols = [s_ for s_ in symbols if s_ in only]
        print(f"Only stocks that had fewer than {ONLY_SHORT_BARS} bars when this pass began: {len(symbols)}.")
        if not symbols:
            progress["done"] = True
            save_json(PROGRESS_PATH, progress)
            print("Nothing to fill.")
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
