#!/usr/bin/env python3
"""
minute_bars.py — a private archive of 1-minute candles for EVERY NSE stock
Zerodha lists, for intraday analysis and backtests (daily open/high/low/close
can't show whether a stock fell 2% before or after rising 2%; minute bars can).

Source: Kite's historical-data API with the HUF login (paid Connect plan).
Kite allows 3 historical requests a second (no daily cap; we use 2.2 to leave
room for the ranges job), serves at most 60
days of minute candles per request, and has minute data back to about 2015.

Storage: release files in the PRIVATE repo (licensed data stays private; a git
repo should stay under ~1 GB, but GitHub doesn't cap the total size of release
files, only 2 GiB per file and 1,000 files per release).
  release "minute-YYYY-MM"  ->  minute-YYYY-MM-DD.parquet   one file per day
  release "minute-history"  ->  minute-hist-YYYY-MM.parquet one file per month
Columns: symbol (str), time (timestamp, IST, minute start), open, high, low,
close (float64), volume (int64). Parquet with zstd compression.

Modes
  archive            today's candles for all NSE stocks (after the close), plus
                     any of the last 30 trading days still missing
  history [budget]   resumable backfill, month by month, oldest first, from
                     Feb 2015 to the day before the daily archive started;
                     stops after `budget` minutes (default 320) and records
                     progress in market/minute_progress.json (private repo)
  daily [budget]     Kite "day" candles (official close, full-day volume incl.
                     the closing auction) for the same universe; also run at
                     the end of every archive. See daily() below.

Why daily candles too: since 3 Aug 2026 F&O-eligible stocks stop continuous
trading at 15:15 and get their official close from the closing auction
(15:15-15:35; from 7 Dec 2026 15:30-15:40, scripts/market_session.py). Kite's
minute candles end at 15:14 for them and carry no auction print, so neither the
official close nor the full-day volume can be rebuilt from minutes.
  release "daily-kite"      ->  daily-kite-YYYY.parquet  one file per year
                                (daily-kite-part-NNN.parquet checkpoints while the first backfill runs)
Columns: symbol (str), date (date), open, high, low, close (float64, close =
the official close), volume (int64, whole day incl. the auction), fetched_on
(date the row was fetched: Kite adjusts past candles for splits/bonuses as of
that day, same caveat as the minute history).

Prices: Kite adjusts past candles for splits/bonuses as of the fetch date, so
history files are adjusted to their fetch date (parquet metadata "fetched_on")
while the daily minute files (minute-YYYY-MM-DD) keep that day's prices; re-adjust
before comparing across a corporate action. daily-kite rows are adjusted as of their
fetched_on; a stock Kite re-adjusts is re-fetched in full on the next run
(progress "daily_adjusted"), so each stock's rows share one basis.
Universe: Kite's NSE instrument list, equity type, excluding bonds/G-secs/
T-bills. Delisted stocks aren't in today's list, so the history has
survivorship bias for them.
Prints counts only.
"""
import datetime as dt, io, json, os, re, sys, threading, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from private_repo import PrivateRepo

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
RATE = 2.2                     # requests per second: under Kite's 3/s, leaving room for the ranges job
WORKERS = 3
HIST_START = dt.date(2015, 2, 1)
PROGRESS = "market/minute_progress.json"
DAILY_TAG = "daily-kite"
DAY_SPAN = 1999                # days per "day" request (Kite serves up to 2000 days of day candles per request)
DAILY_REFETCH = 5              # each update re-fetches the last 5 saved sessions (Kite corrects recent candles)
DAILY_BATCH = 300              # stocks per backfill part file (a resumable checkpoint)
DAILY_BUDGET_MIN = int(os.environ.get("DAILY_BUDGET_MIN", "90"))
ADJ_TOL = 0.005                # a re-fetched close >0.5% off the saved one: Kite re-adjusted (split/bonus)
PART_RE = re.compile(r"^daily-kite-part-(\d{3,})\.parquet$")
# Debt and other non-equity series that Kite also types as "EQ" on NSE
NON_EQUITY = re.compile(r"-(N\d|Y\d|Z\d|GB|GS|SG|TB|D\d|P\d|NB|IV|RR|MF)$")


# ── Kite ─────────────────────────────────────────────────────────────────────
def kite_client():
    from kiteconnect import KiteConnect
    from kite_token_reader import get_kite_token
    token, stale = get_kite_token(allow_overnight=True)   # yesterday's login works until ~06:00
    key = os.environ.get("KITE_API_KEY", "")
    if not token or stale or not key:
        return None
    k = KiteConnect(api_key=key, timeout=30)
    k.set_access_token(token)
    return k


def universe(kite):
    """{tradingsymbol: instrument_token} for NSE equities."""
    out = {}
    for i in kite.instruments("NSE"):
        s = i.get("tradingsymbol", "")
        if i.get("segment") == "NSE" and i.get("instrument_type") == "EQ" and s and not NON_EQUITY.search(s):
            out[s] = i["instrument_token"]
    return out


class Limiter:
    def __init__(self, rate):
        self.gap, self.next, self.lock = 1.0 / rate, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


def fetch_all(kite, toks, frm, to, deadline=None, sink=None, batch=200):
    """Minute candles for every symbol between two dates (inclusive, <= 60
    days), fetched in batches of `batch` stocks. Each finished batch goes to
    `sink` (a ParquetSink) and is then dropped, so a whole month for ~2,700
    stocks never sits in memory at once.
    Returns (stocks_with_data, failed_symbols, stopped_early)."""
    from concurrent.futures import ThreadPoolExecutor
    lim, failed, stop, got = Limiter(RATE), [], threading.Event(), 0

    def one(item, res):
        sym, tok = item
        if stop.is_set():
            return
        for attempt in range(4):
            if deadline and time.monotonic() > deadline:
                stop.set()
                return
            lim.wait()
            try:
                c = kite.historical_data(tok, dt.datetime.combine(frm, dt.time(0, 0)),
                                         dt.datetime.combine(to, dt.time(23, 59)), "minute")
                if c:
                    res[sym] = c
                return
            except Exception as e:
                name = type(e).__name__
                if "Token" in name:                 # login expired: no point continuing
                    stop.set()
                    failed.append(sym)
                    return
                if name in ("PermissionException", "InputException"):
                    return                          # not retryable: Kite has no candles to give for this stock
                time.sleep(2.0 * (attempt + 1))     # 429 / network: back off and retry
        failed.append(sym)

    items = sorted(toks.items())
    with ThreadPoolExecutor(WORKERS) as ex:
        for i in range(0, len(items), batch):
            res = {}
            list(ex.map(lambda it: one(it, res), items[i:i + batch]))
            if stop.is_set():
                break
            got += len(res)
            if sink is not None and res:
                sink.add(res)
    return got, failed, stop.is_set()


# ── Parquet ──────────────────────────────────────────────────────────────────
class ParquetSink:
    """Builds one Parquet file in memory, one row group per batch of stocks."""
    COLS = ("symbol", "time", "open", "high", "low", "close", "volume")

    def __init__(self):
        import pyarrow as pa, pyarrow.parquet as pq
        self.pa = pa
        self.schema = pa.schema([("symbol", pa.dictionary(pa.int32(), pa.string())),
                                 ("time", pa.timestamp("ms", tz="Asia/Kolkata")),
                                 ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
                                 ("close", pa.float64()), ("volume", pa.int64())],
                                metadata={b"fetched_on": dt.datetime.now(IST).date().isoformat().encode(),
                                          b"note": b"Kite adjusts past candles for splits/bonuses as of fetched_on; "
                                                   b"daily files keep that day's prices. Re-adjust with corporate actions before comparing."})
        self.buf = io.BytesIO()
        self.w = pq.ParquetWriter(self.buf, self.schema, compression="zstd", compression_level=9)
        self.rows = 0

    def add(self, res):
        pa, cols = self.pa, {k: [] for k in self.COLS}
        for s in sorted(res):
            for c in res[s]:
                t = c["date"]
                if not isinstance(t, dt.datetime):
                    t = dt.datetime.fromisoformat(str(t))
                if t.tzinfo is None:
                    t = t.replace(tzinfo=IST)
                cols["symbol"].append(s)
                cols["time"].append(t)
                for f in ("open", "high", "low", "close"):
                    cols[f].append(float(c[f]))
                try:
                    v = int(c.get("volume") or 0)
                except (TypeError, ValueError, OverflowError):   # NaN / junk in old candles
                    v = None
                # Kite's older candles occasionally carry a corrupt volume beyond 64 bits
                # (Mar 2015 crashed the backfill): store it as missing, keep the prices.
                cols["volume"].append(v if v is not None and -2**63 <= v < 2**63 else None)
        if not cols["symbol"]:
            return
        arr = [pa.array(cols["symbol"], type=pa.string()).dictionary_encode().cast(self.schema.field("symbol").type),
               pa.array(cols["time"], type=self.schema.field("time").type)] + \
              [pa.array(cols[f], type=pa.float64()) for f in ("open", "high", "low", "close")] + \
              [pa.array(cols["volume"], type=pa.int64())]
        self.w.write_table(pa.Table.from_arrays(arr, schema=self.schema))
        self.rows += len(cols["symbol"])

    def close(self):
        self.w.close()
        return self.buf.getvalue()


def to_parquet(res):
    sink = ParquetSink()
    sink.add(res)
    return sink.close(), sink.rows


# ── Releases in the private repo ─────────────────────────────────────────────
class Releases:
    def __init__(self, priv):
        self.repo, self.hdr = priv.repo, dict(priv.hdr)

    def _call(self, method, url, data=None, headers=None):
        h = dict(self.hdr, **(headers or {}))
        req = PrivateRepo._req(url, h, data=data, method=method)   # the key never follows a redirect
        with urllib.request.urlopen(req, timeout=900) as r:
            body = r.read()
            return json.loads(body) if body else None

    def release(self, tag, title, body_text="1-minute candles, NSE equities (Kite). Parquet, zstd."):
        try:
            return self._call("GET", f"https://api.github.com/repos/{self.repo}/releases/tags/{tag}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        body = json.dumps({"tag_name": tag, "name": title, "body": body_text,
                           "draft": False, "prerelease": True}).encode()
        return self._call("POST", f"https://api.github.com/repos/{self.repo}/releases", body,
                          {"Content-Type": "application/json"})

    def assets(self, rel):
        out, page = [], 1
        while True:
            got = self._call("GET", f"https://api.github.com/repos/{self.repo}/releases/{rel['id']}/assets?per_page=100&page={page}")
            out += got or []
            if not got or len(got) < 100:
                return out
            page += 1

    def has(self, rel, name):
        return any(a["name"] == name for a in self.assets(rel))

    def upload(self, rel, name, data):
        for a in self.assets(rel):
            if a["name"] == name:                  # replace a partial or earlier copy
                self._call("DELETE", f"https://api.github.com/repos/{self.repo}/releases/assets/{a['id']}")
        url = f"https://uploads.github.com/repos/{self.repo}/releases/{rel['id']}/assets?name={name}"
        return self._call("POST", url, data, {"Content-Type": "application/octet-stream"})

    def delete(self, asset):
        self._call("DELETE", f"https://api.github.com/repos/{self.repo}/releases/assets/{asset['id']}")

    def replace(self, rel, name, data):
        """Swap in a new copy of `name` without a window where neither exists: upload as tmp-<name>, delete the
        old copy, rename. A run that dies in between leaves tmp-<name>, which readers take (pick())."""
        tmp = "tmp-" + name
        new = self.upload(rel, tmp, data)
        for a in self.assets(rel):
            if a["name"] == name:
                self.delete(a)
        body = json.dumps({"name": name}).encode()
        return self._call("PATCH", f"https://api.github.com/repos/{self.repo}/releases/assets/{new['id']}", body,
                          {"Content-Type": "application/json"})

    @staticmethod
    def pick(assets, name):
        """The asset `name`, or the tmp- copy a replace() left behind."""
        by = {a["name"]: a for a in assets}
        return by.get(name) or by.get("tmp-" + name)

    def download(self, asset, path):
        """Asset bytes to `path`. GitHub redirects to a signed storage URL that must not get our token."""
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        url = f"https://api.github.com/repos/{self.repo}/releases/assets/{asset['id']}"
        h = dict(self.hdr, Accept="application/octet-stream")
        for attempt in range(4):
            try:
                try:
                    with urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url, headers=h), timeout=900) as r:
                        data = r.read()
                except urllib.error.HTTPError as e:
                    if e.code not in (301, 302, 303, 307, 308):
                        raise
                    with urllib.request.urlopen(urllib.request.Request(e.headers["Location"], headers={"User-Agent": "nse-tracker"}),
                                                timeout=900) as r:
                        data = r.read()
                with open(path, "wb") as f:
                    f.write(data)
                return path
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))


def too_many_failed(failed, toks):
    """Transient failures (429s, network) above ~1% of stocks: don't save the file as
    complete; the next run fetches it again. A few stragglers are accepted (and
    counted in the progress file) so one bad symbol can't block the backfill."""
    return len(failed) > max(10, len(toks) // 100)


# ── modes ────────────────────────────────────────────────────────────────────
def month_end(m0):
    return dt.date(m0.year + (m0.month == 12), m0.month % 12 + 1, 1) - dt.timedelta(days=1)


def months(start, end):
    m = dt.date(start.year, start.month, 1)
    while m <= end:
        yield m, min(end, month_end(m))
        m = month_end(m) + dt.timedelta(days=1)


def archive(kite, priv, day=None, with_daily=True):
    """Save today's file, and any of the last 30 days that are missing (a day
    without a login, or a run that never happened). Kite serves 60 days of
    minute candles, so missed days can still be fetched."""
    import market_session
    t0 = time.monotonic()
    today = day or dt.datetime.now(IST).date()
    rels = Releases(priv)
    prog, sha = priv.get_json(PROGRESS, None)
    prog = prog or {}
    start = max(dt.date.fromisoformat(prog["archive_from"]), today - dt.timedelta(days=30)) \
        if prog.get("archive_from") else today
    toks, fetched_days = None, 0
    no_session = set(prog.get("no_session", []))
    # A past day is noted as "no trading" only in a run where Kite demonstrably answers: its probe is empty
    # AND another day's probe in the same run has candles. An empty answer for every day (a Kite blip, a lapsed
    # historical permission) used to mark each real session of the last 30 days as closed for good (review R02).
    kite_answers, maybe_closed = False, []

    def note_closed(days):
        for d_ in days:
            print(f"{d_}: no trading (not in the holiday calendar) — noted, skipped from now on.")
            no_session.add(d_.isoformat())
        prog["no_session"] = sorted(no_session)
        prog_now, sha_now = priv.get_json(PROGRESS, None)
        prog_now = prog_now or {}
        prog_now["no_session"] = prog["no_session"]
        priv.put_json(PROGRESS, prog_now, f"minute bars: {days[-1]} had no trading", sha_now)

    span = (today - start).days
    # today first: it is the newest download and the one a later cut-off or the 3-day cap must not cost;
    # then the missed days, oldest first
    for k in [span] + list(range(span)):
        d = start + dt.timedelta(days=k)
        ses = market_session.session(d)
        if not ses or d.isoformat() in no_session or (d == today and dt.datetime.now(IST) < ses[1] and day is None):
            continue
        if fetched_days >= 3:                     # at most 3 days per run (~21 min each); later runs catch up
            print("Catch-up limit reached for this run; the next run continues.")
            break
        rel = rels.release(f"minute-{d:%Y-%m}", f"Minute candles {d:%b %Y}")
        name = f"minute-{d.isoformat()}.parquet"
        if rels.has(rel, name) and not (d == today and os.environ.get("FORCE") == "1"):
            continue
        toks = toks or universe(kite)
        # Probe one liquid stock first: a holiday missing from the calendar costs
        # one request, not a ~2,700-request pass repeated for 30 days.
        probes = [toks[s_] for s_ in ("RELIANCE", "HDFCBANK", "TCS", "INFY") if s_ in toks][:2]
        if probes:
            try:
                if not any(kite.historical_data(p_, dt.datetime.combine(d, dt.time(0, 0)),
                                                dt.datetime.combine(d, dt.time(23, 59)), "minute") for p_ in probes):
                    if d >= today:
                        print(f"{d}: no candles from Kite yet — retried next run.")
                    elif kite_answers:
                        note_closed([d])
                    else:
                        maybe_closed.append(d)
                        print(f"{d}: no candles — decided once Kite returns candles for another day.")
                    continue
                kite_answers = True
                if maybe_closed:
                    note_closed(maybe_closed)
                    maybe_closed = []
            except Exception as e:
                if "Token" in type(e).__name__:
                    print("Kite login expired — stopping."); break
        sink = ParquetSink()
        got, failed, stopped = fetch_all(kite, toks, d, d, sink=sink)
        data = sink.close()
        fetched_days += 1
        if stopped:
            print(f"{d}: stopped early with {got} of {len(toks)} stocks (login expired?) — not saved; the next run retries.")
            break
        if not got:
            print(f"{d}: no candles")
            continue
        if too_many_failed(failed, toks):
            print(f"{d}: {len(failed)} stocks failed after retries (rate limit / network) — not saved; the next run retries.")
            continue
        rels.upload(rel, name, data)
        print(f"{d}: saved {sink.rows:,} candles for {got} of {len(toks)} stocks ({len(failed)} failed), {len(data)/1e6:.1f} MB.")
        if not prog.get("archive_from"):
            prog_now, sha = priv.get_json(PROGRESS, None)
            prog_now = prog_now or {}
            prog_now["archive_from"] = prog["archive_from"] = d.isoformat()   # the history backfill stops the day before
            priv.put_json(PROGRESS, prog_now, "minute bars: daily archive started", sha)
    if day is None and with_daily:
        # official close + whole-day volume (the minute candles of F&O stocks miss the closing auction)
        # job timeout 180 min: daily gets what is left of ~160 min after the minute days (resumable)
        run_daily(kite, priv, max(0, min(DAILY_BUDGET_MIN, 160 - int((time.monotonic() - t0) // 60))))


def history(kite, priv, budget_min=320):
    deadline = time.monotonic() + budget_min * 60
    prog, _ = priv.get_json(PROGRESS, None)
    prog = prog or {}
    if prog.get("archive_from"):
        end = dt.date.fromisoformat(prog["archive_from"]) - dt.timedelta(days=1)
    else:   # daily archive not started yet: only whole months, so no part-month is marked done
        t = dt.datetime.now(IST).date()
        end = dt.date(t.year, t.month, 1) - dt.timedelta(days=1)
    done = set(prog.get("months_done", []))
    rels = Releases(priv)
    rel = rels.release("minute-history", "Minute candles history")
    # A month whose file is already in the release but is not noted in the progress file (the run was cut
    # off, or the note failed to save, after the upload): continue from the saved file instead of
    # downloading the month again. A file is uploaded only for a complete month (see below).
    try:
        saved = {a.get("name") for a in rels.assets(rel) if a.get("state", "uploaded") == "uploaded" and a.get("size", 1)}
    except Exception as e:
        print(f"::warning::could not list the saved history files ({type(e).__name__})")
        saved = set()
    adopt = sorted(k for k in (f"{m0:%Y-%m}" for m0, _ in months(HIST_START, end))
                   if k not in done and f"minute-hist-{k}.parquet" in saved)
    if adopt:
        done |= set(adopt)
        print(f"{len(adopt)} month(s) already saved as files but not noted: noted as done, not downloaded again.")
        try:
            prog, sha = priv.get_json(PROGRESS, None)
            prog = prog or {}
            prog["months_done"] = sorted(done | set(prog.get("months_done", [])))
            prog["updated_at"] = dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
            priv.put_json(PROGRESS, prog, f"minute history: {len(adopt)} saved month(s) noted", sha)
        except Exception as e:
            print(f"::warning::could not save the progress note ({type(e).__name__}); the next run notes it")
    toks = universe(kite)
    did, last_dur = 0, 30 * 60
    for m0, m1 in months(HIST_START, end):
        key = f"{m0:%Y-%m}"
        if key in done:
            continue
        if time.monotonic() > deadline - max(35 * 60, 1.3 * last_dur):   # don't start a month we can't finish
            break
        t_month = time.monotonic()
        sink = ParquetSink()
        got, failed, stopped = fetch_all(kite, toks, m0, m1, deadline, sink=sink)
        data = sink.close()
        if stopped:
            print(f"{key}: stopped before finishing (time budget or login expired); redone next run.")
            break
        if too_many_failed(failed, toks):
            print(f"{key}: {len(failed)} stocks failed after retries (rate limit / network) — not marked done; redone next run.")
            break
        if got:
            rels.upload(rel, f"minute-hist-{key}.parquet", data)
            print(f"{key}: {sink.rows:,} candles, {got} stocks with data, {len(failed)} failed, {len(data)/1e6:.0f} MB")
        elif m0 >= dt.date(2015, 4, 1):        # no stock at all has candles: permission lapse / outage (review R02)
            print(f"{key}: no candles for any stock — not marked done (Kite historical permission?); redone next run.")
            break
        else:
            print(f"{key}: no candles (before the data starts)")
        done.add(key)
        last_dur = time.monotonic() - t_month
        prog, sha = priv.get_json(PROGRESS, None)   # re-read: the daily archive may have written it
        prog = prog or {}
        prog["months_done"] = sorted(done)
        if failed:
            prog.setdefault("failed", {})[key] = len(failed)
        prog["updated_at"] = dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
        priv.put_json(PROGRESS, prog, f"minute history: {key}", sha)
        did += 1
    remaining = sum(1 for m0, _ in months(HIST_START, end) if f"{m0:%Y-%m}" not in done)
    print(f"Done {did} month(s) this run; {remaining} to go.")
    return remaining


# ── daily candles (official close + full-day volume) ─────────────────────────
def day_windows(frm, to):
    """[frm, to] split into inclusive windows of at most DAY_SPAN days (one "day" request each)."""
    out, a = [], frm
    while a <= to:
        b = min(to, a + dt.timedelta(days=DAY_SPAN - 1))
        out.append((a, b))
        a = b + dt.timedelta(days=1)
    return out


def _ist_date(t):
    if not isinstance(t, dt.datetime):
        if isinstance(t, dt.date):
            return t
        t = dt.datetime.fromisoformat(str(t))
    return (t.astimezone(IST) if t.tzinfo else t).date()


def fetch_days(kite, items, deadline=None, batch=200):
    """Day candles for items [(symbol, token, from_date, to_date)]. A symbol counts only if every window of its
    range came back (no part-histories). Returns (res {symbol: [(date, o, h, l, c, v)]}, ok_symbols (fetched,
    with or without candles), failed_symbols, stop_reason None | "login" | "time")."""
    from concurrent.futures import ThreadPoolExecutor
    lim, failed, stop, why = Limiter(RATE), [], threading.Event(), []
    res, ok = {}, []

    def one(item, out):
        sym, tok, frm, to = item
        rows = []
        for a, b in day_windows(frm, to):
            for attempt in range(4):
                if stop.is_set():
                    return
                if deadline and time.monotonic() > deadline:
                    why.append("time"); stop.set()
                    return
                lim.wait()
                try:
                    c = kite.historical_data(tok, dt.datetime.combine(a, dt.time(0, 0)),
                                             dt.datetime.combine(b, dt.time(23, 59)), "day")
                    rows += c or []
                    break
                except Exception as e:
                    name = type(e).__name__
                    if "Token" in name:             # login expired: stop cleanly, nothing half-done is saved
                        why.append("login"); stop.set()
                        return
                    if name in ("PermissionException", "InputException"):
                        break                       # no candles for this window (e.g. before listing)
                    time.sleep(2.0 * (attempt + 1))
            else:
                failed.append(sym)
                return
        out[sym] = rows

    with ThreadPoolExecutor(WORKERS) as ex:
        for i in range(0, len(items), batch):
            out = {}
            list(ex.map(lambda it: one(it, out), items[i:i + batch]))
            if stop.is_set():
                break
            for sym, rows in out.items():
                ok.append(sym)
                by = {}
                for c in rows:
                    try:
                        v = int(c.get("volume") or 0)
                    except (TypeError, ValueError, OverflowError):
                        v = None
                    by[_ist_date(c["date"])] = (float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"]),
                                                v if v is not None and -2**63 <= v < 2**63 else None)
                if by:
                    res[sym] = [(d,) + by[d] for d in sorted(by)]
    return res, ok, failed, (why[0] if why else None)


def daily_schema():
    import pyarrow as pa
    return pa.schema([("symbol", pa.string()), ("date", pa.date32()),
                      ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
                      ("volume", pa.int64()), ("fetched_on", pa.date32())])


def daily_table(res, fetched_on):
    """{symbol: [(date, o, h, l, c, v)]} -> pyarrow table (daily_schema), sorted by symbol, date."""
    import pyarrow as pa
    cols = {k: [] for k in ("symbol", "date", "open", "high", "low", "close", "volume")}
    for s in sorted(res):
        for d, o, h, l, c, v in res[s]:
            for k, x in zip(cols, (s, d, o, h, l, c, v)):
                cols[k].append(x)
    sch = daily_schema()
    arrs = [pa.array(cols[k], type=sch.field(k).type) for k in cols]
    arrs.append(pa.array([fetched_on] * len(cols["symbol"]), type=pa.date32()))
    return pa.Table.from_arrays(arrs, schema=sch)


def daily_bytes(table, year=None):
    """Parquet bytes (zstd) with the fetch-date caveat in the file metadata."""
    import pyarrow.parquet as pq, pyarrow.compute as pc
    f = table.column("fetched_on")
    lo, hi = (pc.min(f).as_py(), pc.max(f).as_py()) if table.num_rows else (None, None)
    meta = {b"fetched_on": dt.datetime.now(IST).date().isoformat().encode(),
            b"fetched_on_range": f"{lo}..{hi}".encode(),
            b"source": b"Kite historical day candles (close = official close, volume = whole day incl. closing auction)",
            b"note": b"Kite adjusts past candles for splits/bonuses as of each row's fetched_on; "
                     b"re-adjust with corporate actions before comparing across one."}
    if year is not None:
        meta[b"year"] = str(year).encode()
    t = table.replace_schema_metadata(meta)
    buf = io.BytesIO()
    pq.write_table(t, buf, compression="zstd", compression_level=9, row_group_size=250_000)
    return buf.getvalue()


def read_daily(path, lo=None, hi=None):
    """A daily-kite parquet as a table (daily_schema), optionally only dates lo..hi."""
    import pyarrow.parquet as pq, pyarrow.compute as pc
    t = pq.read_table(path)
    t = t.select(list(daily_schema().names)).cast(daily_schema())
    if lo is not None:
        t = t.filter(pc.and_(pc.greater_equal(t["date"], lo), pc.less_equal(t["date"], hi)))
    return t


def merge_daily(old, new, repl):
    """Rows of `old` for symbol s on/after repl[s] are replaced by `new`; other old rows are kept.
    Returns (merged table sorted by symbol, date; symbols whose re-fetched close moved > ADJ_TOL on a common day)."""
    import pyarrow as pa, pyarrow.compute as pc
    if old is None or not old.num_rows:
        return new.sort_by([("symbol", "ascending"), ("date", "ascending")]), set()
    rt = pa.table({"symbol": pa.array(list(repl), pa.string()), "_from": pa.array(list(repl.values()), pa.date32())})
    o = old.join(rt, "symbol", join_type="left outer")
    keep = pc.fill_null(pc.or_kleene(pc.is_null(o["_from"]), pc.less(o["date"], o["_from"])), True)
    changed = set()
    ov = o.filter(pc.invert(keep)).select(["symbol", "date", "close"]).rename_columns(["symbol", "date", "old_close"])
    if ov.num_rows and new.num_rows:
        j = ov.join(new.select(["symbol", "date", "close"]), ["symbol", "date"], join_type="inner")
        if j.num_rows:
            with_old = pc.greater(j["old_close"], 0)
            j = j.filter(with_old)
            diff = pc.abs(pc.subtract(pc.divide(j["close"], j["old_close"]), 1.0))
            changed = set(pc.unique(j.filter(pc.greater(diff, ADJ_TOL))["symbol"]).to_pylist())
    kept = o.filter(keep).select(list(daily_schema().names)).cast(daily_schema())
    out = pa.concat_tables([kept, new.cast(daily_schema())])
    return out.sort_by([("symbol", "ascending"), ("date", "ascending")]), changed


def write_year(rels, rel, year, new, repl, work, assets=None):
    """Merge `new` rows (one year) into daily-kite-<year>.parquet in the release; returns (rows, changed symbols)."""
    name = f"daily-kite-{year}.parquet"
    a = Releases.pick(assets if assets is not None else rels.assets(rel), name)
    old = None
    if a is not None:
        p = rels.download(a, os.path.join(work, name))
        old = read_daily(p)
        os.remove(p)
    out, changed = merge_daily(old, new, repl)
    rels.replace(rel, name, daily_bytes(out, year))
    return out.num_rows, changed


def last_closed_session(now=None):
    """The latest session whose closing auction is over (15 min after the close) as of `now` (IST)."""
    import market_session
    now = now or dt.datetime.now(IST)
    d = now.date()
    s = market_session.session(d)
    if s and now >= s[1] + dt.timedelta(minutes=15):
        return d
    for k in range(1, 15):
        if market_session.session(d - dt.timedelta(days=k)):
            return d - dt.timedelta(days=k)
    return d - dt.timedelta(days=1)


def sessions_back(day, n):
    """The date n-1 sessions before `day` (so [result, day] holds n sessions); calendar of market_session."""
    import market_session
    d, seen = day, 0
    for _ in range(40):
        if market_session.session(d):
            seen += 1
            if seen >= n:
                return d
        d -= dt.timedelta(days=1)
    return d


def update_progress(priv, fn, msg):
    """Read-modify-write of the progress file; a concurrent write (409) re-reads and re-applies."""
    for attempt in range(3):
        prog, sha = priv.get_json(PROGRESS, None)
        prog = prog or {}
        fn(prog)
        try:
            priv.put_json(PROGRESS, prog, msg, sha, retries=1)
            return prog
        except urllib.error.HTTPError as e:
            if e.code not in (409, 422) or attempt == 2:
                raise
            time.sleep(3)


def daily(kite, priv, budget_min=DAILY_BUDGET_MIN, now=None, work=None):
    """Kite day candles for every stock in universe() into the private release "daily-kite".
    First runs: a resumable backfill from HIST_START, DAILY_BATCH stocks per part file (progress key
    "daily_from" = backfill start, "daily_parts" = parts saved); when every stock is done the parts are merged
    into one file per year and "daily_done" = the last session saved. Afterwards each run fetches from
    DAILY_REFETCH sessions before "daily_done" to the last finished session (re-fetching recent candles picks
    up Kite's corrections) and merges; a stock never fetched before gets its full history.
    Login expired / time budget used up: stops, saves nothing half-done; the next run continues. Counts only."""
    import tempfile
    now = now or dt.datetime.now(IST)
    deadline = time.monotonic() + budget_min * 60
    if now.time() < dt.time(5, 40):                      # overnight: the login ends ~06:00
        deadline = min(deadline, time.monotonic() + (dt.datetime.combine(now.date(), dt.time(5, 40), IST) - now).total_seconds())
    today, last = now.date(), last_closed_session(now)
    prog, _ = priv.get_json(PROGRESS, None)
    prog = prog or {}
    if prog.get("daily_done") and prog["daily_done"] >= last.isoformat():
        print("Daily candles: already up to date.")
        return "up_to_date"
    rels = Releases(priv)
    rel = rels.release(DAILY_TAG, "Daily candles (Kite)",
                       "Kite day candles, NSE equities: official close and whole-day volume (incl. closing auction). "
                       "One parquet per year. Private: licensed data.")
    try:
        toks = universe(kite)
    except Exception as e:
        if "Token" in type(e).__name__:
            print("Daily candles: Kite login expired — stopping.")
            return "login"
        raise
    own = work is None
    work = work or tempfile.mkdtemp(prefix="daily-kite-")
    try:
        if not prog.get("daily_done"):
            r = _daily_backfill(kite, priv, rels, rel, toks, prog, today, last, deadline, work)
            if r != "merged":
                return r
            prog, _ = priv.get_json(PROGRESS, None)
            if prog.get("daily_done", "") >= last.isoformat():
                return "merged"
        return _daily_update(kite, priv, rels, rel, toks, prog, today, last, deadline, work)
    finally:
        if own:
            import shutil
            shutil.rmtree(work, ignore_errors=True)


def _daily_backfill(kite, priv, rels, rel, toks, prog, today, last, deadline, work):
    if not prog.get("daily_from"):
        update_progress(priv, lambda p: p.__setitem__("daily_from", HIST_START.isoformat()), "daily candles: backfill started")
    parts = dict(prog.get("daily_parts") or {})
    done = {s for v in parts.values() for s in v["symbols"]}
    todo = sorted(s for s in toks if s not in done)
    nwin = len(day_windows(HIST_START, last))
    print(f"Daily candles backfill: {len(done)} stocks done, {len(todo)} to go ({nwin} requests each).")
    nxt = max([int(PART_RE.match(n).group(1)) for n in parts] + [0]) + 1
    finished = True
    for i in range(0, len(todo), DAILY_BATCH):
        chunk = todo[i:i + DAILY_BATCH]
        est = len(chunk) * nwin / RATE * 1.3 + 60
        if time.monotonic() + est > deadline:
            print("Daily candles: time budget left is too short for the next batch; the next run continues.")
            finished = False
            break
        res, ok, failed, why = fetch_days(kite, [(s, toks[s], HIST_START, last) for s in chunk], deadline)
        if why:
            print(f"Daily candles: stopped ({'Kite login expired' if why == 'login' else 'time budget'}); "
                  f"this batch not saved, the next run continues.")
            return why
        if too_many_failed(failed, chunk):
            print(f"Daily candles: {len(failed)} of {len(chunk)} stocks failed after retries — batch not saved; the next run retries.")
            return "failed"
        if len(chunk) >= 50 and not res:        # no stock in the batch has a candle: permission lapse, not data (R02)
            print("Daily candles: no candles for any stock in the batch — not saved; the next run retries.")
            return "failed"
        name = f"daily-kite-part-{nxt:03d}.parquet"
        nxt += 1
        t = daily_table(res, today)
        rels.upload(rel, name, daily_bytes(t))
        entry = {"symbols": sorted(ok), "to": last.isoformat(), "rows": t.num_rows, "failed": len(failed)}
        update_progress(priv, lambda p: p.setdefault("daily_parts", {}).__setitem__(name, entry),
                        f"daily candles: backfill part {name}")
        parts[name] = entry
        print(f"Daily candles: part saved, {len(ok)} stocks ({len(res)} with candles, {len(failed)} failed), {t.num_rows:,} rows.")
    if not finished:
        return "partial"
    # every stock has been attempted: merge the parts into one file per year (failed stragglers are fetched
    # in full by the next update, as stocks never seen before)
    assets = rels.assets(rel)
    paths = []
    for name in sorted(parts):
        a = Releases.pick(assets, name)
        if a is None:
            print("Daily candles: a backfill part is missing from the release — redoing its stocks next run.")
            update_progress(priv, lambda p: (p.get("daily_parts") or {}).pop(name, None), "daily candles: part missing")
            return "failed"
        paths.append(rels.download(a, os.path.join(work, name)))
    syms = {s for v in parts.values() for s in v["symbols"]}
    repl = {s: HIST_START for s in syms}
    total = 0
    for y in range(HIST_START.year, last.year + 1):
        lo, hi = dt.date(y, 1, 1), dt.date(y, 12, 31)
        import pyarrow as pa
        new = pa.concat_tables([read_daily(p, lo, hi) for p in paths])
        if not new.num_rows:
            continue
        rows, _ = write_year(rels, rel, y, new, repl, work, assets)
        total += rows
    done_to = min(v["to"] for v in parts.values()) if parts else last.isoformat()

    def fin(p):
        p["daily_done"] = done_to
        p["daily_syms"] = sorted(syms)
        p["daily_updated_on"] = today.isoformat()
        p["daily_rows"] = total
        p.pop("daily_parts", None)
    update_progress(priv, fin, "daily candles: backfill merged")
    for a in rels.assets(rel):
        if PART_RE.match(a["name"]):
            rels.delete(a)
    for p in paths:
        os.remove(p)
    print(f"Daily candles backfill merged: {len(syms)} stocks, {total:,} rows in {last.year - HIST_START.year + 1} yearly files.")
    return "merged"


def _daily_update(kite, priv, rels, rel, toks, prog, today, last, deadline, work):
    import pyarrow.compute as pc
    frm = sessions_back(dt.date.fromisoformat(prog["daily_done"]), DAILY_REFETCH)
    known = set(prog.get("daily_syms") or [])
    items = [(s, toks[s], frm if s in known else HIST_START, last) for s in sorted(toks)]
    new_syms = sum(1 for s in toks if s not in known)
    est = sum(len(day_windows(a, b)) for _, _, a, b in items) / RATE * 1.2
    if time.monotonic() + est > deadline:
        print("Daily candles: not enough time budget left for today's update; the next run does it.")
        return "time"
    res, ok, failed, why = fetch_days(kite, items, deadline)
    if why:
        print(f"Daily candles: stopped ({'Kite login expired' if why == 'login' else 'time budget'}); nothing saved, the next run retries.")
        return why
    if too_many_failed(failed, toks):
        print(f"Daily candles: {len(failed)} stocks failed after retries — not saved; the next run retries.")
        return "failed"
    t = daily_table(res, today)
    # only stocks that returned candles replace their saved rows (an empty answer never deletes history)
    repl = {s: (frm if s in known else HIST_START) for s in res}
    years = sorted({d.year for d in pc.unique(t["date"]).to_pylist()}) if t.num_rows else []
    assets, changed, rows = rels.assets(rel), set(), 0
    for y in years:
        part = t.filter(pc.equal(pc.year(t["date"]), y))
        n, ch = write_year(rels, rel, y, part, repl, work, assets)
        changed |= ch
        rows += part.num_rows
    got_last = t.num_rows and pc.max(t["date"]).as_py() >= last

    def fin(p):
        if got_last:
            p["daily_done"] = last.isoformat()
        # re-adjusted stocks: drop them so the next run re-fetches their whole history on one adjustment basis
        p["daily_syms"] = sorted((set(p.get("daily_syms") or []) | set(ok)) - changed)
        p["daily_updated_on"] = today.isoformat()
        if changed:                                   # Kite re-adjusted these (split/bonus): older rows are not
            adj = p.setdefault("daily_adjusted", {})
            for s in changed:
                adj[s] = today.isoformat()
    update_progress(priv, fin, f"daily candles: {last}")
    print(f"Daily candles: {len(ok)} stocks fetched ({new_syms} new, full history), {len(failed)} failed, "
          f"{rows:,} rows written to {len(years)} yearly file(s); {len(changed)} stock(s) re-adjusted by Kite."
          + ("" if got_last else " The last session has no day candles yet — retried next run."))
    return "updated"


def run_daily(kite, priv, budget_min=DAILY_BUDGET_MIN):
    """daily() for the end of archive(): its failure is a warning, not a failed archive."""
    try:
        return daily(kite, priv, budget_min)
    except Exception as e:
        print(f"::warning::daily candles failed ({type(e).__name__}); the next run retries.")
        return "error"


def main():
    priv = PrivateRepo()
    kite = kite_client()
    mode = sys.argv[1] if len(sys.argv) > 1 else "archive"
    left = None
    if not priv.ok or kite is None:
        print("No private-repo access or no fresh Kite login today: nothing to do.")
    elif mode == "archive":
        archive(kite, priv)                      # ends with the daily candles (run_daily)
    elif mode == "daily":
        r = daily(kite, priv, int(sys.argv[2]) if len(sys.argv) > 2 else DAILY_BUDGET_MIN)
        return 1 if r in ("failed", "error") else 0
    elif mode == "minutes":
        # First step of the history workflow: only the minute files of today / the missed days, each
        # uploaded as soon as it is downloaded, before the long jobs (daily candles, history months).
        now = dt.datetime.now(IST)
        import market_session
        ses = market_session.session(now.date())
        if (ses and now >= ses[1]) or now.time() < dt.time(5, 40):
            archive(kite, priv, with_daily=False)
            left = -1
        else:
            print("Session not over yet: no minute file to save first.")
    elif mode == "history":
        # Today's archive comes first: GitHub keeps only one waiting run per
        # concurrency group, so a history run started around the close could
        # otherwise push the day's archive out of the queue.
        t0 = time.monotonic()
        try:
            import market_session
            now = dt.datetime.now(IST)
            ses = market_session.session(now.date())
            if (ses and now >= ses[1]) or now.time() < dt.time(5, 40):   # overnight: the last session
                if os.environ.get("MINUTE_DAYS_DONE") == "1":            # the step before saved the minute files
                    run_daily(kite, priv, DAILY_BUDGET_MIN)
                else:
                    archive(kite, priv)
        except Exception as e:
            print(f"::warning::today's archive check failed ({type(e).__name__})")
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 320
        left = history(kite, priv, max(0, budget - int((time.monotonic() - t0) // 60)))
    out = os.environ.get("GITHUB_OUTPUT")
    if out and left is not None:
        with open(out, "a") as f:
            f.write("minutes_done=1\n" if mode == "minutes" else f"remaining={left}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
