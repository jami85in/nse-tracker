#!/usr/bin/env python3
"""Delivery %: how much of each day's traded volume was taken into demat.

Reads NSE's public "full" securities bhavcopy (products/content/
sec_bhavdata_full_DDMMYYYY.csv on the archive server, the same file the price
worker reads) and keeps DELIV_PER for the last KEEP sessions in
data/lab/delivery.json:

  {"generated_at": ..., "dates": [oldest .. newest],
   "symbols": {"SYM": [pct or null, ...]},   # aligned with "dates"
   "status": {...}, "no_file": [...]}

A high delivery % on a breakout day means buyers kept the shares (conviction);
a low one means mostly same-day churn. The dashboard shows the latest value
against the stock's own 20-session average.

Public market data only; no secrets. If NSE can't be reached the previous file
is kept and "status" says so. A file whose DATE1 column isn't the requested day
(NSE sometimes serves the previous file for an unpublished day) is rejected.

Usage: python scripts/lab_delivery.py [--from-file DATE CSV]   (offline test)
"""
import csv, datetime as dt, io, json, os, sys, time, urllib.error, urllib.request

ROOT = os.getcwd()
DEST = os.path.join(ROOT, "data", "lab", "delivery.json")
KEEP = 30                       # sessions kept
MAX_FETCH = 12                  # downloads per run (the first run backfills over a few runs)
URLS = ["https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv",
        "https://archives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"]
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) nse-tracker-lab", "Accept": "text/csv,*/*"}
SERIES_RANK = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DEADLINE = time.monotonic() + 6 * 60     # the Lab workflow has a 15-minute limit for everything

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import market_session as MS          # NSE holidays and weekend special sessions
except Exception:                        # noqa: BLE001 - weekdays only if it can't be read
    MS = None


def session_days(today, n):
    """The last n NSE session dates up to today (holidays skipped when the calendar knows them)."""
    out, d = [], today
    while len(out) < n and d > today - dt.timedelta(days=n * 3):
        ok = d.weekday() < 5
        if MS is not None:
            try:
                ok = MS.session(d) is not None
            except Exception:            # noqa: BLE001
                ok = d.weekday() < 5
        if ok:
            out.append(d)
        d -= dt.timedelta(days=1)
    return sorted(out)


def fetch(day):
    """(text or None, note)."""
    seen = []
    for tmpl in URLS:
        url, last = tmpl.format(d=day.strftime("%d%m%Y")), "not tried"
        for attempt in (1, 2):
            if time.monotonic() + 50 > DEADLINE:
                last = "time budget"
                break
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                    return r.read().decode("utf-8-sig", "replace"), "ok"
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code in (401, 403, 404):
                    break
            except Exception as e:       # noqa: BLE001 - network error, timeout
                last = type(e).__name__
            time.sleep(3 * attempt)
        seen.append(last)
    # "HTTP 404" (which can mark the day as never published) only when every host said 404
    return None, ("HTTP 404" if all(n == "HTTP 404" for n in seen) else " / ".join(seen))


def parse(text, day):
    """{symbol: delivery %} for one file, or (None, reason) if it isn't that day's file."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return None, "empty file"
    head = [h.strip().upper() for h in rows[0]]
    need = ("SYMBOL", "SERIES", "DATE1", "DELIV_PER")
    if any(c not in head for c in need):
        return None, "unexpected header"
    i_sym, i_ser, i_dt, i_dp = (head.index(c) for c in need)
    want = day.strftime("%d-%b-%Y").upper()
    out, rank, dates = {}, {}, set()
    for r in rows[1:]:
        if len(r) <= max(i_sym, i_ser, i_dt, i_dp):
            continue
        ser = r[i_ser].strip().upper()
        if ser not in SERIES_RANK:
            continue
        dates.add(r[i_dt].strip().upper())
        try:
            v = float(r[i_dp].strip())
        except ValueError:
            continue                     # "-": no delivery figure for that row
        if not 0 <= v <= 100:
            continue
        sym = r[i_sym].strip().upper()
        if sym in out and rank[sym] <= SERIES_RANK[ser]:
            continue                     # the EQ row wins over BE/BZ/SM/ST
        out[sym], rank[sym] = round(v, 1), SERIES_RANK[ser]
    if dates and want not in dates:
        return None, f"file is for {sorted(dates)[0].title()}, not {want.title()}"
    if not out:
        return None, "no delivery figures"
    return out, ""


def main():
    now = dt.datetime.now(IST)
    today = now.date() if now.hour >= 18 else now.date() - dt.timedelta(days=1)   # NSE posts it in the evening
    try:
        old = json.load(open(DEST))
        by_day = {}
        for i, d in enumerate(old.get("dates") or []):
            by_day[d] = {s: v[i] for s, v in (old.get("symbols") or {}).items() if i < len(v) and v[i] is not None}
        no_file = set(old.get("no_file") or [])
    except Exception:                    # noqa: BLE001 - missing or damaged: start again
        old, by_day, no_file = {}, {}, set()

    offline = None
    if len(sys.argv) == 4 and sys.argv[1] == "--from-file":
        offline = (dt.date.fromisoformat(sys.argv[2]), open(sys.argv[3], encoding="utf-8-sig").read())
        today = max(today, offline[0])

    days = session_days(today, KEEP)
    fetched, notes, tries = 0, [], 0
    for d in sorted(days, reverse=True):          # newest first
        key = d.isoformat()
        if key in by_day or key in no_file:
            continue
        if offline:
            if d != offline[0]:
                continue
            text, note = offline[1], "ok"
        else:
            if tries >= MAX_FETCH or time.monotonic() > DEADLINE:
                notes.append("stopped early: download budget used up")
                break
            tries += 1
            text, note = fetch(d)
            time.sleep(1)
        if text is None:
            notes.append(f"{key}: {note}")
            if note == "HTTP 404" and (today - d).days >= 4:
                no_file.add(key)                  # not published days later: stop asking
            continue
        vals, why = parse(text, d)
        if vals is None:
            notes.append(f"{key}: {why}")
            continue
        by_day[key] = vals
        fetched += 1

    keep = sorted(k for k in by_day if k in {x.isoformat() for x in days})[-KEEP:]
    # A renamed stock (data/symbol_renames.json, as the price files): its sessions under the old symbol go under
    # the new one, so the 20-day average does not start again on the rename day (review L19).
    try:
        renames = json.load(open(os.path.join(os.path.dirname(DEST), "..", "symbol_renames.json")))
    except Exception:                    # noqa: BLE001 - no file: nothing to join
        renames = {}
    for o_, r_ in (renames.items() if isinstance(renames, dict) else []):
        n_ = str((r_ or {}).get("to") or "").upper() if isinstance(r_, dict) else ""
        if not n_ or n_ == o_:
            continue
        for k in keep:
            if o_ in by_day[k]:
                v_ = by_day[k].pop(o_)
                by_day[k].setdefault(n_, v_)
    syms = sorted({s for k in keep for s in by_day[k]})
    out = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M IST"),
        "source": "NSE archive sec_bhavdata_full (public): DELIV_PER, EQ row preferred over BE/BZ/SM/ST",
        "dates": keep,
        "symbols": {s: [by_day[k].get(s) for k in keep] for s in syms},
        "no_file": sorted(x for x in no_file if x >= (keep[0] if keep else "")),
        "status": {"ok": bool(keep) and (fetched > 0 or not notes), "added_days": fetched,
                   "latest": keep[-1] if keep else None, "checked_at": now.strftime("%Y-%m-%d %H:%M IST"),
                   "notes": notes[:6]},
    }
    same = lambda o: json.dumps([o.get("dates"), o.get("symbols"), o.get("no_file"),
                                 (o.get("status") or {}).get("ok")], sort_keys=True)   # notes alone don't commit
    if old and same(old) == same(out):
        print(f"delivery: unchanged ({len(keep)} sessions, {len(syms)} symbols)")
        return 0
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    with open(DEST, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"delivery: {fetched} new session(s), {len(keep)} kept, {len(syms)} symbols, {len(notes)} note(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
