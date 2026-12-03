#!/usr/bin/env python3
"""Trade Lab: NSE bulk and block deals, kept for 180 days.

Downloads the day's two static report files from NSE's archive server
(content/equities/bulk.csv and block.csv: public market reports, not an
announcement API), merges them into data/lab/deals.json and drops deals older
than 180 days. Each file only ever holds the latest trading day, so the history
builds up from the day this first runs.

If a download fails, the previous deals are kept and the failure is written into
the file's "status" so the Trade Lab page can say the source is down instead of
showing an old list as if it were new.

Insider (PIT/SAST) disclosures are NOT fetched: NSE only publishes them through
its announcement API, which this project does not use.

Usage: python scripts/lab_deals.py [--from-files bulk.csv block.csv]
"""
import csv, datetime as dt, io, json, os, sys, time, urllib.error, urllib.request

ROOT = os.getcwd()
DEST = os.path.join(ROOT, "data", "lab", "deals.json")
KEEP_DAYS = 180
SOURCES = {
    "bulk": ["https://nsearchives.nseindia.com/content/equities/bulk.csv",
             "https://archives.nseindia.com/content/equities/bulk.csv"],
    "block": ["https://nsearchives.nseindia.com/content/equities/block.csv",
              "https://archives.nseindia.com/content/equities/block.csv"],
}
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) nse-tracker-lab", "Accept": "text/csv,*/*"}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def fetch(urls):
    """(text, http_status_or_error, url). Two tries per URL."""
    last = "not tried"
    for url in urls:
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                    return r.read().decode("utf-8-sig", "replace"), r.status, url
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code in (401, 403, 404):
                    break
            except Exception as e:  # network error, timeout
                last = type(e).__name__
            time.sleep(3 * attempt)
    return None, last, urls[-1]


def _num(s):
    s = str(s or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _date(s):
    s = str(s or "").strip()
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return dt.datetime.strptime(s.title() if "%b" in fmt or "%B" in fmt else s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def parse(text, kind):
    """Rows of the NSE bulk/block CSV, matched by header words so a renamed column still works."""
    if not text or not text.strip():
        return [], "empty file"
    if "no record" in text[:300].lower():
        return [], ""                       # NSE's "NO RECORDS" file: a day without deals
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return [], "empty file"
    head = [h.strip().lower() for h in rows[0]]

    def col(*words):
        for i, h in enumerate(head):
            if all(w in h for w in words):
                return i
        return -1

    ci = {"date": col("date"), "symbol": col("symbol"), "name": col("security", "name"), "client": col("client"),
          "side": col("buy"), "qty": col("quantity"), "price": col("price"), "remarks": col("remark")}
    missing = [k for k in ("date", "symbol", "client", "side", "qty", "price") if ci[k] < 0]
    if missing:
        return [], f"unexpected columns (missing {', '.join(missing)})"
    out, bad = [], 0
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        get = lambda k: r[ci[k]].strip() if 0 <= ci[k] < len(r) else ""
        d, q, p = _date(get("date")), _num(get("qty")), _num(get("price"))
        side = get("side").upper()
        side = {"B": "BUY", "BUY": "BUY", "S": "SELL", "SELL": "SELL"}.get(side, side)
        sym = get("symbol").upper()
        if not (d and sym and q and p is not None and side in ("BUY", "SELL")):
            bad += 1
            continue
        out.append({"date": d, "kind": kind, "symbol": sym, "name": get("name"), "client": get("client"),
                    "side": side, "qty": int(q), "price": round(p, 2), "value_cr": round(q * p / 1e7, 3),
                    "remarks": get("remarks") if get("remarks") not in ("-", "") else ""})
    note = f"{bad} unreadable row(s) skipped" if bad else ""
    return out, note


def key(d):
    return (d["date"], d["kind"], d["symbol"], d["client"], d["side"], d["qty"], d["price"])


def main():
    old = {}
    try:
        old = json.load(open(DEST))
    except Exception:
        pass
    deals = {key(d): d for d in old.get("deals", [])}
    status = {}
    files = None
    if "--from-files" in sys.argv:
        i = sys.argv.index("--from-files")
        if len(sys.argv) < i + 3:
            sys.exit("usage: lab_deals.py --from-files BULK.csv BLOCK.csv")
        files = {"bulk": sys.argv[i + 1], "block": sys.argv[i + 2]}
    now = dt.datetime.now(IST)
    for kind, urls in SOURCES.items():
        if files:
            text, code, url = open(files[kind], encoding="utf-8-sig").read(), "file", files[kind]
        else:
            text, code, url = fetch(urls)
        if text is None:
            prev = (old.get("status") or {}).get(kind, {})
            status[kind] = {"ok": False, "error": str(code), "checked_at": now.strftime("%Y-%m-%d %H:%M IST"),
                            "last_ok_date": prev.get("last_ok_date") or prev.get("date")}
            print(f"{kind}: download failed ({code}); keeping {sum(1 for d in deals.values() if d['kind'] == kind)} earlier row(s)")
            continue
        rows, note = parse(text, kind)
        if not rows and note:
            prev = (old.get("status") or {}).get(kind, {})
            status[kind] = {"ok": False, "error": note, "checked_at": now.strftime("%Y-%m-%d %H:%M IST"),
                            "last_ok_date": prev.get("last_ok_date") or prev.get("date")}
            print(f"{kind}: {note}")
            continue
        added = 0
        for d in rows:
            k = key(d)
            if k not in deals:
                added += 1
            deals[k] = d
        day = max((d["date"] for d in rows), default=None)
        prev = (old.get("status") or {}).get(kind, {})
        status[kind] = {"ok": True, "rows": len(rows), "added": added, "date": day,
                        "last_ok_date": day or prev.get("last_ok_date"),
                        "checked_at": now.strftime("%Y-%m-%d %H:%M IST"), "note": note or ("no deals in the file" if not rows else "")}
        print(f"{kind}: {len(rows)} row(s) for {day or 'no date'}, {added} new")
    # NSE lists some block-window trades in the bulk report too: keep each trade once (as block).
    same_trade = lambda d: (d["date"], d["symbol"], d["client"], d["side"], d["qty"], d["price"])
    in_block = {same_trade(d) for d in deals.values() if d["kind"] == "block"}
    for k in [k for k, d in deals.items() if d["kind"] == "bulk" and same_trade(d) in in_block]:
        del deals[k]
    for d in deals.values():
        d.pop("also_bulk", None)          # an earlier flag that marked every block row; not used
    cutoff = (now.date() - dt.timedelta(days=KEEP_DAYS)).isoformat()
    kept = sorted((d for d in deals.values() if d["date"] >= cutoff),
                  key=lambda d: (d["date"], d["value_cr"]), reverse=True)
    out = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M IST"),
        "source": "NSE archive reports content/equities/bulk.csv and block.csv (public). Insider PIT/SAST filings not included.",
        "keep_days": KEEP_DAYS,
        "first_collected": old.get("first_collected") or now.date().isoformat(),
        "status": status,
        "count": len(kept),
        "deals": kept,
    }
    def same(a, b):   # ignore the run's own clock when deciding whether anything changed
        drop = lambda o: json.dumps({**o, "generated_at": None,
                                     "status": {k: {**v, "checked_at": None, "added": None} for k, v in (o.get("status") or {}).items()}},
                                    sort_keys=True)
        return drop(a) == drop(b)
    if old and same(old, out):
        print(f"deals.json: unchanged ({len(kept)} deal(s)); file left as it was")
        return
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    tmp = DEST + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    os.replace(tmp, DEST)
    print(f"deals.json: {len(kept)} deal(s) kept (from {cutoff})")
    # Exit 0 even when NSE refused: the page shows the status; a red run would only add noise.


if __name__ == "__main__":
    main()
