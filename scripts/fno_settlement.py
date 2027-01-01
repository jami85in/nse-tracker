#!/usr/bin/env python3
"""
fno_settlement.py - data/fno_settlement.json: the exchange's settlement price of every stock and index whose futures
expired, by expiry day. Read by the private ledger to close a contract held to expiry (owner, 2 Jan 2027).

Why not the day's close: for expiries from 7 Dec 2026 the settlement price of a stock contract is the stock's
volume-weighted average price over the last 30 minutes of continuous trading, across all exchanges (SEBI circular,
Oct 2026), while the official close comes from the closing auction. The two differ.

Source: NSE's public daily F&O bhavcopy (UDiFF), column SttlmPric, rows whose expiry is that very day.
All stocks are written, so the file never shows what anyone holds. A day once written is never changed. Any failure
leaves the file as it is; the next nightly run tries again (12 days back).
"""
import csv
import datetime as dt
import io
import json
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import market_session  # noqa: E402

OUT = "data/fno_settlement.json"
URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
BACK = 12                     # days looked back for an expiry not yet on file
MIN_STOCKS = 100              # a monthly expiry has over 200; fewer in a file with any stock future: not a full file
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def expiry_days(now):
    """NSE expiry days (Tuesday, or the session before it on a holiday) whose file can be out by now."""
    out, d = set(), now.date() - dt.timedelta(days=BACK)
    while d <= now.date() + dt.timedelta(days=7):
        if d.weekday() == 1:
            e = d
            while not market_session.session(e):
                e -= dt.timedelta(days=1)
            if e < now.date() or (e == now.date() and now.hour >= 18):
                out.add(e)
        d += dt.timedelta(days=1)
    return sorted(out)


def parse(text, day):
    """{symbol: settlement price} of the futures expiring on `day`, or {} when the file is not a full one of that day."""
    px, stocks = {}, 0
    for r in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items() if isinstance(v, str)}
        if r.get("TradDt") != day or r.get("XpryDt") != day or r.get("FinInstrmTp") not in ("STF", "IDF"):
            continue
        try:
            p = float(r.get("SttlmPric") or 0)
        except ValueError:
            continue
        if p > 0 and r.get("TckrSymb"):
            px[r["TckrSymb"]] = round(p, 4)
            stocks += r["FinInstrmTp"] == "STF"
    return {} if 0 < stocks < MIN_STOCKS else px


def fetch(day):
    req = urllib.request.Request(URL.format(d=day), headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) nse-tracker", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=40) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    return z.read(next(n for n in z.namelist() if n.lower().endswith(".csv"))).decode("utf-8-sig", "replace")


def main(now=None):
    now = now or dt.datetime.now(IST)
    doc = {"days": {}}
    if os.path.exists(OUT):
        with open(OUT) as f:
            doc = json.load(f)                     # unreadable: stop here, never start the file afresh
    new = 0
    for e in expiry_days(now):
        k = e.isoformat()
        if k in doc["days"]:
            continue
        try:
            px = parse(fetch(e), k)
        except Exception as x:
            print(f"fno_settlement: {k} not read ({type(x).__name__}) - tried again on the next run")
            continue
        print(f"fno_settlement: {k}: {len(px)} expiring futures")
        if px:
            doc["days"][k] = px
            new += 1
    if not new:
        print("fno_settlement: nothing new")
        return
    doc.update(source="NSE F&O bhavcopy (UDiFF), SttlmPric of contracts expiring that day", updated=now.strftime("%Y-%m-%d %H:%M IST"))
    with open(OUT + ".tmp", "w") as f:
        json.dump(doc, f, separators=(",", ":"), sort_keys=True)
    os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main()
