#!/usr/bin/env python3
"""
fno_stocks.py — which NSE stocks have futures and options, for the F&O tag on the dashboard's Cycles tab.

Writes data/fno_stocks.json (public market data, nothing about anyone's holdings):
  {"as_of": "YYYY-MM-DD", "source": "...", "stocks": {"SYMBOL": {"lot": 125, "expiry": "YYYY-MM-DD", "options": true}}}
lot and expiry come from the nearest future still trading (lots can differ between expiries). options = the stock
also has option contracts. lot is null when Kite lists two different lots for that same expiry: not guessed.

Source: Kite's NFO instrument list, one download a run, with the day's login (kite_token_reader), like
build_symbols_meta.py. Runs as its own step in symbols_meta.yml after that day's metadata build.

Safe by design: with no login, a failed download, an unreadable reply or a list that looks cut short, the old file
stays and the exit code is still 0, so the host job is never affected. The file is written when the list changed, or
when the saved date is REDATE_DAYS old (the dashboard warns after 10 days, and a list can stay the same for a month).
To accept a real fall of more than MAX_DROP, delete data/fno_stocks.json and run the workflow again.
"""
import datetime as dt
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "data/fno_stocks.json"
CYCLES = "data/cycles/summary.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CLOSE = dt.time(15, 30)      # after this, a contract that expires today has stopped trading
MIN_STOCKS = 100
MAX_DROP = 0.10
REDATE_DAYS = 4
# NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50 and any later NIFTY index; NSE's dummy test contracts
NOT_A_STOCK = re.compile(r"NIFTY|^SENSEX|^BANKEX$|^INDIAVIX$|NSETEST")
# 'M&M27JANFUT', 'M&M27JAN3000CE' -> 'M&M'. Kite's own sample file leaves "name" empty on futures and options.
CONTRACT = re.compile(r"^(.+?)\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(?:FUT|\d+(?:\.\d+)?(?:CE|PE))$")


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _date(v):
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    try:
        return dt.date.fromisoformat(str(v or "").strip())
    except ValueError:
        return None


def _lot(v):
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return int(n) if 0 < n < 1e9 and n == int(n) else None


def parse(rows, now):
    """{underlying: {lot, expiry, options}} from Kite's NFO rows (dicts with the list's own column names)."""
    first = now.date() + dt.timedelta(days=1) if now.time() >= CLOSE else now.date()
    futs, opts = {}, {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        name = str(r.get("name") or "").strip().upper()
        if not name:
            m = CONTRACT.match(str(r.get("tradingsymbol") or "").strip().upper())
            name = m.group(1) if m else ""
        seg, exp = r.get("segment"), _date(r.get("expiry"))
        if not name or NOT_A_STOCK.search(name) or exp is None or exp < first:
            continue
        if seg == "NFO-OPT":
            opts[name] = min(exp, opts.get(name, exp))
        elif seg == "NFO-FUT" and r.get("instrument_type") == "FUT":
            futs.setdefault(name, {}).setdefault(exp, set()).add(_lot(r.get("lot_size")))
    out = {}
    for name in sorted(set(futs) | set(opts)):
        if name not in futs:       # options only (should not happen): still tagged, a missing tag would read as "no F&O"
            out[name] = {"lot": None, "expiry": opts[name].isoformat(), "options": True}
            continue
        exp = min(futs[name])
        lots = futs[name][exp] - {None}
        out[name] = {"lot": lots.pop() if len(lots) == 1 else None, "expiry": exp.isoformat(), "options": name in opts}
    return out


def _bare(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def match_names(stocks, symbols):
    """File each stock under the dashboard's own symbol. Kite's name is normally the NSE symbol, M&M and BAJAJ-AUTO
    included. A name that differs only in punctuation is filed under the Cycles symbol, when exactly one fits.
    Returns (stocks, number matched exactly, number matched on letters and digits)."""
    known, by_bare = set(symbols), {}
    for s in known:
        by_bare.setdefault(_bare(s), []).append(s)
    out, near = {}, 0
    for name, v in stocks.items():
        hit = by_bare.get(_bare(name), [])
        if name not in known and len(hit) == 1 and hit[0] not in stocks:
            name, near = hit[0], near + 1
        out[name] = v
    return dict(sorted(out.items())), sum(1 for n in out if n in known) - near, near


def why_not(new, old):
    """Reason to distrust the new list, or None."""
    n_opt = sum(1 for v in new.values() if v["options"])
    if len(new) < MIN_STOCKS:
        return f"only {len(new)} stocks"
    if n_opt < len(new) * 0.8:
        return f"only {n_opt} of {len(new)} stocks have options"
    if old and len(new) < len(old) * (1 - MAX_DROP):
        return f"{len(new)} stocks, down from {len(old)}"
    return None


def fetch():
    """Kite's NFO rows, or None with the reason printed (error types only: no reply text, no token)."""
    from kite_token_reader import get_kite_token
    key = os.environ.get("KITE_API_KEY", "")
    token, stale = get_kite_token(allow_overnight=True)   # GitHub often starts this after midnight
    if not key or not token or stale:
        print("fno_stocks: no Kite login for today: keeping the old file.")
        return None
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=key, timeout=60)
    kite.set_access_token(token)
    return kite.instruments("NFO")


def run(now=None, get=fetch):
    now = now or dt.datetime.now(IST)
    today = now.date()
    old = load_json(OUT)
    old = old if isinstance(old, dict) and isinstance(old.get("stocks"), dict) else {}
    old_day = _date(old.get("as_of"))
    if old_day == today:
        print("fno_stocks: already checked today.")
        return
    rows = get()
    if rows is None:
        return
    stocks = parse(rows, now)
    bad = why_not(stocks, old.get("stocks"))
    if bad:
        print(f"::warning::fno_stocks: the list looks incomplete ({bad}): keeping the old file.")
        return
    cycles = load_json(CYCLES)
    symbols = [s["symbol"] for s in (cycles or {}).get("stocks") or [] if isinstance(s, dict) and s.get("symbol")] if isinstance(cycles, dict) else []
    stocks, exact, near = match_names(stocks, symbols)
    if symbols and exact + near < len(stocks) / 2:     # normally most of them are Cycles stocks: the names have changed form
        print(f"::warning::fno_stocks: only {exact + near} of {len(stocks)} names fit a Cycles symbol: keeping the old file.")
        return
    print(f"fno_stocks: {len(stocks)} stocks with futures; {exact + near} of {len(symbols)} Cycles stocks tagged "
          f"({near} matched on letters and digits only); {sum(1 for v in stocks.values() if v['lot'] is None)} without a clear lot.")
    lost = sorted(set(old.get("stocks") or {}) - set(stocks))
    if lost:                       # public names; a lost tag must be visible to someone
        print(f"::warning::fno_stocks: {len(lost)} stock(s) no longer on the list: {', '.join(lost[:40])}")
    if stocks == old.get("stocks") and old_day and 0 <= (today - old_day).days < REDATE_DAYS:
        print("fno_stocks: no change.")
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"as_of": today.isoformat(), "source": "Kite instrument list (NFO)", "stocks": stocks}, f, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, OUT)
    print("fno_stocks: saved.")


if __name__ == "__main__":
    try:
        run()
    except Exception as e:      # never fail the host job
        print(f"::warning::fno_stocks: not refreshed ({type(e).__name__}): keeping the old file.")
