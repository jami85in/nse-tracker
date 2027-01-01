#!/usr/bin/env python3
"""
fut_margins.py — overnight (NRML) margin of each stock's nearest future, as % of the contract value.

Writes data/fut_margins.json for Trade Lab's futures sizing (public market data, nothing about anyone's holdings):
  {"as_of": "YYYY-MM-DD", "source": "...", "pct": {"SYMBOL": 21.58}}

Asks Kite (POST /margins/orders, one lot) with the day's login; it places no order. Both sides are asked and the larger
answer kept: an order that would close an open position can need less, and that must not show in a public file.
Runs in symbols_meta.yml after fno_stocks.py. With no login, a failed call or too few answers the old file stays and the
exit code is still 0.
"""
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fno_stocks import CLOSE, IST, NOT_A_STOCK, _date, _lot, load_json

OUT = "data/fut_margins.json"
LIST = "data/fno_stocks.json"
LOW, HIGH = 3.0, 100.0       # % of contract value: anything outside is not a full margin for one lot
MIN_SHARE = 0.9              # of the F&O stocks must get a figure
MIN_LEVEL = 0.7              # new margins / saved ones, middle stock: lower means a wrong answer, and too many lots
CHUNK = 50


def nearest(rows, now):
    """{stock: (tradingsymbol, lot)} of the nearest future still trading."""
    first = now.date() + dt.timedelta(days=1) if now.time() >= CLOSE else now.date()
    best = {}
    for r in rows:
        name, exp, lot = str(r.get("name") or "").strip().upper(), _date(r.get("expiry")), _lot(r.get("lot_size"))
        if r.get("segment") != "NFO-FUT" or not name or NOT_A_STOCK.search(name) or not exp or exp < first or not lot:
            continue
        if name not in best or exp < best[name][0]:
            best[name] = (exp, r["tradingsymbol"], lot)
    return {n: v[1:] for n, v in best.items()}


def rates(kite, futs, pause=0.4):
    """{stock: margin % of contract value}."""
    by_ts = {ts: (n, lot) for n, (ts, lot) in futs.items()}
    names, out = sorted(by_ts), {}
    for i in range(0, len(names), CHUNK):
        part = names[i:i + CHUNK]
        ltp = kite.ltp([f"NFO:{t}" for t in part])
        ans = kite.order_margins([{"exchange": "NFO", "tradingsymbol": t, "transaction_type": s, "variety": "regular", "product": "NRML",
                                   "order_type": "MARKET", "quantity": by_ts[t][1], "price": 0, "trigger_price": 0}
                                  for t in part for s in ("BUY", "SELL")])
        for a in ans:
            n, lot = by_ts[a["tradingsymbol"]]
            px = (ltp.get(f"NFO:{a['tradingsymbol']}") or {}).get("last_price") or 0
            pct = float(a.get("total") or 0) / (lot * px) * 100 if px > 0 else 0
            if LOW <= pct <= HIGH:
                out[n] = max(out.get(n, 0), round(pct, 2))
        time.sleep(pause)
    return dict(sorted(out.items()))


def run(now=None, kite=None):
    now = now or dt.datetime.now(IST)
    if kite is None:
        from kite_token_reader import get_kite_token
        key = os.environ.get("KITE_API_KEY", "")
        token, stale = get_kite_token(allow_overnight=True)   # GitHub often starts this after midnight
        if not key or not token or stale:
            print("fut_margins: no Kite login for today: keeping the old file.")
            return
        from kiteconnect import KiteConnect
        kite = KiteConnect(api_key=key, timeout=60)
        kite.set_access_token(token)
    listed = set(((load_json(LIST) or {}).get("stocks")) or {})      # the page's own names: nothing else is saved
    futs = {n: v for n, v in nearest(kite.instruments("NFO"), now).items() if n in listed}
    pct = rates(kite, futs)
    if not listed or len(pct) < MIN_SHARE * len(listed):
        print(f"::warning::fut_margins: only {len(pct)} of {len(listed)} stocks got a figure: keeping the old file.")
        return
    was = (load_json(OUT) or {}).get("pct") or {}
    level = sorted(v / was[n] for n, v in pct.items() if was.get(n))
    if level and level[len(level) // 2] < MIN_LEVEL:      # to accept a real fall this big, delete the file and run again
        print("::warning::fut_margins: margins are far below the saved ones: keeping the old file.")
        return
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"as_of": (now - dt.timedelta(hours=6)).date().isoformat(), "source": "Kite margin for one lot (NRML, nearest month)", "pct": pct}, f, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, OUT)
    print(f"fut_margins: {len(pct)} of {len(listed)} stocks saved.")


if __name__ == "__main__":
    try:
        run()
    except Exception as e:      # never fail the host job
        print(f"::warning::fut_margins: not refreshed ({type(e).__name__}): keeping the old file.")
