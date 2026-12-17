#!/usr/bin/env python3
"""
fetch_zerodha_holdings.py — pulls your ACTUAL Zerodha demat holdings via
Kite Connect's holdings() API, so stocks you hold that were bought outside
this app's own "Invest" flow can show up in Long-Term Holdings automatically
instead of needing manual entry.

Reads today's access_token the same way prices_kite.py does (see
kite_token_reader.py). Safe degradation: if no fresh token, exits cleanly
without touching the existing data/zerodha_holdings.json.

WHAT THIS DOES NOT DO: it does not write into the app's Long-Term Holdings
list directly — that list lives in the browser's localStorage on your
phone, which a GitHub Action has no way to reach. This script only writes
the server-side data/zerodha_holdings.json; index.html reads that file and
merges it into your local holdings on load (see the merge logic there for
exactly how new vs. already-known vs. manually-added holdings are handled
— manually-added entries are never touched or duplicated).

Kite's holdings() response does not include an original purchase date, so
synced holdings show "Synced from Zerodha" instead of a since-date.

PRIVACY: this repo is public, so the file holds only WHICH symbols you hold
(the price and scan jobs need that list) and their exchange — never the
quantity, average price or P&L. Those live in the private
nse-tracker-secrets repo (ledger/portfolio_ledger.json), which the
dashboard reads with your read-only key.
"""
import json, os, sys, datetime
from kiteconnect import KiteConnect
from kite_token_reader import get_kite_token

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
API_KEY = os.environ.get("KITE_API_KEY", "")
OUT_PATH = "data/zerodha_holdings.json"


def main():
    now_ist = datetime.datetime.now(IST)
    print(f"=== Zerodha Holdings Sync: {now_ist.strftime('%Y-%m-%d %H:%M IST')} ===")

    access_token, is_stale = get_kite_token()
    if access_token is None:
        print("  ERROR: no Kite access token available. Preserving existing file.")
        return
    if is_stale:
        print("  WARNING: today's Kite token hasn't been generated yet. "
              "Preserving existing file.")
        return
    if not API_KEY:
        print("  ERROR: KITE_API_KEY not set. Preserving existing file.")
        return

    kite = KiteConnect(api_key=API_KEY)
    kite.set_access_token(access_token)

    try:
        raw_holdings = kite.holdings()
    except Exception as e:
        print(f"  ERROR fetching holdings ({type(e).__name__}). Preserving existing file.")
        return

    holdings = {}
    skipped = []
    for h in raw_holdings:
        sym = h.get("tradingsymbol")
        if not sym:
            skipped.append((h, "no tradingsymbol at all"))
            continue
        # NO exchange filter — a prior version dropped anything not tagged
        # exchange=="NSE" in Kite's response, but Kite tags holdings by
        # whichever exchange the position happens to be registered under
        # (often BSE for some stocks even when the same shares are fully
        # NSE-tradeable), which was very likely silently dropping real
        # holdings (confirmed pattern: IDEA, IDFCFIRSTB, MEESHO and others
        # went missing this way). Every symbol is captured regardless of
        # its exchange tag; downstream price lookups are NSE-specific
        # anyway and work correctly off the tradingsymbol alone.
        #
        # Quantity includes collateral (pledged shares) too — those are
        # still real holdings you own, just not immediately sellable,
        # and excluding them would be the same class of silent-drop bug.
        qty = ((h.get("quantity") or 0) + (h.get("t1_quantity") or 0)
               + (h.get("collateral_quantity") or 0))
        if qty <= 0:
            skipped.append((h, "zero/negative total quantity"))   # no quantity: this log is public (review R09)
            continue
        # NO avg_price filter — a prior version dropped any holding with a
        # falsy average_price, which incorrectly treats a legitimate 0
        # (e.g. bonus/gifted shares with no cost basis) the same as missing
        # data. Missing is None; 0 is a valid, real value. Default to 0.0
        # only when truly absent, never silently drop the holding.
        holdings[sym] = {"exchange": h.get("exchange")}

    print(f"  Fetched {len(raw_holdings)} raw holdings from Kite, {len(holdings)} captured "
          f"(no exchange/avg_price filtering), {len(skipped)} genuinely skipped.")
    # PUBLIC log: counts only - no symbols, quantities or which ones were skipped (review R09)

    # Recently-bought stocks can sit in kite.positions() for up to a day
    # before they settle into kite.holdings() (T+1 settlement) — a real,
    # normal Zerodha/exchange behavior, not a bug. A stock bought yesterday
    # or today would be invisible to holdings() alone. Merge in any CNC
    # (delivery, not intraday) position with a positive net quantity that
    # holdings() didn't already report, using the position's own average
    # buy price. Only ADDS symbols missing from holdings() — never
    # overwrites a holdings()-sourced entry, since that's the more
    # authoritative, fully-settled source once it exists.
    try:
        raw_positions = kite.positions()
        added_from_positions = []
        for p in raw_positions.get("net", []):
            sym = p.get("tradingsymbol")
            if not sym or sym in holdings:
                continue
            if p.get("product") != "CNC":  # CNC = delivery equity, not MIS/intraday
                continue
            qty = p.get("quantity") or 0
            if qty <= 0:
                continue
            holdings[sym] = {"exchange": p.get("exchange")}   # no flag: it would mark a buy in the last day (review R09)
            added_from_positions.append(sym)
        # nothing printed here: even a count says "bought something today" in a public log (review R09)
    except Exception as e:
        print(f"  WARNING: kite.positions() fetch failed ({type(e).__name__}) — continuing with "
              f"holdings() and the symbols of today's earlier sync, not fatal.")
        # Without positions() a stock bought today is missing, and the dashboard reads "absent" as "sold"
        # and drops it until the next hourly sync. Keep the symbols this file already listed TODAY
        # (never an older day's: those could be stocks sold since) - review-40 L17.
        try:
            with open(OUT_PATH) as f:
                old = json.load(f)
            if str(old.get("updated_at", ""))[:10] == now_ist.strftime("%Y-%m-%d"):
                for s_, v_ in (old.get("holdings") or {}).items():
                    if isinstance(v_, dict):
                        holdings.setdefault(s_, {"exchange": v_.get("exchange")})
        except (OSError, ValueError, AttributeError):
            pass

    # Sanity guard: the frontend now treats "symbol absent from this file"
    # as "you sold it" and REMOVES it from Long-Term Holdings. That makes
    # writing a suspiciously-empty or drastically-shrunk result dangerous —
    # a transient Kite API glitch that returns an empty (not erroring) list
    # could otherwise silently wipe out real holdings on the next page load.
    # Compare against whatever's already committed and refuse to overwrite
    # if this looks like a glitch rather than genuine, large-scale selling.
    prev_count = 0
    if os.path.exists(OUT_PATH):
        try:
            prev_count = json.load(open(OUT_PATH)).get("count", 0)
        except Exception:
            prev_count = 0
    if prev_count >= 3 and len(holdings) == 0:
        print(f"  REFUSING to write: got 0 holdings but {prev_count} were previously recorded — "
              f"this looks like a transient API issue, not genuine full liquidation. "
              f"Preserving existing file untouched.")
        return
    if prev_count >= 5 and len(holdings) < prev_count * 0.3:
        print(f"  REFUSING to write: holdings count dropped from {prev_count} to {len(holdings)} "
              f"(>70% drop) in a single sync — too large a swing to trust without confirmation. "
              f"Preserving existing file untouched. If you genuinely sold this much, next run "
              f"after the count stabilizes will pick it up correctly.")
        return

    output = {
        "updated_at": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "source": "Kite Connect (licensed) — kite.holdings(); symbols only (quantities and prices are kept private)",
        "count": len(holdings),
        # sorted: a delivery buy from positions() was always appended LAST, so the public file's order
        # alone marked "bought in the last day" - the flag removed in review-20 R09 (review-40 L03)
        "holdings": dict(sorted(holdings.items())),
    }
    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH + ".tmp", "w") as f:      # whole file or nothing: a killed run (timeout 120) leaves the old list
        json.dump(output, f)
    os.replace(OUT_PATH + ".tmp", OUT_PATH)
    print(f"  ✓ Written {len(holdings)} holdings to {OUT_PATH}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
