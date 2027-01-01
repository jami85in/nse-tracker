#!/usr/bin/env python3
"""
Live intraday price updater using Zerodha Kite Connect — the OFFICIAL,
licensed data source. Replaces the earlier NSE-scraping prices.py, which
was fundamentally unreliable because NSE blocks datacenter IPs from live
endpoints. Kite Connect has no such restriction since it's a paid, licensed
API — it works reliably from GitHub Actions.

Reads today's access_token from the private secrets repo (see
kite_token_reader.py). If no valid (non-stale) token is found — i.e. you
haven't done today's Kite login on the kite-login page yet — this exits cleanly without
touching prices_live.json, preserving whatever was there before.

Runs every 2 minutes (INTERVAL_SECONDS) inside the price loop of
.github/workflows/prices_kite.yml (Kite Connect allows 1 quote request a second,
so the calls of one round are spaced by _paced_quote; the quote endpoint takes up
to 500 instruments per call). An exchange
holiday missing from scripts/market_session.py is caught from 09:17 by the
traded-today check, which keeps the old prices file.
"""
import json, os, sys, datetime, time
from kiteconnect import KiteConnect
from kite_token_reader import get_kite_token
import market_session

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
API_KEY = os.environ.get("KITE_API_KEY", "")


def is_market_hours():
    """NSE trading right now? Uses market_session.py, which knows weekday
    holidays and special sessions such as Diwali Muhurat trading on a Sunday.
    (Until 8 Nov 2026 this returned False for every Saturday and Sunday, so the
    Muhurat session got no live prices even after the daily login.)
    FORCE_SESSION=1 (the workflow's force input) skips the calendar for a
    special session nobody added yet; quotes are still checked for freshness."""
    if os.environ.get("FORCE_SESSION", "").strip().lower() in ("1", "true", "yes"):
        return True
    return market_session.is_open()


def get_symbols():
    symbols = set()
    try:
        with open("data/scan_latest.json") as f:
            data = json.load(f)
        for section in ["squeeze_stocks", "blast_stocks", "watchlist_stocks",
                        "short_squeeze_stocks", "short_breakdown_stocks"]:
            for s in data.get(section, []):
                symbols.add(s["symbol"])
    except Exception as e:
        print(f"  Warning reading scan_latest.json: {e}")
    try:
        with open("data/active_positions.json") as f:
            ledger = json.load(f)
        for sym, v in ledger.items():
            if isinstance(v, dict) and v.get("status") in ("SQUEEZE", "BLAST", "WATCHLIST"):
                symbols.add(sym)
    except Exception as e:
        print(f"  Warning reading ledger: {e}")
    # Real Zerodha holdings (written by fetch_zerodha_holdings.py). This is
    # THE fix for Long-Term Holdings showing "no price" — those symbols live
    # in the browser's localStorage, which no server-side script can see
    # directly, but this file (built from the same kite.holdings() call) is
    # a server-knowable proxy for "what the user actually holds". Without
    # this, any holding with no active scan signal had no reliable price
    # source at all — the frontend's browser-side Yahoo fallback was
    # covering that gap, but Yahoo has since locked down that endpoint
    # entirely (confirmed: HTTP 401 "user is unable to access this
    # feature") — this is the real, durable fix, not another fallback.
    n_before = len(symbols)
    try:
        with open("data/zerodha_holdings.json") as f:
            zdata = json.load(f)
        for sym in zdata.get("holdings", {}):
            symbols.add(sym)
    except Exception as e:
        print(f"  Warning reading zerodha_holdings.json: {e}")
    print(f"  +{len(symbols) - n_before} symbols added from Zerodha holdings.")
    # Every stock with futures: an open future is valued from its share's live price, also when no shares are held.
    # The whole public list, so the public price file never shows which futures are held.
    try:
        with open("data/fno_stocks.json") as f:
            symbols.update(json.load(f)["stocks"])
    except Exception as e:
        print(f"  Warning reading fno_stocks.json: {e}")
    # STRONG seasonal-cycle stocks from the month before their buy month through their sell month: the
    # cycle-dip alerts (buy month and up-season) and the level/volume WATCH alerts (all of it) in scripts/notify.py.
    n_before = len(symbols)
    try:
        month = datetime.datetime.now(IST).month
        with open("data/cycles/summary.json") as f:
            for s in json.load(f).get("stocks", []):
                if s.get("grade") == "STRONG" and s.get("entry"):
                    since = (month - s["entry"]) % 12
                    if since == 11 or since <= (s.get("hold") or 0):
                        symbols.add(s["symbol"])
    except Exception as e:
        print(f"  Warning reading cycles summary: {e}")
    print(f"  +{len(symbols) - n_before} symbols added from STRONG cycles (month before the buy month to the sell month).")
    return sorted(symbols)


QUOTE_GAP = 1.1      # seconds between quote calls: Kite's quote limit is 1 request a second per API key
_last_quote = [0.0]


def _paced_quote(kite, instruments):
    """kite.quote(), never sooner than QUOTE_GAP after the previous call of this run. The round's 2-4 calls
    (two batches, the -BE/-BZ retry, the family names) used to go out back to back (review-40 L17)."""
    wait = QUOTE_GAP - (time.monotonic() - _last_quote[0])
    if wait > 0:
        time.sleep(wait)
    try:
        return kite.quote(instruments)
    finally:
        _last_quote[0] = time.monotonic()


def get_family():
    """Holdings of the family accounts other than the HUF, written by
    fetch_family_holdings.py: symbol -> Kite instruments to try, best first
    (Zerodha's own name, such as "OLAPP-E1" or a BSE-only code, can differ
    from the symbol the ledger and the dashboard use)."""
    try:
        with open("data/family_holdings.json") as f:
            return {s: v.get("try") or [f"NSE:{s}"] for s, v in json.load(f).get("holdings", {}).items()}
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"  Warning reading family_holdings.json: {e}")
        return {}


def fetch_family_prices(kite, family, have):
    """Quote each family holding not already priced, by the first of its
    instruments that Kite knows, and file the price under the ledger's symbol."""
    need = {s: c for s, c in family.items() if s not in have}
    if not need:
        return {}
    wanted = sorted({i for c in need.values() for i in c})
    got = {}
    for i in range(0, len(wanted), 400):
        try:
            for key, q in _paced_quote(kite, wanted[i:i + 400]).items():
                p = q.get("last_price")
                if p and p > 0:
                    got[key] = round(float(p), 2)
        except Exception as e:
            print(f"  Family batch fetch error ({type(e).__name__})")   # the message can carry the quote URL with symbols
    out = {}
    for s, c in need.items():
        for inst in c:
            if inst in got:
                out[s] = got[inst]
                break
    missing = sorted(set(need) - set(out))
    print(f"  Family holdings: {len(out)}/{len(need)} priced" + (f"; {len(missing)} without a quote" if missing else ""))
    return out


PREV_CLOSE = {}   # previous session's close per symbol, from the same quote call (ohlc.close)
TRADED_TODAY = set()   # symbols whose last trade is from today (an unlisted holiday leaves this empty)
CIRCUITS = {}   # today's [lower, upper] circuit limits per symbol (order links stay inside them)


ALIAS = {}   # "SYM-BE" -> "SYM": a stock moved to trade-to-trade, quoted under Kite's name, filed under SYM
DAY = {}     # today's open / high / low / cumulative volume per symbol (traded today), from the same quote call
# The day's open/high/volume go to a file on the runner only (never committed: Kite volume stays out of the public
# repo), for the level/volume WATCH alerts of scripts/cycle_signals.py, which notify.py runs after this script.
QUOTES_FILE = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "nse-live-quotes.json")


def _take(quotes, prices):
    for key, q in quotes.items():
        sym = key.split(":", 1)[1]
        sym = ALIAS.get(sym, sym)
        price = q.get("last_price")
        if price and price > 0:
            prices[sym] = round(float(price), 2)
            lo, hi = q.get("lower_circuit_limit"), q.get("upper_circuit_limit")
            if lo and hi:
                CIRCUITS[sym] = [round(float(lo), 2), round(float(hi), 2)]
            if str(q.get("last_trade_time") or "")[:10] == datetime.datetime.now(IST).date().isoformat():
                TRADED_TODAY.add(sym)
                o = q.get("ohlc") or {}
                try:
                    DAY[sym] = {"open": float(o.get("open") or 0) or None, "high": float(o.get("high") or 0) or None,
                                "low": float(o.get("low") or 0) or None, "volume": int(q.get("volume") or 0)}
                except (TypeError, ValueError):
                    pass
            pc = (q.get("ohlc") or {}).get("close")
            if pc and pc > 0:
                PREV_CLOSE[sym] = round(float(pc), 2)


def fetch_prices_kite(kite, symbols):
    """Kite's quote API wants 'EXCHANGE:SYMBOL' format and returns rich data
    (ohlc, depth, volume) — we keep last_price, circuit limits, the previous
    close and, for stocks traded today, the day's open/high/low/volume. Supports up to
    500 instruments per call; batch defensively at 400 to leave headroom."""
    prices = {}
    instruments = [f"NSE:{s}" for s in symbols]
    BATCH = 400
    for i in range(0, len(instruments), BATCH):
        batch = instruments[i:i + BATCH]
        try:
            try:
                quotes = _paced_quote(kite, batch)
            except Exception as e1:              # one retry, so a hiccup doesn't drop ~400 symbols
                print(f"  Batch fetch error ({type(e1).__name__}) - retrying once")
                time.sleep(2)
                quotes = _paced_quote(kite, batch)
            _take(quotes, prices)
        except Exception as e:
            print(f"::warning::Quote batch of {len(batch)} symbols failed twice ({type(e).__name__}) - those prices are missing this round")
    # A stock moved to trade-to-trade is SYM-BE / SYM-BZ at Kite: retry the few unpriced symbols under
    # those names, filed under SYM (skipped when many are missing: that is an outage, not a series change).
    missing = [s for s in symbols if s not in prices and not s.endswith(("-BE", "-BZ", "-SM", "-ST"))]
    if 0 < len(missing) <= 40:
        alt = {f"{s}-{x}": s for s in missing for x in ("BE", "BZ")}
        ALIAS.update(alt)
        try:
            _take(_paced_quote(kite, [f"NSE:{k}" for k in alt]), prices)
        except Exception as e:
            print(f"  -BE/-BZ retry failed ({type(e).__name__})")
        moved = {v for v in alt.values() if v in prices}
        if moved:
            print(f"  Priced under their -BE/-BZ names: {len(moved)}")
    return prices


FUT_MONTHS = 2      # this month's and next month's contracts


def fut_contracts(now_ist, path="data/fno_stocks.json"):
    """Kite names of the stock futures of this month and the next, for every stock on the public F&O list
    (so the public price file never shows which futures are held)."""
    with open(path) as f:
        stocks = json.load(f)["stocks"]
    out, y, m = [], now_ist.year, now_ist.month
    for _ in range(FUT_MONTHS):
        tag = f"{y % 100:02d}{datetime.date(y, m, 1).strftime('%b').upper()}FUT"
        out += [f"{s}{tag}" for s in stocks]
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fetch_futures(kite, now_ist):
    """{contract: last price} for futures that traded today. Extra to the share prices: any failure here
    gives fewer (or no) futures prices, and the dashboard then estimates from the share's move as before."""
    out = {}
    try:
        names, today = fut_contracts(now_ist), now_ist.date().isoformat()
        for i in range(0, len(names), 400):
            for key, q in _paced_quote(kite, [f"NFO:{c}" for c in names[i:i + 400]]).items():
                p = q.get("last_price")
                if p and p > 0 and str(q.get("last_trade_time") or "")[:10] == today:
                    out[key.split(":", 1)[1]] = round(float(p), 2)
    except Exception as e:
        print(f"  Futures prices incomplete this round ({type(e).__name__})")
    print(f"  Futures: {len(out)} priced.")
    return out


def futures_only(now_ist):
    """After the share close, until the price loop ends: stock futures trade until 15:45 (5 minutes past the closing
    auction). False on a special session and on a day without that auction."""
    s, ca = market_session.session(now_ist.date()), market_session.closing_auction(now_ist.date())
    return bool(s and ca) and s[1] < now_ist <= ca[1] + datetime.timedelta(minutes=10)


def update_futures(kite, now_ist, path="data/prices_live.json"):
    """After the share close: new futures prices into today's file, with their own time (futures_at). Everything else,
    updated_at too, stays as the last share round wrote it: no alert, %-change or scan rule sees an after-close quote."""
    try:
        with open(path) as f:
            doc = json.load(f)
        if doc.get("data_date") != now_ist.strftime("%Y-%m-%d") or "kite" not in str(doc.get("source", "")).lower():
            raise ValueError("not today's file")
    except Exception as e:
        print(f"  No share prices from today to add futures to ({type(e).__name__}) - file left as it is.")
        return
    futures = fetch_futures(kite, now_ist)
    if not futures or len(futures) < len(doc.get("futures") or {}):   # a batch failed: keep the last full set and its time
        print("  Futures incomplete this round - the last ones are kept.")
        return
    doc["futures"], doc["futures_at"] = futures, now_ist.strftime("%Y-%m-%d %H:%M IST")
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f)
    os.replace(path + ".tmp", path)


CARRY_MINUTES = 15


def carry_forward(prices, want, now_ist, path="data/prices_live.json"):
    """A quote batch that failed twice must not drop ~400 symbols priced minutes ago: the dashboard would
    show them at the previous close under the Live badge (review-20 R02-5). Symbols in `want` that got no
    quote this round keep the price, previous close, circuit band and traded-today flag from today's file,
    for at most CARRY_MINUTES after the round that really quoted them (the time is kept per symbol, so a
    batch that keeps failing can't hold a price all day). Fills `prices` and returns {symbol: "HH:MM"}."""
    carried = {}
    try:
        with open(path) as f:
            old = json.load(f)
        if not isinstance(old, dict) or old.get("data_date") != now_ist.strftime("%Y-%m-%d") \
                or "kite" not in str(old.get("source", "")).lower():
            return carried
        day, file_hm = old["data_date"], str(old.get("updated_at", ""))[11:16]
        was = old.get("carried") if isinstance(old.get("carried"), dict) else {}
        old_traded = set(old.get("traded_today") or [])
        for s, p in (old.get("prices") or {}).items():
            if s not in want or s in prices or not isinstance(p, (int, float)) or p <= 0:
                continue
            hm = str(was.get(s) or file_hm)
            at = datetime.datetime.strptime(f"{day} {hm}", "%Y-%m-%d %H:%M").replace(tzinfo=IST)
            if not datetime.timedelta(0) <= now_ist - at <= datetime.timedelta(minutes=CARRY_MINUTES):
                continue
            prices[s] = p
            carried[s] = hm
            if s in (old.get("prev_close") or {}):
                PREV_CLOSE.setdefault(s, old["prev_close"][s])
            if s in (old.get("circuits") or {}):
                CIRCUITS.setdefault(s, old["circuits"][s])
            if s in old_traded:
                TRADED_TODAY.add(s)
    except Exception as e:
        print(f"  Nothing carried from the last round ({type(e).__name__})")
    return carried


def main():
    now_ist = datetime.datetime.now(IST)
    print(f"=== Kite Live Price Update: {now_ist.strftime('%Y-%m-%d %H:%M IST')} ===")

    in_market = is_market_hours()
    fut_only = not in_market and futures_only(now_ist)
    print(f"  In market hours: {in_market}" + (" (futures only)" if fut_only else ""))
    if not in_market and not fut_only:
        print("  Market closed — preserving existing prices_live.json, exiting.")
        return

    access_token, is_stale = get_kite_token()
    if access_token is None:
        print("  ERROR: no Kite access token available (check SECRETS_REPO_PAT / "
              "SECRETS_REPO secrets are set). Preserving existing file.")
        return
    if is_stale:
        print("  WARNING: today's Kite token hasn't been generated yet — "
              "do today's Kite login on the kite-login page. "
              "Preserving existing prices_live.json for now.")
        return

    if not API_KEY:
        print("  ERROR: KITE_API_KEY not set. Preserving existing file.")
        return

    kite = KiteConnect(api_key=API_KEY)
    kite.set_access_token(access_token)
    if fut_only:
        update_futures(kite, now_ist)
        return

    family = get_family()
    symbols = sorted(set(get_symbols()) | {s for s, c in family.items() if f"NSE:{s}" in c})
    print(f"  Tracked symbols: {len(symbols)} (incl. {len(family)} family holdings)")

    try:
        prices = fetch_prices_kite(kite, symbols)
    except Exception as e:
        print(f"  ERROR fetching quotes ({type(e).__name__}). Preserving existing file.")
        return

    prices.update(fetch_family_prices(kite, family, prices))
    print(f"  Fetched {len(prices)}/{len(symbols)} prices.")   # counts only in the public log

    if len(prices) == 0:
        print("  No prices fetched — preserving existing file.")
        return
    # An exchange holiday missing from scripts/market_session.py: Kite still answers, with the
    # last session's trades. Don't publish those as today's prices (the dip alerts would read
    # them as today's moves).
    # (no quote at all traded today: also before 09:17 - pre-open trades carry today's time on a real session)
    if prices and (not TRADED_TODAY or (now_ist.time() >= datetime.time(9, 17) and len(TRADED_TODAY) < 0.2 * len(prices))):
        print(f"::warning::Only {len(TRADED_TODAY)} of {len(prices)} quotes traded today - an exchange holiday missing "
              "from scripts/market_session.py? Preserving existing file.")
        return

    carried = carry_forward(prices, set(symbols) | set(family), now_ist)
    if carried:
        print(f"::warning::{len(carried)} prices carried from an earlier round (their quote batch failed)")

    output = {
        "updated_at": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        # Kite only writes during live market hours (see the is_market_hours
        # guard above), so the prices always belong to today's session.
        # Declaring it explicitly lets the frontend compare DATA recency
        # against the scan baseline rather than file write times — the
        # baseline can legitimately be written later in the evening while
        # still containing the PREVIOUS day's closes, if NSE's bhavcopy
        # for today hadn't published yet when the scan ran.
        "data_date": now_ist.strftime("%Y-%m-%d"),
        "market_open": True,
        "in_market_hours": True,
        "source": "Kite Connect (licensed, live)",
        "count": len(prices),
        "prices": prices,
        # previous session's close, for today's % change (cycle-dip alerts)
        "prev_close": {k: v for k, v in PREV_CLOSE.items() if k in prices},
        # symbols with a trade today: the others' last_price is yesterday's last trade, not today's move (review R15)
        "traded_today": sorted(s for s in TRADED_TODAY if s in prices),
        # today's circuit band, so order links never carry a limit Kite would reject
        "circuits": {k: v for k, v in CIRCUITS.items() if k in prices},
    }
    futures = fetch_futures(kite, now_ist)   # real futures prices for the dashboard's open F&O (owner, 1 Jan 2027)
    if futures:
        output["futures"] = futures
    if carried:   # symbol -> "HH:MM" of the round that really quoted it (notify.py runs no dip rule on these)
        output["carried"] = carried
    os.makedirs("data", exist_ok=True)
    # write then rename: a run stopped mid-write (the loop's time limit) can't leave a cut-off file
    # for the loop to commit (review 27 Nov 2026)
    with open("data/prices_live.json.tmp", "w") as f:
        json.dump(output, f)
    os.replace("data/prices_live.json.tmp", "data/prices_live.json")
    print(f"  ✓ Written {len(prices)} live prices to data/prices_live.json")
    try:   # same round as prices_live.json (notify.py checks updated_at); a failure here only costs the WATCH alerts
        with open(QUOTES_FILE + ".tmp", "w") as f:
            json.dump({"updated_at": output["updated_at"], "q": {k: v for k, v in DAY.items() if k in prices}}, f)
        os.replace(QUOTES_FILE + ".tmp", QUOTES_FILE)
    except Exception as e:
        print(f"  Warning: day quotes for the WATCH alerts not saved ({type(e).__name__})")


if __name__ == "__main__":
    main()
