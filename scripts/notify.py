#!/usr/bin/env python3
"""
notify.py — buzzes your phone (ntfy app) when something needs action.

Runs every round of the price loop, after prices are fetched. Each alert is
sent ONCE per stock per day (state kept in the private repo, so a relay run
doesn't repeat it). Checks:

  1. Swing levels on recent buys: target reached / exit level reached
     (from each account's private ledger, the "swing" field).
  2. GTT orders in Kite, for each account that logged in today: price within
     1% of a trigger (heads-up), at/through a trigger, or triggered today.
     Regular (non-GTT) orders, which Kite lists for the current day only:
     filled, rejected, or a pending order within 0.5% of its price/trigger.
  3. Cycle dips (1-day rule): a STRONG seasonal-cycle stock that is in its
     up-season, is down 3% or more today (2% until 24 Nov 2026), and still has
     at least 12% to go to its seasonal target (the Cycles tab's median
     seasonal gain on top of this cycle's entry-month close): a
     heads-up during the day, and one note from 15:10 IST. Both priority 3, no order button,
     and both say "not proven" (review D, 24 Dec 2026). The paper record keeps the
     price of the first round from 15:10 that met the rule. Plan: +2% after charges within 5 trading
     days, else exit at the day-5 close. Backtest (Sep 2020 - Nov 2026, daily
     bars, one position per stock): today's STRONG list and medians
     (in-sample) 81.3% hit, misses avg -4.9%, +0.70% a trade (3,492 trades,
     with the 1:10-bonus skip); medians from earlier years only 79.3%, +0.60%;
     2026 with the list refit on data to Dec 2025 75.7%, +0.21%, against
     +0.20% for any in-season day of the same stocks: no measurable edge in
     2026 (review 24 Nov 2026). The room rule (8%, then 12% from 24
     Nov 2026) removes stocks at or past their target; it changes the count
     more than the results.
  4. Cycle dips (3-day rule, added 24 Nov 2026): down 5-12% over the last 3
     trading days (today's price vs the close 3 sessions ago), after already
     falling 5%+ over the 20 sessions before those 3, with the same 12% room:
     an alert from 15:10 IST: in season priority 5 with an order button and "not proven, small
     sample"; buy month priority 3, no button, "not proven" (review D, 24 Dec 2026). Plan: +4% after
     charges within 10 trading days, else exit at the day-10 close. Groups
     (backtest: full history | medians from earlier years | 2026 refit):
       STRONG in season      83.6% hit, +2.61% a trade (641) | 81.9%, +2.29% | 81.4%, +2.20%
       STRONG buy month      77.9%, +1.47% (371) | 78.0%, +1.44% | 79.5%, +1.70%
     (buy month = the Cycles tab's BUY WINDOW, the usual entry month; its
     target is the median seasonal gain on the last weekly close). STRONG
     only, by the user's choice (24 Nov 2026), and only stocks that held their latest walk-forward test
     (DIP_REQUIRE_HELD, also the user's choice; applies to the 1-day rule too): MODERATE in season tested
     +2.00% / +1.65% / +1.70% but is not alerted. Left out as weaker: the
     month before the buy month (STRONG +0.22% / -0.04% / +0.45%). The 1-day
     rule stays STRONG in season only: other groups made -0.5% to +0.5%.
     Gradual slides do as well as one big day; worst trade about -20%;
     signals bunch up on sell-off days. Daily closes come from the
     nightly price history (data/backtest/raw_ohlc, split/bonus-adjusted as in
     cycles.py); a stock is skipped unless that history ends at the previous
     regular session at Kite's previous close (within 0.3%); one missed
     nightly update is filled from Kite's previous close.
     A stock that meets both rules gets one alert naming both. One buy alert
     per stock per day across both rules; a stock still in an earlier plan
     (5 / 10 sessions) gets its alert without an order button. 5+ alerts of
     one kind become one summary; 2-4 buy-at-close stocks also get one basket
     button.
  5. Status notices (priority 3-4): live prices not updating, cycle-dip
     checks off, 3-day rule couldn't run, NSE holidays missing. Both rules are
     logged to the private repo as paper records (state "dips" and "dips3"),
     so they can be judged on new data before real money goes in.
  6. Level / volume WATCH alerts (added 2 Dec 2026, scripts/cycle_signals.py): STRONG cycle stocks from the month
     before their buy month through their sell month that break their 20-day, 55-day or 52-week high or tested
     resistance for the first time today (a gap open counts), or trade >= 3x their usual volume for the time of day,
     or a level break with volume >= 2x ("level + 2x volume"). Priority 3, always "WATCH (untested)": research-04
     (2 Dec 2026) found no break rule that beat random on 2023-26 after costs; at most one
     alert per stock per signal per day, and one ping per stock per round. Today's signals go to the private
     market/cycle_signals_today.json for the Cycles tab.

Phone setup: install "ntfy" (Play Store), tap +, subscribe to the topic name
saved as the NTFY_TOPIC secret. Action alerts use priority 5 (sound + long
vibration); heads-ups use priority 4.

PRIVACY: this runs in the PUBLIC repo, so it prints nothing about alerts,
holdings or orders, only failures by type. Notification text travels via
ntfy.sh under the private topic name.
"""
import datetime as dt, json, os, secrets, sys, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from private_repo import PrivateRepo

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
PREV_CLOSE_TOL = 0.003      # Kite's previous close vs the nightly history's last close (they match exactly on a normal day)
DIP_PCT = -3.0             # 1-day rule: today's fall (was -2.0 until 24 Nov 2026)
DIP3_FALL = (5.0, 12.0)    # 3-day rule: fall over the last 3 sessions, % (min, max)
DIP3_PRIOR_PCT = -5.0      # ... after falling at least this much over the 20 sessions before them
DIP3_TARGET_PCT, DIP3_DAYS = 4.0, 10   # plan: +4% after charges within 10 sessions, else exit at the day-10 close
DIP3_GROUPS = {   # (grade, phase) -> evidence line for the alert: 2026 only, seasons fitted to Dec 2025, stocks that
                  # held their latest test, after charges, beside the same group's stocks on the same days. The rule's
                  # thresholds were chosen with 2026 in view, so this is not a clean test (review D, 24 Dec 2026)
    ("STRONG", "IN_SEASON"): "Not proven, small sample: in a 2026 check 44 such trades made about +2.9% each after charges, "
                             "1.7 points better than other in-season STRONG stocks on the same days.",
    ("STRONG", "BUY_WINDOW"): "Not proven: in a 2026 check 22 such trades made about +0.4% each after charges, "
                              "0.4 points worse than other buy-month STRONG stocks on the same days.",
}
DIP1_EVIDENCE = ("Not proven: in 2026 tests such dips made about +0.21% a trade after charges, against +0.20% for any "
                 "in-season day of the same stocks.")
NO_BUTTON = " For your information only: kept as a paper record, so there is no order button."
DIP_GRADES = ("STRONG",)
# Cycle-dip alerts (heads-ups and buys, both rules) only for stocks whose Cycles card shows "✓ held in latest test"
# (summary wf_worked is True); "✗ failed latest test" and untested stocks get none (user's choice, 24 Nov 2026).
# Backtest (+2%/5d 1-day; +4%/10d 3-day), all STRONG -> held only, full history | earlier-years medians | 2026
# with the test as of end-2025: 1-day +0.70 -> +0.74 | +0.60 -> +0.68 | +0.21 -> +0.24%; 3-day in season
# +2.61 -> +2.42 | +2.29 -> +2.15 | +2.20 -> +2.69%; buy month +1.47 -> +1.36 | +1.44 -> +1.56 | +1.70 -> +2.48%.
# About 45% fewer trades; the 2026 gain rests on 41 and 22 trades.
DIP_REQUIRE_HELD = True
DIP_MIN_ROOM_PCT = 12.0    # cycle dips: the seasonal target must be at least this far above the price
GTT_NEAR_PCT = 1.0
COST_PCT = 0.23
# Near the close (from 15:05) the dip and swing alerts matter most and everything is sent at the end of the round, which
# the price loop stops after 240 s: once a slow Kite or GitHub has used this many seconds, the remaining GTT, order,
# login and WATCH checks wait for the next round (review B7, 24 Dec 2026).
CLOSE_FROM, CLOSE_BUDGET_S = dt.time(15, 5), 90
START = time.monotonic()
ACCOUNTS = [  # (id, label, token file, API-key env var)
    ("huf", "HUF", "kite_token.json", "KITE_API_KEY"),
    ("wife", "Wife", "tokens/wife.json", "KITE_API_KEY_WIFE"),
    ("mother", "Mother", "tokens/mother.json", "KITE_API_KEY_MOTHER"),
]


def _near_close(now):
    return CLOSE_FROM <= now.time() < MARKET_CLOSE


def _late(name, now=None):
    """True when this check must wait for the next round (see CLOSE_BUDGET_S); counted as a skipped check."""
    if not _near_close(now or dt.datetime.now(IST)) or time.monotonic() - START <= CLOSE_BUDGET_S:
        return False
    if name not in SKIPPED:
        print("::warning::a check left for the next round: slow answers near the close")
        SKIPPED.append(name)
    return True


def rupees(v):
    return f"₹{v:,.2f}"


def send(topic, title, body, priority=5, tags="chart_with_upwards_trend", click=None, order_url=None):
    """Publish with ntfy's JSON API (UTF-8 titles, emoji and ₹ work)."""
    msg = {"topic": topic, "title": title, "message": body, "priority": priority, "tags": [tags]}
    if click:
        msg["click"] = click
    if order_url:     # a button on the alert: opens Kite's order screen, filled in (see order links below)
        msg["actions"] = [{"action": "view", "label": "Review order in Kite", "url": order_url, "clear": True}]
    req = urllib.request.Request("https://ntfy.sh/", data=json.dumps(msg).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status


def in_season(s, month):
    since = (month - s["entry"]) % 12
    return 1 <= since <= (s.get("hold") or 0) - 1      # up-leg months, excluding the month it usually ends


def _ca_evidence(sym, pc, day, closes=None):
    """Has Kite's previous close `pc` been re-based for a bonus/split with today as the ex-date?
    True / False / None (can't tell). On an ex-date the exchange feed's previous close is already
    the adjusted one (TECHM 30 Nov 2026: 907.0 against 1,813.9 in the nightly history; KAPSTON 10 Dec:
    138.4 against 691.9), while on a real fall it equals the history's last close (APLAPOLLO 25 Nov,
    SGMART 25-26 Nov: ratio 1.0000). So today's price / pc says nothing about a bonus, and a genuine
    7-11% or 15-18% fall is no longer taken for one (review-40 L01). None when the history (NSE
    daily bars, SME file as a fallback) doesn't end at the previous regular session."""
    try:
        want = _prev_session(day)
        if not pc or want is None or _weekend_special_since(want, day):
            return None
        cl = (closes or _raw_closes)(sym, day.isoformat())
        if not cl or cl[-1][0] != want.isoformat() or not cl[-1][1] or cl[-1][1] <= 0:
            return None
        r = pc / cl[-1][1]
    except Exception:
        return None
    if abs(r - 1) <= PREV_CLOSE_TOL:
        return False
    return True if not 0.95 <= r <= 1.05 else None


def _raw_closes(sym, today):
    """(date, close) of the last few daily bars before `today`, unadjusted: the nightly NSE history,
    else the public SME bhavcopy file. [] when there is neither."""
    for folder in ("data/backtest/raw_ohlc", "data/sme/raw_ohlc"):
        for name in (sym, sym[:-3] if sym.endswith("-SM") else None):
            if not name:
                continue
            try:
                with open(os.path.join(folder, f"{name}.json")) as f:
                    raw = json.load(f)
            except (OSError, ValueError):
                continue
            out = sorted((str(b["date"])[:10], float(b["close"])) for b in (raw or [])[-90:]
                         if isinstance(b, dict) and b.get("date") and b.get("close") and str(b["date"])[:10] < today)
            if out:
                return out[-5:]
    return []


def swing_alerts(priv, prices, plans=({}, {}), prev=None, plan_account="huf", day=None, closes=None):
    """plans = open_plans(): a cycle-dip buy in the buy account follows its own plan, not the ledger's
    automatic +-1.5% swing levels. prev = Kite's previous closes (bonus/split ex-date guard).
    day / closes: today's IST date and a (sym, today) -> [(date, close)] reader, for tests."""
    day = day or dt.datetime.now(IST).date()
    o1, o3 = plans
    out = []
    accts, _ = priv.get_json("ledger/accounts.json", {"accounts": []})
    for a in (accts or {}).get("accounts", []):
        aid = a.get("id")
        path = "ledger/portfolio_ledger.json" if aid == "huf" else f"ledger/accounts/{aid}/portfolio_ledger.json"
        led, _ = priv.get_json(path, {})
        label = a.get("short") or aid
        for h in (led or {}).get("holdings", []):
            sw, sym = h.get("swing"), h.get("symbol")
            p = prices.get(sym) or prices.get(h.get("zerodha_symbol") or "") or prices.get(f"{sym}-SM")
            if not sw or not p:
                continue
            # Keyed by the level and the buy date, not the day: a stock sitting above its target
            # buzzes once, and a later re-buy at the same price gets its own alert.
            # The text carries no level: target/exit are fixed % from the buy price, so
            # printing them would reveal the cost (levels are on the dashboard).
            since = sw.get("since", "")
            # a cycle-dip buy (bought on or after its plan's alert day) follows the dip plan: +2%/+4% after
            # charges, else the day-5/day-10 close - not the +-1.5% levels, whose stop would fire inside
            # the plan in about 2 trades of 3 (review E6)
            pday = o3.get(sym) or o1.get(sym)
            if aid == plan_account and pday and str(since) >= str(pday):
                continue
            pc = (prev or {}).get(sym) or (prev or {}).get(h.get("zerodha_symbol") or "") or (prev or {}).get(f"{sym}-SM")
            # Bonus/split guard for the exit alert (worked out only when the price is at the exit level):
            #  - Kite's previous close no longer equals last night's close: an ex-date today (_ca_evidence);
            #  - it does equal it: a real fall, so the sell button stays (until 16 Dec 2026 any fall of
            #    7.3-10.9% or 15-18.3%, a 10% lower circuit included, lost it as "bonus-like");
            #  - no history to compare with: only a fall within 0.25% of a 1:10 / 1:5 / 1:4 bonus ratio;
            #  - and a split the ledger hasn't applied yet leaves the price far under the old levels on later days.
            ca_like = False
            if sw.get("stop") and p <= sw["stop"]:
                ev_ = _ca_evidence(sym, pc, day, closes) if pc else None
                ca_like = (ev_ is True
                           or (p < 0.8 * sw["stop"] and not (ev_ is False and pc >= 0.8 * sw["stop"]))   # not today's own crash
                           or (ev_ is None and bool(pc)
                               and any(abs(p / pc / f - 1) <= 0.0025 for f in (10 / 11, 5 / 6, 4 / 5))))
            if pc and p < 0.8 * pc and _ca_evidence(sym, pc, day, closes) is not False:
                # down >20% on yesterday (beyond any circuit band): a bonus/split ex-date the ledger
                # hasn't applied yet - no sell button for the whole pre-bonus quantity (review E6).
                # Not when Kite's previous close equals last night's close: that is a real crash
                # (a stock without a price band), and its exit alert must go out.
                out.append((f"swing-ca:{aid}:{sym}:{since}", f"ℹ️ {sym} far below yesterday's close ({label})",
                            "Likely a bonus or split ex-date: swing levels resume once the ledger has it. No order button.",
                            3, "information_source"))
                continue
            # Sell link: the swing position (not shares from older rounds), on the symbol and
            # exchange Kite knows the holding by (SME "-SM", BSE-only scrips).
            q_ = int(min(sw.get("qty") or h.get("qty") or 0, h.get("qty") or 0))
            k_sym = h.get("zerodha_symbol") or sym
            k_ex = h.get("zerodha_exchange") or "NSE"

            def spec(px):
                # sell on NSE when Kite lists the stock there (prices and circuit bands are NSE's)
                ex_ = "NSE" if k_ex != "NSE" and f"NSE:{k_sym}" in _instruments() else k_ex
                o = _order(k_sym, "SELL", q_, px, exchange=ex_) if q_ >= 1 else None
                return ({"account": aid, "client": a.get("client"), "who": label, "label": f"Sell {sym} ({label})",
                         "orders": [o]} if o else None)
            if p >= sw["target"]:
                out.append((f"swing-t:{aid}:{sym}:{sw['target']}:{since}", f"🎯 {sym} swing target reached ({label})",
                            f"Now {rupees(p)}. Target and exit are on the dashboard's Swing levels.", 5, "dart", spec(p)))
            elif sw.get("stop") and p <= sw["stop"]:
                # exit: a limit 0.5% under the price so the order fills while the price is falling
                out.append((f"swing-s:{aid}:{sym}:{sw['stop']}:{since}", f"🛑 {sym} at swing exit level ({label})",
                            f"Now {rupees(p)}. Target and exit are on the dashboard's Swing levels."
                            + (" Kite's previous close or the price points to a bonus/split (or it sits far under the"
                               " levels): check for an ex-date the ledger hasn't applied before selling. No order button."
                               if ca_like else ""), 5, "warning",
                            None if ca_like else spec(p * 0.995)))
    return out


def _live():
    """NSE trading right now (or a forced run for an unlisted session)? GTT and order heads-ups compare
    live prices only then: before the open Kite's LTP is the last close (or the pre-open price), and a
    "near" / "at trigger" alert sent at 08:47 on that price is kept for the whole day, so the real
    approach later in the session went unalerted (review 28 Nov 2026)."""
    import market_session
    return (os.environ.get("FORCE_SESSION", "").strip().lower() in ("1", "true", "yes")
            or market_session.is_open(dt.datetime.now(IST)))


REFUSED = {}     # account id -> generated_at of the token Kite refused this round (review E8)
TOKMADE = {}


def _kite(priv, tok_path, key):
    from kite_token_reader import token_is_stale
    tok, _ = priv.get_json(tok_path, None)
    if not key or not tok or not tok.get("access_token") or token_is_stale(tok):
        return None
    TOKMADE[tok_path] = str(tok.get("generated_at") or "")
    from kiteconnect import KiteConnect
    k = KiteConnect(api_key=key)
    k.set_access_token(tok["access_token"])
    return k


def gtt_alerts(priv, prices, today):
    out, huf = [], None
    live = _live()
    for aid, label, tok_path, key_env in ACCOUNTS:
        if _late("gtt"):
            break
        try:
            kite = _kite(priv, tok_path, os.environ.get(key_env, ""))
            if kite is None:
                continue
            if aid == "huf":
                huf = kite
            allg = kite.get_gtts() or []
            gtts = [g for g in allg if g.get("status") == "active" and g.get("condition")]
            fired = [g for g in allg if g.get("status") == "triggered" and str(g.get("updated_at", ""))[:10] == today]
            slim = [{"id": g.get("id"), "type": g.get("type"), "symbol": g["condition"].get("tradingsymbol"),
                     "exchange": g["condition"].get("exchange"), "triggers": g["condition"].get("trigger_values"),
                     "set_at_price": g["condition"].get("last_price"),
                     "orders": [{"side": o.get("transaction_type"), "qty": o.get("quantity"), "price": o.get("price")}
                                for o in g.get("orders", [])]} for g in gtts]
            gpath = "ledger/gtt.json" if aid == "huf" else f"ledger/accounts/{aid}/gtt.json"
            old, sha = priv.get_json(gpath, None)
            if not old or old.get("gtts") != slim or old.get("date") != today:
                priv.put_json(gpath, {"date": today, "updated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
                                      "gtts": slim}, f"gtt: {aid} {today}", sha)
            for g in fired:
                sym = (g.get("condition") or {}).get("tradingsymbol", "?")
                out.append((f"gtt-fired:{aid}:{g.get('id')}", f"✅ {sym} GTT triggered ({label})",
                            "Kite has sent the order — check in Kite that it went through.", 5, "white_check_mark"))
            # GTTs on stocks the price job doesn't quote: one LTP call with the HUF login
            missing = sorted({f"{g['exchange'] or 'NSE'}:{g['symbol']}" for g in slim
                              if not (prices.get(g["symbol"]) or prices.get(f"{g['symbol']}-SM"))})
            if missing and live and (huf or aid != "huf"):
                q = huf or _kite(priv, "kite_token.json", os.environ.get("KITE_API_KEY", ""))
                if q is not None:
                    for k_, v in (q.ltp(missing) or {}).items():
                        if v.get("last_price"):
                            prices[k_.split(":", 1)[1]] = float(v["last_price"])
            for g in (slim if live else []):            # fired GTTs above are reported at any time
                p = prices.get(g["symbol"]) or prices.get(f"{g['symbol']}-SM")
                if not p:
                    continue
                base = g.get("set_at_price")
                trigs = [t_ for t_ in (g["triggers"] or []) if t_]
                for i, trig in enumerate(g["triggers"] or []):
                    if not trig:
                        continue
                    o = g["orders"][i] if i < len(g["orders"]) else (g["orders"][0] if g["orders"] else {})
                    what = (o.get("side") or "order").lower()
                    gap = (p / trig - 1) * 100
                    # Two-leg (OCO) GTTs, trailing or not: the lower trigger is the stop-loss and
                    # fires at or below it, the higher one is the target and fires at or above it.
                    # A trailing stop moves up after the GTT is set, so the price at creation can't
                    # give the direction (that sent false "at its GTT trigger" alerts on 23 Nov 2026).
                    # A single GTT fires when the price crosses its trigger from where it was set.
                    if len(trigs) == 2:
                        crossed = p <= trig if trig == min(trigs) else p >= trig
                    else:
                        crossed = base is not None and ((base < trig <= p) or (base > trig >= p))
                    if crossed or abs(gap) <= 0.1:
                        out.append((f"gtt-hit:{aid}:{g['id']}:{i}", f"⚡ {g['symbol']} at its GTT trigger ({label})",
                                    f"Now {rupees(p)} ({what} GTT). Check the order in Kite.", 5, "zap"))
                    elif abs(gap) <= GTT_NEAR_PCT:
                        out.append((f"gtt-near:{aid}:{g['id']}:{i}", f"👀 {g['symbol']} near its GTT ({label})",
                                    f"Now {rupees(p)}, {abs(gap):.1f}% from the trigger ({what}).", 4, "eyes"))
        except Exception as e:                   # one account failing mustn't stop the others
            print(f"::{'warning' if type(e).__name__ == 'TokenException' else 'error'}::GTT check skipped for one account ({type(e).__name__})")
            if type(e).__name__ == "TokenException":
                REFUSED[aid] = TOKMADE.get(tok_path, "")
    return out


CLOSE_ROUND = dt.time(15, 10)    # the backtest buys at the close: the "buy" alert waits for the last rounds


OPEN_STATES = {"OPEN", "TRIGGER PENDING", "AMO REQ RECEIVED", "OPEN PENDING", "VALIDATION PENDING",
               "PUT ORDER REQ RECEIVED", "MODIFY PENDING", "MODIFY VALIDATION PENDING"}
ORDER_NEAR_PCT = 0.5


def order_alerts(priv, prices, today):
    """Regular (non-GTT) orders: Kite lists only TODAY's orders. Saves a slim
    private copy for the dashboard (ledger/orders.json or
    ledger/accounts/<id>/orders.json) and alerts when an order fills, is
    rejected, or a pending order's price/trigger is within 0.5% (in the session only)."""
    out = []
    live = _live()
    for aid, label, tok_path, key_env in ACCOUNTS:
        if _late("orders"):
            break
        try:
            kite = _kite(priv, tok_path, os.environ.get(key_env, ""))
            if kite is None:
                continue
            orders = [o for o in (kite.orders() or []) if o.get("exchange") in ("NSE", "BSE", "NFO")]
            slim = [{"id": o.get("order_id"), "symbol": o.get("tradingsymbol"), "exchange": o.get("exchange"),
                     "side": o.get("transaction_type"), "type": o.get("order_type"), "product": o.get("product"),
                     "variety": o.get("variety"), "status": o.get("status"), "qty": o.get("quantity"),
                     "filled": o.get("filled_quantity"), "price": o.get("price"), "trigger": o.get("trigger_price"),
                     "avg": o.get("average_price"), "time": str(o.get("order_timestamp") or "")[:16],
                     "note": (o.get("status_message") or "")[:120] if o.get("status") == "REJECTED" else ""}
                    for o in orders]
            opath = "ledger/orders.json" if aid == "huf" else f"ledger/accounts/{aid}/orders.json"
            old, sha = priv.get_json(opath, None)
            if not old or old.get("orders") != slim or old.get("date") != today:
                priv.put_json(opath, {"date": today, "updated_at": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
                                      "orders": slim}, f"orders: {aid} {today}", sha)
            for o in slim:
                side = (o["side"] or "").lower()
                if o["status"] == "COMPLETE":
                    out.append((f"ord-done:{aid}:{o['id']}", f"✅ {o['symbol']} {side} order filled ({label})",
                                "Executed — details in Kite.", 5, "white_check_mark"))
                elif o["status"] == "REJECTED":
                    # Kite's reason often carries margin amounts or quantities: kept in the private
                    # orders file for the dashboard, not sent through ntfy.
                    out.append((f"ord-rej:{aid}:{o['id']}", f"❌ {o['symbol']} {side} order rejected ({label})",
                                "See Kite (or the dashboard's Today's orders) for the reason.", 5, "x"))
                elif o["status"] in OPEN_STATES and live:
                    p = prices.get(o["symbol"]) or prices.get(f"{o['symbol']}-SM")
                    lvl = o["trigger"] or o["price"]
                    if p and lvl and o["type"] != "MARKET" and abs(p / lvl - 1) * 100 <= ORDER_NEAR_PCT:
                        what = "trigger" if o["trigger"] else "limit"
                        out.append((f"ord-near:{aid}:{o['id']}", f"👀 {o['symbol']} near its {side} order ({label})",
                                    f"Now {rupees(p)}, {abs(p / lvl - 1) * 100:.1f}% from the order's {what}.", 4, "eyes"))
        except Exception as e:
            print(f"::{'warning' if type(e).__name__ == 'TokenException' else 'error'}::order check skipped for one account ({type(e).__name__})")
            if type(e).__name__ == "TokenException":
                REFUSED[aid] = TOKMADE.get(tok_path, "")
    return out


MARKET_CLOSE = dt.time(15, 30)   # the loop runs a few minutes past the close: no "buy" alert then
# Prices older than this pause the cycle-dip checks and raise the "not updating" notice. The loop
# fetches every 2 minutes since 27 Nov 2026 (was 10, with 25 minutes here): 10 minutes = 5 missed rounds.
PRICE_MAX_AGE = 10 * 60


def cycle_target(s, p):
    """Seasonal target of an in-season cycle stock, as on the Cycles tab: this
    cycle's entry-month close x (1 + the median seasonal gain). The entry-month
    close comes from the weekly summary: last close / (1 + this cycle so far).
    Returns (target, % above p), or None when it can't be worked out safely."""
    med, cr, lc = s.get("median"), s.get("cycle_return"), s.get("last_close")
    if not isinstance(med, (int, float)) or not isinstance(lc, (int, float)) or lc <= 0 or not p or p <= 0:
        return None
    if isinstance(cr, (int, float)) and cr > -100:
        entry_close = lc / (1 + cr / 100)
    elif s.get("phase") == "BUY_WINDOW":
        entry_close = lc            # summary dated inside the entry month: its last close stands in
    else:
        return None
    if not 0.82 <= p / lc <= 1.22:  # split/bonus (even 1:4) since the weekly summary: not comparable
        return None
    t = entry_close * (1 + med / 100)
    return t, (t / p - 1) * 100


def dip_alerts(cycles, prices, prev, month, now, buy=None, closes=None):
    out, papers = [], []
    if now.time() >= MARKET_CLOSE:
        return out, papers
    closing = now.time() >= CLOSE_ROUND
    closes = closes or _daily_closes
    want = _prev_session(now.date()).isoformat()
    spec = _weekend_special_since(_prev_session(now.date()), now.date())
    for s in cycles:
        if s.get("grade") not in DIP_GRADES or not s.get("entry") or not in_season(s, month):
            continue
        if DIP_REQUIRE_HELD and s.get("wf_worked") is not True:   # "✗ failed latest test" / untested: no alert
            continue
        sym = s["symbol"]
        p, pc = prices.get(sym), prev.get(sym)
        if not p or not pc:
            continue
        if spec:   # after a weekend special session: measure from the history's close, as the backtest did
            try:
                cl0 = closes(sym, now.date().isoformat())
            except Exception:
                cl0 = None
            if not cl0 or cl0[-1][0] != want:
                continue
            pc = cl0[-1][1]
        chg = (p / pc - 1) * 100
        if chg > DIP_PCT or chg < -15:          # below -15%: likely a split/bonus ex-date, not a real fall
            continue
        if _bonus_like(p / pc):                  # ~-9.09% today: may be a 1:10 bonus ex-date, not a fall
            continue
        try:   # Kite's previous close must agree with the price history when that is up to date
            cl = closes(sym, now.date().isoformat())
            if cl and cl[-1][0] == want and abs(cl[-1][1] / pc - 1) > PREV_CLOSE_TOL:
                continue
        except Exception:
            pass
        ct = cycle_target(s, p)
        if not ct or ct[1] < DIP_MIN_ROOM_PCT:   # too close to (or past) its seasonal target, or unknown
            continue
        # A 1:5 or 1:10 bonus since the weekly summary (live/weekly ratio ~0.833 / ~0.909) would
        # leave the target that much too high: skip when the stock only passes if no bonus happened.
        r_ = p / s["last_close"]
        if any(abs(r_ / f - 1) <= 0.015 and (ct[0] * f / p - 1) * 100 < DIP_MIN_ROOM_PCT for f in (5 / 6, 10 / 11)):
            continue
        season = f"Median seasonal target {rupees(ct[0])} (+{ct[1]:.0f}% from here)."
        tgt = p * (1 + (2.0 + COST_PCT) / 100)
        if closing:
            papers.append({"symbol": sym, "change_pct": round(chg, 2), "price": p, "prev_close": pc, "target": round(tgt, 2),
                           "cycle_target": round(ct[0], 2), "room_pct": round(ct[1], 1),
                           "plan": "+2% after charges within 5 sessions, else day-5 close",
                           "plan_not_sent": True})   # the note shows no plan: a buy keeps its normal swing alerts
            # no order button and priority 3: no edge found (review D3, 24 Dec 2026)
            out.append((f"dip-close:{sym}", f"📉 {sym} −{abs(chg):.1f}% near the close · 1-day dip, not proven",
                        f"Now {rupees(p)} (previous close {rupees(pc)}). STRONG cycle in season. {season} {DIP1_EVIDENCE}{NO_BUTTON}",
                        3, "chart_with_downwards_trend", None))
        else:
            out.append((f"dip-early:{sym}", f"👀 {sym} −{abs(chg):.1f}% · STRONG cycle in season",
                        f"Now {rupees(p)}. {season} Heads-up only. {DIP1_EVIDENCE} You will get one more note after 3:10 pm if it is still down 3% or more.", 3, "eyes"))
    return out, papers


def _bonus_like(r):
    """A day-to-day price ratio within 0.25% of a 1:5 (5/6) or 1:10 (10/11) bonus factor:
    cycles.py only adjusts gaps deeper than -18%, so such a day may be a bonus, not a fall."""
    return any(abs(r / f - 1) <= 0.0025 for f in (5 / 6, 10 / 11))


def _weekend_special_since(want_d, day):
    """A weekend special session (Muhurat Sunday, budget Saturday) between the previous regular session
    and `day`: Kite's previous close is then that session's close, which the nightly history and the
    backtest don't have (review E7)."""
    import market_session as M
    d = want_d + dt.timedelta(days=1)
    while d < day:
        if d.isoformat() in M.SPECIAL_SESSIONS:
            return True
        d += dt.timedelta(days=1)
    return False


def _prev_session(day):
    """The last regular NSE trading day before `day` (weekday, not in market_session.HOLIDAYS).
    Weekend special sessions (Muhurat) are skipped: the nightly price history has no bar for
    them, and the backtest windows didn't count them either."""
    import market_session as M
    d = day - dt.timedelta(days=1)
    for _ in range(15):
        if d.weekday() < 5 and d.isoformat() not in M.HOLIDAYS:
            return d
        d -= dt.timedelta(days=1)
    return None


def _recent_sessions(day, n):
    """The n regular sessions before `day`, newest first."""
    out, d = [], day
    while len(out) < n:
        d = _prev_session(d)
        out.append(d)
    return out


def _daily_closes(sym, today):
    """Daily closes before today, oldest first, from the nightly price history
    (data/backtest/raw_ohlc), split/bonus-adjusted the same way as cycles.py."""
    import cycles as C
    raw = C.load_json(os.path.join(C.RAW_DIR, f"{sym}.json"), []) or []
    bars = [b for b in C.clean_bars(raw[-90:]) if b["date"] < today]
    bars, _, _ = C.adjust_corporate_actions(bars, sym)
    return [(b["date"], b["c"]) for b in bars]


def dip3_alerts(cycles, prices, prev, month, now, buy=None, closes=_daily_closes):
    """3-day rule: a cycle stock in one of DIP3_GROUPS (STRONG in season or in its
    buy month) down 5-12% over the last 3 sessions after a 5%+ fall
    over the 20 sessions before them, with its seasonal target still 12%+ above the price.
    Closing-window alerts only (from 15:10 IST); a buy-month dip gets no order button (review D2, 24 Dec 2026)."""
    out, papers = [], []
    if not CLOSE_ROUND <= now.time() < MARKET_CLOSE:
        return out, papers
    import cycles as _C                          # fail the whole rule (keeping the last paper record) if missing
    today = now.date().isoformat()
    want_d = _prev_session(now.date())
    want = want_d.isoformat()                    # the history must end at the previous trading session
    before_want = _prev_session(want_d).isoformat()
    spec = _weekend_special_since(want_d, now.date())   # Kite's prev close is then a weekend session's
    missing = checked = 0
    for s in cycles:
        if not s.get("entry"):
            continue
        phase = "BUY_WINDOW" if (month - s["entry"]) % 12 == 0 else "IN_SEASON" if in_season(s, month) else None
        group = DIP3_GROUPS.get((s.get("grade"), phase))
        if DIP_REQUIRE_HELD and s.get("wf_worked") is not True:   # "✗ failed latest test" / untested: no alert
            continue
        if not group:
            continue
        sym = s["symbol"]
        p, pc = prices.get(sym), prev.get(sym)
        if not p or not pc or (p / pc - 1) * 100 < -15:     # below -15% today: likely a split/bonus ex-date
            continue
        try:
            cl = closes(sym, today)
            last_day = cl[-1][0]
        except Exception:
            missing += 1
            continue
        if spec and last_day == want:
            pc = cl[-1][1]
        filled = False
        # the nightly refresh missed one session: Kite's previous close is that close (unless it equals the
        # history's last close - then "yesterday" was probably an exchange holiday missing from the calendar)
        if not spec and last_day == before_want and abs(cl[-1][1] / pc - 1) > 1e-4:
            cl, last_day, filled = cl + [(want, pc)], want, True
        # the history must end at the previous session, at Kite's previous close (within 0.3%):
        # a missed nightly refresh would otherwise shift the 3- and 20-session windows by a day
        if len(cl) < 23 or last_day != want or abs(cl[-1][1] / pc - 1) > PREV_CLOSE_TOL:
            missing += 1
            continue
        checked += 1
        window = [x[1] for x in cl[-23:]] + [p]
        if any(_bonus_like(b / a) for a, b in zip(window, window[1:])):
            continue                             # possible unadjusted 1:5 / 1:10 bonus inside the windows
        c3, c23 = cl[-3][1], cl[-23][1]
        fall, prior = (p / c3 - 1) * 100, (c3 / c23 - 1) * 100
        if not -DIP3_FALL[1] < fall <= -DIP3_FALL[0] or prior >= DIP3_PRIOR_PCT:
            continue
        if phase == "BUY_WINDOW":   # the cycle starts this month: median gain on the last weekly close
            med, lc = s.get("median"), s.get("last_close")
            ct = ((lc * (1 + med / 100), (lc * (1 + med / 100) / p - 1) * 100)
                  if isinstance(med, (int, float)) and isinstance(lc, (int, float)) and lc > 0 and 0.82 <= p / lc <= 1.22 else None)
        else:
            ct = cycle_target(s, p)
        if not ct or ct[1] < DIP_MIN_ROOM_PCT:
            continue
        r_ = p / s["last_close"]
        if any(abs(r_ / f - 1) <= 0.015 and (ct[0] * f / p - 1) * 100 < DIP_MIN_ROOM_PCT for f in (5 / 6, 10 / 11)):
            continue
        tgt = p * (1 + (DIP3_TARGET_PCT + COST_PCT) / 100)
        label = f"{s['grade']} cycle" + (" · buy month" if phase == "BUY_WINDOW" else " in season") + ", not proven"
        papers.append({"symbol": sym, "fall_3d_pct": round(fall, 2), "prior_20d_pct": round(prior, 2), "price": p,
                       "close_3_sessions_ago": round(c3, 2), "prev_close": pc, "target": round(tgt, 2),
                       "cycle_target": round(ct[0], 2), "room_pct": round(ct[1], 1), "grade": s["grade"], "phase": phase,
                       **({"history_filled_from_kite": want} if filled else {}),
                       **({"plan_not_sent": True} if phase == "BUY_WINDOW" else {}),
                       "plan": "+4% after charges within 10 sessions, else day-10 close"})
        out.append((f"dip3-close:{sym}", f"📉 {sym} −{abs(fall):.1f}% over 3 days · {label}",
                    f"Now {rupees(p)} ({rupees(c3)} three sessions ago; it had already fallen {abs(prior):.0f}% over the 20 sessions before). "
                    + (f"Seasonal target ≈ {rupees(ct[0])} (+{ct[1]:.0f}% from here: last weekly close + the median seasonal gain; "
                       f"the Cycles tab shows a target once the season starts). " if phase == "BUY_WINDOW" else
                       f"Median seasonal target {rupees(ct[0])} (+{ct[1]:.0f}% from here). ")
                    + (group + NO_BUTTON if phase == "BUY_WINDOW" else
                       f"{group} The rule tested: buy before the close, sell at {rupees(tgt)} (+4% after charges, 4.23% above the "
                       f"buy price) within 10 trading days, else at the day 10 close. Paper test it first.{_no_buy_note(buy, p)}"),
                    3 if phase == "BUY_WINDOW" else 5, "chart_with_downwards_trend",
                    None if phase == "BUY_WINDOW" else _buy_spec(buy, sym, p)))
    if missing:
        print(f"::notice::3-day rule: {missing} eligible stock(s) skipped - price history not up to the previous session")
        if not checked:   # nothing could be checked: keep the last paper record instead of wiping it
            raise RuntimeError("no price history up to the previous session")
    return out, papers


def open_plans(priv, day, sent_only=False):
    """Stocks still inside an earlier paper-record plan: ({sym: day} for the 1-day rule (last 5
    sessions), {sym: day} for the 3-day rule (last 10 sessions)). Plans that hit their target
    early still count until the window ends (no prices needed; errs towards fewer buy buttons).
    sent_only: only plans the alert spelled out (swing alerts pause for those, not for information notes)."""
    days = [d.isoformat() for d in _recent_sessions(day, 10)]
    recs = {"dips": {}, "dips3": {}}
    for m in sorted({d[:7] for d in days}):
        st, _ = priv.get_json(f"notify/state-{m}.json", {})
        for k in recs:
            recs[k].update((st or {}).get(k) or {})
    o1, o3 = {}, {}
    new_ = lambda r: not (isinstance(r, dict) and (r.get("repeat_of")   # a repeat was not a new position
                                                   or (sent_only and r.get("plan_not_sent"))))
    for i, d in enumerate(days):                 # newest first, so the earliest day wins
        for sym, r in (recs["dips"].get(d) or {}).items():
            if i < 5 and new_(r):
                o1[sym] = d
        for sym, r in (recs["dips3"].get(d) or {}).items():
            if new_(r):
                o3[sym] = d
    return o1, o3


def _dmy(d):
    try:
        return dt.date.fromisoformat(str(d)[:10]).strftime("%d %b")
    except ValueError:
        return str(d)


def mark_repeats(a1, papers1, a3, papers3, o1, o3):
    """A buy alert for a stock already in an open plan keeps its text but loses the order button and
    says so (1-day alerts: a 1-day or 3-day plan; 3-day alerts: a 3-day plan only, with a note when a
    1-day plan is open, since the rules are paper-tested side by side; review 24 Nov 2026); the paper record notes repeats per rule (the backtest held one
    position per stock, so repeats are kept apart when judging the rules)."""
    def fix(alerts, kind):
        out = []
        for a in alerts:
            k, _, sym = a[0].partition(":")
            if kind == "dip3-close":            # the 3-day rule is judged on its own plans
                since, other = o3.get(sym), o1.get(sym)
            else:                               # no 1-day buy on top of an open 3-day plan
                since, other = o1.get(sym) or o3.get(sym), None
            if k == kind and since:
                which = "the 3-day plan" if kind == "dip-close" and not o1.get(sym) else "the plan"
                a = (a[0], a[1], a[2] + f" Repeat: still inside {which} from its {_dmy(since)} alert. The tested rule holds one "
                                        f"position per stock, so this is not a new one"
                     + ("." if NO_BUTTON in a[2] else " and there is no order button."),
                     min(a[3], 4), a[4], None)
            elif k == kind and other and "buy month" not in a[1]:   # a buy-month dip has no order button to skip
                a = (a[0], a[1], a[2] + f" A 1-day plan from its {_dmy(other)} alert is open on paper: if you bought that one, "
                                        f"skip this to avoid doubling up.") + tuple(a[3:])
            out.append(a)
        return out
    for pp in papers1:
        if pp["symbol"] in o1:
            pp["repeat_of"] = o1[pp["symbol"]]
    for pp in papers3:
        if pp["symbol"] in o3:
            pp["repeat_of"] = o3[pp["symbol"]]
    return fix(a1, "dip-close"), fix(a3, "dip3-close")


def merge_dips(a1, a3):
    """A stock that meets both rules gets one alert (the 3-day one, naming the 1-day rule too)."""
    one = {a[0].split(":", 1)[1]: a for a in a1 if a[0].startswith("dip-close:")}
    out3 = []
    for a in a3:
        b = one.pop(a[0].split(":", 1)[1], None)
        if b:
            pct = b[1].split("−", 1)[1].split("%", 1)[0] if "−" in b[1] else "3+"
            a = (a[0], a[1], a[2] + f" It is also down {pct}% today, so it meets the 1-day rule too "
                                   f"(not proven either; the paper record tracks each rule).") + tuple(a[3:])
        out3.append(a)
    return [a for a in a1 if not a[0].startswith("dip-close:") or a[0].split(":", 1)[1] in one] + out3


# ── One-tap order links ──────────────────────────────────────────────────────
# Actionable alerts (swing target/exit, buy-at-close) carry a "Review order in Kite"
# button. The order details (stock, side, quantity, limit price) are saved in the
# PRIVATE repo (notify/links-<date>.json) under a random id; the alert carries only
# https://kite-login.jami85in.workers.dev/o/<date>/<id>. The kite-login worker turns
# that into Kite's own basket screen for the account: you check and edit it there,
# and nothing is placed until you confirm in Kite. Links work on the alert's day only.
# Several buy-at-close stocks in one round also get one basket link for all of them.
# Settings (private repo, notify/order_links.json; defaults below):
#   enabled      false turns the buttons off
#   buy_account  which account's Kite the buy links open (huf / wife / mother)
#   buy_amount   rupees per stock for buy links: quantity = amount / price, rounded down
#   product      CNC (delivery)
ORDER_LINK = "https://kite-login.jami85in.workers.dev/o"
LINKS_CFG_PATH = "notify/order_links.json"
LINKS_DEFAULT = {"enabled": True, "buy_account": "huf", "buy_amount": 25000, "product": "CNC"}


_INSTR = None


def _instruments():
    """{"EXCH:SYMBOL": (tick_size, lot_size)} from Kite's public instrument lists (NSE, BSE),
    fetched once a day per runner and cached in RUNNER_TEMP. {} if unreachable: _tick then
    falls back to NSE's price bands and quantities aren't rounded to lots."""
    global _INSTR
    if _INSTR is not None:
        return _INSTR
    import csv, io, time
    today = dt.datetime.now(IST).date().isoformat()
    cache = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", f"kite-instruments-{today}.json")
    try:
        got = json.load(open(cache))
        # a failed download is retried at most once an hour (each round is a new process)
        if not got.get("_failed_at") or time.time() - got["_failed_at"] < 3600:
            _INSTR = got
            return _INSTR
    except (OSError, ValueError, AttributeError):
        pass
    out = {}
    for ex in ("NSE", "BSE"):
        try:
            req = urllib.request.Request(f"https://api.kite.trade/instruments/{ex}",
                                         headers={"X-Kite-Version": "3", "User-Agent": "nse-tracker-notify"})
            with urllib.request.urlopen(req, timeout=20) as r:
                for row in csv.DictReader(io.StringIO(r.read().decode("utf-8", "replace"))):
                    if row.get("segment") == ex and row.get("instrument_type") == "EQ":
                        out[f"{ex}:{row['tradingsymbol']}"] = (float(row.get("tick_size") or 0), int(float(row.get("lot_size") or 1)))
        except Exception as e:
            print(f"::warning::Kite instrument list not read ({type(e).__name__}) - tick from price bands")
    _INSTR = out
    nse_ok = any(k.startswith("NSE:") for k in out)   # NSE is what the orders use: retry hourly without it
    try:
        json.dump(out if nse_ok else dict(out, _failed_at=time.time()), open(cache, "w"))
    except OSError:
        pass
    return _INSTR


def _tick(p, side, tick=None):
    """A limit price on the stock's tick grid. Kite's instrument list gives the tick in
    force (NSE resets it monthly from the last month-end close); without it, NSE's
    price bands from 15 Apr 2025 (NSE/CMTR/67133): 0.01 below 250, 0.05 to 1,000,
    0.10 to 5,000, 0.50 to 10,000, 1 to 20,000, 5 above, using the larger tick near
    a band edge (a whole multiple of the smaller). Buys round up, sells round down."""
    import math
    p = float(p)
    band = lambda x: (0.01 if x < 245 else 0.05 if x < 980 else 0.10 if x < 4900
                      else 0.50 if x < 9800 else 1.0 if x < 19600 else 5.0)
    # without Kite's tick: the coarser of today's band and the band ~30% higher (NSE sets the tick
    # from the last month-end close; a coarser grid is always also valid on a finer one)
    t = tick if tick and tick > 0 else max(band(p), band(p * 1.3))
    n = p / t
    n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
    return round(n * t, 2)


CIRCUITS = {}   # {symbol: [lower, upper]} circuit limits from the live price file (prices_kite.py)


def _order(sym, side, qty, price, exchange="NSE", product="CNC"):
    """One LIMIT order, or None when the quantity is under one share (or one lot for SME stocks),
    or when Kite's instrument list doesn't know the symbol (in any series)."""
    inst = _instruments()
    ts = sym
    if any(k.startswith(exchange + ":") for k in inst) and f"{exchange}:{sym}" not in inst:
        ts = next((sym + s for s in ("-SM", "-ST", "-BE", "-BZ") if f"{exchange}:{sym}{s}" in inst), None)
        if not ts:                               # a link Kite would reject: better no button
            return None
    tick, lot = (inst.get(f"{exchange}:{ts}") or (None, 1))[:2]
    q = int(qty) // lot * lot if lot and lot > 1 else int(qty)
    if q < 1:
        return None
    px = _tick(price, side, tick)
    cb = CIRCUITS.get(sym) or CIRCUITS.get(ts)
    lo, hi = cb[:2] if isinstance(cb, (list, tuple)) and len(cb) >= 2 else (None, None)
    if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and 0 < lo < hi):
        lo = hi = None                           # a malformed band is ignored
    if lo and px < lo:                           # Kite rejects limits outside today's circuit band
        px = _tick(lo, "BUY", tick)
    if hi and px > hi:
        px = _tick(hi, "SELL", tick)
    return {"exchange": exchange, "tradingsymbol": ts, "transaction_type": side, "order_type": "LIMIT",
            "quantity": q, "price": px, "product": product, "variety": "regular",
            "validity": "DAY", "tag": "nsetrk"}       # Kite allows up to 20 characters


def _buy_spec(buy, sym, p):
    """Buy-at-close link: quantity = the configured amount / today's price."""
    if not buy or not p:
        return None
    # limit 0.3% over the price, so the order fills if the stock ticks up into the close;
    # quantity from the limit price, so the order never exceeds the amount
    q = int(float(buy.get("amount") or 0) // (float(p) * 1.003))
    o = _order(sym, "BUY", q, p * 1.003, product=buy.get("product") or "CNC") if q >= 1 else None
    return {"account": buy["account"], "client": buy.get("client"), "who": buy.get("who"),
            "label": f"Buy {sym} at the close ({buy.get('who')})", "orders": [o]} if o else None


def _no_buy_note(buy, p):
    """Why a buy-at-close alert has no order button, when the amount is the reason."""
    amt = float((buy or {}).get("amount") or 0)
    return " No order button: one share costs more than the set buy amount." if buy and p and amt < float(p) * 1.003 else ""


def _links_config(priv):
    """(links on?, buy settings or None)."""
    try:
        cfg, _ = priv.get_json(LINKS_CFG_PATH, None)
        cfg = {**LINKS_DEFAULT, **(cfg if isinstance(cfg, dict) else {})}
        if not cfg.get("enabled"):
            return False, None
        accts, _ = priv.get_json("ledger/accounts.json", {"accounts": []})
        a = next((x for x in (accts or {}).get("accounts", []) if x.get("id") == cfg["buy_account"]), {})
        return True, {"account": cfg["buy_account"], "client": a.get("client"), "who": a.get("short") or cfg["buy_account"],
                      "amount": cfg.get("buy_amount"), "product": cfg.get("product") or "CNC"}
    except Exception as e:
        print(f"::warning::order-link settings not read ({type(e).__name__})")
        return False, None


def _save_links(priv, today, now, alerts):
    """Save this round's order details privately; returns {alert key: link}."""
    ids = {a[0]: secrets.token_hex(12) for a in alerts if len(a) > 5 and a[5] and a[5].get("orders")}
    if not ids:
        return {}
    try:
        path = f"notify/links-{today}.json"
        for try_ in (1, 2, 3):   # re-read on a conflict: a blind retry would drop links saved since the read
            data, sha = priv.get_json(path, {})
            data = data if isinstance(data, dict) else {}
            for a in alerts:
                if a[0] in ids:
                    data[ids[a[0]]] = dict(a[5], made=now.strftime("%H:%M"))
            try:
                priv.put_json(path, data, f"notify links {today}", sha, retries=1)
                break
            except urllib.error.HTTPError as e1:
                if e1.code not in (409, 422) or try_ == 3:
                    raise
    except Exception as e:
        print(f"::warning::order links not saved this round ({type(e).__name__})")
        return {}
    return {k: f"{ORDER_LINK}/{today}/{v}" for k, v in ids.items()}


LOGIN_URL = "https://kite-login.jami85in.workers.dev/"
LOCAL_SENT = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "notify-sent.json")


def _local_sent(today, add=None):
    """What this run already sent today, kept on the runner too, so a failed save
    of the state file can't make an alert repeat every 10 minutes."""
    try:
        got = json.load(open(LOCAL_SENT))
    except (OSError, ValueError):
        got = {}
    have = set(got.get(today, []))
    if add:
        have |= set(add)
        try:
            json.dump({today: sorted(have)}, open(LOCAL_SENT, "w"))
        except OSError:
            pass
    return have


PAPERS = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "notify-papers.json")


def _local_papers(today, upd=None):
    """This run's paper records for today ({"dips": {...}, "dips3": {...}}), kept on the runner so a
    failed state save in a closing round doesn't lose them or move their price to a later round."""
    if upd is not None:
        try:
            json.dump({today: upd}, open(PAPERS, "w"))
        except OSError:
            pass
        return upd
    try:
        got = json.load(open(PAPERS))
        return got.get(today) or {} if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _merge_papers(a, b):
    """Union of two {symbol: record} maps; per symbol the earliest round's record wins."""
    out = json.loads(json.dumps(a or {}))
    for sym, rec in (b or {}).items():
        cur = out.get(sym)
        if cur is None or str(rec.get("seen_at", "")) < str(cur.get("seen_at", "")):
            keep = dict(rec)
            last = max(str((cur or {}).get("last_seen_at") or (cur or {}).get("seen_at") or ""), str(rec.get("last_seen_at") or ""))
            if cur is not None and last > str(keep.get("seen_at", "")):
                keep["last_seen_at"] = last
            out[sym] = keep
    return out


def private_repo_reachable(priv, topic, now):
    """If GitHub refuses the private-repo token (expired or revoked), nothing
    else can work: say so once a day by ntfy (which needs no GitHub) and stop."""
    import urllib.error, urllib.request
    try:
        with urllib.request.urlopen(PrivateRepo._req(f"https://api.github.com/repos/{priv.repo}", priv.hdr),
                                    timeout=30) as r_:
            exp_ = str(r_.headers.get("GitHub-Authentication-Token-Expiration") or "")[:10]
        try:   # a fine-grained PAT carries its expiry date: warn from 14 days ahead, once a morning (review R20-2)
            left_ = (dt.date.fromisoformat(exp_) - now.date()).days if exp_ else None
            key_ = f"pat-expiring:{exp_}"
            if (topic and left_ is not None and left_ <= 14 and dt.time(9, 20) <= now.time() < dt.time(9, 40)
                    and key_ not in _local_sent(now.date().isoformat())):
                send(topic, "🔑 GitHub token expires soon",
                     f"SECRETS_REPO_PAT (the public repo's key to the private repo) expires on {exp_}, in {max(left_, 0)} "
                     f"day(s). Renew it and re-save the secret in the nse-tracker repo settings; once it lapses there are "
                     f"no prices, trade sync or alerts.", 4, "key", click="https://github.com/settings/personal-access-tokens")
                _local_sent(now.date().isoformat(), [key_])
        except Exception as e_:
            print(f"::warning::token expiry check skipped ({type(e_).__name__})")
        return True
    except urllib.error.HTTPError as e:
        if e.code == 403 and (e.headers.get("X-RateLimit-Remaining") == "0" or e.headers.get("Retry-After")):
            # the account's API quota is used up (e.g. many hits on the public worker): not a broken token
            print("::error::GitHub API rate limit reached for the private-repo token - skipping this round")
            day_ = now.date().isoformat()
            hits = sum(1 for k_ in _local_sent(day_) if k_.startswith("_rl:")) + 1
            _local_sent(day_, [f"_rl:{now:%H:%M}"])
            if topic and hits >= 2 and "sys:ratelimit" not in _local_sent(day_):   # ntfy needs no GitHub (review E8)
                try:
                    rs_ = dt.datetime.fromtimestamp(int(e.headers.get("X-RateLimit-Reset") or 0), IST)
                    send(topic, "⚠️ Alerts paused: GitHub API limit reached",
                         "The private-repo token has used up GitHub's hourly API allowance"
                         + (f" (resets about {rs_:%H:%M})" if rs_ > now else "") + ": no prices, trade sync or alerts until then. "
                         "Many hits on the worker's pages can cause this.", 4, "warning")
                    _local_sent(day_, ["sys:ratelimit"])
                except Exception as e3:
                    print(f"::warning::couldn't send the rate-limit notice ({type(e3).__name__})")
            return False
        if e.code not in (401, 403, 404) or (e.code == 404 and (e.geturl() or "") != f"https://api.github.com/repos/{priv.repo}"):
            return True                           # GitHub hiccup, or a 404 after a redirect (the key doesn't follow it): let the round try as usual
        code = e.code
    except Exception:
        return True
    print(f"::error::GitHub refuses SECRETS_REPO_PAT for the private repo (HTTP {code}): prices, trade sync "
          f"and alerts are stopped until it is renewed.")
    key = f"pat-broken:{code}"
    if topic and key not in _local_sent(now.date().isoformat()):
        try:
            send(topic, "🔧 NSE tracker stopped: GitHub token problem",
                 f"GitHub refused the private-repo token (HTTP {code}). Renew SECRETS_REPO_PAT in the nse-tracker repo "
                 f"settings; until then there are no prices, trade sync or alerts.", 5, "wrench",
                 click="https://github.com/settings/personal-access-tokens")
            _local_sent(now.date().isoformat(), [key])
        except Exception as e2:
            print(f"::warning::couldn't send the token alert ({type(e2).__name__})")
    return False
# 09:05, not 08:45: since 27 Nov the login worker starts the loop at 08:45, before the usual 08:40-09:30 login,
# so an 08:45 start buzzed (with the wife/mother prompts and the watchdog's morning line) almost every day (review 28 Nov 2026)
REMIND_FROM, REMIND_TO = dt.time(9, 5), dt.time(14, 30)


def login_reminders(priv, now):
    """Trading days from REMIND_FROM (09:05 IST) to REMIND_TO: one buzz per account per day while today's
    Kite login is missing (HUF at priority 5 — prices and alerts depend on it;
    wife/mother at 4, only once their API key is set up)."""
    import market_session
    from kite_token_reader import token_is_stale
    if not (REMIND_FROM <= now.time() <= REMIND_TO) or not market_session.session(now.date()):
        return []
    out = []
    for aid, label, tok_path, key_env in ACCOUNTS:
        if not os.environ.get(key_env):
            continue
        tok, _ = priv.get_json(tok_path, None)
        if tok and tok.get("access_token") and not token_is_stale(tok, now):
            continue
        out.append((f"login:{aid}", f"🔑 Kite login needed today ({label})",
                    "Tap to open the login page." + (" Live prices, swing and cycle-dip alerts and the HUF trade sync wait for this login."
                                                     if aid == "huf" else " Today's trades sync once logged in."),
                    5 if aid == "huf" else 4, "key"))
    return out


def holidays_short(year, holidays, specials):
    """How many weekday closures of `year` are listed when that is too few for a finished list, else None. NSE closes on
    roughly 9 to 16 weekdays a year (2027 is a low year: many of its holidays fall on a weekend), so a finished list has
    at least 8. A weekday Muhurat day counts (it is kept in SPECIAL_SESSIONS only); weekend dates don't. 2026's list was
    started in November, so for it any date will do (review B5, 24 Dec 2026)."""
    n = 0
    for k in set(holidays) | set(specials):
        try:
            d = dt.date.fromisoformat(k)
        except ValueError:
            continue
        n += d.year == year and d.weekday() < 5
    return n if n < (8 if year >= 2027 else 1) else None


SKIPPED = []   # checks that raised this round: main() then exits 3, so the price loop's guard alerts after 3 rounds


def main():
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    priv = PrivateRepo()
    if not priv.ok:
        print("::error::no alerts: SECRETS_REPO / SECRETS_REPO_PAT not set")
        return 3
    now = dt.datetime.now(IST)
    today = now.date().isoformat()
    if not private_repo_reachable(priv, topic, now):
        return 0
    try:
        live = json.load(open("data/prices_live.json"))
    except (OSError, ValueError):
        live = {}
    if not isinstance(live, dict):               # "null" / "[]" in the file
        live = {}
    fresh = live.get("data_date") == today       # price alerts only on today's prices
    CIRCUITS.clear()                             # today's circuit limits, to keep order links inside them
    CIRCUITS.update((live.get("circuits") or {}) if fresh else {})
    prices = dict(live.get("prices") or {}) if fresh else {}
    prev = (live.get("prev_close") or {}) if fresh else {}
    if fresh and isinstance(live.get("traded_today"), list):   # no trade yet today: no %-change (dip rules) on it
        tt_ = set(live["traded_today"])
        prev = {k: v for k, v in prev.items() if k in tt_}
    prev_ca = dict(prev)   # the bonus/split guard keeps Kite's previous close for carried prices (review-40 L07)
    if fresh and isinstance(live.get("carried"), dict):   # prices kept from an earlier round (their quote batch failed):
        prev = {k: v for k, v in prev.items() if k not in live["carried"]}   # up to 15 min old, so no %-change rule on them
    links_on, buy_cfg = _links_config(priv)

    # GTT and order checks also refresh the private gtt/orders files the dashboard
    # shows, so they run without a topic and before the HUF login (wife/mother).
    checks = [("gtt", lambda: gtt_alerts(priv, prices, today)), ("orders", lambda: order_alerts(priv, prices, today))]
    if topic:
        checks.append(("login", lambda: login_reminders(priv, now)))
        if fresh:
            try:
                plans_ = open_plans(priv, now.date(), sent_only=True)
            except Exception as e:
                plans_ = ({}, {})
                print(f"::warning::open plans not read for swing alerts ({type(e).__name__})")
            acct_ = (buy_cfg or {}).get("account") or "huf"
            checks.insert(0, ("swing", lambda: swing_alerts(priv, prices, plans_, prev_ca, acct_, now.date())))
    alerts, papers, papers3 = [], [], []
    for name, fn in checks:
        try:
            alerts += fn()
        except Exception as e:
            print(f"::warning::{name} check skipped this round ({type(e).__name__})")
            SKIPPED.append(name)
    if not topic:
        print("::error::no alerts: NTFY_TOPIC not set")
        return 3                                  # nowhere to send alerts
    for aid_, made_ in REFUSED.items():           # today's login file is in, but Kite refuses it (logged out,
        label_ = next(x[1] for x in ACCOUNTS if x[0] == aid_)   # or a newer login elsewhere) - review E8
        alerts.append((f"login:refused:{aid_}:{made_}", f"🔑 Kite refused today's {label_} login",
                       "Kite no longer accepts this morning's login (logged out, or a newer login elsewhere). Tap to log in again."
                       + (" Until then there are no live prices, swing, cycle-dip or buy-at-close alerts." if aid_ == "huf" else ""),
                       5 if aid_ == "huf" else 4, "key"))
    dips_ok = dips3_ok = False
    dip_off = None                               # why the dip rules couldn't run (for the phone notice)
    upd = str(live.get("updated_at") or "")
    try:   # cycle-dip alerts and paper records only on prices from the last PRICE_MAX_AGE seconds
        age = (now - dt.datetime.strptime(upd[:16], "%Y-%m-%d %H:%M").replace(tzinfo=IST)).total_seconds()
        if age < -120:                           # a time in the future: not trustworthy
            age = None
    except (ValueError, TypeError):
        age = None
    closing_now = CLOSE_ROUND <= now.time() < MARKET_CLOSE
    if fresh and now.date().weekday() >= 5:
        # a weekend special session isn't in the price history or the backtest; its buys would also be
        # invisible to the open-plan check (review E7)
        print("::notice::cycle-dip checks off on a weekend special session")
    elif fresh and ((age is None or age > PRICE_MAX_AGE) or (closing_now and upd[11:16] < "15:05")):
        # buy-at-close alerts and paper records need a price from the closing window
        print("::warning::cycle-dip checks skipped - " + (f"live prices are older than {PRICE_MAX_AGE // 60} minutes" if (age is None or age > PRICE_MAX_AGE)
                                                          else "waiting for a price from the closing window"))
        if closing_now and now.time() >= dt.time(15, 18):   # say so: silence after a heads-up reads as "no longer qualifies"
            alerts.append(("sys:close-wait", "⚠️ No closing prices yet",
                           f"Live prices last updated at {upd[11:16]}, so the buy-at-close checks haven't run today. No buy alert "
                           "does not mean today's heads-ups stopped qualifying. Check Kite and the price-loop run.", 4, "warning"))
    elif fresh:
        a, a3 = [], []
        try:
            cycles = (json.load(open("data/cycles/summary.json")) or {}).get("stocks") or []
            # rows with a malformed field are skipped one by one instead of failing a whole rule
            cycles = [s for s in cycles if isinstance(s, dict) and isinstance(s.get("symbol"), str) and s["symbol"]
                      and (s.get("entry") is None or isinstance(s.get("entry"), int))
                      and (s.get("hold") is None or isinstance(s.get("hold"), int))]
            if not cycles:
                raise ValueError("no usable rows")
        except Exception as e:
            cycles = None
            dip_off = "the cycle summary (data/cycles/summary.json) is missing, unreadable or empty"
            print(f"::warning::cycle-dip checks skipped this round ({type(e).__name__})")
        if cycles is not None and DIP_REQUIRE_HELD and not any(s.get("wf_worked") is True for s in cycles):
            # every alert needs "held in latest test": a summary without that field would silence them all
            dip_off = "no stock in the cycle summary is marked as held in its latest test (wf_worked missing?)"
        if prices and not prev:
            dip_off = "Kite's previous closes are missing from the live price file"
        if cycles is not None:
            try:
                a, papers = dip_alerts(cycles, prices, prev, now.month, now, buy_cfg)
                dips_ok = True
            except Exception as e:
                print(f"::warning::1-day cycle-dip check skipped this round ({type(e).__name__})")
                SKIPPED.append("dip1")
            try:
                a3, papers3 = dip3_alerts(cycles, prices, prev, now.month, now, buy_cfg)
                dips3_ok = True
            except Exception as e:
                print(f"::warning::3-day cycle-dip check skipped this round ({type(e).__name__})")
                SKIPPED.append("dip3")
                if closing_now:
                    why = ("Last night's price-history update is missing (or couldn't be read)"
                           if isinstance(e, RuntimeError) else f"The check failed ({type(e).__name__})")
                    alerts.append(("sys:dip3-off", "⚠️ 3-day dip rule couldn't run today",
                                   f"{why}, so the 3-day rule made no buy-at-close check today"
                                   + (". The 1-day rule ran." if dips_ok else ".") , 3, "warning"))
            try:
                o1, o3 = open_plans(priv, now.date())
                a, a3 = mark_repeats(a, papers, a3, papers3, o1, o3)   # also marks the paper records
            except Exception as e:
                print(f"::warning::open-plan check skipped ({type(e).__name__}) - repeats keep their order button")
        alerts += merge_dips(a, a3)
    # Level / volume WATCH alerts (scripts/cycle_signals.py): on live prices from the last PRICE_MAX_AGE seconds of a
    # weekday session; a failure costs only these alerts.
    sig_rec = None
    if fresh and age is not None and age <= PRICE_MAX_AGE and now.date().weekday() < 5 and not _late("watch", now):
        try:
            import cycle_signals as CS
            summ_ = (json.load(open("data/cycles/summary.json")) or {}).get("stocks") or []
            a_s, f_s, l_s, st_s = CS.live_alerts(summ_, live, CS.nightly_doc(priv, now), now)
            alerts += a_s
            sig_rec = (f_s, l_s, st_s)
            if st_s.get("stoch_failed"):
                SKIPPED.append("stoch")   # 3 rounds in a row -> the loop's own notice, like the other checks
            if st_s.get("priced") and 2 * st_s.get("levels_stale", 0) > st_s["priced"] and now.time() >= dt.time(9, 45):
                alerts.append(("sys:levels-stale", "⚠️ Level WATCH alerts are off",
                               f"{st_s['levels_stale']} of {st_s['priced']} cycle stocks have no daily history up to the previous "
                               "session (or it disagrees with Kite's previous close): their 20/55-day, 52-week and resistance "
                               "breaks aren't checked today. Check the nightly OHLC refresh.", 3, "warning"))
        except Exception as e:
            print(f"::warning::cycle level/volume check skipped this round ({type(e).__name__})")
            SKIPPED.append("watch")
    try:   # prices stuck although today's HUF login is in (Kite outage, subscription, failing fetch)
        import market_session as M
        from kite_token_reader import token_is_stale
        s_ = M.session(now.date())
        if s_ and s_[0] + dt.timedelta(minutes=30) <= now <= s_[1] and (not fresh or age is None or age > PRICE_MAX_AGE):
            tok, _ = priv.get_json(ACCOUNTS[0][2], None)
            try:   # a login in the last 20 minutes: no full round has run with it yet (the login can land
                   # between this round's token check and notify.py - review E1 25 Nov 2026)
                made = dt.datetime.strptime(str((tok or {}).get("generated_at", ""))[:16], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
            except ValueError:
                made = None
            if (tok and tok.get("access_token") and not token_is_stale(tok, now)
                    and (made is None or now - made >= dt.timedelta(minutes=20))):
                alerts.append((f"sys:prices-stale:{upd[11:16] or 'none'}", "⚠️ Live prices not updating",
                               f"Today's HUF login is in, but live prices last updated {upd or 'not today'}. "
                               "Cycle-dip alerts are paused; swing alerts may use an old price. Check Kite (outage or "
                               "subscription), the price-loop run, and whether today is an exchange holiday the tracker "
                               "doesn't know (add it to scripts/market_session.py).",
                               4, "warning"))
        if s_ and dip_off and s_[0] + dt.timedelta(minutes=30) <= now <= s_[1]:
            alerts.append(("sys:dip-inputs", "⚠️ Cycle-dip checks are off", f"The dip rules can't run: {dip_off}.",
                           3, "warning"))
    except Exception:
        pass
    try:   # the holiday calendar must cover this year (and next year from mid-December); daytime only:
        import market_session as M   # late scheduled loops can run after midnight (review E3)
        for y in [] if now.time() < dt.time(8, 45) else [now.year] + ([now.year + 1] if (now.month, now.day) >= (12, 15) else []):
            n_ = holidays_short(y, M.HOLIDAYS, M.SPECIAL_SESSIONS)
            if n_ is not None:
                alerts.append((f"sys:calendar-{y}", f"⚠️ NSE {y} holiday list not complete",
                               f"scripts/market_session.py lists {n_} weekday holiday(s) for {y}, a full year has 8 or more: without them the price loop runs on exchange "
                               f"holidays and the dip rules count sessions wrongly. Add NSE's {y} list there, to NSE_HOLIDAYS in "
                               f"app.src.html (the dashboard) and HOLIDAYS in agents.html (the Agents page); the login "
                               f"worker reads market_session.py itself.", 3, "warning"))
    except Exception:
        pass
    try:   # the cycle summary is rebuilt every Saturday; an old one silently misses stocks entering their season
        as_of = dt.date.fromisoformat(str((json.load(open("data/cycles/summary.json")) or {}).get("as_of"))[:10])
        if (now.date() - as_of).days > 10 and now.time() >= dt.time(9, 45):
            alerts.append((f"sys:cycles-old-{as_of}", "⚠️ Cycle summary is out of date",
                           f"data/cycles/summary.json is from {as_of:%d %b}: stocks whose season started since then get no "
                           "dip checks. Check the 'cycles' workflow in GitHub Actions.", 3, "warning"))
    except Exception:
        pass

    state_path = f"notify/state-{today[:7]}.json"
    state_ok = True
    try:
        for try_ in (1, 2):   # one retry: a successor run (after 14:40) has no local record of the morning
            try:
                state, sha = priv.get_json(state_path, {})
                state = {} if state is None else state
                levels, lsha = priv.get_json("notify/levels.json", {})   # swing level alerts: once per level, across months
                levels = {} if levels is None else levels
                if not isinstance(state, dict) or not isinstance(state.get(today, []), list) or not isinstance(levels, dict):
                    raise ValueError("unexpected content")
                for k_ in ("dips", "dips3"):            # paper records: {day: {symbol: {...}}}
                    if not isinstance(state.get(k_, {}), dict) or not isinstance(state.get(k_, {}).get(today, {}), dict):
                        raise ValueError("unexpected paper-record content")
                sent_today = set(state.get(today, [])) | _local_sent(today)
                sticky = set(levels.get("sent") or [])
                if "_state_read" not in sent_today:
                    _local_sent(today, ["_state_read"])   # this runner has seen today's record once
                break
            except Exception:
                if try_ == 2:
                    raise
                import time
                time.sleep(5)
    except Exception as e:
        # A GitHub error/timeout here used to lose the whole round. Send anyway (the runner's own
        # record still stops repeats) and save nothing, so the month's file is never overwritten.
        print(f"::warning::alert state not readable this round ({type(e).__name__}) - sending, saving nothing")
        SKIPPED.append("state")   # exit 3: a record that stays unreadable holds back every swing/GTT/order alert of
        # a fresh runner, and until now only this log line said so (review-40 L16)
        state_ok, state, sha, levels, lsha = False, {}, None, {}, None
        sent_today, sticky = set(_local_sent(today)), set()
    # A stock already alerted by the 3-day rule today gets no 1-day note on top. The other way round the 3-day alert
    # still goes out: the 1-day note carries no order button since 24 Dec 2026, so there is no second one.
    told3 = {k.partition(":")[2] for k in sent_today if k.startswith("dip3-close:")}
    new = [a for a in alerts if a[0] not in sent_today and a[0] not in sticky
           and not (a[0].startswith("dip-close:") and a[0].partition(":")[2] in told3)]
    if not state_ok and "_state_read" not in sent_today:
        # a runner that has never read today's record (the 14:40 successor, a restarted run) would re-send
        # the whole day: only closing-window buys, notices and login prompts go now, the rest waits (review E8)
        held = [a for a in new if a[0].split(":", 1)[0] not in ("dip-close", "dip3-close", "sys", "login")]
        if held:
            print(f"::warning::{len(held)} alert(s) held back until today's alert record can be read")
        new = [a for a in new if a not in held]
    # More than 4 new alerts of one kind in a round (e.g. the first round after a
    # login finds the day's fills): one summary per kind instead of a burst.
    BATCH = {"dip-close": ("📉", "STRONG cycle stocks down 3%+ near the close (1-day dips, not proven)",
                           f" {DIP1_EVIDENCE}{NO_BUTTON}"),
             "dip3-close": ("📉", "STRONG cycle stocks down 5–12% over 3 days (not proven)",
                            f" {DIP3_GROUPS[('STRONG', 'IN_SEASON')]} The rule tested: sell at +4.23% over the buy price (+4% after"
                            f" charges) within 10 trading days, else at the day 10 close. * = buy month, no order button."
                            f" {DIP3_GROUPS[('STRONG', 'BUY_WINDOW')]}"),
             "dip-early": ("👀", "STRONG cycle stocks down 3%+ today (heads-up, not proven)", f" {DIP1_EVIDENCE}"),
             "stk": ("📉", "in-season STRONG cycle stocks: Stoch RSI went below 2 (dip watch)",
                     " Below 2 at the last close or at today's price; some may be back above it. Each stock's reading is on the Cycles tab. Not proven, and not buy signals on their own."),
             "swing-t": ("🎯", "swing targets reached", ""), "swing-s": ("🛑", "swing exit levels reached", ""),
             "gtt-fired": ("✅", "GTTs triggered", " Check the orders in Kite."),
             "gtt-hit": ("⚡", "stocks at their GTT trigger", " Check the orders in Kite."),
             "gtt-near": ("👀", "stocks near their GTT trigger", ""),
             "ord-done": ("✅", "orders filled", " Details in Kite."), "ord-rej": ("❌", "orders rejected", " See Kite."),
             "ord-near": ("👀", "stocks near their pending order", ""),
             "sig": ("👀", "cycle stocks broke a key level or ran heavy volume (WATCH)",
                     " Watch signals, not buy signals, all untested (research-04 found no break rule that beat random);"
                     " levels and volume are on the Cycles tab.")}
    batch_keys = {}
    try:   # WATCH alerts: one ping per stock per round (several levels / volume at once); members remembered below
        import cycle_signals as CS
        new, sig_members = CS.merge_round(new)
        batch_keys.update(sig_members)
    except Exception as e:
        print(f"::warning::WATCH alerts not merged ({type(e).__name__})")
    for kind, (icon, words, tail) in BATCH.items():
        group = [a for a in new if a[0].split(":", 1)[0] == kind]
        if len(group) > 4:
            syms = []
            for a in group:                     # titles read "<icon> SYMBOL ..."
                s_ = ((a[1].split(" ")[1] if " " in a[1] else "?") + ("*" if kind == "dip3-close" and "buy month" in a[1] else "")
                      + (" (repeat)" if "Repeat:" in a[2] else "")
                      # swing / GTT / order alerts end "(HUF)", "(Wife)", "(Mother)": the summary keeps it (review-40 L16)
                      + (" (" + a[1].rsplit(" (", 1)[1] if kind.startswith(("swing-", "gtt-", "ord-")) and " (" in a[1]
                         and a[1].endswith(")") else ""))
                if s_ not in syms:
                    syms.append(s_)
            specs = [a[5] for a in group if len(a) > 5 and a[5]]
            basket = None             # one basket link for the whole group (same account, up to 10)
            orders_ = [o for s_ in specs for o in s_["orders"]]
            if specs and len({s_["account"] for s_ in specs}) == 1:
                basket = dict(specs[0], orders=orders_[:10],
                              label=(f"First 10 of {len(orders_)}: " if len(orders_) > 10 else f"{len(orders_)}: ") + words)
            short = ""                # say when the basket holds fewer stocks than the alert lists
            reps = sum(1 for a in group if "Repeat:" in a[2])
            nb = len(basket["orders"]) if basket else 0
            bm = sum(1 for a in group if "buy month" in a[1] and "Repeat:" not in a[2])
            if kind == "dip3-close" and nb < len(group):
                why = ((["Kite takes 10 at a time"] if len(orders_) > 10 else [])
                       + ([f"{reps} repeat{'s' if reps > 1 else ''}, still inside an earlier plan"] if reps else [])
                       + ([f"{bm} in the buy month"] if bm else [])
                       + ((["order links are off or their settings couldn't be read"] if not buy_cfg else
                           ["one share costs more than the buy amount"]) if len(specs) + reps + bm < len(group) else []))
                short = f" Order button: {nb} of {len(group)}" + (f" ({'; '.join(why)})." if why else ".")
            new = [a for a in new if a[0].split(":", 1)[0] != kind] + [(
                f"{kind}:batch", f"{icon} {len(group)} {words}", ", ".join(syms) + "." + tail + short,
                max(a[3] for a in group), group[0][4], basket)]
            batch_keys[f"{kind}:batch"] = [a[0] for a in group]
    # 2-4 buy-at-close stocks in one round: also one basket link that fills in all of them
    singles = [a for a in new if a[0].split(":", 1)[0] in ("dip-close", "dip3-close") and not a[0].endswith(":batch")
               and len(a) > 5 and a[5]]
    if len(singles) >= 2 and len({a[5]["account"] for a in singles}) == 1:
        syms_ = sorted(a[5]["orders"][0]["tradingsymbol"] for a in singles)
        new.append((f"dip-basket:{'+'.join(syms_)}", f"🧺 {len(singles)} dip stocks in one basket (not proven)",
                    f"{', '.join(syms_)}. Not proven, small sample. One tap opens Kite with all {len(singles)} filled in. Use this or "
                    "the single buttons, not both. Check quantities and prices in Kite. Nothing is placed until you confirm there.",
                    5, "shopping_cart", dict(singles[0][5], label=f"Buy at the close: {', '.join(syms_)}",
                                             orders=[a[5]["orders"][0] for a in singles][:10])))
        # a delivered basket counts for its stocks too: a single alert that failed to send is not
        # re-sent next round with a second order button
        batch_keys[f"dip-basket:{'+'.join(syms_)}"] = [a[0] for a in singles]
    links = _save_links(priv, today, now, new) if links_on else {}
    new = [a for a in new if not a[0].startswith("dip-basket:") or a[0] in links]   # its only point is the button
    if _near_close(now):   # the most urgent first: ntfy may be slow (review B7)
        new.sort(key=lambda a: -a[3])
    delivered, unsure, send_fail = [], {}, 0
    for a_ in new:
        key, title, body, prio, tags = a_[:5]
        try:
            send(topic, title, body, prio, tags,
                 click=LOGIN_URL if key.startswith("login:") else "https://jami85in.github.io/nse-tracker/",
                 order_url=links.get(key))
            delivered.append(key)
        except Exception as e:
            print(f"::warning::a notification could not be sent ({type(e).__name__})")
            send_fail += 1
            if not isinstance(e, urllib.error.HTTPError):   # timeout / dropped answer: ntfy may have it anyway
                unsure[key] = (title, body)
    if unsure:   # a re-send next round would carry a second order button for the same buy (review E8)
        try:
            with urllib.request.urlopen(f"https://ntfy.sh/{topic}/json?poll=1&since={int(now.timestamp()) - 120}",
                                        timeout=20) as r_:
                have_ = {(m_.get("title"), m_.get("message")) for m_ in
                         (json.loads(l_) for l_ in r_.read().decode("utf-8").splitlines() if l_.strip())}
            got_ = [k_ for k_, tb_ in unsure.items() if tb_ in have_]
            delivered += got_
            send_fail -= len(got_)
            if got_:
                print(f"::notice::{len(got_)} notification(s) reached ntfy although the answer was lost")
        except Exception as e:
            print(f"::warning::couldn't check ntfy for lost answers ({type(e).__name__})")
    for _ in range(2):   # twice: a batch of merged WATCH alerts -> merged keys -> their signals
        for bk_, members in batch_keys.items():
            if bk_ in delivered:
                delivered += [m_ for m_ in members if m_ not in delivered]
    before = json.dumps(state, sort_keys=True)
    # the members are what's remembered (a merged WATCH key "sig:SYM:a+b" stands for sig:SYM:a and sig:SYM:b)
    delivered = [d for d in delivered if not d.endswith(":batch") and not (d.startswith("sig:") and "+" in d)]
    _local_sent(today, delivered)
    if delivered:
        state[today] = sorted({k_ for k_ in sent_today if not k_.startswith("_")} | {d for d in delivered if not d.startswith("swing-")})
    new_levels = {d for d in delivered if d.startswith("swing-")}
    if state_ok:   # plus level alerts this runner sent in a round that couldn't read or save the record: without
        # this they stayed on the runner only and repeated after the 14:40 handover and the next morning (review-40 L16)
        new_levels |= {k_ for k_ in sent_today if k_.startswith("swing-")} - sticky
    if new_levels and state_ok:
        try:
            priv.put_json("notify/levels.json", {"sent": sorted(sticky | new_levels)}, f"notify levels {today}", lsha)
        except Exception as e:
            print(f"::warning::alert levels not saved ({type(e).__name__})")
    local_p = _local_papers(today)
    if fresh and CLOSE_ROUND <= now.time() < MARKET_CLOSE:
        # Paper records of the tested rules ("dips" = 1-day, "dips3" = 3-day): rebuilt every
        # round from 15:10: every stock that met the rule in any closing round is kept, at the
        # first such round's price (later rounds add last_seen_at), not the official close. A failed check keeps
        # that rule's last record.
        for ok_, key_, recs in ((dips_ok, "dips", papers), (dips3_ok, "dips3", papers3)):
            if not ok_:
                continue
            # every stock that met the rule in a closing round stays (the alert went out then);
            # the first round's price is kept, later rounds only update last_seen_at
            rebuilt = _merge_papers(state.get(key_, {}).get(today, {}) if state_ok else {}, local_p.get(key_, {}))
            for pp in recs:
                if pp["symbol"] in rebuilt:
                    rebuilt[pp["symbol"]]["last_seen_at"] = now.strftime("%H:%M")
                    if pp.get("repeat_of") and not rebuilt[pp["symbol"]].get("repeat_of"):
                        rebuilt[pp["symbol"]]["repeat_of"] = pp["repeat_of"]   # a later round saw the open plan (review E10)
                else:
                    rebuilt[pp["symbol"]] = dict(pp, seen_at=now.strftime("%H:%M"),
                                                 price_is="first round from 15:10 that met the rule")
            if rebuilt:
                local_p[key_] = rebuilt
                if state_ok:
                    state.setdefault(key_, {})[today] = rebuilt
        _local_papers(today, local_p)
    elif state_ok:   # a closing round whose save failed: its records go in now (review E8)
        for key_, recs_ in local_p.items():
            m_ = _merge_papers(state.get(key_, {}).get(today, {}), recs_)
            if m_:
                state.setdefault(key_, {})[today] = m_
    if state_ok and not {k_ for k_ in sent_today if not k_.startswith(("swing-", "_"))} <= set(state.get(today, [])):   # an earlier round's failed save
        state[today] = sorted(set(state.get(today, [])) | {k_ for k_ in sent_today if not k_.startswith(("swing-", "_"))})
    if state_ok and json.dumps(state, sort_keys=True) != before:   # commit only when something changed
        try:
            priv.put_json(state_path, state, f"notify: {today}", sha, retries=1)   # a conflict: next round merges
        except Exception as e:
            print(f"::warning::alert state not saved ({type(e).__name__})")
    if sig_rec is not None:   # today's WATCH signals and volume pace for the Cycles tab (private)
        try:
            CS.record_today(priv, *sig_rec, now)
        except Exception as e:
            print(f"::warning::cycle signals record skipped ({type(e).__name__})")
    if SKIPPED or send_fail > 0:
        print(f"::error::alerts incomplete this round: {len(SKIPPED)} check(s) skipped, {send_fail} alert(s) not sent")
    return 3 if (SKIPPED or send_fail > 0) else 0   # a check that raised, or a failed send: the loop's guard counts it: 3 rounds in a row -> its own notice


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"::error::notifications skipped this round ({type(e).__name__})")
        sys.exit(3)   # the price loop counts failed rounds and alerts after 3 in a row (review 27 Nov 2026)
