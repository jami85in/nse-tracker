#!/usr/bin/env python3
"""
market_session.py — when is NSE actually trading today?

One place for the trading calendar, used by prices_kite.py, notify.py
(previous-session checks of both dip rules, login reminders, stale-price and
calendar notices), the price-loop workflow and the nightly OHLC check. HOLIDAYS
must hold every NSE weekday holiday of the current year, and next year's
before 1 January (notify.py warns from 15 December). Normal days are Monday–Friday 09:15–15:30 IST. Exchange special
sessions on other days (Diwali Muhurat trading, budget-day Saturdays, mock or
special live sessions) go in SPECIAL_SESSIONS; weekday exchange holidays go in
HOLIDAYS. F&O-eligible stocks also have a closing auction (CAS_PHASES, continuous_end(), closing_auction()).

Why this exists: on Sunday 8 Nov 2026 (Muhurat trading, 14:20–15:30) the Kite
price loop started fine after the daily login, but prices_kite.py treated
every Saturday/Sunday as closed, so it fetched nothing and the dashboard kept
Friday's prices.

Add a line to SPECIAL_SESSIONS whenever NSE announces one. If a session is
missed, the price workflow can also be run by hand with force=true.

CLI (used by the workflow):
  python scripts/market_session.py end   -> epoch seconds the price loop should
                                             stop at today (5 min after the F&O close at
                                             15:45, or after the close of a special session),
                                             or 0 if there is no session today
  python scripts/market_session.py info  -> human-readable summary
"""
import datetime, sys

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
REGULAR = ("09:15", "15:30")

# date: (open, close, label) — equity continuous-trading window, IST
SPECIAL_SESSIONS = {
    # Past sessions the old price worker saved under the next holiday's date (see HOLIDAYS below and
    # scripts/redate_special_sessions.py). Listed so the bars moved back to these dates count as sessions.
    "2020-11-14": ("18:15", "19:15", "Diwali Muhurat trading (Samvat 2077, Saturday)"),
    "2021-11-04": ("18:15", "19:15", "Diwali Muhurat trading (Samvat 2078)"),
    "2024-01-20": ("09:15", "15:30", "Saturday full session (22 Jan 2024 was made a holiday)"),
    "2024-05-18": ("09:15", "12:30", "Saturday special session (disaster-recovery site test)"),
    "2026-11-08": ("14:20", "15:30", "Diwali Muhurat trading (Samvat 2083)"),
}

# Weekday exchange holidays (NSE equity segment)
HOLIDAYS = {
    # Past holidays that follow a special session: the old worker saved that session's bars under these dates.
    "2020-11-16": "Diwali Balipratipada",
    "2021-11-04": "Diwali Laxmi Pujan",      # Muhurat session that evening: stays a session (rule below)
    "2021-11-05": "Diwali Balipratipada",
    "2024-01-22": "Special holiday",
    "2024-05-20": "General election (Mumbai)",
    "2026-11-10": "Diwali Balipratipada",
    "2026-11-24": "Guru Nanak Jayanti",
    "2026-12-25": "Christmas",
    # 2027: NSE circular NSE/CMTR/78111 of 22 Dec 2026 (10 weekday holidays; nine more fall on a weekend).
    "2027-01-26": "Republic Day",
    "2027-03-10": "Id-Ul-Fitr (Ramadan Eid)",
    "2027-03-22": "Holi",
    "2027-03-26": "Good Friday",
    "2027-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2027-04-15": "Shri Ram Navami",
    "2027-04-19": "Shri Mahavir Jayanti",
    "2027-05-17": "Bakri Id",
    "2027-06-16": "Muharram",
    "2027-10-29": "Diwali Laxmi Pujan",      # Muhurat trading that day, time not announced yet: add it to
                                             # SPECIAL_SESSIONS when NSE gives the time (the rule below then applies)
}
# A day in both lists is a special session (e.g. a weekday Diwali holiday with Muhurat trading, as NSE's
# holiday list shows it): the exchange trades and publishes a bar, so it counts as a session for the dip
# rules, the holiday-bar purge and the OHLC check (review E7).
HOLIDAYS = {k: v for k, v in HOLIDAYS.items() if k not in SPECIAL_SESSIONS}


def special_session_before(day_iso):
    """The special session that is the last session before the holiday `day_iso` ('YYYY-MM-DD'), or None.
    The old price worker read no weekend file and got that session's file back when it asked for the
    holiday, so a real (non-copy) bar found on such a holiday belongs to this date: Sat 14 Nov 2020 for
    Mon 16 Nov 2020, Thu 4 Nov 2021 for Fri 5 Nov 2021. None when a regular session lies in between."""
    if day_iso not in HOLIDAYS:
        return None
    try:
        d = datetime.date.fromisoformat(day_iso)
    except ValueError:
        return None
    for _ in range(7):
        d -= datetime.timedelta(days=1)
        k = d.isoformat()
        if k in SPECIAL_SESSIONS:
            return k
        if d.weekday() < 5 and k not in HOLIDAYS:
            return None
    return None


def _hm(day, hm):
    h, m = map(int, hm.split(":"))
    return datetime.datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


def session(day=None):
    """(open_dt, close_dt, label) for `day` (IST date), or None if NSE is closed."""
    day = day or datetime.datetime.now(IST).date()
    key = day.isoformat()
    if key in SPECIAL_SESSIONS:
        o, c, label = SPECIAL_SESSIONS[key]
        return _hm(day, o), _hm(day, c), label
    if day.weekday() >= 5 or key in HOLIDAYS:
        return None
    return _hm(day, REGULAR[0]), _hm(day, REGULAR[1]), "regular session"


def is_open(now=None):
    now = now or datetime.datetime.now(IST)
    s = session(now.date())
    return bool(s) and s[0] <= now <= s[1]


# Closing Auction Session (CAS) for F&O-eligible stocks: their official close comes from a call auction after
# continuous trading, not from the last 30 minutes' VWAP. Kite's 1-minute candles cover continuous trading only, so
# for these stocks the minute archive ends before the auction and has no auction print (the official close and the
# full-day volume incl. the auction are in Kite's "day" candles: scripts/minute_bars.py daily).
# start date: (continuous trading of F&O stocks ends, auction start, auction end), IST; each phase runs until the next.
CAS_PHASES = {
    "2026-08-03": ("15:15", "15:15", "15:35"),   # phase 1: F&O stocks stop continuous trading at 15:15
    "2026-12-07": ("15:30", "15:30", "15:40"),   # from 7 Dec 2026: continuous trading back to 15:30, auction after it
}


def cas_phase(day):
    """(continuous_end, auction_start, auction_end) as 'HH:MM' for F&O stocks on `day`, or None before the CAS."""
    key = day.isoformat()
    starts = [k for k in sorted(CAS_PHASES) if k <= key]
    return CAS_PHASES[starts[-1]] if starts else None


def continuous_end(day, fo_eligible):
    """When continuous trading ends on `day` (IST datetime) for an F&O-eligible stock or another stock; None if NSE
    is closed. Special sessions keep their own close. The minute candles of that stock end one minute earlier
    (a candle is stamped with its start minute): 15:14 for F&O stocks from 3 Aug to 4 Dec 2026, 15:29 otherwise."""
    s = session(day)
    if not s:
        return None
    if not fo_eligible or day.isoformat() in SPECIAL_SESSIONS:
        return s[1]
    ph = cas_phase(day)
    return min(s[1], _hm(day, ph[0])) if ph else s[1]


def closing_auction(day):
    """(start, end) IST datetimes of the F&O closing auction on `day`, or None (no session / before the CAS)."""
    s, ph = session(day), cas_phase(day)
    if not s or not ph or day.isoformat() in SPECIAL_SESSIONS:
        return None
    return _hm(day, ph[1]), _hm(day, ph[2])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    s = session()
    if cmd == "end":
        # F&O trades until 15:45 since 7 Dec 2026, 5 minutes past the closing auction: 5 more after that
        ca = closing_auction(datetime.datetime.now(IST).date())
        end = ca[1] + datetime.timedelta(minutes=10) if ca else s and s[1] + datetime.timedelta(minutes=5)
        print(int(end.timestamp()) if s else 0)
    else:
        print(f"{datetime.datetime.now(IST):%Y-%m-%d %H:%M IST}: "
              + (f"{s[2]} {s[0]:%H:%M}–{s[1]:%H:%M}" if s else "no trading session today"))
