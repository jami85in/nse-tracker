#!/usr/bin/env python3
"""
purge_holiday_bars.py — remove fake bars on NSE holidays from the price archive.

Why: the price worker asks NSE for a bhavcopy on every weekday. On an
exchange holiday it gets the previous session's file back, so every stock
gained a "trading day" identical to the day before — about 70 of them since
2020 (Republic Day, Diwali Balipratipada, Christmas, 10 Nov 2026 ...). Those
copies count as extra sessions in the Ranges, Cycles and scan maths: a flat
day that never happened, and a second chance for the previous day's high or
low to fill a tested order.

How a fake day is recognised: a date on which at least 90% of stocks (and at
least MIN_SYMBOLS of them) have a bar identical in open, high, low and close
to their previous bar. A real session never looks like that market-wide; a
single untraded stock does, and is left alone. Dates in market_session.HOLIDAYS
are removed too, with one exception: a holiday that directly follows a special
session (Saturday / Muhurat) and whose bars are NOT copies holds that session's
real prices under the wrong date (2020-11-16, 2021-11-05, 2024-01-22,
2024-05-20). Those bars are moved to the session's date instead (same rules as
scripts/redate_special_sessions.py); if they cannot be moved they are left in
place and counted, never deleted.

Idempotent and cheap: run after every daily OHLC refresh. Prints only dates
and counts.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from market_session import HOLIDAYS  # noqa: E402
except Exception:                        # keep working even if the calendar module moves
    HOLIDAYS = {}
try:
    from market_session import special_session_before  # noqa: E402
    from redate_special_sessions import redate_bars    # noqa: E402
except Exception:                        # without both, such bars are left where they are
    special_session_before = redate_bars = None

DIRS = [d for d in os.environ.get("PURGE_DIRS", "data/backtest/raw_ohlc,data/backtest/raw_ohlc_hist").split(",") if d]
SHARE = 0.9
MIN_SYMBOLS = int(os.environ.get("PURGE_MIN_SYMBOLS", "100"))
KEYS = ("open", "high", "low", "close")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else None
    except Exception:
        return None


LAST = {}   # extra counts of the latest purge() call: {"moved": n, "left": n, "dates": {holiday: session}}


def survey(folder):
    """(seen, same): per date, how many files have a bar after an earlier bar / identical to it."""
    seen, same = collections.Counter(), collections.Counter()
    for name in os.listdir(folder):
        if not name.endswith(".json"):
            continue
        bars = load(os.path.join(folder, name))
        if not bars:
            continue
        for a, b in zip(bars, bars[1:]):
            d = b.get("date")
            if not d:
                continue
            seen[d] += 1
            if all(a.get(k) == b.get(k) for k in KEYS):
                same[d] += 1
    return seen, same


def copy_dates(seen, same):
    return {d for d, n in seen.items() if n >= MIN_SYMBOLS and same[d] >= SHARE * n}


def fake_dates(folder):
    seen, same = survey(folder)
    return copy_dates(seen, same) | {d for d in HOLIDAYS if d in seen}


def session_moves(seen, same):
    """{holiday: special session} for listed holidays whose bars are real prices of the special session
    just before them: not copies (under 90% equal to the previous bar, whatever the file count)."""
    if not (special_session_before and redate_bars):
        return {}
    out = {}
    for h in HOLIDAYS:
        if seen.get(h) and same[h] < SHARE * seen[h] and h not in copy_dates(seen, same):
            t = special_session_before(h)
            if t:
                out[h] = t
    return out


def protected_dates(seen, same):
    """Listed holidays with non-copy bars that this run can't check for a special session: left alone."""
    if special_session_before and redate_bars:
        return set()
    return {h for h in HOLIDAYS if seen.get(h) and same[h] < SHARE * seen[h]}


def purge(folder):
    if not os.path.isdir(folder):
        return 0, 0, []
    LAST.clear()
    LAST.update(moved=0, left=0, dates={})
    seen, same = survey(folder)
    moves = session_moves(seen, same)
    bad = copy_dates(seen, same) | {d for d in HOLIDAYS if d in seen}
    if not bad:
        return 0, 0, []
    LAST["dates"] = dict(moves)
    delete = bad - set(moves) - protected_dates(seen, same)
    files = removed = 0
    for name in os.listdir(folder):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        bars = load(path)
        if not bars:
            continue
        moved_here, src = False, bars
        if moves:
            new, counts = redate_bars(bars, moves)
            if new is not None:
                src, moved_here = new, True
            LAST["moved"] += sum(n for (what, _), n in counts.items() if what == "moved")
            removed += sum(n for (what, _), n in counts.items() if what == "dropped")
        LAST["left"] += sum(1 for b in src if isinstance(b, dict) and b.get("date") in bad and b.get("date") not in delete)
        keep = [b for b in src if not (isinstance(b, dict) and b.get("date") in delete)]
        if moved_here or len(keep) != len(src):
            removed += len(src) - len(keep)
            files += 1
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(keep, f)                  # same format as backtest_fetch_ohlc.py
            os.replace(tmp, path)
    return files, removed, sorted(bad)


def main():
    for folder in DIRS:
        files, removed, bad = purge(folder)
        if bad:
            shown = ", ".join(bad[-6:]) + (f" (+{len(bad) - 6} earlier)" if len(bad) > 6 else "")
            print(f"{folder}: {len(bad)} holiday date(s) found [{shown}] — "
                  f"removed {removed} bars, {files} files changed")
            if LAST.get("moved") or LAST.get("left"):
                print(f"{folder}: special-session bars stored under a holiday: moved {LAST['moved']} to the "
                      f"session's date ({len(LAST['dates'])} date(s)), left in place {LAST['left']}")
        else:
            print(f"{folder}: no holiday bars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
