#!/usr/bin/env python3
"""
redate_special_sessions.py — one-off: put four special NSE sessions back on their true dates.

Why: the old price worker asked NSE for a daily file on every weekday and never on a weekend. On
the holiday after a Saturday / Muhurat session NSE handed back that session's file, so its bars
were saved under the holiday's date:

    stored (a holiday)   true session
    2020-11-16           2020-11-14  Diwali Muhurat (Saturday)
    2021-11-05           2021-11-04  Diwali Muhurat (Thursday, itself a listed holiday)
    2024-01-22           2024-01-20  Saturday full session
    2024-05-20           2024-05-18  Saturday special session

They are real prices (not copies of the previous bar), so they are moved, not deleted.

Rule per file and per stored date (nothing else in the file is ever changed):
  * true date has no bar            -> the bar's date is changed to the true date ("moved")
  * true date has an identical bar  -> the mis-dated bar is dropped ("dropped")
  * true date has a different bar   -> both are left alone ("conflict")
  * file not a sorted list of bars, or two bars on the stored date -> file left alone ("skipped")
A stored date is only handled while market_session lists it as a holiday and its true date as a
special session. Bars stay sorted by date; files are written through a temp file and a rename.
Running it again changes nothing. Prints counts only.

  python scripts/redate_special_sessions.py --dry-run
  python scripts/redate_special_sessions.py [--dirs data/backtest/raw_ohlc,data/sme/raw_ohlc]
"""
import argparse
import bisect
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MISDATED = {
    "2020-11-16": "2020-11-14",
    "2021-11-05": "2021-11-04",
    "2024-01-22": "2024-01-20",
    "2024-05-20": "2024-05-18",
}
DEFAULT_DIRS = os.environ.get("REDATE_DIRS", "data/backtest/raw_ohlc,data/backtest/raw_ohlc_hist")


def _same(a, b):
    """Same bar apart from its date."""
    return {k: v for k, v in a.items() if k != "date"} == {k: v for k, v in b.items() if k != "date"}


def redate_bars(bars, mapping):
    """(new_bars, counts) for one file's bars and a {stored date: true date} map. new_bars is None
    when nothing changes. counts: Counter of ("moved" | "dropped" | "conflict", stored date) and
    ("skipped", reason). The input list and its bars are never modified."""
    counts = collections.Counter()
    if not isinstance(bars, list) or not all(isinstance(b, dict) and isinstance(b.get("date"), str) for b in bars):
        counts[("skipped", "not a list of dated bars")] += 1
        return None, counts
    dates = [b["date"] for b in bars]
    if not any(d in mapping for d in dates):
        return None, counts
    if any(x > y for x, y in zip(dates, dates[1:])):
        counts[("skipped", "bars not in date order")] += 1
        return None, counts
    out, changed = list(bars), False
    for stored in sorted(mapping):
        true = mapping[stored]
        dates = [b["date"] for b in out]
        at = [i for i, d in enumerate(dates) if d == stored]
        if not at:
            continue
        if len(at) > 1:
            counts[("skipped", "two bars on one stored date")] += 1
            continue
        bar = out[at[0]]
        there = [i for i, d in enumerate(dates) if d == true]
        if not there:
            del out[at[0]]
            moved = {k: (true if k == "date" else v) for k, v in bar.items()}   # same keys, same order
            out.insert(bisect.bisect_left([b["date"] for b in out], true), moved)
            counts[("moved", stored)] += 1
            changed = True
        elif len(there) == 1 and _same(out[there[0]], bar):
            del out[at[0]]
            counts[("dropped", stored)] += 1
            changed = True
        else:
            counts[("conflict", stored)] += 1
    return (out if changed else None), counts


def write_atomic(path, bars):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(bars, f)                      # same format as backtest_fetch_ohlc.py / purge_holiday_bars.py
    os.replace(tmp, path)


def listed_mapping():
    """MISDATED entries the shared calendar agrees with; (mapping, number left out)."""
    from market_session import HOLIDAYS, SPECIAL_SESSIONS
    ok = {s: t for s, t in MISDATED.items() if s in HOLIDAYS and t in SPECIAL_SESSIONS}
    return ok, len(MISDATED) - len(ok)


def run_folder(folder, mapping, dry_run=False):
    """Counter for one folder: ("files", "changed" | "read" | "unreadable") plus redate_bars' counts."""
    total = collections.Counter()
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as f:
                bars = json.load(f)
        except Exception:
            total[("files", "unreadable")] += 1
            continue
        total[("files", "read")] += 1
        new, counts = redate_bars(bars, mapping)
        total.update(counts)
        if new is not None:
            total[("files", "changed")] += 1
            if not dry_run:
                write_atomic(path, new)
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description="Move four special NSE sessions to their true dates.")
    ap.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    ap.add_argument("--dirs", default=DEFAULT_DIRS, help="comma-separated bar folders")
    args = ap.parse_args(argv)
    try:
        mapping, left_out = listed_mapping()
    except Exception as e:
        print(f"Calendar (scripts/market_session.py) not usable ({type(e).__name__}): nothing done")
        return 1
    if left_out:
        print(f"{left_out} date pair(s) skipped: not listed as holiday + special session in market_session.py")
    if not mapping:
        print("Nothing to do: no date pair is listed in the calendar")
        return 1
    mode = "DRY RUN, nothing written" if args.dry_run else "files rewritten"
    for folder in [d for d in args.dirs.split(",") if d]:
        if not os.path.isdir(folder):
            print(f"{folder}: no such folder — skipped")
            continue
        t = run_folder(folder, mapping, args.dry_run)
        print(f"{folder}: {t[('files', 'read')]} files read, {t[('files', 'changed')]} changed ({mode}), "
              f"{t[('files', 'unreadable')]} unreadable")
        for stored in sorted(mapping):
            print(f"  {stored} -> {mapping[stored]}: moved {t[('moved', stored)]}, "
                  f"dropped as identical {t[('dropped', stored)]}, conflicts left {t[('conflict', stored)]}")
        skipped = {k[1]: v for k, v in t.items() if k[0] == "skipped"}
        print("  skipped files: " + (", ".join(f"{v} ({k})" for k, v in sorted(skipped.items())) if skipped else "0"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
