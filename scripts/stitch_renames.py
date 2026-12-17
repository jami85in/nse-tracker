#!/usr/bin/env python3
"""
stitch_renames.py — one-off per rename: join a renamed stock's old price file onto its new one.

data/symbol_renames.json lists the renames:
    {"OLD": {"to": "NEW", "last_old": "YYYY-MM-DD", "first_new": "YYYY-MM-DD"}, ...}

For each row (raw_ohlc/OLD.json + raw_ohlc/NEW.json -> raw_ohlc/NEW.json):
  REFUSED (nothing at all is written for any row, exit 1) when
    * a date is in both files with different open/high/low/close (equal duplicates are fine),
    * the old file has a bar after last_old,
    * the old file's last date is not before the first bar that only the new file has,
    * new first open / old last close is outside 0.80-1.20 (a hidden split, bonus or demerger),
    * the new file is missing or empty, a file is not a sorted list of dated bars, or the map row is bad.
  Otherwise the two are merged by date. A bar already in the new file always wins; nothing under
  the new symbol is ever overwritten. NEW.json is written through a temp file and a rename, then
  OLD.json is deleted from raw_ohlc (it stays in git history).
  Also: symbols_all.json loses OLD (and holds NEW); symbols.json has OLD replaced by NEW;
  symbols_meta.json: NEW's avg_volume = the larger of the two, OLD removed; market_caps.json: NEW
  gets OLD's entry (with its as_of) if it has none, OLD removed.
Running it again changes nothing and exits 0. Prints symbols and counts only.

  python scripts/stitch_renames.py --dry-run
  python scripts/stitch_renames.py [--data-dir data] [--map data/symbol_renames.json]
"""
import argparse
import datetime
import json
import os
import sys

BAND = (0.80, 1.20)                 # the widest NSE price band either side of the old close
OHLC = ("open", "high", "low", "close")
REFERENCE = "TORNTPHARM"            # a full-history stock: its dates are the trading calendar


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_atomic(path, data, **kw):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, **kw)
    os.replace(tmp, path)


def _is_date(x):
    try:
        return isinstance(x, str) and datetime.date.fromisoformat(x).isoformat() == x
    except ValueError:
        return False


def check_map(renames):
    """List of problems with the map itself (empty = usable)."""
    bad = []
    if not isinstance(renames, dict):
        return ["the map is not an object"]
    for old, row in renames.items():
        if not isinstance(row, dict) or not isinstance(row.get("to"), str) or not row.get("to"):
            bad.append(f"{old}: no 'to' symbol"); continue
        if row["to"] == old or row["to"] in renames:
            bad.append(f"{old}: 'to' is itself an old symbol (point every old name at the final one)")
        if not _is_date(row.get("last_old")) or not _is_date(row.get("first_new")):
            bad.append(f"{old}: last_old / first_new must be YYYY-MM-DD")
        elif row["last_old"] >= row["first_new"]:
            bad.append(f"{old}: last_old must be before first_new")
    return bad


def _bars_ok(bars):
    if not isinstance(bars, list) or not all(isinstance(b, dict) and _is_date(b.get("date")) for b in bars):
        return False
    dates = [b["date"] for b in bars]
    return all(x < y for x, y in zip(dates, dates[1:]))


def _same(a, b):
    return all(a.get(k) == b.get(k) for k in OHLC)


def plan_pair(old_bars, new_bars, last_old, calendar=None):
    """Checks for one rename. Returns a dict: counts, 'refuse' (list of reasons, empty = may merge)
    and 'merged' (the joined bars, or None when refused). The inputs are never modified."""
    r = {"old": 0, "new": 0, "overlap": 0, "conflicts": 0, "ratio": None, "merged_count": None,
         "missing_between": None, "refuse": [], "merged": None}
    if not _bars_ok(old_bars) or not _bars_ok(new_bars):
        r["refuse"].append("a file is not a sorted list of dated bars")
        return r
    r["old"], r["new"] = len(old_bars), len(new_bars)
    if not new_bars:
        r["refuse"].append("the new file has no bars")
        return r
    old_by = {b["date"]: b for b in old_bars}
    both = [b for b in new_bars if b["date"] in old_by]
    r["overlap"] = len(both)
    r["conflicts"] = sum(not _same(b, old_by[b["date"]]) for b in both)
    if r["conflicts"]:
        r["refuse"].append(f"{r['conflicts']} date(s) in both files with different prices")
    if old_bars and old_bars[-1]["date"] > last_old:
        r["refuse"].append(f"the old file has {sum(b['date'] > last_old for b in old_bars)} bar(s) after last_old")
    only_new = [b for b in new_bars if b["date"] not in old_by]     # equal duplicates are fine (rule 2)
    if old_bars and not only_new:       # only copies of old bars so far: no join to check yet
        r["refuse"].append("the new file has no bar of its own yet (wait for its first bar)")
    if old_bars and only_new:
        last, first = old_bars[-1], only_new[0]
        if not last["date"] < first["date"]:
            r["refuse"].append("the old file's last date is not before the new file's first date")
        else:
            try:
                r["ratio"] = float(first["open"]) / float(last["close"])
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                r["refuse"].append("no usable open/close at the join")
            else:
                if not BAND[0] <= r["ratio"] <= BAND[1]:
                    r["refuse"].append(f"new first open / old last close = {r['ratio']:.3f}, outside "
                                       f"{BAND[0]:.2f}-{BAND[1]:.2f}: looks like a corporate action")
            if calendar:
                r["missing_between"] = sum(last["date"] < d < first["date"] for d in calendar)
    by = dict(old_by)
    by.update({b["date"]: b for b in new_bars})                     # the new file's bars always win
    r["merged_count"] = len(by)
    if calendar:
        r["reference_count"] = len(calendar)
        r["reference_days_absent"] = sum(d not in by for d in calendar)
    if not r["refuse"]:
        r["merged"] = [by[d] for d in sorted(by)]
    return r


def reference_calendar(data_dir):
    """(sorted dates, name) from the reference stock, else the Nifty 50 file, else ([], None)."""
    for name, path in ((REFERENCE, os.path.join(data_dir, "backtest", "raw_ohlc", REFERENCE + ".json")),
                       ("Nifty 50", os.path.join(data_dir, "backtest", "raw_indices", "Nifty_50.json"))):
        try:
            days = sorted({b["date"] for b in load(path) if isinstance(b, dict) and _is_date(b.get("date"))})
        except Exception:
            continue
        if days:
            return days, name
    return [], None


def _edit_lists(data_dir, renames, done, dry):
    """symbols_all.json / symbols.json for the renames in `done`. Returns the paths changed."""
    changed = []
    for name, add_new in (("symbols_all.json", True), ("symbols.json", False)):
        path = os.path.join(data_dir, "backtest", name)
        try:
            syms = load(path)
        except FileNotFoundError:
            continue
        if not isinstance(syms, list):
            print(f"  {name}: not a list — left alone"); continue
        out = set(syms)
        for old in done:
            new = renames[old]["to"]
            if add_new or old in out:           # Nifty 500 list: the new name only replaces the old one
                out.add(new)
            out.discard(old)
        if syms == sorted(syms):
            out = sorted(out)
        else:                                   # a hand-ordered list keeps its order
            kept = list(dict.fromkeys(renames[s]["to"] if s in done else s for s in syms))
            out = kept + sorted(out - set(kept))
        if out != syms:
            print(f"  {name}: {len(syms)} -> {len(out)} symbols")
            changed.append(path)
            if not dry:
                write_atomic(path, out)
    return changed


def _edit_meta(data_dir, renames, done, dry):
    path = os.path.join(data_dir, "symbols_meta.json")
    try:
        meta = load(path)
    except FileNotFoundError:
        return []
    if not isinstance(meta, dict):
        print("  symbols_meta.json: not an object — left alone"); return []
    hit = False
    for old in done:
        new = renames[old]["to"]
        if old not in meta:
            continue
        o = meta.pop(old)
        hit = True
        if not isinstance(meta.get(new), dict):
            meta[new] = o                                   # the new name had no entry at all
        elif isinstance(o, dict) and isinstance(o.get("avg_volume"), (int, float)):
            cur = meta[new].get("avg_volume")
            if not isinstance(cur, (int, float)) or o["avg_volume"] > cur:
                meta[new]["avg_volume"] = o["avg_volume"]   # the larger of old and new
        print(f"  symbols_meta.json: {old} removed, {new} keeps the larger average volume")
    if hit and not dry:
        write_atomic(path, meta)                            # same format as build_symbols_meta.py
    return [path] if hit else []


def _edit_caps(data_dir, renames, done, dry):
    path = os.path.join(data_dir, "market_caps.json")
    try:
        cache = load(path)
    except FileNotFoundError:
        return []
    caps = cache.get("caps") if isinstance(cache, dict) else None
    if not isinstance(caps, dict):
        print("  market_caps.json: no 'caps' object — left alone"); return []
    hit = False
    for old in done:
        new = renames[old]["to"]
        if old not in caps:
            continue
        o = caps.pop(old)
        hit = True
        copied = new not in caps
        if copied:
            caps[new] = o                                   # with its as_of; the weekly refresh replaces it
        print(f"  market_caps.json: {old} removed, {new} {'given its entry' if copied else 'keeps its own entry'}")
    if hit and not dry:
        write_atomic(path, cache, separators=(",", ":"), sort_keys=True)   # as fetch_market_caps.py
    return [path] if hit else []


def run(data_dir, map_path, dry=False):
    try:
        renames = load(map_path)
    except FileNotFoundError:
        print(f"{map_path}: no rename map — nothing to do"); return 0
    except Exception as e:
        print(f"{map_path}: not readable ({type(e).__name__}) — nothing done"); return 1
    problems = check_map(renames)
    if problems:
        print("Rename map REFUSED: " + "; ".join(problems)); return 1
    if not renames:
        print("Rename map is empty — nothing to do"); return 0
    raw = os.path.join(data_dir, "backtest", "raw_ohlc")
    calendar, cal_name = reference_calendar(data_dir)
    print(f"Mode: {'DRY RUN, nothing written' if dry else 'files rewritten'}. "
          f"Trading calendar: {cal_name or 'none found'} ({len(calendar)} days).")
    plans, done, refused = {}, [], 0
    # the latest rename first, so a stock renamed twice (A->C, B->C) joins B before A
    for old in sorted(renames, key=lambda s: renames[s]["last_old"], reverse=True):
        new = renames[old]["to"]
        po, pn = os.path.join(raw, old + ".json"), os.path.join(raw, new + ".json")
        if not os.path.exists(po):
            if os.path.exists(pn):
                print(f"{old} -> {new}: already joined (no {old} file)")
                done.append(old)
            else:
                print(f"{old} -> {new}: neither file exists — skipped")
            continue
        try:
            old_bars = load(po)
            new_bars = plans[new]["merged"] if new in plans else load(pn)
        except FileNotFoundError:
            print(f"{old} -> {new}: REFUSED: no {new} file yet (wait for its first bar)"); refused += 1; continue
        except Exception as e:
            print(f"{old} -> {new}: REFUSED: a file is unreadable ({type(e).__name__})"); refused += 1; continue
        p = plan_pair(old_bars, new_bars, renames[old]["last_old"], calendar)
        ratio = "n/a" if p["ratio"] is None else f"{p['ratio']:.3f}"
        gap = "n/a" if p["missing_between"] is None else p["missing_between"]
        print(f"{old} -> {new}: old {p['old']}, new {p['new']}, overlap {p['overlap']}, conflicts {p['conflicts']}, "
              f"boundary ratio {ratio}, merged {p['merged_count'] if p['merged_count'] is not None else 'n/a'}, "
              f"trading days missing between old and new {gap}")
        if "reference_count" in p:
            print(f"  calendar has {p['reference_count']} days; {p['reference_days_absent']} of them have no bar after the join")
        if p["refuse"]:
            print(f"  REFUSED: " + "; ".join(p["refuse"])); refused += 1; continue
        p["olds"] = (plans[new]["olds"] if new in plans else []) + [old]
        plans[new] = p
        done.append(old)
    if refused:
        print(f"{refused} rename(s) refused: nothing written. Fix the cause (or the map) and run again.")
        return 1
    changed = []
    for new, p in plans.items():
        pn = os.path.join(raw, new + ".json")
        changed.append(pn)
        if not dry:
            write_atomic(pn, p["merged"])                   # same format as backtest_fetch_ohlc.py
        for old in p["olds"]:
            changed.append(os.path.join(raw, old + ".json"))
            if not dry:
                os.remove(os.path.join(raw, old + ".json"))
        print(f"  {new}.json: {len(p['merged'])} bars; {', '.join(o + '.json' for o in p['olds'])} deleted")
    hist = os.path.join(data_dir, "backtest", "raw_ohlc_hist")
    for old in done:
        if os.path.exists(os.path.join(hist, old + ".json")):
            print(f"  note: raw_ohlc_hist/{old}.json exists and is NOT joined by this script")
    changed += _edit_lists(data_dir, renames, done, dry)
    changed += _edit_meta(data_dir, renames, done, dry)
    changed += _edit_caps(data_dir, renames, done, dry)
    print(f"{len(changed)} file(s) {'would change' if dry else 'changed'}.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Join renamed stocks' price files (data/symbol_renames.json).")
    ap.add_argument("--dry-run", action="store_true", help="print the checks and counts, write nothing")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--map", default=None, help="default: <data-dir>/symbol_renames.json")
    a = ap.parse_args(argv)
    return run(a.data_dir, a.map or os.path.join(a.data_dir, "symbol_renames.json"), a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
