#!/usr/bin/env python3
"""
lab_check.py — is the Trade Lab already built from the current bars and the current scan?

The Trade Lab workflow (.github/workflows/lab_nightly.yml) is started after the daily OHLC refresh
AND after the scan, so it used to build twice a night. This check runs first and takes a second:

  current  every output is there, reads cleanly and was built from the newest bars and the scan now
           in the repo -> the run ends here and commits nothing
  build    an output is missing, damaged or older than the bars / the scan (also what a failed
           earlier run leaves behind), or the run was started by hand -> the full build runs
  wait     started by the OHLC refresh while the scan is still on an older day: the scan starts from
           the same refresh and starts the Trade Lab again when it finishes, so building now would
           only be thrown away two minutes later. The 21:47 and 06:17 backup runs never wait, so a
           failed scan cannot leave the page stale for long. (LAB_WAIT_FOR_SCAN=0 turns this off.)

"Current" is read from the files' own stamps, never from file times (a fresh checkout has none):
  bars      B = the newest date in the reference large caps' daily bars (data/backtest/raw_ohlc)
  scan      data/scan_latest.json: data_date and scan_time
  odds      data/lab/odds_latest.json: has stocks, data_date >= B, scan_time == the scan's scan_time,
            and the scan itself is for B
  delivery  data/lab/delivery.json: newest date >= B (or B is listed under no_file)
  deals     data/lab/deals.json: bulk and block both read OK, each dated >= B or checked after
            18:00 IST on day B (a day without block deals has no date of its own)
Prints dates and file names only. Exit code is always 0; the answer goes to GITHUB_OUTPUT as
build=true / build=false. Any error inside the check means "build".
"""
import argparse
import json
import os
import sys

REFERENCE = ("RELIANCE", "HDFCBANK", "TCS", "INFY")     # as backtest_fetch_ohlc.py's calendar stocks
REFRESH_NAME = "NSE Daily OHLC Refresh"


def _load(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return json.load(f)


def _day(x):
    return x[:10] if isinstance(x, str) and len(x) >= 10 and x[4] == "-" and x[7] == "-" else ""


def newest_bar(root):
    best = ""
    for s in REFERENCE:
        try:
            bars = _load(root, f"data/backtest/raw_ohlc/{s}.json")
            d = _day(bars[-1].get("date")) if isinstance(bars, list) and bars and isinstance(bars[-1], dict) else ""
        except Exception:
            d = ""
        best = max(best, d)
    return best or None


def check(root, event="", trigger="", wait_for_scan=True):
    """('current' | 'build' | 'wait', [reasons])."""
    if event == "workflow_dispatch":
        return "build", ["started by hand: full build"]
    why = []
    bar = newest_bar(root)
    if not bar:
        return "build", ["no reference daily bars readable"]
    try:
        scan = _load(root, "data/scan_latest.json")
        scan_day, scan_time = _day(scan.get("data_date")), scan.get("scan_time")
    except Exception:
        scan, scan_day, scan_time = None, "", None
    if not scan_day or not scan_time:
        why.append("scan_latest.json missing, unreadable or undated")
    elif scan_day < bar:
        why.append(f"scan is for {scan_day}, bars go to {bar}")

    try:
        odds = _load(root, "data/lab/odds_latest.json")
        if not isinstance(odds, dict) or not isinstance(odds.get("stocks"), list) or not odds["stocks"]:
            why.append("odds_latest.json has no stocks")
        else:
            if _day(odds.get("data_date")) < bar:
                why.append(f"odds built on bars to {_day(odds.get('data_date')) or 'unknown'}, bars go to {bar}")
            if scan_time and odds.get("scan_time") != scan_time:
                why.append("odds built from an earlier scan")
    except Exception:
        why.append("odds_latest.json missing or unreadable")

    try:
        dl = _load(root, "data/lab/delivery.json")
        dates = dl.get("dates") if isinstance(dl, dict) else None
        if not isinstance(dates, list) or not dates or not isinstance(dl.get("symbols"), dict) or not dl["symbols"]:
            why.append("delivery.json has no sessions")
        elif _day(dates[-1]) < bar and bar not in (dl.get("no_file") or []):
            why.append(f"delivery goes to {_day(dates[-1]) or 'unknown'}, bars go to {bar}")
    except Exception:
        why.append("delivery.json missing or unreadable")

    try:
        de = _load(root, "data/lab/deals.json")
        st = de.get("status") if isinstance(de, dict) else None
        if not isinstance(de.get("deals"), list) or not isinstance(st, dict):
            why.append("deals.json has no deals list or status")
        else:
            for kind in ("bulk", "block"):
                s = st.get(kind)
                if not isinstance(s, dict) or s.get("ok") is not True:
                    why.append(f"deals: {kind} report not read OK last time")
                    continue
                day = _day(s.get("date") or s.get("last_ok_date") or "")
                seen = s.get("checked_at") if isinstance(s.get("checked_at"), str) else ""
                if day < bar and seen[:16] < f"{bar} 18:00":
                    why.append(f"deals: {kind} report dated {day or 'unknown'}, bars go to {bar}")
    except Exception:
        why.append("deals.json missing or unreadable")

    if not why:
        return "current", [f"bars to {bar}, scan {scan_time}: every Trade Lab file is current"]
    if (wait_for_scan and event == "workflow_run" and trigger == REFRESH_NAME
            and scan_day and scan_day < bar):
        return "wait", why + ["started by the OHLC refresh and the scan is still on the older day: "
                              "the scan's own finish starts the build"]
    return "build", why


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    try:
        verdict, why = check(a.root, os.environ.get("EVENT", ""), os.environ.get("TRIGGER", ""),
                             os.environ.get("LAB_WAIT_FOR_SCAN", "1") != "0")
    except Exception as e:                                  # the check must never block a build
        verdict, why = "build", [f"check failed ({type(e).__name__})"]
    for w in why:
        print(f"  - {w}")
    print({"current": "Trade Lab is current: nothing to build, nothing committed.",
           "wait": "Trade Lab build left to the run the scan starts.",
           "build": "Trade Lab: full build."}[verdict])
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"build={'true' if verdict == 'build' else 'false'}\nverdict={verdict}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
