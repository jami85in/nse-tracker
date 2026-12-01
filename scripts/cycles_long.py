#!/usr/bin/env python3
"""cycles_long.py — the Cycles tab's stocks on the longer history (Feb 2015 on), for deep analysis.

The Cycles tab grades each stock on its daily history since Sep 2020 (about 6 seasons). This reruns the SAME
cycle code (cycles.py: analyse_windows, peak_trough_timing, select_best with the live rule, grade) on daily bars
built from the private 1-minute archive (minute_daily.py), which start in Feb 2015 (about 11 seasons).
It does NOT change the tab's grades. For each stock in data/cycles/summary.json it writes:
  live  — the tab's own buy/sell window (same entry month and hold), scored over every season since 2015,
          with each season's return and the market's (equal-weight universe) return over the same months;
  long  — the window and grade the same code would pick if it saw the whole history.
Daily bars are adjusted the way season_study.load_stock does (intraday_study.ca_events on the regular-session
calendar, with the first unadjusted daily file as the bonus cut-off, plus intraday_study.KNOWN_CA), then
cycles.build_months.

Output (public, statistics only): data/cycles_long.json. No prices, no daily bars: those stay private.
Logs print counts only. Env: SECRETS_REPO_PAT, SECRETS_REPO.
Local test: python scripts/cycles_long.py --local <daily-from-minute.parquet> <daily-calendar.parquet> <summary.json> <out.json>
"""
import datetime as dt, json, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402
import cycles as cy                   # noqa: E402
import minute_daily as md             # noqa: E402

OUT = os.environ.get("CYCLES_LONG_OUT", "data/cycles_long.json")
SUMMARY = os.environ.get("CYCLES_LONG_SUMMARY", "data/cycles/summary.json")
TAB_FROM = None                       # set from summary.json history_from


def unadj_from_sources(sources):
    dl = sorted(s[7:17] for s in sources if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
    return dl[0] if dl else None


def adjusted_bars(sb, calendar, unadj_from, sym):
    """One stock's daily rows (sorted by date) -> cycles bar dicts, adjusted as season_study.load_stock does."""
    days = sb["date"].values.astype("datetime64[D]")
    kd = np.isin(days, calendar)
    if not kd.any():
        return None, 0
    days = days[kd]
    O0 = sb["open"].values[kd].astype(float)
    H = sb["high"].values[kd].astype(float)
    L = sb["low"].values[kd].astype(float)
    C = sb["close"].values[kd].astype(float)
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, O0, C, prev_ok, unadj_from)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
            ev[j_] = True
            fct[j_] = float(O0[j_] / C[j_ - 1])
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        O0, H, L, C = O0 * mult, H * mult, L * mult, C * mult
    ds = days.astype(str)
    bars = [{"date": d, "o": float(o), "h": float(h), "l": float(l), "c": float(c)}
            for d, o, h, l, c in zip(ds, O0, H, L, C)]
    return bars, int(ev.sum())


def compact(w):
    if not w:
        return None
    return {k: w.get(k) for k in ("entry", "exit", "hold", "n", "hit", "median", "worst", "best", "beat_rate",
                                  "excess_median", "edge", "off_median", "score")}


def analyse(summary, bars_df, cal_df, sources):
    cal = cal_df[cal_df["regular"]]["d"].values.astype("datetime64[D]")
    calendar = np.array(sorted(set(cal.tolist())), dtype="datetime64[D]")
    unadj = unadj_from_sources(sources)
    live_rows = {r["symbol"]: r for r in summary.get("stocks", [])}
    by_sym = {s: g.sort_values("date") for s, g in bars_df[bars_df["symbol"].isin(live_rows)].groupby("symbol")}
    prepared, ca_n = {}, {}
    for s, g in by_sym.items():
        try:
            bars, n_ev = adjusted_bars(g, calendar, unadj, s)
        except Exception as e:                      # one bad stock must not stop the run
            print(f"  a stock was skipped ({type(e).__name__})")
            continue
        if not bars or len(bars) < 250 * cy.MIN_YEARS:
            continue
        prepared[s] = {"bars": bars, "months": cy.build_months(bars)}
        ca_n[s] = n_ev
    bench = cy.build_benchmark(prepared)
    out, counts = {}, {"STRONG": 0, "MODERATE": 0, "WEAK": 0, "NONE": 0}
    for s, p in prepared.items():
        months, bars = p["months"], p["bars"]
        last_date = bars[-1]["date"]
        complete = {ym for ym in months if cy.month_complete(ym, last_date)}
        top, table = cy.analyse_windows(months, complete, bench)
        if not top:
            continue
        lr = live_rows[s]
        live = next((w for w in table if w["entry"] == lr["entry"] and w["hold"] == lr["hold"]), None)
        timing_rows, timing = cy.peak_trough_timing(months, complete)
        best, _alts = cy.select_best(table, timing)
        g = cy.grade(best)
        counts[g] += 1
        rec = {"first_date": bars[0]["date"], "last_date": last_date, "ca_events": ca_n[s],
               "tab_grade": lr.get("grade"), "long_grade": g, "long": compact(best), "live": compact(live)}
        if live:
            rec["live"]["grade_on_long"] = cy.grade(live)
            rec["live"]["by_year"] = [[r["year"], r["ret"], r["market"]] for r in live["by_year"]]
            rec["live"]["beat_n"] = sum(1 for r in live["by_year"] if r["market"] is not None)   # beat_rate's denominator
        out[s] = rec
    return out, counts, unadj, bench


def write(out, counts, unadj, summary, bars_df):
    doc = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tab_as_of": summary.get("as_of"), "tab_history_from": summary.get("history_from"),
        "history_from": min((r["first_date"] for r in out.values()), default=None),
        "as_of": max((r["last_date"] for r in out.values()), default=None),
        "source": "daily bars built from the private 1-minute archive (09:15-15:29 candles); prices stay private",
        "method": "same cycles.py window search, timing rule A and grades as the Cycles tab, on the longer history; "
                  "'live' = the tab's own window scored over every season; 'long' = the window the code picks on the "
                  "whole history. The tab's grades are unchanged.",
        "benchmark": "equal-weight average of these stocks (each month capped at +/-50%), as cycles.py",
        "counts_long_grade": counts,
        "tab_stocks": len(summary.get("stocks", [])),
        "stocks": dict(sorted(out.items())),
    }
    try:                                     # never shrink the public file by much (a partial daily set)
        old = json.load(open(OUT))
        prev, prev_tab = len(old.get("stocks") or {}), old.get("tab_stocks")
    except Exception:
        prev, prev_tab = 0, None
    if prev and prev_tab:                    # the tab's own list shrank too (e.g. its market-cap fallback): follow it
        prev = int(prev * min(1.0, doc["tab_stocks"] / prev_tab))
    if prev and len(out) < 0.8 * prev:
        print(f"::error::only {len(out)} stocks against {prev} expected; {OUT} left as it was")
        return 1
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    tmp = OUT + ".new"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, OUT)
    print(f"Wrote {len(out)} stocks (long-history grades {counts}).")
    return 0


def main():
    global OUT
    if len(sys.argv) == 6 and sys.argv[1] == "--local":
        bars_df, sources = md.read_parquet(sys.argv[2])
        cal_df, _ = md.read_parquet(sys.argv[3])
        summary = json.load(open(sys.argv[4]))
        OUT = sys.argv[5]
    else:
        summary = json.load(open(SUMMARY))
        try:
            rel = md.DailyRel()
            r = rel._json(f"https://api.github.com/repos/{rel.repo}/releases/tags/{md.TAG}")
            assets = {a["name"]: a for a in rel.assets(r)}
            os.makedirs(md.WORK, exist_ok=True)
            bp, cp = os.path.join(md.WORK, md.BARS), os.path.join(md.WORK, md.CAL)
            rel.download(assets[md.BARS], bp)
            rel.download(assets[md.CAL], cp)
            bars_df, sources = md.read_parquet(bp)
            cal_df, _ = md.read_parquet(cp)
        except Exception as e:
            print(f"::error::daily history not available ({type(e).__name__}); {OUT} left as it was")
            return 1
    if bars_df is None or not len(bars_df):
        print(f"::error::no daily bars; {OUT} left as it was")
        return 1
    try:
        out, counts, unadj, _ = analyse(summary, bars_df, cal_df, sources)
    except Exception as e:
        print(f"::error::{type(e).__name__}; message withheld from the public log; {OUT} left as it was")
        return 1
    if not out:
        print(f"::error::no stock had {cy.MIN_YEARS}+ years; {OUT} left as it was")
        return 1
    return write(out, counts, unadj, summary, bars_df)


if __name__ == "__main__":
    sys.exit(main())
