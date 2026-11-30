#!/usr/bin/env python3
"""
season_study.py — the owner's "season" plan, tested walk-forward on the private 1-minute archive.

THE PLAN (owner, 29 Nov 2026 04:40 IST): per stock-SEASON (the stock's own cycle, e.g. SCHAEFFLER Nov -> May, not a
calendar or fiscal year):
  * CORE    Rs 1,00,000 bought in the cycle's entry (buy) month, held to the end of its exit month.
  * SLEEVE  another Rs 1,00,000 of WORKING CASH (not capital) that trades the season's dips: the owner's rule is a fall
            of 2-3% in a day that is filled back in the next 2-3 days. PRIMARY rule family (pre-registered at 04:40,
            before run 1 at 04:48): limit buy at the previous close -2% / -3%, sell when the fall is filled back (limit
            sell at the signal day's previous close), else at 15:20 on session 2 / 3 after the buy; no stop, one trade
            at a time, only while in season. The headline sleeve is the MEAN of those 4 rules (no rule picked from
            data). -4%/-5% fill-back rules and research-01's 18 big-fall rules (-3/-4/-5%, +2/+3%, hold 1/3/5) are
            secondary.
  * RETURN on the ORIGINAL Rs 1 lakh = (core Rs gain + sleeve Rs trading profit) / Rs 1,00,000, reported as
            "core % + sleeve points". The owner expects > 100% per season.

NO LOOK-AHEAD ("WF-S" / "WF-SM"): the cycle is re-fitted as a MONTHLY decision. At the start of month M the fit uses
the stock's monthly bars to the end of M-1 only (cycles.py's own analyse_windows / peak_trough_timing / select_best /
grade, MIN_YEARS, HOLD_MIN/MAX and prepare_symbol's >= 250*MIN_YEARS daily-bar history rule counted before M). A season
starts in M only if that fit is eligible and its entry month IS M; its exit month (entry + hold) is frozen at entry.
A season that would start before the same stock's previous season has ended is skipped (counted). Eligible: grade
STRONG ("S") or STRONG/MODERATE ("SM"). "LA-S" / "LA-SM" use today's data/cycles/<SYM>.json window and grade for
every year: LOOK-AHEAD, shown only under "Look-ahead contrast (NOT results)".
WINDOW RULES: the headline fits use cycles.py's window rule A (the owner's live choice, passed explicitly). Rules B and C
(cycles.py a807623f, CYCLES_WINDOW_RULE) are applied to the SAME monthly decisions as "WF-S rule B" etc. and compared
under "Window rule comparison" (core + headline sleeve on the original Rs 1 lakh; switch test on seasons starting 2023+:
stock-clustered CI of the gain > 0 AND ahead in each of the start years 2023, 2024, 2025).
ROUND 2 (season_study.py.r2): stock-clustered Wilson CI on "k of n > 100%"; an illustrative after-tax k of n (STCG 15% /
20% + cess by sale date, same-day sleeve profit at slab); same-stock placebo (other start months) beside "mean core > 0"
and "beats FD"; data flags (corporate-action nights across data holes, stale exits -> no_exit_data, late / short legs,
stocks too short); one sleeve position across back-to-back seasons; capital = Rs 1 lakh per concurrent core season,
annualised from the first season, lead-list books first. See layers/INTEGRATION-r2.md.
ROUND 3 (season_study.py.r3): the NEUTRAL random-sample list leads every headline figure, the k of n, the timing check,
the portfolio and the window-rule switch test (owner, 30 Nov); control + broad and the hindsight-picked 'cycle' list
are shown alongside, labelled. Summary opens with the answer block; claim lines give means that add (medians flagged);
a TIMING SHOWN / NOT SHOWN verdict by the stock-clustered CI; the chance share > 100% beside every k of n; k-of-n CIs
with a two-way (stock + start-year) design effect and a small-hit bound; a later-starts placebo diagnostic; "out of
season" counted from each stock's first season. See layers/INTEGRATION-r3.md.
Works with cycles.py 468d52c2 too (no rule argument: A only, comparison skipped and labelled).

UNIVERSE: the union of the three intraday-study caches (cycle / control / broad; lists from intraday_study's own
functions so the cache keys match); every stock is tagged with its list. The 'cycle' list was picked from today's
Cycles fit (HINDSIGHT); control and broad are selected on today's fit the other way (L20). The LEAD list is
'neutral': broad's seeded hash cut applied to the whole broad pool (today's cycle / control stocks at the same cut), built
in universe_lists; a live run stops if it cannot be built (SEASON_ALLOW_NO_NEUTRAL=1 falls back to control + broad,
labelled; a local run without SEASON_NEUTRAL_SYMBOLS does the same). Market-cap tiers (owner: Rs 3,000 / 5,000 / 10,000 cr):
headline tiers use the POINT-IN-TIME cap at season start (today's cap x close before the season / last close); tiers
on today's cap are shown as hindsight. Stocks under Rs 3,000 cr (or with no cap) stay loaded (calendar, benchmark,
pool) but are outside every tier result.

Engine: everything per minute comes from scripts/intraday_study.py (grid, ca_events, KNOWN_CA, first_hit/run_hold,
charges_pct, THROUGH, SLIP, liq_slip, calendar via market_moves). The fill-back exit is run_hold with a per-trade
target LEVEL (the signal day's previous close) instead of a % target (run_hold_level, same code otherwise).
Daily bars for the cycle fit and the core are the adjusted minute grid's day open / max high / min low / 15:29 close.

Output (PRIVATE repo): analysis/season_study/results.json, headline.json, summary.md. Logs print counts only.
Runtime (L07/L07b measurements): ~50-60 min for ~304 stocks plus 2-3 GB of cache downloads; peak ~0.7 GB.
Local test run: SEASON_LOCAL_PARQUETS="a.parquet,b.parquet" SEASON_OUT=/tmp/out [SEASON_CYCLES_DIR=...]
                [SEASON_MCAP_FILE=market_caps.json  (absent locally -> untiered run, labelled)]
                [SEASON_NEUTRAL_SYMBOLS="A,B,..."  (the lead list for a local run; absent -> control + broad, labelled)]
"""
import datetime as dt, hashlib, inspect, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as isd          # noqa: E402  (the reviewed 1-minute engine, study 6bb54a5b)
import cycles as cy                   # noqa: E402  (the Cycles tab's fit)

OUT_DIR = "analysis/season_study"
UNIVERSES = tuple((os.environ.get("SEASON_UNIVERSES") or "cycle control broad").strip().lower().split())
if not UNIVERSES or set(UNIVERSES) - {"cycle", "control", "broad"} or len(set(UNIVERSES)) < len(UNIVERSES):
    # as intraday_study does for STUDY_UNIVERSE: an unknown name would silently fetch the cycle list again
    sys.exit("SEASON_UNIVERSES must be one or more of cycle, control, broad (space separated, no repeats)")
CYCLES_DIR = os.environ.get("SEASON_CYCLES_DIR", "data/cycles")
MCAP_FILE = os.environ.get("SEASON_MCAP_FILE", "data/market_caps.json")
YEARS = list(range(int(os.environ.get("SEASON_Y0", "2019")), int(os.environ.get("SEASON_Y1", "2026")) + 1))
SPLIT_YEAR = 2022                      # secondary view: seasons starting 2019-2022 vs 2023-2026
MIN_BARS = int(os.environ.get("SEASON_MIN_BARS", str(250 * cy.MIN_YEARS)))   # cycles.prepare_symbol's history rule
MIN_COVERAGE = float(os.environ.get("SEASON_MIN_COVERAGE", "0.9"))   # check_caches: share of listed symbols with data
EXTRACT_MIN = float(os.environ.get("SEASON_EXTRACT_MIN", "120"))     # total extract budget (min) over all caches
CAP = 100000.0                         # Rs 1 lakh core (the capital); Rs 1 lakh sleeve (working cash)
TIERS = (3000.0, 5000.0, 10000.0)      # owner's market-cap thresholds, Rs cr (as on the Cycles tab)
DEFAULT_TIER = 10000.0
EXIT_STALE_MAX = 5                     # L09: a closed season whose stock data stop > 5 sessions before the exit month's end -> no_exit_data
LOAD_INFO = {"dup_across_caches": 0, "dup_differs": 0}   # L09: filled by load_all (counts only)
# research-01's big-fall rules (secondary): limit buy at prev close -X%, sell at +T%, else 15:20 on session H
SLEEVE_X, SLEEVE_T, SLEEVE_H = (0.03, 0.04, 0.05), (0.02, 0.03), (1, 3, 5)
# the owner's fill-back rules: limit buy at prev close -X%, limit sell at that previous close, else 15:20 on session H
FB_X, FB_H = (0.02, 0.03, 0.04, 0.05), (2, 3)
PRIMARY_X = (0.02, 0.03)               # primary: -2% / -3% (the owner's words); -4/-5% secondary
CORE_ENTRIES = {"open1": "open of the first session of the entry month (main; the owner said 'in its buy month', any day)",
                "close1": "close of the first session of the entry month",
                "cyc": "close of the last session of the entry month (cycles.py's own window; the Cycles tab says 'buy by end' of the month)",
                "mavg": "mean of the entry month's daily closes (buying spread evenly over the whole buy month)"}
FIT_VARIANTS = {"WF-S": ("walk-forward monthly refit, grade STRONG", False),
                "WF-SM": ("walk-forward monthly refit, grade STRONG or MODERATE", False),
                "LA-S (look-ahead)": ("today's data/cycles fit, grade STRONG, applied to every year: LOOK-AHEAD", True),
                "LA-SM (look-ahead)": ("today's data/cycles fit, grade STRONG or MODERATE, every year: LOOK-AHEAD", True)}
HEADLINE_VARIANT = "WF-S"
# Cycles window rules (cycles.py a807623f: CYCLES_WINDOW_RULE, default A = the owner's live choice). The headline uses A,
# passed explicitly. B and C are compared walk-forward on the same monthly decisions; the owner switches only if one
# passes WINDOW_SWITCH_TEST (approved 29 Nov, tightened 30 Nov ~06:4x: also ahead in EACH of the start years 2023, 2024,
# 2025). Older cycles.py (468d52c2) has only A: no comparison.
HAS_RULES = "rule" in inspect.signature(cy.select_best).parameters
WINDOW_RULES = ("A", "B", "C") if HAS_RULES else ("A",)
WINDOW_RULE_TEXT = {"A": "live: top score, swapped for a window within 25% that matches the chart's usual low/high months",
                    "B": "no timing: among same-grade windows scoring >= 75% of the top (at most one more losing season), the "
                         "least-bad worst season",
                    "C": "no timing: the top-scoring window"}
WINDOW_VARIANTS = {f"{g} rule {r}": (g, r) for g in ("WF-S", "WF-SM") for r in WINDOW_RULES if r != "A"}
LATER_FROM = SPLIT_YEAR + 1            # "later seasons" for the window-rule switch test: seasons starting 2023 or later
SWITCH_YEARS = tuple(range(LATER_FROM, LATER_FROM + 3))             # 2023, 2024, 2025 (owner, 30 Nov)
APPROVED_SWITCH_TEST = ("on WF-S closed seasons starting 2023 or later (lead list = the neutral random sample since the owner's "
                        "30 Nov choice, control + broad before; headline set = market cap "
                        ">= Rs 3,000 cr at season start), the mean return on the original Rs 1 lakh beats A's with the 95% "
                        "stock-clustered bootstrap CI of the difference above 0")
WINDOW_SWITCH_TEST = ("switch from A to B or C only if BOTH (1) " + APPROVED_SWITCH_TEST + " AND (2) its mean beats A's in EACH "
                      "of the start years " + ", ".join(map(str, SWITCH_YEARS)) + " (same seasons; a year without seasons "
                      "for A or for the rule counts as not ahead); otherwise stay on A (WF-SM shown as a check). Owner: (1) "
                      "approved 29 Nov, (2) added 30 Nov 06:4x; lead list neutral 30 Nov (control + broad and all lists "
                      "shown alongside as diagnostics)")
YEAR_BLOCK_NOTE = ("diagnostic only (not part of the rule): 95% bootstrap CI of the difference resampling whole start years "
                   "(2023+); with 3-4 years it adds almost nothing to 'ahead in each year' (L14)")
SIM_L14 = {   # random-walk universes, no seasonality, season_study's own fit/season code (L14, 29 Nov 2026); fixed text
    "switch": "L14 random-walk universes (no true difference; 140 pipeline runs of 40-100 stocks): false 'better' on WF-S 1.4% for part (1) alone (B/C picks differed from A on only 1-3 stocks), 1.4% for 'ahead in each of 2023-25' alone, 0.7% for both (the switch test); WF-SM 6.4% / 12.1% / 3.6%. Abstract model where B/C differ on most stocks: part (1) alone 1.8-7% with no common shock and 6-38% with a shared yearly market shock; both parts 1.5-3.5% and 3.5-10% (L14 measured both parts with the start-year-block CI also required, which adds almost nothing)",
    "chance": "L14 random-walk universes (100 runs of 40 stocks, no seasonality, season_study's own fits): 0.1% (no drift) to 0.5% (+12% a year market) of seasons beat 100% by chance, so a few of several hundred is expected; the fit's median window return averaged 19-26% while realised core averaged -2.6% to +5.5%; with +12% drift the mean-core CI was above 0 in 20-62% of runs and core-minus-FD in up to 28%, but season-minus-placebo only in 2-6%."}
FD_RATE = isd.FD_RATE
BOOT_REPS, BOOT_SEED = 2000, 20261129
Y_START = np.datetime64(f"{YEARS[0]}-01-01", "D")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MCAP = None                            # symbol -> today's market cap (Rs cr); None = no cap file (untiered local run)
DATA_FLAGS = {"too_short": 0}          # L10: stocks with data but < 120 regular sessions (load_stock None), counted
NEUTRAL = set()                        # L20: broad's seeded hash cut over the WHOLE broad pool (cycle / control stocks not
                                       # excluded): a random sample with no selection on today's Cycles fit (universe_lists)
NEUTRAL_LABEL = ("neutral random sample (broad's seeded draw over the whole pool, today's cycle / control stocks included: no "
                 "selection on today's Cycles grades; L20)")
CB_LABEL = "control + broad (selected on today's Cycles fit the other way: no stock STRONG today can be in it; L20)"


def lead_key():
    """the LEAD list (owner, 30 Nov): 'neutral' whenever the neutral list was built (live: always, else the run stops);
    'all_except_cycle' (control + broad) only as a labelled fallback (a local run without SEASON_NEUTRAL_SYMBOLS, or
    SEASON_ALLOW_NO_NEUTRAL=1)."""
    return "neutral" if NEUTRAL else "all_except_cycle"


def lead_name():
    return ("neutral random sample" if NEUTRAL else
            "control + broad (FALLBACK: the neutral list was not built in this run)")


def is_lead(r):
    """record (or stock) r is in the lead list."""
    return bool(r.get("neutral")) if NEUTRAL else r.get("universe") != "cycle"


def lead_books():
    """(core-only book, headline-sleeve book) of the lead list."""
    return (NEU_CORE, NEU_MAIN) if NEUTRAL else (CB_CORE, CB_MAIN)


def sleeve_name(X, T, H):
    return f"D-fall{X*100:g} | +{T*100:g}% / no stop | hold ≤{H} day{'s' if H > 1 else ''}"


def fb_name(X, H):
    return f"FB-fall{X*100:g} | fill-back to prev close / no stop | hold ≤{H} day{'s' if H > 1 else ''}"


SLEEVES = [fb_name(X, H) for X in FB_X for H in FB_H] + [sleeve_name(X, T, H) for X in SLEEVE_X for T in SLEEVE_T for H in SLEEVE_H]
PRIMARY = [fb_name(X, H) for X in PRIMARY_X for H in FB_H]
MAIN_SLEEVE = "Owner fill-back, mean of 4 | -2%/-3% fall, sell at prev close / no stop | hold ≤2-3 days"
ALL_SLEEVES = [MAIN_SLEEVE] + SLEEVES
# portfolio books per list (L15; r3): the neutral random sample (the LEAD, owner 30 Nov) and control + broad (shown
# alongside: selected on today's fit the other way); the untagged books hold all lists incl. the hindsight 'cycle' list
NEU_TAG = " [LEAD list: neutral random sample]"
CB_TAG = " [control + broad]"
NEU_CORE, NEU_MAIN = "core_only" + NEU_TAG, MAIN_SLEEVE + NEU_TAG
CB_CORE, CB_MAIN = "core_only" + CB_TAG, MAIN_SLEEVE + CB_TAG
RUN1_MAIN = sleeve_name(0.05, 0.03, 5)  # research-01's in-sample-ranked rule, run 1's main: secondary only


def season_label(e_ym, x_ym):
    """'Nov 2024 – May 2025': one season, entry month to exit month."""
    return f"{MONTHS[int(e_ym[5:7]) - 1]} {e_ym[:4]} – {MONTHS[int(x_ym[5:7]) - 1]} {x_ym[:4]}"


def cache_key(syms):
    return f"subset-{hashlib.sha256(','.join(syms).encode()).hexdigest()[:10]}.parquet"


# ── charges for a delivery round trip of unequal buy/sell value (core and buy-and-hold legs) ────────────────────
def delivery_charges(buy, sell):
    """Rs, Zerodha delivery (CNC), same schedule as intraday_study.charges_pct('delivery') but with the sell-side
    STT and fees on the actual sell value: STT 0.1% each side, stamp 0.015% of the buy, exchange 0.00307% and SEBI
    0.0001% each side, GST 18% on those fees (brokerage 0), DP Rs 15.34 on the sell day."""
    exch, sebi = 0.0000307, 0.000001
    fees = (buy + sell) * (exch + sebi)
    return 0.001 * buy + 0.001 * sell + 0.00015 * buy + fees + 0.18 * fees + 15.34


# ── universe and data ─────────────────────────────────────────────────────────
def universe_lists():
    """symbol list per intraday-study universe, from its own functions (so subset-<sha256>[:10] keys match)."""
    saved = os.environ.pop("STUDY_SYMBOLS", None)
    out = {}
    try:
        for u in UNIVERSES:
            isd.UNIVERSE = u
            out[u] = isd.study_symbols()
        NEUTRAL.clear()
        if set(out) == {"cycle", "control", "broad"} and out["broad"]:
            # L20: 'control' (today's non-STRONG twins) and 'broad' (excludes cycle + control) are selected on today's fit too;
            # every stock of the broad pool whose seeded hash is <= the largest broad pick's is a uniform random sample, and
            # all of them are loaded (broad picks, or cycle / control stocks)
            n0 = isd.BROAD_N
            try:
                isd.BROAD_N = 10 ** 9
                pool = isd.broad_symbols(set())
                hh = lambda s: hashlib.sha256(f"{isd.BROAD_SEED}:{s}".encode()).hexdigest()
                cut = max(hh(s) for s in out["broad"])
                NEUTRAL.update(s for s in pool if hh(s) <= cut)
            except Exception:                   # caches() stops a live run without it (the lead list, owner 30 Nov)
                NEUTRAL.clear()
            finally:
                isd.BROAD_N = n0
    finally:
        isd.UNIVERSE = "cycle"
        isd.CONTROL_PAIRS.clear()
        if saved is not None:
            os.environ["STUDY_SYMBOLS"] = saved
    return out


class ReadOnlyRel:
    """isd.Rel whose upload() is a no-op: the season study reads the shared study-cache assets (owned by
    intraday_study.yml / research-01) but never rewrites them. Rel.upload deletes the old asset before posting the
    new one, so an upload failing or killed in between would remove that cache."""
    def __init__(self, rel):
        self._rel = rel

    def __getattr__(self, k):
        return getattr(self._rel, k)

    def upload(self, rel, name, path):
        print("Season study: the shared cache is read-only here; new source files are used for this run only "
              "(the 'Cache saved' line below is the local copy).")


def caches():
    """Local paths of the subset parquet files (one row group per symbol), in UNIVERSES order."""
    local = os.environ.get("SEASON_LOCAL_PARQUETS")
    if local:
        nl = os.environ.get("SEASON_NEUTRAL_SYMBOLS", "")
        NEUTRAL.update(s.strip().upper() for s in nl.replace(",", " ").split() if s.strip())
        return [p for p in local.replace(",", " ").split() if p], None
    rel = isd.Rel()
    if not rel.priv.ok:
        return None, None
    lists = universe_lists()
    if not NEUTRAL:
        if os.environ.get("SEASON_ALLOW_NO_NEUTRAL") != "1":
            print("::error::the neutral list (the lead list, owner 30 Nov) could not be built: it needs all three lists (cycle "
                  "control broad) and data/backtest/raw_ohlc + data/symbols_meta.json (SEASON_ALLOW_NO_NEUTRAL=1 runs with "
                  "control + broad as a labelled fallback lead).")
            raise RuntimeError("neutral list missing")
        print("::warning::no neutral list: lead = control + broad (labelled fallback)")
    else:
        print(f"Neutral list (lead): {len(NEUTRAL)} symbols")
    have = {a["name"] for a in rel.assets(rel.release("study-cache", "Study data cache"))}
    missing = [u for u, syms in lists.items() if cache_key(syms) not in have]
    if missing and os.environ.get("SEASON_ALLOW_BUILD") != "1":   # check all before any download: no silent rebuild
        for u in missing:
            print(f"::error::no study-cache asset for universe {u}: its symbol list changed since intraday_study.yml built "
                  f"it (data/cycles/summary.json or the broad pool moved). Run intraday_study.yml with universe={u} first "
                  "(SEASON_ALLOW_BUILD=1 builds it locally for this run only, from every source file: hours).")
        raise RuntimeError("study-cache asset missing")
    ro = ReadOnlyRel(rel)
    end = time.monotonic() + 60 * EXTRACT_MIN          # one budget for all extracts (L07b): leaves >= 2 h for the study
    paths, listed = [], []
    for u, syms in lists.items():
        print(f"Universe {u}: {len(syms)} symbols")
        os.environ["STUDY_EXTRACT_MIN"] = f"{max(0.0, (end - time.monotonic()) / 60):.3f}"
        p = isd.extract(syms, ro)                  # same cache asset as intraday_study (new source files read, not re-uploaded)
        if p is None:
            print(f"::error::universe {u}: cache incomplete (extract time budget): run again")
            raise RuntimeError("cache incomplete (extract time budget): run again")
        paths.append(p)
        listed.append(len(syms))
    return check_caches(paths, listed), rel


def check_caches(paths, listed):
    """caches() guard: every cache must hold the same source files (one that skipped an unreadable file would leave a
    hole in ~100 stocks on a session the union calendar keeps) and >= MIN_COVERAGE of the listed symbols must have
    data. Stops with a counts-only ::error:: line (runtime messages are withheld from the public log)."""
    import pyarrow.parquet as pq
    srcs, with_data = [], 0
    for p in paths:
        pf = pq.ParquetFile(p)
        srcs.append(set(json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]"))))
        with_data += sum(1 for i in range(pf.num_row_groups) if pf.metadata.row_group(i).num_rows)
    print(f"Caches: {with_data} of {sum(listed)} listed symbols have data; source files {' / '.join(str(len(s)) for s in srcs)}")
    if any(s != srcs[0] for s in srcs) and os.environ.get("SEASON_ALLOW_SOURCE_MISMATCH") != "1":
        print("::error::the caches hold different source-file sets: a file was skipped or arrived mid-run. Run again "
              "(SEASON_ALLOW_SOURCE_MISMATCH=1 to proceed anyway).")
        raise RuntimeError("caches out of step")
    if with_data < MIN_COVERAGE * sum(listed):
        print(f"::error::only {with_data} of {sum(listed)} listed symbols have data in the caches (SEASON_MIN_COVERAGE)")
        raise RuntimeError("caches incomplete")
    return paths


def load_caps(required):
    """today's market caps (Rs cr) from data/market_caps.json ({"caps": {SYM: {"mcap_cr": x}}}, as cycles.py reads it).
    Missing file: an error on the CI path (the owner's universe is >= Rs 3,000 cr), an untiered run locally."""
    if not os.path.exists(MCAP_FILE):
        if required:
            print("::error::market-cap file missing (data/market_caps.json): the tiers cannot be built")
            raise RuntimeError("market caps missing")
        return None
    d = json.load(open(MCAP_FILE))
    caps = {}
    for s, v in ((d.get("caps") if isinstance(d, dict) and "caps" in d else d) or {}).items():
        x = v.get("mcap_cr") if isinstance(v, dict) else v
        if isinstance(x, (int, float)) and x > 0:
            caps[s] = float(x)
    return caps


def calendar_and_unadj(paths):
    """Market calendar = intraday_study.market_moves' regular sessions; a date is a session if it is regular in any
    cache (each cache alone has enough stocks). unadj_from = the first unadjusted daily file in any cache."""
    import re, pyarrow.parquet as pq
    ok, dl = {}, []
    for p in paths:
        pf = pq.ParquetFile(p)
        cal = {}
        isd.market_moves(pf, cal)
        for d, v in cal.items():
            ok[d] = ok.get(d, False) or v
        srcs = json.loads((pf.schema_arrow.metadata or {}).get(b"sources", b"[]"))
        dl += sorted(s[7:17] for s in srcs if re.fullmatch(r"minute-\d{4}-\d{2}-\d{2}\.parquet", s))
    cal = np.array(sorted(d for d, v in ok.items() if v), dtype="datetime64[D]")
    return cal, (os.environ.get("STUDY_UNADJ_FROM") or (min(dl) if dl else None))


def run_hold_level(g, rows, entry_px, entry_min, tl, H):
    """intraday_study.run_hold with a per-trade target LEVEL tl (no stop) instead of entry_px*(1+T): the owner's
    fill-back exit (limit sell at the signal day's previous close). Same code path otherwise (first_hit, THROUGH,
    15:20 on the H-th session, intraday charges only for a same-day exit). Tested equal to run_hold at tl=px*(1+T)."""
    n = len(rows)
    px = np.full(n, np.nan); kind = np.zeros(n, int); day = np.full(n, -1)
    tl = np.asarray(tl, float)
    for d in range(H + 1):
        open_ = day < 0
        if not open_.any():
            break
        rr = rows + d
        last = d == H
        hi = isd.M1520 + 1 if last else isd.NMIN
        start = entry_min + 1 if d == 0 else np.zeros(n, int)
        p_, k_ = isd.first_hit(g["H"][rr, :hi], g["L"][rr, :hi], g["O"][rr, :hi], start, tl, None)
        hit = open_ & (k_ != 0)
        px = np.where(hit, p_, px); kind = np.where(hit, k_, kind); day = np.where(hit, d, day)
        if last:
            rest = day < 0
            px = np.where(rest, g["C"][rr, isd.M1520], px); day = np.where(rest, d, day)
    return px / entry_px - 1, kind, day == 0, day


def ca_suspects(days, O0, close, consec, ev, fct, unadj_from):
    """L09 diagnostics; nothing is changed (lists in results.json stocks[].ca_suspect, counts in headline data_integrity).
    bonus_like_gaps: an unadjusted opening gap within BONUS_TOL of a 1:4 / 1:5 / 1:10 bonus ratio on the first session of
    a calendar month before the first daily file (each history month is adjusted to its own fetch date, so a bonus whose
    ex-date fell between two months' fetches leaves one such gap, which ca_events cannot tell from a market move), or the
    inverse ratio on the first daily file's session (history adjusted for a bonus that the daily files still show).
    close_disagrees: a corporate-action night whose close-to-close move is outside the price band around its factor
    (e.g. a bad opening print taken as a split, which rescales every earlier price)."""
    out = {"bonus_like_gaps": [], "close_disagrees": []}
    if len(days) < 2:
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.r_[np.nan, O0[1:] / close[:-1]]
        rc = np.r_[np.nan, close[1:] / close[:-1]]
        near = lambda x: np.any([np.abs(x / b - 1) <= isd.BONUS_TOL for b in isd.BONUS_INBAND], 0)
        mon = days.astype("datetime64[M]")
        first = np.r_[False, mon[1:] != mon[:-1]]
        ua = np.datetime64(unadj_from, "D") if unadj_from else None
        ok = consec & ~ev & np.isfinite(r)
        sus = ok & first & ((days < ua) if ua is not None else True) & near(r)
        if ua is not None:
            sus |= ok & (days == ua) & near(1 / r)
        out["bonus_like_gaps"] = [[str(days[j]), round(float(r[j]), 4)] for j in np.where(sus)[0]]
        q = rc / fct
        bad = ev & ~((q >= isd.BAND_LO) & (q <= isd.BAND_HI))
        out["close_disagrees"] = [[str(days[j]), round(float(fct[j]), 4), round(float(rc[j]), 4)] for j in np.where(bad)[0]]
    return out


def load_stock(t, sym, calendar, unadj_from):
    """Adjusted minute grid -> daily bars, liquidity slippage and every sleeve candidate trade (from YEARS[0] on).
    The grid / calendar / corporate-action steps are intraday_study.study()'s lines, unchanged."""
    g = isd.grid(t)
    if g is None:
        return None
    kd = np.isin(g["days"], calendar)
    if not kd.any():
        return None
    g = {k: (v[kd] if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    if len(g["days"]) < 120:
        return None
    days = g["days"]
    ci = np.searchsorted(calendar, days)
    prev_ok = np.r_[False, np.diff(ci) == 1]
    fct, ev = isd.ca_events(days, g["O"][:, 0], g["C"][:, -1], prev_ok, unadj_from)
    for d_ in isd.KNOWN_CA.get(sym, ()):
        j_ = int(np.searchsorted(days, np.datetime64(d_, "D")))
        if 0 < j_ < len(days) and days[j_] == np.datetime64(d_, "D") and prev_ok[j_] and not ev[j_]:
            ev[j_] = True; fct[j_] = float(g["O"][j_, 0] / g["C"][j_ - 1, -1])
    sus = ca_suspects(days, g["O"][:, 0], g["C"][:, -1], prev_ok, ev, fct, unadj_from)   # L09: before scaling
    if ev.any():
        mult = np.r_[np.cumprod(fct[::-1])[::-1][1:], 1.0]
        for k_ in ("O", "H", "L", "C"):
            g[k_] = g[k_] * mult[:, None]
    gap_ev = ev & ~prev_ok      # L10: a 'corporate action' across a data hole (snapped factor) may be a real -25/-33/-50% move
    prev_ok &= ~ev
    O, H, L, C = g["O"], g["H"], g["L"], g["C"]
    close = C[:, -1]
    prevC = np.where(prev_ok, np.r_[np.nan, close[:-1]], np.nan)
    nxt_ok = np.r_[prev_ok[1:], False]
    slip = isd.liq_slip(g["turnover"])
    years = days.astype("datetime64[Y]").astype(int) + 1970
    st = {"sym": sym, "days": days, "ci": ci, "dO": O[:, 0].copy(), "dH": H.max(1), "dL": L.min(1), "dC": close.copy(),
          "slip": slip, "ca_events": int(ev.sum()), "ca_suspect": sus, "cand": {}, "sig": {},
          "ca_rows": np.where(ev)[0], "ca_gap_rows": np.where(gap_ev)[0], "ca_across_gap": int(gap_ev.sum())}
    # ---- sleeve candidates: intraday_study D-fall<X> fills (lines 902-910 / 927-944 of study()) ----
    for X in sorted(set(SLEEVE_X) | set(FB_X)):
        lvl = prevC * (1 - X)
        hit = L[:, :isd.M1525 + 1] <= lvl[:, None] * (1 - isd.THROUGH)
        any_ = hit.any(1) & ~np.isnan(prevC)
        kk = hit.argmax(1)
        fill = np.where(kk == 0, np.minimum(lvl, O[:, 0]), lvl)
        sig = any_ & ~np.isnan(prevC) & (years >= YEARS[0])
        for Hh in sorted(set(SLEEVE_H) | set(FB_H)):
            specs = ([(sleeve_name(X, T, Hh), T) for T in SLEEVE_T] if X in SLEEVE_X and Hh in SLEEVE_H else []) \
                + ([(fb_name(X, Hh), None)] if X in FB_X and Hh in FB_H else [])
            if not specs:
                continue
            okH = np.ones(len(days), bool)
            for k_ in range(Hh):
                okH &= np.r_[nxt_ok[k_:], np.zeros(k_, bool)]
            rows = np.where(any_ & okH & ~np.isnan(fill) & ~np.isnan(prevC) & (years >= YEARS[0]))[0]
            for v, T in specs:
                # signals dropped by the inherited next-H-session check (L01): counted, reported
                st["sig"][v] = [int(sig.sum()), int((sig & ~okH).sum())]
                if not len(rows):
                    st["cand"][v] = None
                    continue
                if T is None:              # fill-back: limit sell at the signal day's previous close
                    ret, kind, same, dheld = run_hold_level(g, rows, fill[rows], kk[rows], prevC[rows], Hh)
                else:
                    ret, kind, same, dheld = isd.run_hold(g, rows, fill[rows], kk[rows], T, None, Hh)
                cost = np.where(same, isd.COST["intraday"], isd.COST["btst"])
                ok = np.isfinite(ret)
                r_ = rows[ok]
                st["cand"][v] = {"row": r_, "dh": dheld[ok].astype(np.int64), "epx": fill[r_], "gross": ret[ok],
                                 "net": ret[ok] - cost[ok] - 2 * isd.SLIP, "net_liq": ret[ok] - cost[ok] - 2 * slip[r_],
                                 "kind": kind[ok].astype(np.int8), "same": same[ok]}
    return st


def months_of(st):
    """cycles.build_months on the adjusted daily bars."""
    ds = st["days"].astype(str)
    bars = [{"date": d, "o": float(o), "h": float(h), "l": float(l), "c": float(c)}
            for d, o, h, l, c in zip(ds, st["dO"], st["dH"], st["dL"], st["dC"])]
    return cy.build_months(bars)


# ── cycle fit (walk-forward, monthly decision) ────────────────────────────────
def decision_month(M):
    """'YYYY-MM' of a decision; an int year Y means January Y (the fit dated 1 Jan Y: data to Dec Y-1)."""
    return f"{int(M):04d}-01" if isinstance(M, (int, np.integer)) else str(M)[:7]


def fit_cycle(months_all, nbars_before, M, bench):
    """cycles.analyse_symbol's window choice as decided at the start of month M, on monthly data to the end of M-1
    only (every month to M-1 is complete). nbars_before = the stock's daily bars before M. Returns None if cycles.py
    would not fit the stock then (too little history / no window with MIN_YEARS years)."""
    if nbars_before < MIN_BARS:
        return None
    M = decision_month(M)
    lim = cy.next_month(M, -1)
    months = {ym: m for ym, m in months_all.items() if ym <= lim}
    complete = set(months)
    best, table = cy.analyse_windows(months, complete, bench)
    if not best:
        return None
    years = sorted({int(ym[:4]) for ym in complete})
    full_years = [y for y in years if all(f"{y:04d}-{m:02d}" in complete for m in range(1, 13))]
    _, timing = cy.peak_trough_timing(months, full_years)    # int years: both the deployed and the season-unit cycles.py
    out = None
    for rule in WINDOW_RULES:                                # A first (the headline); B, C share the table and timing
        best = pick_window(table, timing, rule)
        f = {"grade": cy.grade(best), "entry": best["entry"], "exit": best["exit"], "hold": best["hold"],
             "n": best["n"], "hit": best["hit"], "median": best["median"], "edge": best["edge"], "score": best["score"],
             "off_median": best["off_median"], "fit_to": lim, "decided": M}
        if out is None:
            out = f
            if len(WINDOW_RULES) > 1:
                out["alt_rules"] = {}
        else:
            out["alt_rules"][rule] = f
    return out


def pick_window(table, timing, rule):
    """cycles.select_best with an explicit window rule (A = the live Cycles tab's rule, whatever CYCLES_WINDOW_RULE says
    in this process). A cycles.py without window rules (before a807623f) has only A."""
    if HAS_RULES:
        return cy.select_best(table, timing, rule)[0]
    assert rule == "A"
    return cy.select_best(table, timing)[0]


def variant_fit(v, f):
    """the fit a walk-forward variant acts on: the A fit, or (window-rule variants) the B / C pick from the same monthly
    decision, carrying that decision's labels (decided / fit_to)."""
    if f is None or v in FIT_VARIANTS:
        return f
    a = (f.get("alt_rules") or {}).get(WINDOW_VARIANTS[v][1])
    return None if a is None else dict(a, decided=f.get("decided"), fit_to=f.get("fit_to"))


def lookahead_fit(sym):
    try:
        d = json.load(open(os.path.join(CYCLES_DIR, f"{sym}.json")))
        b = d["best"]
        return {"grade": d.get("grade"), "entry": int(b["entry"]), "exit": int(b["exit"]), "hold": int(b["hold"]),
                "n": b.get("n"), "hit": b.get("hit"), "median": b.get("median"), "edge": b.get("edge"),
                "score": b.get("score"), "fit_to": d.get("as_of")}
    except Exception:
        return None


def eligible(fit, which):
    if not fit:
        return False
    return fit["grade"] == "STRONG" if which == "S" else fit["grade"] in ("STRONG", "MODERATE")


# ── per-season evaluation ─────────────────────────────────────────────────────
def month_start(ym):
    return np.datetime64(ym + "-01", "D")


def season_rows(st, Y, E, L, cal_end, cal=None):
    """(i0, i1, iE, status, e_ym, x_ym): stock rows of the first session of the entry month, the last session of the
    exit month and the last session of the entry month; status 'closed' / 'open' (exit month not finished at the data
    end) / 'no_exit_data'; None if the stock has no session in the entry month."""
    days = st["days"]
    e_ym = f"{Y:04d}-{E:02d}"
    x_ym = cy.next_month(e_ym, L)
    a = month_start(e_ym)
    i0 = int(np.searchsorted(days, a))
    if i0 >= len(days) or days[i0] >= month_start(cy.next_month(e_ym, 1)):
        return None
    iE = int(np.searchsorted(days, month_start(cy.next_month(e_ym, 1)))) - 1
    i1 = int(np.searchsorted(days, month_start(cy.next_month(x_ym, 1)))) - 1
    closed = cy.next_month(x_ym, 1) <= str(cal_end)[:7]
    if i1 < i0:
        return None
    status = "open" if not closed else ("closed" if days[i1] >= month_start(x_ym) else "no_exit_data")
    if status == "closed" and cal is not None:     # L09: the stock's data stop well before the exit month's last session
        ce = int(np.searchsorted(cal, month_start(cy.next_month(x_ym, 1)))) - 1
        if ce - int(np.searchsorted(cal, days[i1])) > EXIT_STALE_MAX:
            status = "no_exit_data"                # the planned sale is not observable (suspension / data hole)
    return i0, i1, iE, status, e_ym, x_ym


def core_leg(st, ib, ix, px_buy, px_sell):
    """Net return (fraction) of a delivery buy at px_buy (row ib) and sale at px_sell (row ix): flat 0.05% slippage
    a side, and liquidity-scaled (per side, on that day's trailing turnover)."""
    g = px_sell / px_buy - 1
    ch = delivery_charges(CAP, CAP * (1 + g)) / CAP
    net = g - ch - isd.SLIP * (2 + g)
    net_liq = g - ch - st["slip"][ib] - st["slip"][ix] * (1 + g)
    return g, net, net_liq


def sequential(cand, a, b):
    """Indices of the candidate trades taken one at a time with entry rows in [a, b]: a new signal only from the
    session after the previous exit (the sleeve has one Rs 1 lakh position at a time)."""
    if cand is None:
        return np.zeros(0, int)
    rows, dh = cand["row"], cand["dh"]
    j = int(np.searchsorted(rows, a))
    out, nxt = [], a
    while j < len(rows) and rows[j] <= b:
        if rows[j] >= nxt:
            out.append(j)
            nxt = rows[j] + dh[j] + 1
        j += 1
    return np.array(out, int)


def sleeve_summary(cand, idx):
    if not len(idx):
        return [0, 0.0, 0.0, 0, 0, None, 0, 0.0]
    n = cand["net"][idx]
    return [int(len(idx)), round(float(n.sum() * CAP), 2), round(float(cand["net_liq"][idx].sum() * CAP), 2),
            int((n > 0).sum()), int((cand["kind"][idx] == 1).sum()), round(float(n.min() * 100), 3),
            int((cand["dh"][idx] + 1).sum()), round(float(n[cand["same"][idx]].sum() * CAP), 2)]


def combo_summary(sums):
    """the headline sleeve: the mean of the primary rules' season summaries (= 4 sub-sleeves of Rs 25,000 each)."""
    k = len(sums)
    w = [s[5] for s in sums if s[5] is not None]
    return [round(sum(s[0] for s in sums) / k, 3), round(sum(s[1] for s in sums) / k, 2), round(sum(s[2] for s in sums) / k, 2),
            round(sum(s[3] for s in sums) / k, 3), round(sum(s[4] for s in sums) / k, 3), min(w) if w else None,
            round(sum(s[6] for s in sums) / k, 3), round(sum(s[7] for s in sums) / k, 2)]


def main_sleeve_summary(st, a, b, free=None):
    """free (optional, updated in place): rule -> first row the sleeve is free again. A trade entered near the end of
    the same stock's previous season may still be open when a back-to-back season starts (L11): one position at a time."""
    out = []
    for s in PRIMARY:
        cand = st["cand"].get(s)
        idx = sequential(cand, a if free is None else max(a, free.get(s, a)), b)
        if free is not None and len(idx):
            free[s] = int(cand["row"][idx[-1]] + cand["dh"][idx[-1]] + 1)
        out.append(sleeve_summary(cand, idx))
    return combo_summary(out)


SLEEVE_COLS = ["trades", "pnl_rs", "pnl_rs_liq", "wins", "targets", "worst_trade_pct", "sessions_busy",
               "pnl_rs_same_day_speculative"]


# ── statistics ────────────────────────────────────────────────────────────────
def dist(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "median": round(float(np.median(x)), 3),
            "p10": round(float(np.percentile(x, 10)), 3), "p90": round(float(np.percentile(x, 90)), 3),
            "worst": round(float(x.min()), 3), "best": round(float(x.max()), 3),
            "share_gt_100": round(float((x > 100).mean()), 4), "share_pos": round(float((x > 0).mean()), 4)}


def boot_ci(x, clusters=None, stat="mean", reps=BOOT_REPS, seed=BOOT_SEED):
    """95% bootstrap CI (seeded) of the mean (or share > 100) of x; resampling whole clusters if given. Vectorised
    (L07b): cluster resamples use per-cluster sums, plain resamples run in memory-capped chunks."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return None
    rng = np.random.default_rng(seed)
    v = x if stat == "mean" else (x > 100).astype(float)
    if clusters is None:
        step = max(1, 4_000_000 // len(x))
        vals = np.concatenate([v[rng.integers(0, len(x), (min(step, reps - k), len(x)))].mean(1) for k in range(0, reps, step)])
    else:
        u, inv = np.unique(np.asarray(clusters), return_inverse=True)
        if len(u) < 3:
            return None
        s_, n_ = np.bincount(inv, weights=v, minlength=len(u)), np.bincount(inv, minlength=len(u)).astype(float)
        pick = rng.integers(0, len(u), (reps, len(u)))
        vals = s_[pick].sum(1) / n_[pick].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def share_ci(x, clusters=None, z=1.959964, years=None):
    """95% CI of the share of x > 100 ('k of n seasons beat 100%'), as a fraction: the Wilson score interval (never
    [0, 0] at k = 0, unlike a percentile bootstrap), on an effective n = n / design effect when clusters (stocks) and/or
    years (season start years) are given: one stock's seasons are correlated, and so are one start year's seasons (one
    market path). Two-way design effect = (V_stock + max(0, V_year - V_iid)) / V_iid (Cameron-Gelbach-Miller, never
    below the stock-only one), floored at 1.
    For k = 1-3 (and n-k = 1-3) the bound next to 0 (1) is the Brown-Cai-DasGupta Poisson bound on the effective n
    (Wilson's is too tight there). L13: the percentile bootstrap covered 10-53% at n 6 and 36-78% at n 30 for true shares
    of 2-5%; Wilson + stock design effect covered 0.88-0.98 (ICC 0-0.6, n >= 30, no year effect). L21: with a shared
    start-year shock (sd 0.15-0.25 in log season return) the stock-only interval's lower bound was above the long-run
    share in 8-20% of samples (n 90-240; 2.5% nominal) and at k = 1 with p 0.05-0.5% in 9-12%; two-way + BCD: <= 5.7%."""
    x = np.asarray(x, float)
    keep = np.isfinite(x)
    h = x[keep] > 100
    n = len(h)
    if n == 0:
        return None
    k, ne = int(h.sum()), float(n)
    p = k / n
    if 0 < k < n and (clusters is not None or years is not None):
        v0 = p * (1 - p) / n
        def _vc(cl):
            if cl is None:
                return v0
            u, inv = np.unique(np.asarray(cl)[keep], return_inverse=True)
            if len(u) < 2:
                return v0
            yi, ni = np.bincount(inv, weights=h.astype(float)), np.bincount(inv).astype(float)
            return len(u) / (len(u) - 1) * float(((yi - p * ni) ** 2).sum()) / n ** 2
        ne = n / max(1.0, (_vc(clusters) + max(0.0, _vc(years) - v0)) / v0)
    d = 1 + z * z / ne
    c, hw = (p + z * z / (2 * ne)) / d, z * np.sqrt(p * (1 - p) / ne + z * z / (4 * ne * ne)) / d
    lo, hi = max(0.0, c - hw), min(1.0, c + hw)
    bcd = (0.0253, 0.2422, 0.6186)       # chi2(2k, 0.025) / 2, k = 1..3 (Brown, Cai and DasGupta 2001)
    if 1 <= k <= 3:
        lo = min(lo, bcd[k - 1] / ne)
    if 1 <= n - k <= 3:
        hi = max(hi, 1 - bcd[n - k - 1] / ne)
    return [round(float(lo), 4), round(float(hi), 4)]


def pct_ci(ci):
    """a share CI (fractions) as text in %, next to a share printed in %."""
    return "n/a" if not ci else f"[{ci[0]:.1%}, {ci[1]:.1%}]"


def trade_stats(net, clusters):
    """Per-trade net mean % with a CI resampling entry months (crash days cluster)."""
    net = np.asarray(net, float) * 100
    if not len(net):
        return {"n": 0}
    return {"n": int(len(net)), "mean": round(float(net.mean()), 4), "win": round(float((net > 0).mean()), 4),
            "worst": round(float(net.min()), 3), "ci95_month_cluster": boot_ci(net, clusters)}


# ── portfolio (secondary view: all seasons of the headline set at once) ──────
class Book:
    """Daily P&L (Rs) on the market calendar; paths are marked to market daily, final values stay realised.
    act = seasons whose core is held (capital, Rs 1 lakh each: owner); pos = act + sleeve trades still open after the core
    was sold (working cash, not capital) (L15)."""
    def __init__(self, n):
        self.n = n
        self.open = np.zeros(n); self.real = np.zeros(n + 2); self.act = np.zeros(n + 2); self.pos = np.zeros(n + 2)
        self.final = 0.0

    def add(self, start, path, core_len=None):
        k = len(path)
        kc = k if core_len is None else min(k, int(core_len))
        self.open[start:start + k] += path
        self.real[start + k] += path[-1]
        self.act[start] += 1; self.act[start + kc] -= 1          # capital: first session .. the exit-month sale
        self.pos[start] += 1; self.pos[start + k] -= 1           # incl. a sleeve trade that runs past the season
        self.final += float(path[-1])

    def stats(self, cal, per=CAP):
        pnl = self.open + np.cumsum(self.real)[:self.n]
        act = np.cumsum(self.act)[:self.n]
        pos = np.cumsum(self.pos)[:self.n]
        if not pos.any():
            return None
        a0 = int(np.argmax(pos > 0))                              # first season start: annualise from here, not Jan Y0
        need = float(act.max() * per)
        yrs = max((cal[-1] - cal[a0]).astype(int), 1) / 365.25
        nav = need + pnl
        dd = nav - np.maximum.accumulate(nav)
        avg_dep = float(act[a0:].mean() * per)
        ys = cal.astype("datetime64[Y]").astype(int) + 1970
        by = {}
        prev = 0.0
        for y in np.unique(ys):
            last = pnl[ys == y][-1]
            by[int(y)] = round(float(last - prev), 0); prev = last
        return {"from": str(cal[a0]), "to": str(cal[-1]), "years": round(float(yrs), 2),
                "calendar_from": str(cal[0]), "years_from_calendar_start": round(float((cal[-1] - cal[0]).astype(int) / 365.25), 2),
                "max_concurrent_seasons": int(act.max()), "capital_needed_rs": round(need),
                "max_positions_incl_sleeve_tails": int(pos.max()),
                "avg_deployed_rs": round(avg_dep), "avg_concurrent_seasons": round(float(act[a0:].mean()), 2),
                "total_pnl_rs": round(float(pnl[-1])), "check_sum_of_seasons_rs": round(self.final),
                "ann_return_on_avg_deployed_pct": round(float(pnl[-1] / yrs / avg_dep * 100), 2) if avg_dep else None,
                "ann_return_on_capital_needed_pct": round(float(pnl[-1] / yrs / need * 100), 2),
                "total_return_on_capital_needed_pct": round(float(pnl[-1] / need * 100), 2),
                "cagr_on_capital_needed_pct": round(float(((nav[-1] / need) ** (1 / yrs) - 1) * 100), 2) if nav[-1] > 0 else -100.0,
                "fd_ann_pct": round(FD_RATE * 100, 2),
                "max_drawdown_rs": round(float(-dd.min())), "max_drawdown_pct_of_capital": round(float(-dd.min() / need * 100), 2),
                "worst_day_rs": round(float(np.diff(np.r_[0, pnl]).min())),
                "pnl_by_calendar_year_rs": by}


# ── main study ────────────────────────────────────────────────────────────────
def load_all(paths, calendar, unadj_from):
    import pyarrow.parquet as pq, pyarrow.compute as pc
    stocks, failed, seen = {}, 0, {}
    LOAD_INFO.update(dup_across_caches=0, dup_differs=0)
    total = sum(pq.ParquetFile(p).num_row_groups for p in paths)
    DATA_FLAGS["too_short"] = 0
    for pi, p in enumerate(paths):
        uni = UNIVERSES[pi] if len(paths) == len(UNIVERSES) else f"cache{pi + 1}"   # caches() keeps UNIVERSES order
        pf = pq.ParquetFile(p)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            if not t.num_rows:
                continue
            sym = t.column("symbol")[0].as_py()
            fp = (t.num_rows, round(float(pc.sum(t.column("close")).as_py() or 0.0), 4))   # L09: duplicate fingerprint
            if sym in seen:
                if seen[sym][0] == pi:     # extract() writes one row group per symbol; a second one would be dropped
                    print("::error::a cache holds one symbol in more than one row group (not extract()'s format)")
                    raise RuntimeError("symbol split over row groups")
                LOAD_INFO["dup_across_caches"] += 1
                LOAD_INFO["dup_differs"] += int(seen[sym][1] != fp)
            else:
                seen[sym] = (pi, fp)
            if sym in stocks:              # first cache wins (the intraday-study lists are disjoint: expect 0)
                continue
            try:
                st = load_stock(t, sym, calendar, unadj_from)
            except Exception as e:
                failed += 1
                import traceback
                print(f"::warning::a stock could not be processed ({type(e).__name__} at line "
                      f"{traceback.extract_tb(e.__traceback__)[-1].lineno}); left out ({failed} so far)")
                if failed > max(2, 0.10 * total):   # cumulative failures vs all caches' stocks
                    raise RuntimeError("too many stocks failed") from e
                continue
            del t
            DATA_FLAGS["too_short"] += st is None
            if st is not None:
                st["months"] = months_of(st)
                st["universe"] = uni
                st["neutral"] = sym in NEUTRAL
                stocks[sym] = st
            if (i + 1) % 25 == 0:
                print(f"  {len(stocks)} stocks loaded", flush=True)
    return stocks, failed


def data_integrity(stocks):
    """L09 counts for headline.json (no symbols; per-stock lists in results.json stocks[].ca_suspect)."""
    hole_s, hole_m, hole_stk = 0, 0, 0
    for st in stocks.values():
        ci = st["ci"]                               # full-calendar index of each stock session
        hole_s += int(ci[-1] - ci[0] + 1 - len(ci))
        mm = st["days"].astype("datetime64[M]").astype(int)
        miss = int(mm[-1] - mm[0] + 1 - len(np.unique(mm)))
        hole_m += miss; hole_stk += miss > 0
    sus = [st.get("ca_suspect") or {} for st in stocks.values()]
    return {"duplicates_across_caches": LOAD_INFO["dup_across_caches"],
            "duplicates_with_different_data": LOAD_INFO["dup_differs"],
            "missing_sessions_inside_stock_spans": hole_s, "missing_whole_months_inside_stock_spans": hole_m,
            "stocks_with_a_missing_whole_month": hole_stk,
            "ca_nights": sum(st["ca_events"] for st in stocks.values()),
            "bonus_like_gaps_not_adjusted": sum(len(x.get("bonus_like_gaps", ())) for x in sus),
            "stocks_with_bonus_like_gaps": sum(1 for x in sus if x.get("bonus_like_gaps")),
            "ca_nights_close_disagrees": sum(len(x.get("close_disagrees", ())) for x in sus),
            "note": "bonus_like_gaps: -9/-17/-20% opening gaps on a month's first session in the history files (or the "
                    "inverse on the first daily file's session) left unadjusted; check each against NSE corporate actions "
                    "and add true ones to KNOWN_CA. close_disagrees: corporate-action nights whose close did not move with "
                    "the open (a bad print?). Whole months missing inside a stock's span are usually history fetch failures."}


def calendar_close(st, cal):
    """The stock's 15:29 close on every calendar session (carried over days without data; NaN before listing)."""
    j = np.searchsorted(st["days"], cal, side="right") - 1
    out = np.where(j >= 0, st["dC"][np.maximum(j, 0)], np.nan)
    return out


def decision_months(cal_end):
    out, M = [], f"{YEARS[0]:04d}-01"
    while M <= str(cal_end)[:7]:
        out.append(M); M = cy.next_month(M, 1)
    return out


def build_seasons(stocks, cal_end, bench, cal=None):
    """fit variant -> list of (sym, Y, fit, rows tuple); plus the monthly walk-forward fits and skip counts.
    WF: at each month M (Jan YEARS[0] .. the data end) the fit uses months to M-1; a season starts in M only if that
    fit is eligible and its entry month is M; the exit (entry + hold) is frozen at entry. LA: today's json window,
    one season a year. WINDOW_VARIANTS ("WF-S rule B" ...) act on the B / C pick of the same monthly decisions."""
    fits = {}
    allv = list(FIT_VARIANTS) + list(WINDOW_VARIANTS)
    seasons = {v: [] for v in allv}
    skipped = {v: {"overlap": 0, "no_session_in_entry_month": 0, "entry_after_data_end": 0, "entry_signals": 0}
               for v in allv}
    dms = decision_months(cal_end)
    for sym, st in stocks.items():
        la = lookahead_fit(sym)
        fs = fits[sym] = {}
        for M in dms:
            nb = int(np.searchsorted(st["days"], month_start(M)))     # daily bars strictly before M
            fs[M] = fit_cycle(st["months"], nb, M, bench)
        for v in allv:
            which = "S" if v.split()[0].endswith("-S") else "SM"
            if v.startswith("LA"):
                cands = [(Y, la) for Y in YEARS] if eligible(la, which) else []
            else:
                vf = [(M, variant_fit(v, fs[M])) for M in dms]
                cands = [(int(M[:4]), f) for M, f in vf if eligible(f, which) and f["entry"] == int(M[5:])]
            skipped[v]["entry_signals"] += len(cands)
            last_i1 = -1
            for Y, f in cands:
                r = season_rows(st, Y, f["entry"], f["hold"], cal_end, cal)
                if r is None:
                    late = month_start(f"{Y:04d}-{f['entry']:02d}") > cal_end
                    skipped[v]["entry_after_data_end" if late else "no_session_in_entry_month"] += 1
                    continue
                if r[0] <= last_i1:              # previous season of this stock still running
                    skipped[v]["overlap"] += 1
                    continue
                if not v.startswith("LA"):       # decided at the start of the entry month on data to the month before
                    assert f["decided"] == r[4] and f["fit_to"] == cy.next_month(r[4], -1)
                    assert st["days"][r[0]] >= month_start(f["decided"]) > np.datetime64(f["fit_to"] + "-28", "D")
                seasons[v].append((sym, Y, f, r))
                last_i1 = r[1]
    return seasons, fits, skipped


def cap_fields(sym, st, i0):
    """today's cap, the price ratio close-before-the-season / last close, and the point-in-time cap at season start."""
    ratio = round(float(st["dC"][i0 - 1] / st["dC"][-1]), 6) if i0 > 0 else None
    today = None if MCAP is None else MCAP.get(sym)
    pit = round(today * ratio, 1) if (today is not None and ratio is not None) else None
    return today, ratio, pit


def in_headline_set(rec):
    """the headline set: market cap >= Rs 3,000 cr at season start (point in time); untiered if no cap file."""
    return True if MCAP is None else (rec.get("cap_pit_cr") is not None and rec["cap_pit_cr"] >= TIERS[0])


def evaluate(stocks, seasons, cal):
    """Per stock-season numbers, in/out-of-season sleeve trades and portfolio books (headline set only)."""
    ncal = len(cal)
    cal_ix = {s: np.searchsorted(cal, st["days"]) for s, st in stocks.items()}
    ccache = {}
    def ccl(sym):
        if sym not in ccache:
            ccache[sym] = calendar_close(stocks[sym], cal)
        return ccache[sym]
    out = {}
    for v, lst in seasons.items():
        if v not in FIT_VARIANTS:            # window-rule variants: window_rule_records (core + headline sleeve only)
            continue
        recs = []
        tr_in = {s: ([], []) for s in ALL_SLEEVES}
        books = {"core_only": Book(ncal), "bh12": Book(ncal), CB_CORE: Book(ncal), CB_MAIN: Book(ncal)}
        if NEUTRAL:
            books.update({NEU_CORE: Book(ncal), NEU_MAIN: Book(ncal)})
        for s in ALL_SLEEVES:
            books[s] = Book(ncal)
        in_ranges, main_syms, sl_free = {}, set(), {}   # sl_free: (sym, rule) -> first row the sleeve is free (L11)
        for sym, Y, f, (i0, i1, iE, status, e_ym, x_ym) in lst:
            st = stocks[sym]
            days, dO, dC = st["days"], st["dO"], st["dC"]
            in_ranges.setdefault(sym, []).append((i0, i1))
            cap_today, ratio, pit = cap_fields(sym, st, i0)
            rec = {"sym": sym, "universe": st.get("universe"), "neutral": bool(st.get("neutral")), "year": Y,
                   "status": status, "entry_month": e_ym, "exit_month": x_ym, "season": season_label(e_ym, x_ym),
                   "cap_today_cr": cap_today, "px_fit_over_last": ratio, "cap_pit_cr": pit,   # PIT cap = cap_today x ratio
                   "fit": {k: f.get(k) for k in ("grade", "entry", "exit", "hold", "n", "hit", "median", "edge", "score", "fit_to")},
                   "from": str(days[i0]), "to": str(days[i1]), "sessions": int(i1 - i0 + 1), "core": {}}
            # L10 data flags: market sessions of the entry month before the buy / of the exit month after the sale (the
            # stock did not trade), and corporate-action nights inside the season (all, and those across a data hole)
            xe = month_start(cy.next_month(x_ym, 1))
            rec["entry_sessions_late"] = int(((cal >= month_start(e_ym)) & (cal < days[i0])).sum())
            rec["exit_sessions_short"] = int(((cal >= month_start(x_ym)) & (cal > days[i1]) & (cal < xe)).sum())
            car, cag = np.asarray(st.get("ca_rows", ())), np.asarray(st.get("ca_gap_rows", ()))
            rec["ca_nights_in_season"] = int(((car > i0) & (car <= i1)).sum())
            rec["ca_across_gap_in_season"] = int(((cag > i0) & (cag <= i1)).sum())
            rec["in_headline_set"] = in_headline_set(rec)
            for ck, (ib, pb) in {"open1": (i0, dO[i0]), "close1": (i0, dC[i0]), "cyc": (iE, dC[iE]),
                                 "mavg": (i0, float(dC[i0:iE + 1].mean()))}.items():
                if ib > i1 or (ck == "cyc" and ib == i1):
                    rec["core"][ck] = None
                    continue
                g, n, nl = core_leg(st, ib, i1, pb, dC[i1])
                rec["core"][ck] = [round(g * 100, 3), round(n * 100, 3), round(nl * 100, 3)]
            # buy-and-hold of the same stock: 12 months from the same entry, and the calendar year Y (full years only)
            j12 = int(np.searchsorted(days, month_start(cy.next_month(e_ym, 12)))) - 1
            g, n, _ = core_leg(st, i0, j12, dO[i0], dC[j12])
            rec["bh12"] = [round(n * 100, 3), str(days[j12]), bool(cy.next_month(e_ym, 12) <= str(cal[-1])[:7])]
            a = int(np.searchsorted(days, np.datetime64(f"{Y}-01-01", "D")))
            b = int(np.searchsorted(days, np.datetime64(f"{Y + 1}-01-01", "D"))) - 1
            rec["bh_cal"] = (round(core_leg(st, a, b, dO[a], dC[b])[1] * 100, 3)        # full calendar years only (L02)
                             if b > a and f"{Y + 1:04d}-01" <= str(cal[-1])[:7] else None)
            dd = int((days[i1] - days[i0]).astype(int)) + 1
            rec["fd_pct"] = round(((1 + FD_RATE) ** (dd / 365.25) - 1) * 100, 3)
            # sleeve: one trade at a time, entries in season
            rec["sleeve"] = {}
            hs = rec["in_headline_set"]
            ci = cal_ix[sym]
            c0, c1 = int(ci[i0]), int(ci[i1])
            cc = ccl(sym)
            core_net_rs = (rec["core"]["open1"][1] / 100 * CAP) if rec["core"]["open1"] else 0.0
            buy_cost = delivery_charges(CAP, 0) - 15.34 + CAP * isd.SLIP     # buy-side charges + slippage, booked at entry
            core_path = CAP * (cc[c0:c1 + 1] / dO[i0] - 1) - buy_cost
            core_path[-1] = core_net_rs
            j12c = int(ci[j12])
            bh_path = CAP * (cc[c0:j12c + 1] / dO[i0] - 1) - buy_cost
            bh_path[-1] = rec["bh12"][0] / 100 * CAP
            in_cb = hs and st.get("universe") != "cycle"            # control + broad
            in_neu = hs and bool(NEUTRAL) and bool(st.get("neutral"))  # the lead list (owner, 30 Nov)
            if hs:
                main_syms.add(sym)
                books["core_only"].add(c0, core_path)
                if in_cb:
                    books[CB_CORE].add(c0, core_path)
                if in_neu:
                    books[NEU_CORE].add(c0, core_path)
                books["bh12"].add(c0, bh_path)
            mon = (days.astype("datetime64[M]").astype(int))
            prim_paths = []
            for s in SLEEVES:
                cand = st["cand"].get(s)
                # one Rs 1 lakh position at a time, also across back-to-back seasons of this stock (L11)
                idx = sequential(cand, max(i0, sl_free.get((sym, s), i0)), i1)
                if len(idx):
                    sl_free[(sym, s)] = int(cand["row"][idx[-1]] + cand["dh"][idx[-1]] + 1)
                rec["sleeve"][s] = sleeve_summary(cand, idx)
                if len(idx) and hs:
                    tr_in[s][0].append(cand["net"][idx]); tr_in[s][1].append(mon[cand["row"][idx]])
                    if s in PRIMARY:
                        tr_in[MAIN_SLEEVE][0].append(cand["net"][idx]); tr_in[MAIN_SLEEVE][1].append(mon[cand["row"][idx]])
                if not hs:
                    continue
                end = c1
                if len(idx):
                    end = max(end, int(ci[cand["row"][idx[-1]] + cand["dh"][idx[-1]]]))
                path = np.zeros(end - c0 + 1)
                path[:c1 - c0 + 1] += core_path
                path[c1 - c0 + 1:] += core_net_rs
                for j in idx:
                    e_, x_ = int(ci[cand["row"][j]]), int(ci[cand["row"][j] + cand["dh"][j]])
                    if x_ > e_:
                        path[e_ - c0:x_ - c0] += CAP * (cc[e_:x_] / cand["epx"][j] - 1)
                    path[x_ - c0:] += cand["net"][j] * CAP
                if s in PRIMARY:
                    prim_paths.append(path)
                if hs:
                    books[s].add(c0, path, c1 - c0 + 1)   # a trade past the season uses working cash, not capital
            rec["sleeve"][MAIN_SLEEVE] = combo_summary([rec["sleeve"][s] for s in PRIMARY])
            if rec["core"]["open1"]:     # the owner's reading: "core % + sleeve points" on the original Rs 1 lakh
                cp_, sp_ = rec["core"]["open1"][1], round(rec["sleeve"][MAIN_SLEEVE][1] / CAP * 100, 3)
                rec["on_original_1L"] = {"core_pct": cp_, "sleeve_pts": sp_, "total_pct": round(cp_ + sp_, 3),
                                         "fit_median_pct": rec["fit"].get("median")}
            if hs:
                k = max(len(p) for p in prim_paths)
                acc = np.zeros(k)
                for p in prim_paths:
                    acc[:len(p)] += p; acc[len(p):] += p[-1]
                books[MAIN_SLEEVE].add(c0, acc / len(PRIMARY), c1 - c0 + 1)
                if in_cb:
                    books[CB_MAIN].add(c0, acc / len(PRIMARY), c1 - c0 + 1)
                if in_neu:
                    books[NEU_MAIN].add(c0, acc / len(PRIMARY), c1 - c0 + 1)
            # "buy ... and then keep buying and selling": headline sleeve entered after the cyc buy, inside the season
            rec["sleeve_main_after_cyc"] = main_sleeve_summary(st, iE + 1, i1)
            # chance baseline (L14): the same stock and hold entered 1-11 months earlier or later (other calendar start
            # months; closed windows from Jan YEARS[0] only), core open1 + headline sleeve. A benchmark, not a strategy.
            pv = []
            hold_ = (int(x_ym[:4]) * 12 + int(x_ym[5:])) - (int(e_ym[:4]) * 12 + int(e_ym[5:]))   # = the fit's hold
            for k_ in range(-11, 12):
                e2 = cy.next_month(e_ym, k_)
                if not k_ or e2 < f"{YEARS[0]:04d}-01":
                    continue
                r2 = season_rows(st, int(e2[:4]), int(e2[5:]), hold_, cal[-1], cal)
                if r2 is None or r2[3] != "closed":
                    continue
                c2 = core_leg(st, r2[0], r2[1], dO[r2[0]], dC[r2[1]])[1] * 100
                pv.append((c2, c2 + main_sleeve_summary(st, r2[0], r2[1])[1] / CAP * 100, k_))
            rec["placebo_other_starts"] = ([len(pv), round(float(np.mean([p[0] for p in pv])), 3),
                                            round(float(np.mean([p[1] for p in pv])), 3),
                                            round(float(np.mean([p[1] > 100 for p in pv])), 4),
                                            # [4], [5]: later starts only (k > 0), mean core (L21 diagnostic)
                                            sum(1 for p in pv if p[2] > 0),
                                            (round(float(np.mean([p[0] for p in pv if p[2] > 0])), 3)
                                             if any(p[2] > 0 for p in pv) else None)] if pv else None)
            recs.append(rec)
        # same stock bought and held from its first closed season's entry to its last closed season's exit (headline set)
        span_bh = {}
        for r in recs:
            if r["status"] == "closed" and r["in_headline_set"]:
                a_, b_ = span_bh.get(r["sym"], (r["from"], r["to"]))[:2]
                span_bh[r["sym"]] = (min(a_, r["from"]), max(b_, r["to"]))
        for sym_, (a_, b_) in span_bh.items():
            st = stocks[sym_]
            ia, ib_ = (int(np.searchsorted(st["days"], np.datetime64(d_, "D"))) for d_ in (a_, b_))
            span_bh[sym_] = [a_, b_, round(core_leg(st, ia, ib_, st["dO"][ia], st["dC"][ib_])[1] * 100, 3)]
        # sleeve out of season on the same stocks: sessions from the stock's FIRST season in this variant (not from YEARS[0])
        # that are not inside any of its seasons. L18: before its first eligible fit a stock's true season months are not
        # 'out of season' (a planted in-season-only edge with no fit yet in 2019 gave in minus out = 0)
        tr_out = {s: ([], []) for s in ALL_SLEEVES}
        exposure = {"in_sessions": 0, "out_sessions": 0}
        for r in recs:
            if r["in_headline_set"]:
                exposure["in_sessions"] += r["sessions"]
        for sym in sorted(main_syms):
            rngs = in_ranges[sym]
            st = stocks[sym]
            a0 = max(int(np.searchsorted(st["days"], Y_START)), min(i0 for i0, _ in rngs))
            n = len(st["days"])
            gaps, prev = [], a0
            for i0, i1 in sorted(rngs):
                if i0 > prev:
                    gaps.append((prev, i0 - 1))
                prev = max(prev, i1 + 1)
            if prev <= n - 1:
                gaps.append((prev, n - 1))
            exposure["out_sessions"] += sum(b - a + 1 for a, b in gaps)
            mon = st["days"].astype("datetime64[M]").astype(int)
            for s in SLEEVES:
                cand = st["cand"].get(s)
                for a, b in gaps:
                    idx = sequential(cand, a, b)
                    if len(idx):
                        tr_out[s][0].append(cand["net"][idx]); tr_out[s][1].append(mon[cand["row"][idx]])
                        if s in PRIMARY:
                            tr_out[MAIN_SLEEVE][0].append(cand["net"][idx]); tr_out[MAIN_SLEEVE][1].append(mon[cand["row"][idx]])
        out[v] = {"recs": recs, "tr_in": tr_in, "tr_out": tr_out, "books": books, "exposure": exposure, "span_bh": span_bh}
    return out


def pool_no_filter(stocks):
    """The same sequential sleeve on every given stock, every session from YEARS[0] (no season filter)."""
    out = {}
    sess = 0
    for st in stocks.values():
        sess += int((st["days"] >= Y_START).sum())
    per = {}
    for s in SLEEVES:
        nets, mons = [], []
        for st in stocks.values():
            cand = st["cand"].get(s)
            a0 = int(np.searchsorted(st["days"], Y_START))
            idx = sequential(cand, a0, len(st["days"]) - 1)
            if len(idx):
                nets.append(cand["net"][idx]); mons.append(st["days"].astype("datetime64[M]").astype(int)[cand["row"][idx]])
        per[s] = (np.concatenate(nets) if nets else np.zeros(0), np.concatenate(mons) if mons else np.zeros(0))
    per[MAIN_SLEEVE] = (np.concatenate([per[s][0] for s in PRIMARY]), np.concatenate([per[s][1] for s in PRIMARY]))
    for s in ALL_SLEEVES:
        net, mon = per[s]
        k = len(PRIMARY) if s == MAIN_SLEEVE else 1          # the headline sleeve = the mean of the 4 primary rules
        out[s] = dict(trade_stats(net, mon), rs_per_250_sessions=round(float(net.sum() * CAP / k / max(1, sess) * 250), 1))
    return out, sess


def base_main(r):
    """core net % (open1) + headline sleeve points: the return on the original Rs 1 lakh."""
    return r["core"]["open1"][1] + r["sleeve"][MAIN_SLEEVE][1] / CAP * 100


# Illustrative after-tax reading (L12; resident individual, no surcharge, each season taxed alone, losses not set off or
# carried forward): core + multi-day sleeve exits = short-term capital gain at 20% + 4% cess for sales from 23 Jul 2024
# (15% + cess before; the season's sale date = the core's exit-month sale decides); same-day sleeve exits = speculative
# business income at the 30% slab + 4% cess, whose loss cannot reduce the STCG tax.
STCG_EFF, STCG_EFF_OLD, SPEC_EFF = 0.20 * 1.04, 0.15 * 1.04, 0.30 * 1.04
STCG_NEW_FROM = "2024-07-23"           # Finance (No. 2) Act 2024: s.111A 15% -> 20% for transfers on or after this date
AFTER_TAX_NOTE = ("All return figures are pre-tax. After tax (resident individual): the core (held 4-10 months) and the "
                  "sleeve's session-2/3 exits are short-term capital gains at 20% + 4% cess = 20.8% for sales from 23 Jul 2024 "
                  "(15% + cess = 15.6% before), so 100% pre-tax is 79.2% after tax (84.4% before 23 Jul 2024) and 100% after tax "
                  "needs 126.3% pre-tax; same-day sleeve exits are speculative income at slab rates (31.2% at 30% + cess) and a "
                  "speculative loss cannot reduce the tax on the core's gain. Each claim cell gives an illustrative after-tax "
                  "k of n with its stock-clustered CI (20.8% / 15.6% by the season's sale date, 31.2% on same-day sleeve profit, "
                  "no surcharge, each season taxed alone, no loss set-off).")


def stcg_eff(sale_date):
    """effective STCG rate incl. 4% cess for a sale on sale_date ('YYYY-MM-DD')."""
    return STCG_EFF if str(sale_date)[:10] >= STCG_NEW_FROM else STCG_EFF_OLD


def after_tax_main(r):
    """illustrative after-tax return on the original Rs 1 lakh (open1 core + headline sleeve), % (see AFTER_TAX_NOTE).
    The STCG rate follows the core's sale date (r['to']); the season's multi-day sleeve exits are taxed at the same rate."""
    core = r["core"]["open1"][1] / 100 * CAP
    sl, spec = r["sleeve"][MAIN_SLEEVE][1], r["sleeve"][MAIN_SLEEVE][7]
    tax = stcg_eff(r.get("to", "9999")) * max(core + sl - spec, 0.0) + SPEC_EFF * max(spec, 0.0)
    return (core + sl - tax) / CAP * 100


def claim_cell(rs):
    """'k of n seasons beat 100% on the original Rs 1 lakh' with the split core % + sleeve points."""
    if not rs:
        return {"n": 0}
    b = np.array([base_main(r) for r in rs]); c = np.array([r["core"]["open1"][1] for r in rs])
    s = np.array([r["sleeve"][MAIN_SLEEVE][1] / CAP * 100 for r in rs])
    fm = [r["core"]["open1"][1] - r["fit"]["median"] for r in rs if r["fit"].get("median") is not None]
    at = np.array([after_tax_main(r) for r in rs])
    return {"n": len(rs), "k_gt_100": int((b > 100).sum()), "share_gt_100": round(float((b > 100).mean()), 4),
            "k_gt_100_after_tax_illustrative": int((at > 100).sum()),
            "ci95_share_gt_100_after_tax_illustrative": share_ci(at, [r["sym"] for r in rs], years=[r["year"] for r in rs]),
            "median_after_tax_pct_illustrative": round(float(np.median(at)), 2),
            "p10_after_tax_pct_illustrative": round(float(np.percentile(at, 10)), 2),
            "p90_after_tax_pct_illustrative": round(float(np.percentile(at, 90)), 2),
            "median_fit_median_pct": (round(float(np.median([r["fit"]["median"] for r in rs if r["fit"].get("median") is not None])), 2)
                                      if fm else None),
            "k_gt_126_3_pre_tax": int((b > 100 / (1 - STCG_EFF)).sum()),
            "ci95_share_gt_100": share_ci(b, [r["sym"] for r in rs], years=[r["year"] for r in rs]),
            "stocks": len({r["sym"] for r in rs}),
            "median_base_pct": round(float(np.median(b)), 2), "mean_base_pct": round(float(b.mean()), 2),
            "p10_base_pct": round(float(np.percentile(b, 10)), 2), "p90_base_pct": round(float(np.percentile(b, 90)), 2),
            "median_core_pct": round(float(np.median(c)), 2), "mean_core_pct": round(float(c.mean()), 2),
            "median_sleeve_pts": round(float(np.median(s)), 2), "mean_sleeve_pts": round(float(s.mean()), 2),
            "median_core_minus_fit_median_pts": round(float(np.median(fm)), 2) if fm else None,
            "placebo_share_gt_100": (round(float(np.mean([r["placebo_other_starts"][3] for r in rs if r.get("placebo_other_starts")])), 4)
                                     if any(r.get("placebo_other_starts") for r in rs) else None)}


def timing_check(rs):
    """the same-stock placebo next to 'mean core > 0' and 'beats the FD' (L14: under plain market drift the first two pass
    often, the placebo rarely): closed seasons rs (evaluate records), CIs resample stocks (and start years)."""
    if not rs:
        return {"n": 0}
    sy, yy = [r["sym"] for r in rs], [r["year"] for r in rs]
    core = np.array([r["core"]["open1"][1] for r in rs])
    dfd = core - np.array([r["fd_pct"] for r in rs])
    out = {"n": len(rs), "stocks": len(set(sy)), "mean_core_pct": round(float(core.mean()), 3),
           "share_core_pos": round(float((core > 0).mean()), 4), "ci95_mean_core_stock_cluster": boot_ci(core, sy),
           "mean_core_minus_fd_pts": round(float(dfd.mean()), 3), "ci95_core_minus_fd_stock_cluster": boot_ci(dfd, sy)}
    pl = [(r, r["placebo_other_starts"]) for r in rs if r.get("placebo_other_starts")]
    if pl:
        dc = np.array([r["core"]["open1"][1] - p[1] for r, p in pl])
        db = np.array([base_main(r) - p[2] for r, p in pl])
        ps = [r["sym"] for r, _ in pl]
        out.update(n_with_placebo=len(pl), placebo_core_pct_mean=round(float(np.mean([p[1] for _, p in pl])), 3),
                   mean_core_minus_placebo_pts=round(float(dc.mean()), 3),
                   ci95_core_minus_placebo_stock_cluster=boot_ci(dc, ps),
                   ci95_core_minus_placebo_start_year_cluster=boot_ci(dc, [r["year"] for r, _ in pl]),
                   mean_total_minus_placebo_pts=round(float(db.mean()), 3),
                   ci95_total_minus_placebo_stock_cluster=boot_ci(db, ps),
                   placebo_share_gt_100=round(float(np.mean([p[3] for _, p in pl])), 4),
                   seasons_share_gt_100=round(float(np.mean([base_main(r) > 100 for r, _ in pl])), 4))
        pll = [(r, p) for r, p in pl if len(p) > 5 and p[5] is not None]
        if pll:   # L21: earlier-start windows overlap the run-up the fit graded STRONG (biased high on random walks)
            dl = np.array([r["core"]["open1"][1] - p[5] for r, p in pll])
            out.update(n_with_later_placebo=len(pll), mean_core_minus_later_placebo_pts=round(float(dl.mean()), 3),
                       ci95_core_minus_later_placebo_stock_cluster=boot_ci(dl, [r["sym"] for r, _ in pll]))
    return out


def timing_text(t):
    if not t or not t.get("n"):
        return "no closed seasons"
    s = (f"mean core {t['mean_core_pct']}% (95% CI by stock {t['ci95_mean_core_stock_cluster']}; {t['share_core_pos']:.0%} of "
         f"{t['n']} seasons > 0); core minus 7% FD {t['mean_core_minus_fd_pts']} pts (CI {t['ci95_core_minus_fd_stock_cluster']})")
    if t.get("n_with_placebo"):
        s += (f"; core minus same-stock placebo (other start months) {t['mean_core_minus_placebo_pts']} pts (CI by stock "
              f"{t['ci95_core_minus_placebo_stock_cluster']}, by start year {t['ci95_core_minus_placebo_start_year_cluster']}); "
              f"core + sleeve minus placebo {t['mean_total_minus_placebo_pts']} pts (CI {t['ci95_total_minus_placebo_stock_cluster']}); "
              f"> 100%: {t['seasons_share_gt_100']:.1%} of these seasons vs {t['placebo_share_gt_100']:.1%} of their placebo "
              f"windows (chance)")
    if t.get("n_with_later_placebo"):
        s += (f"; diagnostic, later start months only (earlier ones overlap the run-up the fit graded): core minus placebo "
              f"{t['mean_core_minus_later_placebo_pts']} pts (CI by stock {t['ci95_core_minus_later_placebo_stock_cluster']})")
    return s + "; " + timing_verdict(t)


def timing_verdict(t):
    """one plain verdict for the same-stock placebo: the stock-clustered CI governs (as in the switch test)."""
    lo = ((t or {}).get("ci95_core_minus_placebo_stock_cluster") or [None])[0]
    if lo is None:
        return "TIMING not tested (no placebo windows)"
    return (("TIMING SHOWN: the fitted start month beat other start months of the same stocks" if lo > 0 else
             "TIMING NOT SHOWN: the fitted start month did not clearly beat other start months of the same stocks")
            + " (rule: 95% CI by stock of core minus placebo above 0; the start-year CI has only 7-8 clusters and is too narrow)")


# r3: the lead list comes first (neutral; control + broad only as a labelled fallback); labels get " (LEAD)" in list_rows
LISTS = [("neutral", NEUTRAL_LABEL, lambda r: bool(r.get("neutral"))),
         ("all_except_cycle", CB_LABEL, lambda r: r.get("universe") != "cycle"),
         ("control", "control", lambda r: r.get("universe") == "control"),
         ("broad", "broad", lambda r: r.get("universe") == "broad"),
         ("cycle", "cycle (HINDSIGHT-SELECTED)", lambda r: r.get("universe") == "cycle"),
         ("all", "all lists incl. 'cycle' (HINDSIGHT-SELECTED)", lambda r: True)]


def list_rows(keys=None):
    """LISTS in output order (lead first), label marked (LEAD); 'neutral' only when the neutral list was built."""
    lk0 = lead_key()
    rows = [(k, l + (" (LEAD)" if k == lk0 else ""), m) for k, l, m in LISTS
            if (k != "neutral" or NEUTRAL) and (keys is None or k in keys)]
    return sorted(rows, key=lambda x: x[0] != lk0)


def tier_sets():
    """(key, label, member) per tier: point-in-time cap at season start (headline) and today's cap (hindsight)."""
    if MCAP is None:
        return [("untiered", "all loaded stocks (no market-cap file: untiered)", lambda r: True)]
    out = []
    for t in sorted(TIERS, reverse=True):
        out.append((f"pit_{t:.0f}", f">= Rs {t:,.0f} cr at season start" + (" (default view)" if t == DEFAULT_TIER else ""),
                    (lambda t: lambda r: r.get("cap_pit_cr") is not None and r["cap_pit_cr"] >= t)(t)))
    for t in sorted(TIERS, reverse=True):
        out.append((f"today_{t:.0f}_hindsight", f">= Rs {t:,.0f} cr today (HINDSIGHT: favours stocks that rose)",
                    (lambda t: lambda r: r.get("cap_today_cr") is not None and r["cap_today_cr"] >= t)(t)))
    return out


def aggregate(v, ev, cal):
    closed_all = [r for r in ev["recs"] if r["status"] == "closed"]
    recs = [r for r in closed_all if r["in_headline_set"]]
    opn = [r for r in ev["recs"] if r["status"] == "open" and r["in_headline_set"]]
    la = FIT_VARIANTS[v][1]
    A = {"label": FIT_VARIANTS[v][0], "look_ahead": la, "lead_list": lead_key(), "lead_list_name": lead_name(),
         "set": ("market cap >= Rs 3,000 cr at season start (point in time)" if MCAP is not None
                 else "all loaded stocks (no market-cap file: untiered)"),
         "seasons_closed": len(recs), "seasons_open": len(opn),
         "seasons_no_exit_data": sum(1 for r in ev["recs"] if r["status"] == "no_exit_data" and r["in_headline_set"]),
         "data_flags_closed": {"exit_sessions_short_gt_0": sum(1 for r in recs if r.get("exit_sessions_short")),
                               "entry_sessions_late_gt_5": sum(1 for r in recs if (r.get("entry_sessions_late") or 0) > 5),
                               "with_ca_night": sum(1 for r in recs if r.get("ca_nights_in_season")),
                               "with_ca_across_data_hole": sum(1 for r in recs if r.get("ca_across_gap_in_season"))},
         "seasons_closed_outside_tiers": ({"below_3000_cr_at_start": sum(1 for r in closed_all if r["cap_pit_cr"] is not None
                                                                          and r["cap_pit_cr"] < TIERS[0]),
                                           "no_cap": sum(1 for r in closed_all if r["cap_pit_cr"] is None)}
                                          if MCAP is not None else None),
         "stocks": len({r["sym"] for r in recs}),
         "seasons_by_start_year": {y: sum(1 for r in recs if r["year"] == y) for y in YEARS},
         "season_months": dist([r["sessions"] / 21 for r in recs])}
    if not la:                  # k of n per tier and list: walk-forward only (never look-ahead)
        A["claim_by_tier_and_list"] = {}
        for tk, tl, tm in tier_sets():
            row = {}
            for lk, ll, lm in list_rows():
                sub = [r for r in closed_all if tm(r) and lm(r)]
                if sub or lk in (lead_key(), "all_except_cycle", "all"):
                    row[lk] = dict(claim_cell(sub), label=ll)
            A["claim_by_tier_and_list"][tk] = {"label": tl, "lists": row}
    if not recs:
        return A
    yrs = np.array([r["year"] for r in recs])
    syms_r = np.array([r["sym"] for r in recs])          # stock clusters (a stock's seasons are correlated)
    A["core"] = {ck: {"net_pct": dist([r["core"][ck][1] if r["core"][ck] else None for r in recs]),
                      "net_liq_pct": dist([r["core"][ck][2] if r["core"][ck] else None for r in recs]),
                      "gross_pct": dist([r["core"][ck][0] if r["core"][ck] else None for r in recs])} for ck in CORE_ENTRIES}
    core = np.array([r["core"]["open1"][1] for r in recs])
    core_liq = np.array([r["core"]["open1"][2] for r in recs])
    A["core"]["open1"]["ci95_mean_season"] = boot_ci(core)
    A["core"]["open1"]["ci95_mean_start_year_cluster"] = boot_ci(core, yrs)
    A["core"]["open1"]["ci95_mean_stock_cluster"] = boot_ci(core, syms_r)
    nx = [r for r in ev["recs"] if r["status"] == "no_exit_data" and r["core"]["open1"] and r["in_headline_set"]]
    A["core"]["open1"]["net_pct_incl_no_exit_data"] = dist(list(core) + [r["core"]["open1"][1] for r in nx])   # at last traded close
    A["core_minus_fit_median_pct"] = dist([r["core"]["open1"][1] - r["fit"]["median"] for r in recs
                                           if r["core"]["open1"] and r["fit"].get("median") is not None])
    A["core_minus_fit_median_note"] = ("core net % (open1) minus the median window return of the fit that opened the season "
                                       "(walk-forward: the fit's own history only; LA: today's tab, which includes the season)")
    A["bh12_pct"] = dist([r["bh12"][0] for r in recs if r["bh12"][2]])
    A["bh_calendar_year_pct"] = dist([r["bh_cal"] for r in recs])
    A["fd_pct"] = dist([r["fd_pct"] for r in recs])
    A["core_minus_bh12_pct"] = dist([r["core"]["open1"][1] - r["bh12"][0] for r in recs if r["bh12"][2]])
    pl = [(r, r["placebo_other_starts"]) for r in recs if r.get("placebo_other_starts")]
    if pl:                       # chance baseline (L14): fitted start month vs other start months, same stocks and holds
        dc = np.array([r["core"]["open1"][1] - p[1] for r, p in pl])
        db = np.array([base_main(r) - p[2] for r, p in pl])
        sy, yy = [r["sym"] for r, _ in pl], [r["year"] for r, _ in pl]
        A["chance_baseline"] = {
            "note": ("placebo: each closed season's stock and hold, entered 1-11 months earlier or later (closed windows from "
                     f"Jan {YEARS[0]}), core open1 + headline sleeve, same costs; season minus placebo per season. Captures the "
                     "stocks' own drift, volatility and market path, so a CI above 0 is evidence the fitted start month beat "
                     "other start months; 'beats FD / buy-and-hold' alone is not (market drift)."),
            "random_walk_universes_l14": SIM_L14["chance"],
            "seasons": len(pl), "windows": int(sum(p[0] for _, p in pl)),
            "placebo_core_pct_mean": round(float(np.mean([p[1] for _, p in pl])), 3),
            "placebo_total_pct_mean": round(float(np.mean([p[2] for _, p in pl])), 3),
            "placebo_share_gt_100": round(float(np.mean([p[3] for _, p in pl])), 4),
            "seasons_share_gt_100": round(float(np.mean([base_main(r) > 100 for r, _ in pl])), 4),
            "core_minus_placebo_pts": dist(dc), "ci95_core_minus_placebo_stock_cluster": boot_ci(dc, sy),
            "ci95_core_minus_placebo_start_year_cluster": boot_ci(dc, yy),
            "total_minus_placebo_pts": dist(db), "ci95_total_minus_placebo_stock_cluster": boot_ci(db, sy)}
    # timing check (headline set, closed): the lead list first, then control + broad and all lists (alongside)
    A["timing_check"] = {"note": ("'mean core > 0' and 'beats the FD' pass under plain market drift (L14: 20-62% / up to 28% of "
                                  "random-walk runs with +12% a year); only core minus the same-stock placebo with a CI above 0 "
                                  "says the fitted start month beat other start months"),
                         "lead_list": lead_key()}
    for lk, _, lm in list_rows(("neutral", "all_except_cycle", "all")):
        A["timing_check"][lk] = timing_check([r for r in recs if lm(r)])
    A["combined"] = {}
    for s in ALL_SLEEVES:
        sl = np.array([r["sleeve"][s][1] for r in recs]) / CAP * 100
        sl_liq = np.array([r["sleeve"][s][2] for r in recs]) / CAP * 100
        base = core + sl
        base_liq = core_liq + sl_liq
        e = {"sleeve_pct": dist(sl), "sleeve_trades_per_season": round(float(np.mean([r["sleeve"][s][0] for r in recs])), 2),
             "seasons_without_sleeve_trade": round(float(np.mean([r["sleeve"][s][0] == 0 for r in recs])), 3),
             "base_1L_pct": dist(base), "base_1L_liq_pct": dist(base_liq),
             "on_2L_pct": dist(base / 2),          # secondary: the sleeve's Rs 1 lakh is working cash, not capital
             "ci95_mean_base_season": boot_ci(base), "ci95_mean_base_start_year_cluster": boot_ci(base, yrs),
             "ci95_mean_base_stock_cluster": boot_ci(base, syms_r),
             "ci95_share_gt_100_season": share_ci(base, syms_r, years=yrs),
             "ci95_mean_sleeve_season": boot_ci(sl),
             "by_start_year": {int(y): [int((yrs == y).sum()), round(float(base[yrs == y].mean()), 2), round(float(np.median(base[yrs == y])), 2),
                                        round(float((base[yrs == y] > 100).mean()), 3)] for y in np.unique(yrs)},
             "split_by_start_year": {"2019-2022": dist(base[yrs <= SPLIT_YEAR]), "2023-2026": dist(base[yrs > SPLIT_YEAR])}}
        A["combined"][s] = e
    A["by_start_year_cols"] = ["seasons", "mean_base_pct", "median_base_pct", "share_gt_100"]
    A["base_mean_across_rules"] = dist([A["combined"][s]["base_1L_pct"]["mean"] for s in SLEEVES])   # no rule picked
    # by season (the unit): one row per season label, e.g. "Nov 2024 – May 2025"
    groups = {}
    for r in recs:
        groups.setdefault((r["entry_month"], r["exit_month"]), []).append(r)
    A["by_season_cols"] = ["seasons", "mean_core_pct", "mean_sleeve_pts", "mean_base_pct", "median_base_pct", "seasons_gt_100"]
    A["by_season"] = {season_label(*k): [len(g), round(float(np.mean([r["core"]["open1"][1] for r in g])), 2),
                                         round(float(np.mean([r["sleeve"][MAIN_SLEEVE][1] for r in g])) / CAP * 100, 2),
                                         round(float(np.mean([base_main(r) for r in g])), 2),
                                         round(float(np.median([base_main(r) for r in g])), 2),
                                         int(sum(base_main(r) > 100 for r in g))] for k, g in sorted(groups.items())}
    A["core_split_by_start_year"] = {"2019-2022": dist(core[yrs <= SPLIT_YEAR]), "2023-2026": dist(core[yrs > SPLIT_YEAR])}
    A["core_by_start_year"] = {int(y): [int((yrs == y).sum()), round(float(core[yrs == y].mean()), 2)] for y in np.unique(yrs)}
    A["split_note"] = ("Secondary view by season start year, for comparison with research-01. Neither half is out-of-sample for "
                       "research-01's rules (ranked on 2015-22, 'edge' label from 2023-26) nor for 'cycle'-list stocks (picked by "
                       "today's fit, which graded the 2020-25 seasons).")
    slm = np.array([r["sleeve"][MAIN_SLEEVE][1] for r in recs]) / CAP * 100
    # the owner's ">100% on the original Rs 1 lakh" for each core buy point (open1 buys into the fitted entry month, which
    # cycles.py measures as the last month of the down-leg; cyc = the window the Cycles tab measures: "buy by end-<month>")
    A["base_1L_main_by_core_entry"] = {ck: dist([r["core"][ck][1] + s_ if r["core"][ck] else None for r, s_ in zip(recs, slm)])
                                       for ck in CORE_ENTRIES}
    if not la:
        def _claim(x, sy, yy=None):
            d = dist(x)
            if d is None:
                return None
            x = np.asarray(x, float)
            return dict(d, seasons_gt_100=int((x > 100).sum()), ci95_share_gt_100_season=share_ci(x, sy, years=yy))
        slm_liq = np.array([r["sleeve"][MAIN_SLEEVE][2] for r in recs]) / CAP * 100
        def _pts(ck):
            return [(r["core"][ck][1] + s_, r["sym"], r["year"]) for r, s_ in zip(recs, slm) if r["core"][ck]]
        cyc_ = [(r["core"]["cyc"][1] + r["sleeve_main_after_cyc"][1] / CAP * 100, r["sym"], r["year"]) for r in recs
                if r["core"]["cyc"]]
        def _cl(t):
            return _claim([a for a, _, _ in t], [b for _, b, _ in t], [c for _, _, c in t])
        A["owner_claim"] = {"claim": OWNER_CLAIM, "open1": _claim(core + slm, syms_r, yrs),
                            "open1_liq": _claim(core_liq + slm_liq, syms_r, yrs),
                            "close1": _cl(_pts("close1")), "cyc": _cl(cyc_), "mavg": _cl(_pts("mavg"))}
    # other readings of "more than 100% in total out of the base 100000" (secondary; Rs 1 lakh re-used each season)
    per = {}
    for r in recs:
        per.setdefault(r["sym"], []).append(base_main(r))
    syms = sorted(per)
    cum = np.array([sum(per[s]) for s in syms])
    bh_span = np.array([ev["span_bh"][s][2] for s in syms])
    best = {}
    for r in recs:
        sc = r["fit"].get("score")
        if sc is not None and (r["year"] not in best or sc > best[r["year"]][0]):
            best[r["year"]] = (sc, base_main(r))
    A["readings_of_100pct"] = {
        "per_season": "owner_claim / combined[headline sleeve].base_1L_pct (each season on its own; the primary reading)",
        "per_stock_sum": {"note": "secondary: per stock, sum of its closed seasons' core % + sleeve points on one Rs 1 lakh base "
                                  "re-used every season, profits withdrawn; compare with the same stock bought and held over the same span",
                          "seasons_per_stock": dist([len(per[s]) for s in syms]), "sum_base_1L_pct": dist(cum),
                          "same_stock_bh_span_pct": dist(bh_span), "sum_minus_bh_span_pct": dist(cum - bh_span)},
        "top1_per_start_year_by_fit_score": {"note": "secondary: one stock per season-start year, the season with the highest cycles.py "
                                                     "score (small n)", "base_1L_pct": dist([b for _, b in best.values()])}}
    # by stock list (headline set): 'cycle' = today's Cycles STRONG + walk-forward held (+ ABB, SCHAEFFLER): picked with
    # hindsight of the 2020-26 seasons; 'control' = today's non-STRONG market-cap twins; 'broad' = seeded random NSE sample
    unis = np.array([r.get("universe") or "?" for r in recs])
    bm = np.array([base_main(r) for r in recs])
    A["by_universe"] = {}
    neu = np.array([bool(r.get("neutral")) for r in recs])
    for u in ((["neutral"] if NEUTRAL else []) + ["all_except_cycle"] + [x for x in ("control", "broad") if x in unis]
              + (["cycle"] if "cycle" in unis else []) + sorted(set(unis) - {"broad", "control", "cycle"})):
        m = neu if u == "neutral" else (unis != "cycle") if u == "all_except_cycle" else (unis == u)
        if not m.any():
            continue
        A["by_universe"][u] = {"hindsight_selected": u == "cycle", "lead": u == lead_key(), "seasons": int(m.sum()),
                               "stocks": len({r["sym"] for r, k in zip(recs, m) if k}), "core_net_pct": dist(core[m]),
                               "base_1L_main_pct": dist(bm[m]), "ci95_mean_core_start_year_cluster": boot_ci(core[m], yrs[m]),
                               "ci95_mean_base_main_start_year_cluster": boot_ci(bm[m], yrs[m]),
                               "ci95_share_gt_100_base_main": share_ci(bm[m], syms_r[m], years=yrs[m])}
    # sleeve per trade: in season vs out of season on the same stocks vs the whole pool (all seasons incl. open ones)
    ex = ev["exposure"]
    A["sleeve_in_vs_out"] = {}
    for s in ALL_SLEEVES:
        k = len(PRIMARY) if s == MAIN_SLEEVE else 1
        ni = np.concatenate(ev["tr_in"][s][0]) if ev["tr_in"][s][0] else np.zeros(0)
        mi = np.concatenate(ev["tr_in"][s][1]) if ev["tr_in"][s][1] else np.zeros(0)
        no = np.concatenate(ev["tr_out"][s][0]) if ev["tr_out"][s][0] else np.zeros(0)
        mo = np.concatenate(ev["tr_out"][s][1]) if ev["tr_out"][s][1] else np.zeros(0)
        A["sleeve_in_vs_out"][s] = {
            "in": dict(trade_stats(ni, mi), rs_per_250_sessions=round(float(ni.sum() * CAP / k / max(1, ex["in_sessions"]) * 250), 1)),
            "out": dict(trade_stats(no, mo), rs_per_250_sessions=round(float(no.sum() * CAP / k / max(1, ex["out_sessions"]) * 250), 1)),
            # is the season what makes the dips refill? per-trade mean in season minus out of season (% points), CI
            # resampling calendar months (in and out trades of one month share the market day; L13)
            "in_minus_out": {"mean_pts": (round(float(ni.mean() * 100 - no.mean() * 100), 4) if len(ni) and len(no) else None),
                             "ci95_month_cluster": boot_diff_by_stock(no * 100, list(mo), ni * 100, list(mi))}}
    A["exposure_sessions"] = ex
    _bk = list(lead_books()) + [k for k in (NEU_CORE, NEU_MAIN, CB_CORE, CB_MAIN) if k not in lead_books()]
    _bk = [k for k in _bk if k in ev["books"]] + [k for k in ev["books"] if k not in _bk]   # lead-list books first
    A["portfolio"] = {k: ev["books"][k].stats(cal, per=CAP) for k in _bk}
    A["portfolio_lead_books"] = {"core_only": lead_books()[0], "headline_sleeve": lead_books()[1], "lead_list": lead_key()}
    for s in ALL_SLEEVES + [NEU_MAIN, CB_MAIN]:
        if A["portfolio"].get(s):   # not capital: Rs 1 lakh per season held or sleeve trade still open
            A["portfolio"][s]["sleeve_working_cash_rs"] = A["portfolio"][s]["max_positions_incl_sleeve_tails"] * round(CAP)
    A["table_cols"] = TABLE_COLS
    A["table"] = {s: table_row(A, s) for s in ALL_SLEEVES}
    A["portfolio_note"] = ("Secondary view. Every season of the headline set (closed and open; open ones marked to the last close) "
                           "runs at once. Capital = Rs 1 lakh per concurrent season (the core); the sleeve's Rs 1 lakh is working "
                           "cash, not capital (owner), so sleeve books show sleeve_working_cash_rs separately. Core and open sleeve "
                           "trades are marked to market at each 15:29 close; costs are booked at exit (buy-side costs at entry for "
                           "the core). Idle cash earns 0. Capital counts a season from its first session to the exit-month "
                           "sale; a sleeve trade still open after that uses working cash. Annual figures run from the first "
                           "season start ('from'), not from Jan of the first year ('calendar_from'). Books tagged '"
                           + NEU_TAG.strip() + "' hold the neutral random sample (the lead list, owner 30 Nov); '"
                           + CB_TAG.strip() + "' control + broad (no 'cycle' list, but selected on today's fit the other way); "
                           "untagged books hold all lists incl. the hindsight-picked 'cycle' list. portfolio_lead_books names "
                           "the lead books of this run.")
    for k_, b_ in ev["books"].items():   # L16: the FD over the same span, and the cash a trader must hold
        p_ = A["portfolio"].get(k_)
        if not p_:
            continue
        yrs_ = (np.datetime64(p_["to"]) - np.datetime64(p_["from"])).astype(int) / 365.25
        fdt = (1 + FD_RATE) ** yrs_ - 1
        p_["fd_total_pct_same_years"] = round(float(fdt * 100), 2)        # compare with total_return_on_capital_needed_pct
        if "sleeve_working_cash_rs" in p_:
            act_ = np.cumsum(b_.act)[:b_.n]
            pos_ = np.cumsum(getattr(b_, "pos", b_.act))[:b_.n]
            cash = float((act_ + pos_).max() * CAP)                          # peak day: core capital + sleeve working cash
            p_["cash_on_hand_needed_rs"] = round(cash)
            p_["total_return_on_cash_on_hand_pct"] = round(float(p_["total_pnl_rs"] / cash * 100), 2) if cash else None
            p_["fd_rs_on_working_cash_same_years"] = round(float(p_["sleeve_working_cash_rs"] * fdt))
    A["portfolio_note"] += (" FD comparison: fd_total_pct_same_years is a 7% FD compounded over the book's own span (from .. to); "
                            "compare it with total_return_on_capital_needed_pct (and cagr_on_capital_needed_pct with fd_ann_pct). "
                            "Idle capital and the idle sleeve working cash earn 0 here, so the plan is not credited the FD "
                            "interest that cash could earn (fd_rs_on_working_cash_same_years, not deducted either). "
                            "cash_on_hand_needed_rs = capital + sleeve working cash on the peak day and "
                            "total_return_on_cash_on_hand_pct are SECONDARY (owner: the sleeve's Rs 1 lakh is not capital). "
                            "Open seasons are valued at the last close net of the sale's charges and slippage.")
    return A


# ── window rules A / B / C (walk-forward comparison) ─────────────────────────
def window_rule_records(stocks, lst):
    """Light season records for the window-rule comparison: the same fields evaluate() gives for the core (open1), the
    headline sleeve and the owner's reading, so claim_cell applies unchanged (rule A = WF-S / WF-SM's own seasons)."""
    recs, free = [], {}      # free: sym -> rule -> first row the sleeve is free (as evaluate, L11)
    for sym, Y, f, (i0, i1, iE, status, e_ym, x_ym) in lst:
        st = stocks[sym]
        cap_today, ratio, pit = cap_fields(sym, st, i0)
        rec = {"sym": sym, "universe": st.get("universe"), "neutral": bool(st.get("neutral")), "year": Y, "status": status,
               "entry_month": e_ym, "exit_month": x_ym, "season": season_label(e_ym, x_ym), "cap_today_cr": cap_today, "cap_pit_cr": pit,
               "fit": {k: f.get(k) for k in ("grade", "entry", "exit", "hold", "n", "hit", "median", "edge", "score", "fit_to")},
               "from": str(st["days"][i0]), "to": str(st["days"][i1]), "core": {}, "sleeve": {}}
        rec["in_headline_set"] = in_headline_set(rec)
        g, n, nl = core_leg(st, i0, i1, st["dO"][i0], st["dC"][i1])
        rec["core"]["open1"] = [round(g * 100, 3), round(n * 100, 3), round(nl * 100, 3)]
        rec["sleeve"][MAIN_SLEEVE] = main_sleeve_summary(st, i0, i1, free.setdefault(sym, {}))
        cp_, sp_ = rec["core"]["open1"][1], round(rec["sleeve"][MAIN_SLEEVE][1] / CAP * 100, 3)
        rec["on_original_1L"] = {"core_pct": cp_, "sleeve_pts": sp_, "total_pct": round(cp_ + sp_, 3),
                                 "fit_median_pct": rec["fit"].get("median")}
        recs.append(rec)
    return recs


def boot_diff_by_stock(xa, sa, xb, sb, reps=BOOT_REPS, seed=BOOT_SEED):
    """95% bootstrap CI of mean(b) - mean(a), resampling STOCKS (the union of both sets): the two rules' seasons on one
    stock overlap, so a stock is the unit."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    if len(xa) < 3 or len(xb) < 3:
        return None
    u = sorted(set(sa) | set(sb))
    if len(u) < 3:
        return None
    ix = {k: i for i, k in enumerate(u)}
    ia, ib = np.array([ix[k] for k in sa]), np.array([ix[k] for k in sb])
    sA, nA = np.bincount(ia, xa, len(u)), np.bincount(ia, minlength=len(u)).astype(float)
    sB, nB = np.bincount(ib, xb, len(u)), np.bincount(ib, minlength=len(u)).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sB[pick].sum(1) / nB[pick].sum(1) - sA[pick].sum(1) / nA[pick].sum(1)
    d = d[np.isfinite(d)]
    if len(d) < reps * 0.9:
        return None
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def _vs_A(recA, later, cut, short=False):
    """the switch test's numbers for one list: rule seasons `later` vs A's `recA` (closed, headline set, start 2023+).
    Part (1): stock-clustered bootstrap CI of mean(rule) - mean(A) > 0; part (2): ahead in EACH of SWITCH_YEARS
    (unrounded; a year without seasons for A or the rule, or an exact tie, is not ahead). short: the core fields only."""
    xa, xb = [base_main(x) for x in recA], [base_main(x) for x in later]
    d = (round(float(np.mean(xb) - np.mean(xa)), 3) if xa and xb else None)
    ci = boot_diff_by_stock(xa, [x["sym"] for x in recA], xb, [x["sym"] for x in later])
    out = {"n_A": len(xa), "n": len(xb), "mean_A_pct": round(float(np.mean(xa)), 3) if xa else None,
           "mean_pct": round(float(np.mean(xb)), 3) if xb else None, "diff_mean_pts": d,
           "ci95_diff_stock_cluster": ci, "better_than_A": bool(ci is not None and ci[0] > 0)}
    # owner's part (2), 30 Nov: ahead of A in EACH of the start years 2023, 2024, 2025
    ys = {}
    for y in SWITCH_YEARS:
        a_ = [base_main(x) for x in recA if x["year"] == y]
        b_ = [base_main(x) for x in later if x["year"] == y]
        ys[y] = float(np.mean(b_) - np.mean(a_)) if a_ and b_ else None
    each = all(ys[y] is not None and ys[y] > 0 for y in SWITCH_YEARS)
    out.update(diff_by_switch_year_pts={y: (round(d_, 3) if d_ is not None else None) for y, d_ in ys.items()},
               ahead_in_each_switch_year=bool(each), switch_met=bool(out["better_than_A"] and each))
    if short:
        return out
    # diagnostics only (L13): the stock bootstrap holds the one 2023-26 market path fixed, so show whether the lead holds
    # in each start year, how many stocks' seasons differ at all, and the test on entries that every rule has closed
    ss = {}
    for i_, L_ in ((0, recA), (1, later)):
        for x in L_:
            ss.setdefault(x["sym"], [set(), set()])[i_].add((x["entry_month"], x["exit_month"]))
    by_y = {}
    for y in sorted({x["year"] for x in recA + later}):
        a_ = [base_main(x) for x in recA if x["year"] == y]
        b_ = [base_main(x) for x in later if x["year"] == y]
        by_y[int(y)] = [len(a_), len(b_), round(float(np.mean(b_) - np.mean(a_)), 2) if a_ and b_ else None]
    ua = [x for x in recA if x["entry_month"] <= cut]
    ub = [x for x in later if x["entry_month"] <= cut]
    cu = boot_diff_by_stock([base_main(x) for x in ua], [x["sym"] for x in ua],
                            [base_main(x) for x in ub], [x["sym"] for x in ub])
    yb = boot_diff_by_stock([base_main(x) for x in recA], [x["year"] for x in recA],   # clusters = start years
                            [base_main(x) for x in later], [x["year"] for x in later])
    out.update(stocks_with_different_seasons=sum(1 for a_, b_ in ss.values() if a_ != b_),
               diff_by_start_year=by_y, start_years_ahead=sum(1 for v_ in by_y.values() if v_[2] is not None and v_[2] > 0),
               start_years_compared=sum(1 for v_ in by_y.values() if v_[2] is not None),
               uncensored={"entries_to": cut, "n_A": len(ua), "n": len(ub), "ci95_diff_stock_cluster": cu},
               ci95_diff_start_year_blocks=yb)                       # diagnostic only (YEAR_BLOCK_NOTE)
    return out


def window_rule_comparison(stocks, seasons, fits, cal_end=None):
    """A (live) vs B vs C, walk-forward, per grade: k of n > 100% on the original Rs 1 lakh per PIT tier x list x
    season-start period, how often the pick differs from A, and the switch test on the later seasons."""
    W = {"rules": {r: WINDOW_RULE_TEXT[r] for r in ("A", "B", "C")}, "live_rule": "A (owner; headline)",
         "rules_compared": list(WINDOW_RULES), "cycles_env_window_rule": getattr(cy, "WINDOW_RULE", None),
         "switch_test": WINDOW_SWITCH_TEST, "later_seasons_from": LATER_FROM,
         "note": ("Every rule picks among windows of the top grade, so grades (and STRONG / MODERATE eligibility) are the same; "
                  "only entry / exit months move. Same monthly decisions, same data to M-1, same costs and headline sleeve. "
                  "Seasons overlap across rules, so the difference CI resamples stocks.")}
    if not HAS_RULES:
        W["note"] = "cycles.py has no window rules (before a807623f): only A, nothing compared."
    tiers = [t for t in tier_sets() if not t[0].startswith("today_")]
    hs_key = tiers[-1][0]                                     # pit_3000 (the headline set) or untiered
    periods = [("all", lambda y: True), (f"{YEARS[0]}-{SPLIT_YEAR}", lambda y: y <= SPLIT_YEAR),
               (f"{LATER_FROM}-{YEARS[-1]}", lambda y: y >= LATER_FROM)]
    lists = list_rows(("neutral", "all_except_cycle", "all"))           # lead first; control + broad and all lists alongside
    end = cal_end if cal_end is not None else max(st["days"][-1] for st in stocks.values())
    cut = cy.next_month(str(end)[:7], -(getattr(cy, "HOLD_MAX", 9) + 1))   # entries every rule's season has closed by
    W["uncensored_entries_to"] = cut
    W["by_grade"], W["records"] = {}, {}
    W["lead_list"], W["lead_list_name"] = lead_key(), lead_name()
    for g in ("WF-S", "WF-SM"):
        recA_by = None
        W["by_grade"][g] = {}
        for r in WINDOW_RULES:
            v = g if r == "A" else f"{g} rule {r}"
            recs = window_rule_records(stocks, seasons.get(v, []))
            if r != "A":
                W["records"][v] = recs
            closed = [x for x in recs if x["status"] == "closed"]
            e = {"variant": v, "seasons_closed_headline_set": sum(1 for x in closed if x["in_headline_set"]), "cells": {}}
            if r != "A":
                dec = [(f, (f.get("alt_rules") or {}).get(r)) for d in fits.values() for f in d.values() if f]
                e["picks_vs_A"] = {"monthly_fits": len(dec),
                                   "different_window": sum(1 for a, b in dec if b and (a["entry"], a["hold"]) != (b["entry"], b["hold"])),
                                   "different_grade": sum(1 for a, b in dec if b and a["grade"] != b["grade"])}
            for tk, tl, tm in tiers:
                row = {}
                for lk, ll, lm in lists:
                    row[lk] = {"label": ll}
                    for pk, pm in periods:
                        sub = [x for x in closed if tm(x) and lm(x) and pm(x["year"])]
                        c = claim_cell(sub)
                        if sub:
                            c["share_core_pos"] = round(float(np.mean([x["core"]["open1"][1] > 0 for x in sub])), 4)
                        row[lk][pk] = c
                e["cells"][tk] = {"label": tl, "lists": row}
            # switch test (owner): the lead list (neutral; control + broad only as a labelled fallback); control + broad and
            # all lists incl. 'cycle' get the same numbers alongside as diagnostics (never the verdict)
            later_by = {lk: [x for x in closed if x["in_headline_set"] and lm(x) and x["year"] >= LATER_FROM]
                        for lk, _, lm in list_rows(("neutral", "all_except_cycle", "all"))}
            if r == "A":
                recA_by = later_by
            else:
                e["vs_A_later_lead"] = dict(_vs_A(recA_by[lead_key()], later_by[lead_key()], cut), lead_list=lead_key())
                e["vs_A_later_alongside"] = {lk: _vs_A(recA_by[lk], later_by[lk], cut, short=True)
                                             for lk in later_by if lk != lead_key()}
            W["by_grade"][g][r] = e
    hs = W["by_grade"]["WF-S"]
    alts = [r for r in WINDOW_RULES if r != "A"]
    def _say(r, full):
        x = hs[r]["vs_A_later_lead"]
        if x["ci95_diff_stock_cluster"] is None:
            return f"{r}: too few later seasons to test (n {x['n']} vs {x['n_A']} for A)"
        yrs_ = ", ".join(f"{y} {d_:+.2f}" if d_ is not None else f"{y} none" for y, d_ in x["diff_by_switch_year_pts"].items())
        if full:
            return (f"{r}: {'SWITCH TEST MET' if x['switch_met'] else 'not met'} ((1) CI of the gain "
                    f"{'> 0' if x['better_than_A'] else 'not > 0'}: diff {x['diff_mean_pts']} pts, CI {x['ci95_diff_stock_cluster']}, "
                    f"n {x['n']} vs {x['n_A']}; (2) ahead in each of {', '.join(map(str, SWITCH_YEARS))}: "
                    f"{'yes' if x['ahead_in_each_switch_year'] else 'no'} (minus A: {yrs_}))")
        return (f"{r}: {'BETTER than A' if x['better_than_A'] else 'not better than A'} (diff {x['diff_mean_pts']} pts, "
                f"CI {x['ci95_diff_stock_cluster']}, n {x['n']} vs {x['n_A']}; ahead in {x.get('start_years_ahead')} of "
                f"{x.get('start_years_compared')} start years; {x.get('stocks_with_different_seasons')} stocks' seasons differ; "
                f"entries to {(x.get('uncensored') or {}).get('entries_to')} only: CI {(x.get('uncensored') or {}).get('ci95_diff_stock_cluster')})")
    if not alts:
        W["verdict"] = W["verdict_approved_only"] = "only rule A available"
    else:
        met = [r for r in alts if hs[r]["vs_A_later_lead"]["switch_met"]]
        if len(met) > 1:          # both pass: the larger mean gain (stated; never happened in tests)
            met.sort(key=lambda r: -hs[r]["vs_A_later_lead"]["diff_mean_pts"])
        W["verdict"] = "; ".join(_say(r, True) for r in alts) + (f" -> switch test met: switch to {met[0]}" if met else " -> stay on A")
        # the 29 Nov approved part (1) alone, kept as a diagnostic (L13 / L14: too easily fooled on one market path)
        W["verdict_approved_only"] = ("; ".join(_say(r, False) for r in alts)
                                      + (" -> approved part (1) alone met" if any(hs[r]["vs_A_later_lead"]["better_than_A"]
                                                                                  for r in alts) else " -> stay on A"))
        W["switch_years"] = list(SWITCH_YEARS)
        W["year_block_note"] = YEAR_BLOCK_NOTE
        W["random_walk_false_switch_l14"] = SIM_L14["switch"]
    W["headline_set_tier"] = hs_key
    return W


def window_rule_lines(W):
    L = ["# Window rule comparison (walk-forward; A = the live Cycles rule and the headline above; B, C for comparison)", ""]
    L.append("Rules: " + "; ".join(f"{r} = {W['rules'][r]}" for r in W["rules"]) + ".")
    L.append(W["note"])
    if len(W["rules_compared"]) < 2:
        return L + [""]
    lk0 = W.get("lead_list", "all_except_cycle")
    L += [f"Switch test (pre-registered before run 2): {W['switch_test']}.",
          f"**Result (WF-S; lead list {W.get('lead_list_name', lk0)}): {W['verdict']}.**"]
    hs = W["by_grade"]["WF-S"]
    L.append(f"Diagnostics (not the rule): part (1) alone (approved 29 Nov): {W['verdict_approved_only']}. Start-year-block CI "
             "(" + YEAR_BLOCK_NOTE.split(': ', 1)[-1] + "): " + "; ".join(
                 f"{r} {hs[r]['vs_A_later_lead'].get('ci95_diff_start_year_blocks')}" for r in W["rules_compared"] if r != "A")
             + f". {W['random_walk_false_switch_l14']}.")
    al = [(r, lk, x) for r in W["rules_compared"] if r != "A" for lk, x in (hs[r].get("vs_A_later_alongside") or {}).items()]
    if al:
        nm = {"all_except_cycle": "control + broad", "all": "all lists incl. 'cycle' (HINDSIGHT-SELECTED)", "neutral": "neutral"}
        L.append("Alongside, NOT the rule (the same test on the other lists, labelled): " + "; ".join(
            (f"{r} on {nm.get(lk, lk)}: too few later seasons (n {x['n']} vs {x['n_A']})" if x["ci95_diff_stock_cluster"] is None
             else f"{r} on {nm.get(lk, lk)}: diff {x['diff_mean_pts']} pts, CI {x['ci95_diff_stock_cluster']}, n {x['n']} vs "
                  f"{x['n_A']}, ahead in each year {'yes' if x['ahead_in_each_switch_year'] else 'no'}, would switch "
                  f"{'yes' if x['switch_met'] else 'no'}")
            for r, lk, x in al) + ".")
    L.append("")
    hk = W["headline_set_tier"]
    for g, byr in W["by_grade"].items():
        lab = byr["A"]["cells"][hk]["label"]
        per = [k for k in byr["A"]["cells"][hk]["lists"][lk0] if k != "label"]
        L += [f"{g}, {lab}, lead list {W.get('lead_list_name', lk0)} (k of n > 100% on the original Rs 1 lakh; median core / median "
              "sleeve / median total, each taken alone, so they do not add):",
              "| rule | " + " | ".join(per) + " | picks differing from A | later seasons vs A (mean pts, CI) |",
              "|---" * (len(per) + 3) + "|"]
        for r, e in byr.items():
            cl = e["cells"][hk]["lists"][lk0]
            cells = []
            for pk in per:
                c = cl[pk]
                cells.append("no closed seasons" if not c.get("n") else
                             f"{c['k_gt_100']} of {c['n']}; {c['median_core_pct']} / {c['median_sleeve_pts']} / {c['median_base_pct']}")
            pv = e.get("picks_vs_A")
            vs = e.get("vs_A_later_lead")
            L.append(f"| {r}{' (live)' if r == 'A' else ''} | " + " | ".join(cells) + " | "
                     + (f"{pv['different_window']} of {pv['monthly_fits']}" if pv else "-") + " | "
                     + (f"{vs['diff_mean_pts']} ({vs['ci95_diff_stock_cluster']})" if vs else "-") + " |")
        L.append("")
    return L


OWNER_CLAIM = ("> 100% per season (buy month to the end of the exit month) on the ORIGINAL Rs 1 lakh: core net Rs gain + "
               "headline-sleeve net trading profit, after costs and slippage, pre-tax")
BTST_TAG = " (owner's BTST on a fall)"
TABLE_COLS = ["mean_base_pct", "median_base_pct", "share_gt_100", "mean_sleeve_pts", "trades_per_season",
              "in_season_trade_mean_pct", "out_season_trade_mean_pct", "port_ann_on_avg_deployed_pct", "port_cagr_on_capital_pct",
              "port_max_dd_pct"]


def table_row(A, s):
    c, io_, p = A["combined"][s], A["sleeve_in_vs_out"][s], A["portfolio"].get(s) or {}
    return [c["base_1L_pct"]["mean"], c["base_1L_pct"]["median"], c["base_1L_pct"]["share_gt_100"], c["sleeve_pct"]["mean"],
            c["sleeve_trades_per_season"], io_["in"].get("mean"), io_["out"].get("mean"), p.get("ann_return_on_avg_deployed_pct"),
            p.get("cagr_on_capital_needed_pct"), p.get("max_drawdown_pct_of_capital")]


def rule_label(s):
    if s == MAIN_SLEEVE:
        return s + " (HEADLINE)"
    if s in PRIMARY:
        return s + " (primary)"
    if s == RUN1_MAIN:
        return s + " (run 1's main; research-01 in-sample-ranked)"
    return s + (BTST_TAG if s.endswith("≤1 day") else "")


def cell_text(c):
    if not c or not c.get("n"):
        return "no closed seasons"
    return (f"{c['k_gt_100']} of {c['n']} seasons > 100% ({c['share_gt_100']:.1%}, 95% CI {pct_ci(c['ci95_share_gt_100'])}; "
            f"{c.get('stocks')} stocks); mean core "
            f"{c['mean_core_pct']}% + sleeve {c['mean_sleeve_pts']} pts = {c['mean_base_pct']}%; median {c['median_base_pct']}% "
            f"(p10 {c['p10_base_pct']}, p90 {c['p90_base_pct']}; median core {c['median_core_pct']}%, median sleeve "
            f"{c['median_sleeve_pts']} pts: medians do not add); the fit's median up-cycle return (median over these "
            f"seasons) {c.get('median_fit_median_pct')}%, core minus it (median of each season's gap: medians do not subtract) "
            f"{c['median_core_minus_fit_median_pts']} pts"
            + (f"; AFTER TAX (illustrative): {c['k_gt_100_after_tax_illustrative']} of {c['n']} > 100% (95% CI "
               f"{pct_ci(c.get('ci95_share_gt_100_after_tax_illustrative'))}), median {c['median_after_tax_pct_illustrative']}% "
               f"(p10 {c.get('p10_after_tax_pct_illustrative')}, p90 {c.get('p90_after_tax_pct_illustrative')})"
               if "k_gt_100_after_tax_illustrative" in c else "")
            + (f"; CHANCE: {c['placebo_share_gt_100']:.1%} of the same stocks' placebo windows (other start months, same "
               f"hold) > 100%" if c.get("placebo_share_gt_100") is not None else ""))


def claim_line(o):
    if not o:
        return "no closed seasons"
    return (f"{o['seasons_gt_100']} of {o['n']} closed seasons ({o['share_gt_100']:.1%}, 95% CI {pct_ci(o['ci95_share_gt_100_season'])}); "
            f"median {o['median']}%, best {o['best']}%")


def variant_lines(H, v, A):
    L = [f"## {v}: {A['label']}"]
    la = A.get("look_ahead")
    if not la:
        cm = A.get("claim_by_tier_and_list") or {}
        pit = [(k, x) for k, x in cm.items() if not k.startswith("today_")]
        lk0, ln0 = A.get("lead_list", "all_except_cycle"), A.get("lead_list_name", "control + broad")
        L.append(f"**Owner's claim ({OWNER_CLAIM}; lead list {ln0}): "
                 + "; ".join(f"{x['label']}: {cell_text(x['lists'].get(lk0))}" for k, x in pit) + ".**")
        if pit:      # owner, 30 Nov: control + broad and the hindsight-picked 'cycle' list shown alongside, labelled
            x1 = pit[0][1]
            L.append(f"Alongside, NOT the lead ({x1['label']}): " + "; ".join(
                f"{c['label']}: {cell_text(c)}" for lk, c in x1["lists"].items() if lk in ("all_except_cycle", "cycle") and lk != lk0)
                + " (every list and tier: By stock list below).")
        tc = A.get("timing_check")
        if tc:
            nm = {"neutral": "neutral random sample", "all_except_cycle": "control + broad",
                  "all": "all lists incl. 'cycle' (HINDSIGHT-SELECTED)"}
            L.append(f"**Timing check (market cap >= Rs 3,000 cr at season start, closed seasons; lead list {ln0}): "
                     f"{timing_text(tc.get(lk0))}.** Alongside, NOT the lead: " + " ".join(
                         f"{nm.get(k, k)}: {timing_text(t)}." for k, t in tc.items() if k in nm and k != lk0) + f" {tc['note']}.")
        if pit:
            k0, x0 = pit[-1]
            L.append(f"By stock list ({x0['label']}; 'cycle' was picked from today's Cycles fit = HINDSIGHT, worth about +3 points "
                     "a season on random data): " + "; ".join(f"{c['label']}: {cell_text(c)}" for lk, c in x0["lists"].items()) + ".")
        hind = [(k, x) for k, x in cm.items() if k.startswith("today_")]
        if hind:
            L.append("Tiers on TODAY's market cap (HINDSIGHT, NOT results): " + "; ".join(
                f"{x['label'].split(' (')[0]}: {(x['lists'].get(lk0) or {}).get('k_gt_100')} of "
                f"{(x['lists'].get(lk0) or {}).get('n')}" for k, x in hind) + f" (lead list {ln0}).")
    else:
        L.append("_Look-ahead contrast only (today's Cycles fit applied to past years): no owner's-claim line, never pooled with "
                 "the walk-forward figures._")
    if not A.get("combined"):
        L += [f"No closed seasons in the headline set ({A.get('seasons_open', 0)} open).", ""]
        return L
    c = A["combined"][MAIN_SLEEVE]
    cr = A["core"]["open1"]["net_pct"]
    fm = A["core_minus_fit_median_pct"] or {}
    L += [f"All figures below: {A['set']}" + ("" if la else "; ALL LISTS incl. the 'cycle' list (HINDSIGHT-SELECTED), NOT the lead "
          "list: the lead-list answer is the Owner's claim, Timing check and By stock list lines above") + f". Closed seasons {A['seasons_closed']} ({A['stocks']} stocks); open {A['seasons_open']}; "
          f"no exit data {A['seasons_no_exit_data']}; outside the tiers {A['seasons_closed_outside_tiers']}. Data flags on the "
          f"closed seasons: {A.get('data_flags_closed')}.",
          f"Core vs the fit's own median window return (the owner's 'median return for an upward cycle'): core minus fit "
          f"median: median {fm.get('median')} pts, mean {fm.get('mean')}, p10 {fm.get('p10')}, p90 {fm.get('p90')} (n {fm.get('n')}); "
          "chance level: about -20 pts (L14 random walks: fit median 19-26% vs realised core -2.6% to +5.5%; the fit's "
          "median is in-sample), so only a gap well above -20 says the cycle repeated.",
          f"Core net % per season: mean {cr['mean']}, median {cr['median']}, p10 {cr['p10']}, p90 {cr['p90']}, worst {cr['worst']} "
          f"(95% CI of mean, by start year {A['core']['open1']['ci95_mean_start_year_cluster']}, by stock "
          f"{A['core']['open1']['ci95_mean_stock_cluster']}, seasons as independent {A['core']['open1']['ci95_mean_season']}).",
          f"Headline sleeve points (of the original Rs 1 lakh): mean {c['sleeve_pct']['mean']}, median {c['sleeve_pct']['median']}; "
          f"{c['sleeve_trades_per_season']} trades a season; seasons with no sleeve trade {c['seasons_without_sleeve_trade']:.1%}.",
          f"Core + sleeve on the original Rs 1 lakh: mean {c['base_1L_pct']['mean']}%, median {c['base_1L_pct']['median']}%, "
          f"p10 {c['base_1L_pct']['p10']}%, p90 {c['base_1L_pct']['p90']}%, worst {c['base_1L_pct']['worst']}%; "
          f"95% CI of mean by start year {c['ci95_mean_base_start_year_cluster']}, by stock {c['ci95_mean_base_stock_cluster']}; "
          f"share > 100%: {c['base_1L_pct']['share_gt_100']:.1%} (95% CI {pct_ci(c['ci95_share_gt_100_season'])}). Secondary, on Rs 2 lakh "
          f"(not the owner's base): mean {c['on_2L_pct']['mean']}%."]
    cb = A.get("chance_baseline")
    if cb and not la:
        L.append(f"Chance baseline (L14; all lists incl. 'cycle', the lead list's is the Timing check line; same stocks and holds entered 1-11 months earlier or later, {cb['windows']} closed "
                 f"windows): {cb['placebo_share_gt_100']:.1%} of those windows > 100% vs {cb['seasons_share_gt_100']:.1%} of "
                 f"these seasons; mean core {cb['placebo_core_pct_mean']}% vs the seasons' {cr['mean']}%. Season minus chance: "
                 f"core {cb['core_minus_placebo_pts']['mean']} pts (95% CI by stock {cb['ci95_core_minus_placebo_stock_cluster']}, "
                 f"by start year {cb['ci95_core_minus_placebo_start_year_cluster']}), core + sleeve "
                 f"{cb['total_minus_placebo_pts']['mean']} pts (CI by stock {cb['ci95_total_minus_placebo_stock_cluster']}). "
                 f"Only a CI above 0 says the fitted start month beat other start months. {SIM_L14['chance']}")
    oc = A.get("owner_claim")
    if oc:
        L.append(f"By core buy point (k of n > 100%; all lists incl. 'cycle' (HINDSIGHT-SELECTED)): open1 {claim_line(oc['open1'])}; with liquidity slippage "
                 f"{claim_line(oc['open1_liq'])}; close1 {claim_line(oc['close1'])}; cyc (entry month's last close, sleeve after "
                 f"the buy) {claim_line(oc['cyc'])}; mavg (spread over the month) {claim_line(oc['mavg'])}.")
    L.append("Core net % by buy point: " + "; ".join(f"{ck} mean {(A['core'][ck]['net_pct'] or {}).get('mean')}, median "
                                                    f"{(A['core'][ck]['net_pct'] or {}).get('median')}" for ck in CORE_ENTRIES) + ".")
    rd = A["readings_of_100pct"]
    _lb = A.get("portfolio_lead_books") or {}
    _lc, _lm = _lb.get("core_only", CB_CORE), _lb.get("headline_sleeve", CB_MAIN)
    _pb = [(f"Portfolio, LEAD list {A.get('lead_list_name', 'control + broad')} (secondary view; capital = Rs 1 lakh per "
            f"concurrent season, the sleeve's Rs 1 lakh is working cash): headline sleeve {A['portfolio'].get(_lm)}; core only "
            f"{A['portfolio'].get(_lc)}")]
    if _lm != CB_MAIN:
        _pb.append(f"Portfolio, control + broad (alongside, NOT the lead; selected on today's fit the other way): headline sleeve "
                   f"{A['portfolio'].get(CB_MAIN)}; core only {A['portfolio'].get(CB_CORE)}")
    L += [f"Secondary readings of '>100% in total': per stock, summed over its seasons "
          f"({(rd['per_stock_sum']['seasons_per_stock'] or {}).get('mean')} a stock): mean {(rd['per_stock_sum']['sum_base_1L_pct'] or {}).get('mean')}%, "
          f"{round(((rd['per_stock_sum']['sum_base_1L_pct'] or {}).get('share_gt_100') or 0) * ((rd['per_stock_sum']['sum_base_1L_pct'] or {}).get('n') or 0))} of "
          f"{(rd['per_stock_sum']['sum_base_1L_pct'] or {}).get('n')} stocks > 100% (same stock held over the same span: mean "
          f"{(rd['per_stock_sum']['same_stock_bh_span_pct'] or {}).get('mean')}%); whole portfolio, total P&L "
          f"lead list {(A['portfolio'].get(_lm) or {}).get('total_return_on_capital_needed_pct')}% of capital needed over "
          f"{(A['portfolio'].get(_lm) or {}).get('years')} years = CAGR {(A['portfolio'].get(_lm) or {}).get('cagr_on_capital_needed_pct')}% "
          f"a year vs a 7% FD over the same years {(A['portfolio'].get(_lm) or {}).get('fd_total_pct_same_years')}% in total "
          "(a multi-year total, NOT the per-season claim) (all lists incl. 'cycle': "
          f"{(A['portfolio'].get(MAIN_SLEEVE) or {}).get('total_return_on_capital_needed_pct')}%); one stock per start year (top fit score; "
          "all lists incl. 'cycle'; no placebo beside it, so not a timing test): "
          f"{rd['top1_per_start_year_by_fit_score']['base_1L_pct']}.",
          f"Same stock, 12 months from the same entry (buy-and-hold): mean {A['bh12_pct'] and A['bh12_pct']['mean']}%; "
          f"7% FD over the season: mean {A['fd_pct']['mean']}%. Neither is a timing test: both move with the market's drift, "
          f"and the 12-month hold is longer than the season (mean {(A['season_months'] or {}).get('mean')} months); the chance "
          "baseline above is the timing test.",
          f"Headline sleeve per trade, in season {A['sleeve_in_vs_out'][MAIN_SLEEVE]['in']} vs out of season (same stocks, from each stock's first season on) "
          f"{A['sleeve_in_vs_out'][MAIN_SLEEVE]['out']}; in minus out {A['sleeve_in_vs_out'][MAIN_SLEEVE]['in_minus_out']} (% points "
          f"a trade, CI by calendar month); all loaded stocks all year: {H['pool_no_filter'][MAIN_SLEEVE]}.",
          f"Secondary, by season start year (research-01 comparison): {c['split_by_start_year']}.",
          *_pb,
          f"Portfolio, all lists incl. 'cycle' (HINDSIGHT-SELECTED): headline sleeve {A['portfolio'].get(MAIN_SLEEVE)}",
          f"Portfolio (core only, all lists incl. 'cycle'): {A['portfolio'].get('core_only')}",
          f"Portfolio (12-month buy-and-hold of the same stock-seasons): {A['portfolio'].get('bh12')}", "",
          "By season (entry month - exit month; all lists incl. 'cycle' (HINDSIGHT-SELECTED); each stock-season with its symbol "
          "is in results.json seasons):", "",
          "| season | " + " | ".join(A["by_season_cols"]) + " |", "|---" * (len(A["by_season_cols"]) + 1) + "|"]
    L += [f"| {k} | " + " | ".join(str(x) for x in row) + " |" for k, row in A["by_season"].items()]
    L += ["", "Sleeve rules compared (all lists incl. 'cycle' (HINDSIGHT-SELECTED); portfolio columns from the all-lists books):", "",
          "| sleeve rule | " + " | ".join(TABLE_COLS) + " | pool trade mean % |", "|---" * (len(TABLE_COLS) + 2) + "|"]
    L += [f"| {rule_label(s).replace('|', '/')} | " + " | ".join(str(x) for x in A["table"][s]) + f" | {H['pool_no_filter'][s].get('mean')} |"
          for s in ALL_SLEEVES]
    L.append("")
    return L


def headline_lines(H):
    hh = H.get("headline") or {}
    L = [f"# Season study ({H['generated_at']})", "",
         f"**Answer to the owner's claim ({hh.get('variant')}; {OWNER_CLAIM}; lead list {hh.get('lead_list_name')}, closed "
         "seasons; details and the after-tax basis below):**"]
    L += [f"- {x['label']}: {x['line']}" for k, x in (hh.get("by_tier") or {}).items() if not k.startswith("today_")] or ["- no closed seasons"]
    L += [f"- {hh.get('timing_verdict')} (lead list, market cap >= Rs 3,000 cr at season start; see Timing check below).",
          f"- Window rule: {(hh.get('window_rule_verdict') or 'not compared').rsplit('-> ', 1)[-1]} (switch test on the lead list, "
          f"WF-S seasons from 2023, >= Rs 3,000 cr at season start: {(hh.get('window_rule_verdict') or 'not compared').rsplit(' -> ', 1)[0]}; "
          "details below).",
          f"- Alongside, NOT the lead ({hh.get('alongside_tier_label')}): " + "; ".join(
              f"{a['label']}: {a['line']}" for a in (hh.get("alongside") or [])) + "." if hh.get("alongside") else
          "- Alongside: no other list in this run.",
          "- Method hindsight: window rule A (the headline), rules B / C and the cycle parameters (grade thresholds, hold range, "
          "score, 25% / 75% margins) were designed in Nov 2026 on today's data and charts (each fit sees only data to M-1).", "",
          f"Stocks loaded: {H['n_stocks']} (union of the cycle / control / broad intraday-study caches; by list "
         f"{H['stocks_by_universe']}; in the neutral lead list {H.get('stocks_neutral_list')}; with a market cap {H['stocks_with_cap'] if H['stocks_with_cap'] is not None else 'n/a (no cap file)'}). "
         f"Seasons decided monthly from Jan {YEARS[0]}. "
         f"Headline sleeve (pre-registered 04:40, before run 1): {MAIN_SLEEVE}. Core bought at the {CORE_ENTRIES['open1']}; sold "
         "at the 15:29 close of the exit month's last session (the month the Cycles tab says the up-leg ends).", "",
         "Frozen before run 2: " + "; ".join(f"{k}: {x}" for k, x in FROZEN.items()), "",
         "Tax: " + AFTER_TAX_NOTE, "",
         f"Data flags: stocks failed {H.get('stocks_failed')}, dropped as too short (< 120 sessions) {H.get('stocks_too_short')}; "
         f"corporate-action nights across data holes (possible real moves scaled away; check against NSE) "
         f"{H.get('ca_nights_across_data_holes')}; " + ", ".join(f"{k} {x}" for k, x in (H.get("data_integrity") or {}).items()
                                                                if k != "note") + ". Per variant: seasons with no exit data "
         "(incl. stock data stopping > " + f"{EXIT_STALE_MAX} sessions before the exit month's end) and flags on closed seasons.", "",
         "Hindsight still in the walk-forward figures: 'cycle'-list stocks were picked from today's Cycles fit and control + "
         "broad excludes today's STRONG stocks (both shown alongside the neutral lead list; see By stock list); window rule A "
         "(the headline), rules B / C and the cycle parameters were designed in Nov 2026 on today's data and charts; "
         "tiers on today's caps favour stocks that rose (headline tiers use the cap at season start); research-01's secondary "
         "rules were ranked on 2015-22 and labelled 'edge' on 2023-26, so their levels are in-sample in every year here.", ""]
    wf = [v for v in H["variants"] if not H["variants"][v].get("look_ahead")]
    for v in wf:
        L += variant_lines(H, v, H["variants"][v])
    if H.get("window_rule_comparison"):
        L += window_rule_lines(H["window_rule_comparison"])
    L += ["# Look-ahead contrast (NOT results: today's Cycles fit applied to past years; never pool with WF figures)", ""]
    for v in H["variants"]:
        if v not in wf:
            L += variant_lines(H, v, H["variants"][v])
    L += ["## Assumptions and limits", ""] + [f"- {a}" for a in H["assumptions"]]
    return "\n".join(L)


FROZEN = {
    "headline variant": "WF-S (walk-forward monthly refit, grade STRONG); WF-SM secondary; LA-* look-ahead contrast only",
    "core buy point": "open1 (first open of the entry month); close1 / cyc / mavg shown",
    "headline sleeve": "mean of the owner's 4 fill-back rules (-2%/-3% x 2/3 sessions), stated by the owner 29 Nov 04:40, "
                       "before run 1 (04:48); -4/-5% fill-back and research-01's 18 rules secondary; run 1's best row is not promoted",
    "unit": "the stock's season (entry month -> exit month), refit monthly on data to the month before",
    "lead universe": "the NEUTRAL random sample (owner, 30 Nov: broad's seeded hash cut over the whole broad pool, drawn "
                     "without today's Cycles grades) leads every headline figure, the k of n, the timing check, the portfolio "
                     "and the window-rule switch test; control + broad (selected on today's fit the other way, L20) and the "
                     "hindsight-picked 'cycle' list are shown alongside, labelled (control + broad led in rounds 1-2)",
    "market cap": "point-in-time cap at season start (today's cap x price ratio), tiers Rs 3,000 / 5,000 / 10,000 cr, "
                  "default view 10,000 cr; today's-cap tiers labelled hindsight",
    "window rule": "A (the owner's live Cycles rule, passed explicitly, whatever CYCLES_WINDOW_RULE says); B and C are "
                   "compared walk-forward on the same monthly decisions (not run in run 1); " + WINDOW_SWITCH_TEST,
    "run 1 seen": "run 1 (code 978e3bec, 29 Nov 04:48, deployed cycles.py 468d52c2, research-01 sleeve, 1-Jan fits, 304 stocks "
                  "incl. 63 under Rs 3,000 cr / no cap) was seen by the owner and reviewers before these choices were frozen",
}


ASSUMPTIONS = [
    "Data flags (L10): an opening jump across a data hole (suspension, missing files) that snaps to a split/bonus factor is "
    "treated as a corporate action and scaled away, so a real -25%/-33%/-50% move over the hole would be hidden: "
    "ca_nights_across_data_holes and each season's ca_across_gap_in_season count them for a check against NSE corporate "
    "actions. Per season: ca_nights_in_season, entry_sessions_late, exit_sessions_short (exit-month sessions after the "
    "stock's last trade: the sale price is that last trade). stocks_too_short: stocks with data but < 120 sessions. The same "
    "ca_events logic produced research-01's prices, so any such night affects its results too (report limit).",
    "WF-* fits have no code-level look-ahead: the decision at the start of month M uses monthly bars to the end of M-1 only "
    f"(cycles.py functions, MIN_YEARS {cy.MIN_YEARS}, >= {MIN_BARS} daily bars before M as in prepare_symbol); a season starts in M "
    "only if that fit's entry month is M, and its exit month is frozen at entry. LA-* variants use today's Cycles fit: LOOK-AHEAD.",
    "Monthly refits give the cycle grade ~12x more chances per stock than one fit a year, so expect more chance STRONG fits "
    "(on random walks the grade alone produced STRONG seasons averaging about -6% core). " + SIM_L14["chance"],
    "Design-level hindsight remains in WF-*: (a) the 'cycle' stock list (and ABB, SCHAEFFLER) was picked from today's Cycles fit, "
    "which graded the 2020-25 seasons; on random-walk data that pick alone added about +3 points a season (8 seeds, -1 to +8): "
    "read by_universe. control + broad (the lead in rounds 1-2) is not selection-free either (L20): 'control' = today's NON-STRONG "
    "stocks of today's >= Rs 3,000 cr screen, matched on today's cap to the cycle stocks, and 'broad' excludes every cycle and control "
    "stock, so no stock that is STRONG and walk-forward-worked today can be in it: stocks whose seasons lasted are under-represented "
    "(that list is biased low if seasons are real; on random walks the effect is about 0, L03), and control's today-cap screen "
    "favours stocks that rose. The 'neutral' list (broad's seeded hash cut applied to the whole broad pool, today's cycle / control "
    "stocks included at the same cut) has neither selection, so it LEADS (owner, 30 Nov): claim cells, timing check, portfolio "
    "and the switch test; it still shares broad's pool filters (listed by Sep 2020, turnover >= Rs 0.5 cr a day today, not an "
    "ETF; survivorship as every list). (b) research-01's rules were ranked on 2015-22 and labelled on 2023-26: their "
    "levels are in-sample in all years; the owner's fill-back rules were stated before any run, and in-season vs out-of-season "
    "and base_mean_across_rules do not depend on a rule choice. (c) cycles.py's grade thresholds, hold range and score, and the window rules (A's timing swap, B, C and their 25% / 75% "
    "margins) were designed in Nov 2026 with today's data and charts: each fit sees only data to M-1, but the choice of method saw "
    "2020-26 (A, the headline and the switch test's default, included). "
    "(d) Market-cap screens on today's caps favour stocks that rose; headline tiers use the point-in-time cap.",
    "Market caps: today's cap from data/market_caps.json; point-in-time cap at season start = today's cap x (close on the session "
    "before the season / last close), i.e. constant share count (dilution, buybacks and demerger share changes ignored). Seasons "
    "under Rs 3,000 cr at start or with no cap are outside every tier result (stocks stay loaded for the calendar, benchmark and pool).",
    "The cycle benchmark (beat rate / excess) is the equal-weight monthly return of the study's loaded stocks (cycles.py uses its "
    "own >= Rs 3,000 cr universe); only months up to M-1 enter a fit. Its stock set is today's (survivorship) and includes the "
    "'cycle' universe, which was picked with today's Cycles grades, so beat/excess can tilt (direction unclear).",
    "Sleeve signals inherit intraday_study's next-session check (research-01 L01): a fall-day buy is dropped if any of the next H "
    "sessions is missing for the stock or opens out of band (treated as a corporate action). This is a small look-ahead that removes "
    "trades followed by a suspension or a > 21.5% gap; sleeve_signals_dropped_next_session_check counts it per primary rule.",
    "Prices: Kite 1-minute candles, split/bonus-adjusted, demergers and out-of-band opens adjusted by intraday_study.ca_events; "
    "dividends are not included (core and buy-and-hold returns are price-only, understated by the dividend yield). Each "
    "history month is adjusted to its own fetch date (the Nov 2026 backfill): a 1:4 / 1:5 / 1:10 bonus that went ex during the "
    "backfill can leave one unadjusted -9/-17/-20% gap at a month boundary, which ca_events cannot tell from a market move; "
    "data_integrity counts such gaps (results.json lists them per stock).",
    "Core: delivery charges on actual buy/sell values + 0.05% slippage a side (liq column: intraday_study's liquidity-scaled "
    "slippage on the entry and exit days). Sleeve: intraday_study D-fall fills, charges and slippage unchanged, Rs 1 lakh a trade "
    "(no compounding); a trade entered in season may finish after the season ends. Fill-back exit = a limit sell at the signal "
    "day's previous close (needs a print through it, as every target), else 15:20 on session 2 / 3 after the buy. The headline "
    "sleeve is the mean of the 4 primary rules, i.e. four Rs 25,000 sub-sleeves, costed as Rs 1 lakh trades (= one of the 4 "
    "rules picked at random with the full Rs 1 lakh). At Rs 25,000 the flat DP charge (Rs 15.34) and the uncapped 0.03% "
    "intraday brokerage cost more: subtract about 0.046 pts per multi-day and 0.024 pts per same-day headline-sleeve trade "
    "(about 0.5 pts a season at 11 trades). Zerodha charges checked 29 Nov 2026 (zerodha.com/charges); NSE IPFT (Rs 0.01 per "
    "crore) is omitted.",
    "Owner's words -> code: 'buy month' = the fitted entry month (main buy: its first open; cyc: its last close, where cycles.py "
    "measures from; mavg: spread over the month); 'till its up cycle ends' = the last session of the exit month (entry + hold), "
    "not the realised peak (known only afterwards); 'another 100000 ... pricing opportunity' = the sleeve, working cash, one "
    "Rs 1 lakh trade at a time, entries from the first session of the entry month (cyc: after the buy) to the end of the exit "
    "month; 'return on the original investment' = core net Rs + sleeve net Rs over Rs 1 lakh, per season, pre-tax. Swing-trading "
    "the core lot itself is NOT tested. Per-stock sums over several seasons and the portfolio are secondary readings.",
    "Core buy point: open1 (main) buys at the first open of the fitted entry month, but cycles.py's window starts at that month's "
    "close (the tab says 'buy by end-<month>') and that month is the tail of the fitted down-leg, so open1 usually starts inside it "
    "(conservative); owner_claim and base_1L_main_by_core_entry give the >100% count for open1, close1, cyc and mavg.",
    "Window rules (cycles.py a807623f, select_best): A = the live tab's rule (headline); B = safest near-best window; C = the "
    "top score. All three see the same table, timing and data to M-1; only the pick differs (never the grade). With an older "
    "cycles.py (no rule argument) only A runs and the comparison says so.",
    "A walk-forward season that would start before the same stock's previous season ends is skipped (counted in skipped).",
    "Statistics: 'k of n > 100%' CIs are Wilson score intervals on n / (two-way stock + start-year design effect; Poisson "
    "bound next to 0 for k = 1-3), so 0 of n still has an upper bound (about 3.8 / (n + 3.8) for independent seasons); they "
    "describe 2019-26's market path, and a boom start year (all stocks up together) widens them (L21). Mean CIs are seeded bootstraps (20261129) by season start year "
    "(only 7-8 clusters: a little too narrow), by stock, and treating seasons as independent (too narrow: seasons share "
    "market months). Seasons of one start year share one market path; no CI here covers a different market regime. The "
    "window-rule switch test's CI part resamples stocks over the one 2023-26 path: a timing pick that happened to pay in "
    "those years on most stocks can pass it (L13 simulation: 10-32% false 'better' per rule with a common yearly shock, vs "
    "2.5% nominal), which is why the owner (30 Nov) also requires the lead in each of the start years 2023, 2024 and 2025 "
    "(L14: false switch 0.7% WF-S / 3.6% WF-SM on random walks, 3.5-10% with a shared yearly market shock; L21 abstract "
    "re-check, B and C each with no edge: 1.7-5.3% per rule, 4.3-10.3% for 'B or C', the verdict's reading). "
    "verdict_approved_only, the uncensored CI and the start-year-block CI are diagnostics.",
    "Stock list = stocks listed today (survivorship: delisted / collapsed stocks are missing; research-01 L16 measured this bias "
    "as large for fall rules).",
    "Tax (all figures pre-tax; rules checked 29 Nov 2026: Income-tax Act 2025 s.196 and s.113, 1961 Act s.111A and s.43(5), "
    "CBDT Circulars 768 and 6/2016). The core is held 4-10 calendar months (first session of the entry month to the last of the "
    "exit month, under 12), so its gain is a short-term capital gain: 20% for sales from 23 Jul 2024 (15% before, i.e. for the "
    "earlier seasons here), plus 4% cess = 20.8%, plus any surcharge (capped at 15% on these gains). Sleeve exits on session "
    "2/3 are delivery sales: STCG at the same rate (or non-speculative business income at slab rates if the trading is treated "
    "as a business). Same-day sleeve exits are speculative business income at slab rates (31.2% at 30% + cess); a speculative "
    "loss is set off only against speculative profit (carried forward up to 4 years), never against the core's gain "
    "(sleeve column pnl_rs_same_day_speculative). FIFO (demat holdings, per account): a delivery sleeve sale is deemed to sell "
    "the oldest (core) shares; within a closed season this only moves gain between the core and sleeve lots, and between tax "
    "years for seasons spanning 31 March; the season's total short-term gain is unchanged because every lot is sold within 12 "
    "months. Same-day exits net off and do not touch the core lot; a separate demat account keeps the lots apart. "
    "With all gains short-term, 100% pre-tax = 79.2% after tax, and 100% after tax needs 126.3% pre-tax (k_gt_126_3_pre_tax; "
    "k_gt_100_after_tax_illustrative taxes core + multi-day sleeve at 20.8%, or 15.6% when the core's sale is before 23 Jul "
    "2024, and same-day sleeve profit at 31.2%, each season alone, no loss set-off). "
    "Comparators: FD interest is taxed at slab rates; 12-month buy-and-hold (sold within 12 months) is also short-term; the "
    "same stock held over the whole span would mostly be long-term (12.5% + cess above Rs 1.25 lakh a year), so the pre-tax "
    "span comparison flatters the seasonal plan.",
    "Open seasons (exit month not finished at the data end) are excluded from the season distributions and kept in the portfolio "
    "(marked to the last close). Seasons with no data in the exit month, or whose stock data stop more than " f"{EXIT_STALE_MAX} sessions before its last session, are counted (no_exit_data) and shown at the last traded "
    "close in core.open1.net_pct_incl_no_exit_data.",
]


def main():
    global MCAP
    t0 = time.monotonic()
    paths, rel = caches()
    if paths is None:
        print("::error::No private-repo access (SECRETS_REPO / SECRETS_REPO_PAT unset): nothing done."); return 1
    MCAP = load_caps(required=rel is not None)
    calendar, unadj_from = calendar_and_unadj(paths)
    print(f"Calendar: {len(calendar)} sessions")
    stocks, failed = load_all(paths, calendar, unadj_from)
    print(f"Stocks loaded: {len(stocks)} ({failed} failed) in {time.monotonic() - t0:.0f}s", flush=True)
    if not stocks:
        raise RuntimeError("no stock data")
    if MCAP is not None:
        print(f"Market caps: {sum(1 for s in stocks if s in MCAP)} of {len(stocks)} stocks have one")
    bench = cy.build_benchmark({s: {"months": st["months"]} for s, st in stocks.items()})
    cal = calendar[calendar >= Y_START]
    seasons, fits, skipped = build_seasons(stocks, cal[-1], bench, cal)
    print("Seasons: " + ", ".join(f"{v.split()[0]} {len(seasons[v])}" for v in FIT_VARIANTS), flush=True)
    if WINDOW_VARIANTS:
        print("Window rules: " + ", ".join(f"{v} {len(seasons[v])}" for v in WINDOW_VARIANTS), flush=True)
    ev = evaluate(stocks, seasons, cal)
    pool, pool_sess = pool_no_filter(stocks)
    dms = decision_months(cal[-1])
    H = {"generated_at": dt.datetime.now(isd.IST).strftime("%Y-%m-%d %H:%M IST"), "n_stocks": len(stocks), "stocks_failed": failed, "stocks_too_short": DATA_FLAGS["too_short"],
         "ca_nights_across_data_holes": sum(st.get("ca_across_gap", 0) for st in stocks.values()),
         "stocks_by_universe": {u: sum(1 for x in stocks.values() if x.get("universe") == u)
                                for u in sorted({x.get("universe") or "?" for x in stocks.values()})},
         "stocks_neutral_list": sum(1 for x in stocks.values() if x.get("neutral")),   # L20 (0 = not built: local run)
         "stocks_with_cap": None if MCAP is None else sum(1 for s in stocks if s in MCAP),
         "tiers_cr": list(TIERS), "default_tier_cr": DEFAULT_TIER, "headline_variant": HEADLINE_VARIANT,
         "frozen_choices": FROZEN, "years": YEARS, "decision_months": [dms[0], dms[-1]],
         "fit_variants": {v: x[0] for v, x in FIT_VARIANTS.items()}, "core_entries": CORE_ENTRIES,
         "main_sleeve": MAIN_SLEEVE, "primary_sleeves": PRIMARY, "run1_main_sleeve": RUN1_MAIN, "sleeves": SLEEVES,
         "capital_rs": CAP, "sleeve_working_cash_rs": CAP, "fd_rate_pct": FD_RATE * 100,
         "costs_pct": {k: round(x * 100, 4) for k, x in isd.COST.items()}, "slippage_pct_side": isd.SLIP * 100,
         "limit_through_pct": isd.THROUGH * 100, "min_bars_for_fit": MIN_BARS, "min_years": cy.MIN_YEARS,
         "skipped": skipped, "data_integrity": data_integrity(stocks),
         "sleeve_signals_dropped_next_session_check": {s: [sum(st["sig"].get(s, [0, 0])[0] for st in stocks.values()),
                                                           sum(st["sig"].get(s, [0, 0])[1] for st in stocks.values())] for s in PRIMARY},
         "sleeve_signals_cols": ["signals_from_Y0", "dropped_by_next_session_check"],
         "units": "All *_pct and dist values are % (12.5 = 12.5%); *_pts are %-points of the original Rs 1 lakh; share_* are "
                  "fractions; *_rs are rupees.",
         "dist_keys": "n, mean, median, p10, p90, worst, best, share_gt_100 (fraction of seasons > 100%), share_pos",
         "assumptions": ASSUMPTIONS, "pool_no_filter": pool, "pool_sessions": pool_sess,
         "monthly_fits_by_year": {y: {g: sum(1 for s in fits for M in dms if M[:4] == str(y) and (fits[s][M] or {}).get("grade") == g)
                                      for g in ("STRONG", "MODERATE", "WEAK", "NONE")}
                                  | {"no_fit": sum(1 for s in fits for M in dms if M[:4] == str(y) and not fits[s][M]),
                                     "entry_signals_STRONG": sum(1 for s in fits for M in dms if M[:4] == str(y) and eligible(fits[s][M], "S")
                                                                 and fits[s][M]["entry"] == int(M[5:]))} for y in YEARS},
         "variants": {}}
    if MCAP is not None:
        ge3 = {s: st for s, st in stocks.items() if (MCAP.get(s) or 0) >= TIERS[0]}
        H["pool_today_ge_3000_cr_hindsight"] = pool_no_filter(ge3)[0] if ge3 else None
    for v in FIT_VARIANTS:
        H["variants"][v] = aggregate(v, ev[v], cal)
    W = window_rule_comparison(stocks, seasons, fits, cal[-1])
    wrec = W.pop("records")
    H["window_rule_comparison"] = W
    hv = H["variants"][HEADLINE_VARIANT].get("claim_by_tier_and_list") or {}
    hA = H["variants"][HEADLINE_VARIANT]
    lk0 = lead_key()
    pit0 = next(((k, x) for k, x in hv.items() if not k.startswith("today_")), None)   # default view (10,000 cr) or untiered
    lb0 = hA.get("portfolio_lead_books") or {}
    H["headline"] = {"question": OWNER_CLAIM,
                     "by_tier": {k: {"label": x["label"], "line": cell_text(x["lists"].get(lk0)),
                                     **{lk: c for lk, c in x["lists"].items()}} for k, x in hv.items()},
                     "timing_verdict": timing_verdict((hA.get("timing_check") or {}).get(lk0)),
                     "lead_list": lk0, "lead_list_name": lead_name(),
                     "lead_list_note": ("owner 30 Nov: the neutral random sample leads every headline figure and the window-rule "
                                        "switch test; control + broad and the hindsight-picked 'cycle' list are shown alongside"
                                        if NEUTRAL else "FALLBACK: the neutral list was not built in this run; control + broad leads"),
                     "alongside_tier_label": pit0[1]["label"] if pit0 else None,
                     "alongside": [{"list": lk, "label": c.get("label"), "line": cell_text(c)}
                                   for lk, c in (pit0[1]["lists"].items() if pit0 else ())
                                   if lk in ("all_except_cycle", "cycle") and lk != lk0],
                     "after_tax": AFTER_TAX_NOTE, "variant": HEADLINE_VARIANT,
                     "portfolio_lead": {"books": lb0, **{k: (hA.get("portfolio") or {}).get(b) for k, b in lb0.items()
                                                         if k != "lead_list"}},
                     "method_hindsight": ("window rule A (the headline and the switch test's default), rules B / C and the cycle "
                                          "parameters (grade thresholds, hold range, score, 25% / 75% margins) were designed in "
                                          "Nov 2026 on today's data and charts; each fit sees only data to M-1 (L20)"),
                     "timing_check": hA.get("timing_check"),
                     "data_flags": {"stocks_failed": failed, "stocks_too_short": DATA_FLAGS["too_short"],
                                    "ca_nights_across_data_holes": H["ca_nights_across_data_holes"],
                                    "seasons_no_exit_data": hA.get("seasons_no_exit_data"),
                                    "closed_season_flags": hA.get("data_flags_closed")},
                     "window_rule_verdict": W.get("verdict")}
    # fits kept in results.json: the monthly decisions that were entry signals (eligible SM, entry month = M)
    # (window-rule B / C picks of those decisions are kept only where they differ from A)
    fits_out = {}
    for s_, d in fits.items():
        for M, f in d.items():
            alt = {r: a for r, a in ((f or {}).get("alt_rules") or {}).items() if (a["entry"], a["hold"]) != (f["entry"], f["hold"])}
            sig = eligible(f, "SM") and f["entry"] == int(M[5:])
            asig = {r: a for r, a in alt.items() if eligible(a, "SM") and a["entry"] == int(M[5:])}
            if sig or asig:
                g_ = {k: x for k, x in f.items() if k != "alt_rules"}
                if asig:
                    g_["alt_rules_differing"] = asig
                fits_out.setdefault(s_, {})[M] = g_
    res = dict(H, seasons={v: ev[v]["recs"] for v in FIT_VARIANTS}, window_rule_seasons=wrec, sleeve_cols=SLEEVE_COLS,
               core_cols=["gross_pct", "net_pct", "net_liq_pct"], bh12_cols=["net_pct", "until", "complete"],
               fits=fits_out,
               stocks={s: {"from": str(st["days"][0]), "to": str(st["days"][-1]), "days": int(len(st["days"])),
                           "ca_events": st["ca_events"], "ca_across_gap": st.get("ca_across_gap", 0), "ca_suspect": st.get("ca_suspect"), "universe": st.get("universe"), "neutral": bool(st.get("neutral")),
                           "cap_today_cr": None if MCAP is None else MCAP.get(s)} for s, st in stocks.items()})
    md = headline_lines(H)
    out_local = os.environ.get("SEASON_OUT")
    def put(name, data, msg):
        if out_local:
            os.makedirs(out_local, exist_ok=True)
            with open(os.path.join(out_local, name), "wb") as f:
                f.write(data)
        if rel is not None:
            rel.priv.put_bytes(f"{OUT_DIR}/{name}", data, msg)
    rj, hj = isd.to_json(res), isd.to_json(H)
    put("results.json", rj, "season study: results")
    put("headline.json", hj, "season study: headline")
    put("summary.md", md.encode(), "season study: summary")
    print(f"results.json {len(rj) / 1e6:.1f} MB, headline.json {len(hj) / 1e3:.0f} KB; done in {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                       # public log: no exception messages
        import traceback
        for fr in traceback.extract_tb(e.__traceback__):
            print(f"  at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}")
        cause = f" (caused by {type(e.__cause__).__name__})" if e.__cause__ is not None else ""
        print(f"::error::{type(e).__name__}{cause}; message withheld from the public log")
        sys.exit(1)
