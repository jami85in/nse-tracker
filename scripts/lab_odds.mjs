#!/usr/bin/env node
/* Trade Lab: tonight's Time Machine odds for the stocks worth a look.
 *
 * Candidates: the daily scan's squeeze, countertrend and watchlist stocks; Strong
 * Cycles stocks in their buy window, buy-soon or in season; and the held symbols
 * (HUF and family files, symbols only). For each one, from the public daily bars
 * (data/backtest/raw_ohlc), with the Cycles split/bonus factors applied:
 *   - 10,000 replays of the next N sessions (lab/engine.js simulate),
 *   - the real record of the same target/stop on past sessions, for "any day" and
 *     for each entry rule that fires on the latest bar (lab/engine.js history).
 * Writes data/lab/odds_latest.json. Reads public files only; writes nothing else.
 * Usage: node scripts/lab_odds.mjs [--target 5] [--stop 3] [--sessions 5]
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const ROOT = process.cwd();
const E = require(path.join(ROOT, "lab", "engine.js"));

const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? +args[i + 1] : d; };
const PLAN = { targetPct: arg("--target", 5), stopPct: arg("--stop", 3), horizon: arg("--sessions", 5), replays: 10000, seed: 19, lookback: 250, block: 3 };
const REF_VALUE = 100000;                       // costs for a Rs 1 lakh position
const STALE_DAYS = 7;                            // skip a stock whose last bar is this many days older than the newest

const readJSON = (p, d = null) => { try { return JSON.parse(readFileSync(path.join(ROOT, p), "utf8")); } catch { return d; } };

const scan = readJSON("data/scan_latest.json", {});
const cycles = readJSON("data/cycles/summary.json", { stocks: [] });
const caps = (readJSON("data/market_caps.json", {}) || {}).caps || {};
const huf = Object.keys((readJSON("data/zerodha_holdings.json", {}) || {}).holdings || {});
const fam = Object.keys((readJSON("data/family_holdings.json", {}) || {}).holdings || {});

const cand = new Map();
const tag = (sym, t) => {
  sym = String(sym || "").trim().toUpperCase().replace(/-(SM|ST|BE|BZ|E1)$/, "");
  if (!sym) return;
  if (!cand.has(sym)) cand.set(sym, new Set());
  cand.get(sym).add(t);
};
for (const [key, t] of [["squeeze_stocks", "scan:squeeze"], ["countertrend_stocks", "scan:countertrend"], ["watchlist_stocks", "scan:watchlist"]])
  for (const s of scan[key] || []) tag(s.symbol, t);
const cyc = new Map();
for (const s of cycles.stocks || []) {
  cyc.set(s.symbol, s);
  if (s.grade === "STRONG" && ["BUY_WINDOW", "BUY_SOON", "IN_SEASON"].includes(s.phase)) tag(s.symbol, "cycles:strong");
}
for (const s of huf) tag(s, "held:huf");
for (const s of fam) tag(s, "held:family");

const results = [], skipped = [];
let newest = "";
const rows = [];
for (const [sym, tags] of cand) {
  const raw = readJSON(`data/backtest/raw_ohlc/${sym}.json`);
  if (!Array.isArray(raw) || !raw.length) { skipped.push({ symbol: sym, why: "no daily bars" }); continue; }
  const cfile = cyc.has(sym) ? readJSON(`data/cycles/${sym}.json`, {}) : {};
  const prep = E.prepare(raw, (cfile && cfile.corporate_actions) || []);
  if (prep.to && prep.to > newest) newest = prep.to;
  rows.push({ sym, tags, prep });
}
const ageDays = (a, b) => (Date.parse(b) - Date.parse(a)) / 86400000;
for (const { sym, tags, prep } of rows) {
  if (!prep.bars.length) { skipped.push({ symbol: sym, why: "no clean bars" }); continue; }
  if (ageDays(prep.to, newest) > STALE_DAYS) { skipped.push({ symbol: sym, why: `last bar ${prep.to}` }); continue; }
  const entry = prep.bars[prep.bars.length - 1].c;
  const cost = E.costFraction(REF_VALUE);
  const mc = E.simulate(prep, Object.assign({ entry, costFraction: cost }, PLAN));
  if (mc.error) { skipped.push({ symbol: sym, why: mc.error }); continue; }
  const hp = Object.assign({ costFraction: cost }, PLAN);
  const hAny = E.history(prep, Object.assign({ rule: "any" }, hp));
  const firing = E.firingToday(prep);
  const rules = {};
  for (const r of firing) {
    const h = E.history(prep, Object.assign({ rule: r }, hp));
    rules[r] = slimHist(h);
  }
  // the rule that best describes today's setup: a firing rule with the most trades, else "any"
  const best = firing.map((r) => [r, rules[r]]).filter(([, h]) => h.trades >= 1).sort((a, b) => b[1].trades - a[1].trades)[0];
  const hMain = best ? E.history(prep, Object.assign({ rule: best[0] }, hp)) : hAny;
  const c = cyc.get(sym);
  results.push({
    symbol: sym,
    tags: [...tags].sort(),
    mcap_cr: caps[sym] ? caps[sym].mcap_cr : c ? c.mcap_cr : null,
    last_date: prep.to, entry: round(entry, 2), history_from: prep.from, notes: prep.notes,
    cycle: c ? { grade: c.grade, phase: c.phase, wf_worked: c.wf_worked } : null,
    firing,
    mc: { pTarget: r4(mc.pTarget), pStop: r4(mc.pStop), pNeither: r4(mc.pNeither), meanNet: r4(mc.meanNet), medianNet: r4(mc.medianNet),
          p10Net: r4(mc.p10Net), p90Net: r4(mc.p90Net), ambiguousShare: r4(mc.ambiguousShare), pool: mc.lookback },
    any: slimHist(hAny),
    rules,
    // no `verdict` field: the replay figure is published as a number only (owner's decision of 18 Dec 2026)
    verdict_rule: best ? best[0] : "any",      // the rule whose past trades the page shows for this stock
  });
}
// Order: number of past trades on record (the ones the page shows for the stock), most first, then symbol.
// Not by the replay average, which did not predict later results (review L24).
const pastTrades = (s) => ((s.verdict_rule !== "any" && s.rules[s.verdict_rule]) || s.any || {}).trades || 0;
results.sort((a, b) => pastTrades(b) - pastTrades(a) || a.symbol.localeCompare(b.symbol));

function slimHist(h) {
  if (!h || h.error) return { error: h ? h.error : "none" };
  const yrs = {};
  for (const [y, v] of Object.entries(h.years)) yrs[y] = { n: v.trades, t: v.target, s: v.stop, avg: r4(v.avgNet) };
  return { trades: h.trades, pTarget: r4(h.pTarget), pStop: r4(h.pStop), avgNet: r4(h.avgNet),
           last12m: { trades: h.last12m.trades, pTarget: r4(h.last12m.pTarget), avgNet: r4(h.last12m.avgNet) }, years: yrs };
}
function r4(x) { return x == null || !isFinite(x) ? null : Math.round(x * 10000) / 10000; }
function round(x, d) { const m = 10 ** d; return Math.round(x * m) / m; }

const out = {
  generated_at: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
  data_date: newest,
  scan_time: scan.scan_time || null,
  cycles_as_of: cycles.as_of || null,
  regime: scan.market_regime || null,
  plan: { targetPct: PLAN.targetPct, stopPct: PLAN.stopPct, sessions: PLAN.horizon, replays: PLAN.replays, seed: PLAN.seed,
          pool_sessions: PLAN.lookback, block: PLAN.block, cost_ref_value: REF_VALUE, cost_fraction: r4(E.costFraction(REF_VALUE) * 1) },
  charges: E.CHARGES,
  method: "Replays: the next sessions are rebuilt 10,000 times from blocks of 3 real daily bars drawn from the stock's last 250 clean sessions. " +
          "Real record: entry at the close on every session the rule fired, one trade at a time. Both: a day that touches stop and target counts as stop; " +
          "an open beyond either exits at the open; results after Zerodha delivery charges on a Rs 1 lakh position. A simulation, not a prediction.",
  counts: { candidates: cand.size, scored: results.length, skipped: skipped.length },
  stocks: results,
  skipped,
};
mkdirSync(path.join(ROOT, "data", "lab"), { recursive: true });
const dest = path.join(ROOT, "data", "lab", "odds_latest.json");
// Same inputs as the file already there? Then leave it alone (no new commit for nothing).
const prev = readJSON("data/lab/odds_latest.json");
const strip = (o) => JSON.stringify(Object.assign({}, o, { generated_at: null }));
if (prev && strip(prev) === strip(JSON.parse(JSON.stringify(out)))) {
  console.log(`Trade Lab odds: unchanged (data to ${newest}); file left as it was.`);
  process.exit(0);
}
writeFileSync(dest + ".tmp", JSON.stringify(out));
renameSync(dest + ".tmp", dest);
console.log(`Trade Lab odds: ${results.length} scored, ${skipped.length} skipped, data to ${newest}.`);
