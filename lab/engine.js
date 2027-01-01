/* Trade Lab engine — shared by lab.html (browser) and scripts/lab_odds.mjs (node).
 * Public file: holds no trade data, no keys, no account figures.
 *
 * What it does
 *  - costs:   Zerodha equity-delivery charges for one buy + one sell.
 *  - prepare: cleans a stock's daily bars, applies known split/bonus factors and
 *             cuts the history at any other split-like gap it cannot explain.
 *  - simulate (Time Machine): replays the next N sessions many times from the
 *             stock's own recent daily bars (block bootstrap) and counts how often
 *             the target is reached before the stop.
 *  - history: runs the same target/stop rule on every past session where an
 *             entry rule fired (non-overlapping trades), on the real bars.
 *  - size / riskCheck: position size per account from a maximum loss, and a
 *             PASS / CAUTION / BLOCK check with reasons.
 *
 * Long trades only. A simulation, not a prediction. Not investment advice.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.LabEngine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /* ---------- charges (zerodha.com/charges, read 3 Dec 2026) ---------- */
  const CHARGES = {
    as_of: "2026-12-03",
    source: "zerodha.com/charges (equity delivery)",
    brokerage: 0,
    stt: 0.001,                                  // 0.1% on buy and on sell
    txn: { NSE: 0.0000307, BSE: 0.0000375 },     // exchange transaction charges
    sebi: 10 / 1e7,                              // Rs 10 per crore
    ipft: 0.01 / 1e7,                            // Rs 0.01 per crore (NSE), GST applies
    gst: 0.18,                                   // on brokerage + SEBI + transaction (+ IPFT)
    stamp: 0.00015,                              // 0.015% on the buy side
    dp: 15.34,                                   // per scrip, on the sell side
  };

  /* Stock futures, one executed order a side (zerodha.com/charges, read 1 Jan 2027). Chosen with exch "NFO". */
  const FUT = { brokPct: 0.0003, brokCap: 20, stt: 0.0005, txn: 0.0000183, stamp: 0.00002 };   // STT on the sell side, stamp on the buy side

  function legCharges(value, side, exch) {
    const v = Math.max(0, +value || 0);
    if (exch === "NFO") {
      const brokerage = Math.min(FUT.brokCap, v * FUT.brokPct), txn = v * FUT.txn, sebi = v * CHARGES.sebi;
      const stt = side === "sell" ? Math.round(v * FUT.stt) : 0, stamp = side === "buy" ? v * FUT.stamp : 0;
      const gst = CHARGES.gst * (brokerage + txn + sebi);
      return { brokerage, stt, txn, sebi, gst, stamp, total: brokerage + stt + txn + sebi + gst + stamp };
    }
    const t = CHARGES.txn[exch] != null ? CHARGES.txn[exch] : CHARGES.txn.NSE;
    const stt = Math.round(v * CHARGES.stt);     // contract notes round STT to the rupee
    const txn = v * t, sebi = v * CHARGES.sebi, ipft = v * CHARGES.ipft;
    const gst = CHARGES.gst * (CHARGES.brokerage + txn + sebi + ipft);
    const stamp = side === "buy" ? v * CHARGES.stamp : 0;
    const dp = side === "sell" && v > 0 ? CHARGES.dp : 0;
    const total = stt + txn + sebi + ipft + gst + stamp + dp;
    return { stt, txn, sebi, ipft, gst, stamp, dp, total };
  }

  function roundTrip(buyPrice, sellPrice, qty, exch) {
    const buy = legCharges(buyPrice * qty, "buy", exch);
    const sell = legCharges(sellPrice * qty, "sell", exch);
    return { buy: buy.total, sell: sell.total, total: buy.total + sell.total };
  }

  /* Round-trip charges as a fraction of the buy value, for a position of `value` rupees. */
  function costFraction(value, exch) {
    const v = Math.max(1, +value || 100000);
    return roundTrip(1, 1, v, exch).total / v;
  }

  /* ---------- random numbers (seeded, so a run can be repeated) ---------- */
  function rng(seed) {
    let a = (seed >>> 0) || 19;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------- bars ---------- */
  const BREAK_LOW = 0.7, BREAK_HIGH = 1.45;      // a one-day move beyond this is treated as a split/bonus

  // opts.raw: keep the bars exactly as traded (no factors, no cut) — for judging paper trades
  function prepare(raw, corporateActions, opts) {
    const notes = [];
    const rawMode = !!(opts && opts.raw);
    const byDate = new Map();
    for (const b of raw || []) {
      const d = String(b.date || b.d || "").slice(0, 10);
      const o = +b.open, h = +b.high, l = +b.low, c = +b.close;
      if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) continue;
      if (!(o > 0 && h > 0 && l > 0 && c > 0)) continue;
      byDate.set(d, { d, o, h: Math.max(o, h, l, c), l: Math.min(o, h, l, c), c });
    }
    let bars = [...byDate.values()].sort((x, y) => (x.d < y.d ? -1 : x.d > y.d ? 1 : 0));
    const dropped = (raw || []).length - bars.length;
    if (dropped > 0) notes.push(`${dropped} bad or duplicate bar(s) ignored`);

    // Known corporate actions: multiply every bar BEFORE the ex-date by the factor.
    const acts = rawMode ? [] : (corporateActions || [])
      .filter((a) => a && /^\d{4}-\d{2}-\d{2}/.test(a.date || "") && +a.factor > 0 && +a.factor !== 1)
      .map((a) => ({ date: String(a.date).slice(0, 10), factor: +a.factor }));
    for (const a of acts) {
      let n = 0;
      for (const b of bars) {
        if (b.d < a.date) { b.o *= a.factor; b.h *= a.factor; b.l *= a.factor; b.c *= a.factor; n++; }
      }
      if (n) notes.push(`adjusted for corporate action on ${a.date} (factor ${a.factor})`);
    }

    // Any remaining split-like gap: keep only the bars after the last one.
    let cutAt = -1, cutDate = null;
    for (let i = 1; i < bars.length; i++) {
      const pc = bars[i - 1].c;
      const r1 = bars[i].o / pc, r2 = bars[i].c / pc;
      if (Math.min(r1, r2) < BREAK_LOW || Math.max(r1, r2) > BREAK_HIGH) { cutAt = i; cutDate = bars[i].d; }
    }
    if (!rawMode) {
      // A day where open, high, low and close all sit ~15%+ below the previous close and within 2% of
      // each other may be an unadjusted bonus (or a locked lower circuit): say so, don't guess.
      for (let i = Math.max(1, cutAt); i < bars.length; i++) {
        const pc = bars[i - 1].c, r = [bars[i].o, bars[i].h, bars[i].l, bars[i].c].map((v) => v / pc);
        const lo = Math.min(...r), hi = Math.max(...r);
        if (hi < 0.85 && hi / lo - 1 <= 0.02) notes.push(`${bars[i].d}: every price about ${Math.round((1 - hi) * 100)}% below the day before — a locked lower circuit, or a bonus the data has not adjusted for`);
      }
    }
    if (cutAt > 0 && !rawMode) {
      notes.push(`history before ${cutDate} dropped (one-day gap that looks like a split or bonus)`);
      bars = bars.slice(cutAt);
    }
    return { bars, from: bars.length ? bars[0].d : null, to: bars.length ? bars[bars.length - 1].d : null, cut: cutDate, notes };
  }

  /* ---------- one bar against the plan (long) ---------- */
  // Returns null if the trade is still open after this bar, else {px, how, amb}.
  function exitOnBar(b, target, stop) {
    if (b.o <= stop) return { px: b.o, how: "stop", gap: true };          // opened through the stop
    if (b.o >= target) return { px: b.o, how: "target", gap: true };      // opened above the target
    const hitS = b.l <= stop, hitT = b.h >= target;
    if (hitS && hitT) return { px: stop, how: "stop", amb: true };        // both inside one day: assume stop first
    if (hitS) return { px: stop, how: "stop" };
    if (hitT) return { px: target, how: "target" };
    return null;
  }

  function pctile(sorted, q) {
    if (!sorted.length) return null;
    const i = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
    return sorted[i];
  }

  function checkPlan(p) {
    const e = +p.entry, t = +p.targetPct, s = +p.stopPct, n = +p.horizon;
    if (!(e > 0)) return "entry price must be above zero";
    if (!(t > 0 && t <= 100)) return "target % must be between 0 and 100";
    if (!(s > 0 && s < 100)) return "stop % must be between 0 and 100";
    if (!(n >= 1 && n <= 60 && Math.floor(n) === n)) return "sessions must be a whole number from 1 to 60";
    return null;
  }

  /* ---------- Time Machine: block-bootstrap replays ---------- */
  function simulate(prepared, plan) {
    const err = checkPlan(plan);
    if (err) return { error: err };
    const bars = prepared.bars || [];
    const lookback = plan.lookback === "all" ? bars.length - 1 : Math.max(20, +plan.lookback || 250);
    const start = Math.max(1, bars.length - lookback);
    const pool = [];
    for (let i = start; i < bars.length; i++) {
      const pc = bars[i - 1].c, b = bars[i];
      pool.push([b.o / pc, b.h / pc, b.l / pc, b.c / pc]);
    }
    if (pool.length < 60) return { error: `only ${pool.length} clean sessions to learn from (need 60)` };

    const replays = Math.min(100000, Math.max(100, +plan.replays || 10000));
    const block = Math.max(1, Math.min(10, +plan.block || 3));
    const N = +plan.horizon, entry = +plan.entry;
    const target = entry * (1 + plan.targetPct / 100), stop = entry * (1 - plan.stopPct / 100);
    const cost = plan.costFraction != null ? +plan.costFraction : costFraction(100000);
    const rand = rng(plan.seed != null ? plan.seed : 19);

    let nT = 0, nS = 0, nN = 0, nAmb = 0, nGap = 0;
    const nets = new Float64Array(replays);
    const daysToExit = { target: new Array(N).fill(0), stop: new Array(N).fill(0) };
    const closes = Array.from({ length: N }, () => new Float64Array(replays));   // unconstrained path, for the fan chart
    for (let r = 0; r < replays; r++) {
      let pc = entry, out = null, k = 0, pos = 0;
      for (let d = 0; d < N; d++) {
        if (k === 0) { pos = Math.floor(rand() * pool.length); k = block; }
        const q = pool[pos]; pos = (pos + 1) % pool.length; k--;
        const b = { o: pc * q[0], h: pc * q[1], l: pc * q[2], c: pc * q[3] };
        if (!out) {
          const x = exitOnBar(b, target, stop);
          if (x) { out = x; daysToExit[x.how][d]++; }
        }
        closes[d][r] = b.c / entry - 1;
        pc = b.c;
      }
      let px;
      if (out) {
        px = out.px;
        if (out.how === "target") nT++; else nS++;
        if (out.amb) nAmb++;
        if (out.gap) nGap++;
      } else { px = pc; nN++; }
      nets[r] = px / entry - 1 - cost;
    }
    const sorted = Array.from(nets).sort((a, b) => a - b);
    let sum = 0; for (const v of sorted) sum += v;
    const fan = closes.map((arr) => {
      const s = Array.from(arr).sort((a, b) => a - b);
      return [0.1, 0.25, 0.5, 0.75, 0.9].map((q) => pctile(s, q));
    });
    // histogram of net results (24 bins between p1 and p99)
    const lo = pctile(sorted, 0.01), hi = pctile(sorted, 0.99);
    const bins = new Array(24).fill(0), w = (hi - lo) / 24 || 1e-9;
    for (const v of sorted) bins[Math.min(23, Math.max(0, Math.floor((v - lo) / w)))]++;
    return {
      replays, block, lookback: pool.length, seed: plan.seed != null ? plan.seed : 19,
      entry, target, stop, horizon: N, cost,
      pTarget: nT / replays, pStop: nS / replays, pNeither: nN / replays,
      ambiguousShare: nS ? nAmb / nS : 0, gapShare: (nT + nS) ? nGap / (nT + nS) : 0,
      meanNet: sum / replays, medianNet: pctile(sorted, 0.5), p10Net: pctile(sorted, 0.1), p90Net: pctile(sorted, 0.9),
      winNet: sorted.filter((v) => v > 0).length / replays,
      daysToExit, fan, hist: { lo, hi, bins },
      poolFrom: bars[start].d, poolTo: bars[bars.length - 1].d,
    };
  }

  /* ---------- entry rules for the history replay ---------- */
  const RULES = {
    any: { label: "Any day (base rate)", fires: () => true },
    dip3: { label: "Fell 3%+ today", fires: (b, i) => i >= 1 && b[i].c / b[i - 1].c - 1 <= -0.03 },
    fall3d5: { label: "Fell 5%+ in 3 sessions", fires: (b, i) => i >= 3 && b[i].c / b[i - 3].c - 1 <= -0.05 },
    breakout20: { label: "20-day closing high", fires: (b, i) => i >= 20 && b[i].c > maxClose(b, i - 20, i) },
    breakout55: { label: "55-day closing high", fires: (b, i) => i >= 55 && b[i].c > maxClose(b, i - 55, i) },
    high52: { label: "New 52-week high", fires: (b, i) => i >= 250 && b[i].c > maxHigh(b, i - 250, i) },
  };
  function maxClose(b, from, to) { let m = -Infinity; for (let j = from; j < to; j++) if (b[j].c > m) m = b[j].c; return m; }
  function maxHigh(b, from, to) { let m = -Infinity; for (let j = from; j < to; j++) if (b[j].h > m) m = b[j].h; return m; }

  function firingToday(prepared) {
    const b = prepared.bars || [], i = b.length - 1;
    if (i < 1) return [];
    return Object.keys(RULES).filter((k) => k !== "any" && RULES[k].fires(b, i));
  }

  function emptyTally() { return { trades: 0, target: 0, stop: 0, neither: 0, ambiguous: 0, sumNet: 0 }; }
  function finishTally(t) {
    const n = t.trades;
    return {
      trades: n, target: t.target, stop: t.stop, neither: t.neither, ambiguous: t.ambiguous,
      pTarget: n ? t.target / n : null, pStop: n ? t.stop / n : null, pNeither: n ? t.neither / n : null,
      avgNet: n ? t.sumNet / n : null,
    };
  }

  /* Real record: enter at the close of every session where the rule fired (skipping
     sessions while a trade is still open), walk the next N real sessions. */
  function history(prepared, plan) {
    const err = checkPlan(Object.assign({ entry: 1 }, plan));
    if (err) return { error: err };
    const rule = RULES[plan.rule || "any"];
    if (!rule) return { error: `unknown rule ${plan.rule}` };
    const b = prepared.bars || [], N = +plan.horizon;
    const cost = plan.costFraction != null ? +plan.costFraction : costFraction(100000);
    const all = emptyTally(), byYear = {}, recent = emptyTally();
    const lastDate = b.length ? b[b.length - 1].d : null;
    const cutoff = lastDate ? shiftYear(lastDate, -1) : null;
    let fired = 0, i = 0;
    const trades = [];
    while (i < b.length - 1) {
      if (!rule.fires(b, i)) { i++; continue; }
      fired++;
      const entry = b[i].c, target = entry * (1 + plan.targetPct / 100), stop = entry * (1 - plan.stopPct / 100);
      let out = null, j = i + 1;
      for (; j <= i + N && j < b.length; j++) { out = exitOnBar(b[j], target, stop); if (out) break; }
      if (!out && i + N >= b.length) break;                  // not enough sessions left to judge: stop here
      let px, how;
      if (out) { px = out.px; how = out.how; } else { j = i + N; px = b[j].c; how = "neither"; }
      const net = px / entry - 1 - cost;
      const yr = b[i].d.slice(0, 4);
      for (const t of [all, (byYear[yr] = byYear[yr] || emptyTally()), b[i].d > cutoff ? recent : null]) {
        if (!t) continue;
        t.trades++; t[how]++; t.sumNet += net; if (out && out.amb) t.ambiguous++;
      }
      trades.push({ d: b[i].d, how, net });
      i = j;                                                  // next entry no earlier than the close of the exit day
    }
    const years = {};
    for (const y of Object.keys(byYear).sort()) years[y] = finishTally(byYear[y]);
    return Object.assign(finishTally(all), {
      rule: plan.rule || "any", label: rule.label, fired, years, last12m: finishTally(recent),
      from: b.length ? b[0].d : null, to: lastDate, lastTrades: trades.slice(-8),
    });
  }

  function shiftYear(d, n) { return String(+d.slice(0, 4) + n) + d.slice(4); }

  /* ---------- sizing ---------- */
  // plan: {entry, stop, target, exch}; acct: {capital, riskPct, maxPosPct}
  function size(plan, acct) {
    const entry = +plan.entry, stop = +plan.stop, target = +plan.target, exch = plan.exch || "NSE";
    const capital = +acct.capital || 0, riskPct = +acct.riskPct || 0, maxPosPct = +acct.maxPosPct || 0;
    const res = { qty: 0, value: 0, lossAtStop: 0, gainAtTarget: 0, rr: null, limitedBy: null, maxLoss: capital * riskPct / 100, error: null };
    if (!(entry > 0 && stop > 0 && target > 0)) { res.error = "entry, stop and target must be above zero"; return res; }
    if (!(stop < entry && target > entry)) { res.error = "stop must be below entry and target above it"; return res; }
    if (!(capital > 0 && riskPct > 0 && maxPosPct > 0)) { res.error = "set capital, risk % and max position % for this account"; return res; }
    if (capital > 1e11) { res.error = "capital looks too large: check the number of zeros"; return res; }
    const lossFor = (q) => q * (entry - stop) + roundTrip(entry, stop, q, exch).total;
    const posCap = capital * maxPosPct / 100;
    // largest q in [0, hi] with f(q) <= limit (f rises with q)
    const largest = (f, limit, hi) => { let lo = 0; hi = Math.max(0, Math.floor(hi)); while (lo < hi) { const m = Math.floor((lo + hi + 1) / 2); if (f(m) <= limit) lo = m; else hi = m - 1; } return lo; };
    const qRisk = largest(lossFor, res.maxLoss, res.maxLoss / (entry - stop));
    const qPos = largest((q) => q * entry + legCharges(q * entry, "buy", exch).total, posCap, posCap / entry);
    const qty = Math.max(0, Math.min(qRisk, qPos));
    res.limitedBy = qty === 0 ? (qRisk === 0 ? "risk" : "position") : qRisk <= qPos ? "risk" : "position";
    res.qty = qty;
    if (qty > 0) {
      res.value = qty * entry;
      res.lossAtStop = lossFor(qty);
      res.gainAtTarget = qty * (target - entry) - roundTrip(entry, target, qty, exch).total;
      res.costsAtTarget = roundTrip(entry, target, qty, exch).total;
      res.rr = res.lossAtStop > 0 ? res.gainAtTarget / res.lossAtStop : null;
      res.positionPct = res.value / capital * 100;
    }
    return res;
  }

  // Stock futures: whole lots. The cap on position size applies to the margin, the money actually blocked; the loss is
  // on the full contract. plan: size()'s plus lot and marginPct (% of contract value). Long only.
  function sizeFut(plan, acct) {
    const res = size(Object.assign({}, plan, { exch: "NFO" }), acct);       // its checks on prices and limits
    const lot = +plan.lot || 0, m = +plan.marginPct || 0, entry = +plan.entry, stop = +plan.stop, target = +plan.target;
    Object.assign(res, { fut: true, capital: +acct.capital || 0, lot, lots: 0, qty: 0, value: 0, lossAtStop: 0, gainAtTarget: 0, rr: null, limitedBy: null });
    if (res.error) return res;
    if (!(Number.isInteger(lot) && lot > 0)) { res.error = "no lot size for this stock: it has no futures on the list"; return res; }
    if (!(m > 0 && m <= 100)) { res.error = "enter the margin %, from your Kite order window"; return res; }
    const lossFor = (n) => n * lot * (entry - stop) + roundTrip(entry, stop, n * lot, "NFO").total;
    const capital = +acct.capital, posCap = capital * acct.maxPosPct / 100;
    res.lotValue = lot * entry; res.lotMargin = res.lotValue * m / 100; res.lotLoss = lossFor(1); res.posCap = posCap;
    const nPos = Math.floor(posCap / res.lotMargin + 1e-9);
    let nRisk = Math.min(nPos + 1, Math.floor(res.maxLoss / (lot * (entry - stop))));     // no need to count past the margin cap
    while (nRisk > 0 && lossFor(nRisk) > res.maxLoss) nRisk--;
    const lots = Math.min(nRisk, nPos), qty = lots * lot;
    res.limitedBy = nRisk <= nPos ? "risk" : "position";
    if (lots > 0) {
      res.lots = lots; res.qty = qty; res.value = qty * entry; res.margin = lots * res.lotMargin;
      res.lossAtStop = lossFor(lots);
      res.costsAtTarget = roundTrip(entry, target, qty, "NFO").total;
      res.gainAtTarget = qty * (target - entry) - res.costsAtTarget;
      res.rr = res.gainAtTarget / res.lossAtStop;
      res.positionPct = res.margin / capital * 100;
      res.gapLoss = qty * entry * 0.1 + roundTrip(entry, entry * 0.9, qty, "NFO").total;     // opens 10% lower, straight past the stop
    }
    return res;
  }

  /* ---------- risk check ---------- */
  // ctx: {sizing, mc, hist, settings:{minRR, minMcapCr, maxOpen}, openCount, held, cycle, regime, mcapCr}
  function riskCheck(ctx) {
    const s = Object.assign({ minRR: 1.3, minMcapCr: 3000, maxOpen: 8 }, ctx.settings || {});
    const checks = [];
    const add = (status, id, text) => checks.push({ status, id, text });
    const z = ctx.sizing || {};
    const inr = (x) => "Rs " + Math.round(x).toLocaleString("en-IN");
    if (z.error) add("BLOCK", "plan", z.error);
    else if (z.fut && z.lots < 1) add("BLOCK", "size", z.limitedBy === "position"
      ? `one lot needs ${inr(z.lotMargin)} margin, above your max position of ${inr(z.posCap)}`
      : `one lot loses ${inr(z.lotLoss)} at this stop, above your max loss of ${inr(z.maxLoss)}`);
    else if (z.qty < 1) add("BLOCK", "size", z.limitedBy === "position"
      ? "one share costs more than your max position size for this account"
      : "the stop is too far for your max loss: not even one share fits");
    else {
      add("PASS", "size", `${z.fut ? z.lots + " lot(s)" : z.qty + " share(s)"}; limited by ${z.limitedBy === "risk" ? "your max loss" : "your max position size"}`);
      if (z.rr == null || z.rr < s.minRR) add("BLOCK", "rr", `reward to risk after costs is ${z.rr == null ? "n/a" : z.rr.toFixed(2)}, below your ${s.minRR}`);
      else add("PASS", "rr", `reward to risk after costs ${z.rr.toFixed(2)}`);
    }
    if (z.fut && !z.error) {
      if (z.lots > 0 && z.value > z.capital) add("CAUTION", "leverage", `the contracts are worth ${inr(z.value)}, more than this account's whole capital`);
      if (ctx.expiry && ctx.planEnd > ctx.expiry) add("CAUTION", "expiry", `the plan can run past this contract's expiry (${ctx.expiry}): a stock future held to expiry settles in shares, for the full value`);
    }
    const mc = ctx.mc;
    // The replay average is stated as a fact with its sample size. It is never a pass, a caution or a block: it did
    // not predict later results (review L24; owner's decision of 18 Dec 2026). INFO lines do not affect the result.
    if (!mc || mc.error) add("INFO", "odds", "Time Machine not run for this plan");
    else add("INFO", "odds", `Time Machine: ${Number(mc.replays).toLocaleString("en-IN")} replays built from ${mc.lookback} past sessions averaged ${(mc.meanNet * 100).toFixed(2)}% a trade after costs; target first ${(mc.pTarget * 100).toFixed(0)}%, stop first ${(mc.pStop * 100).toFixed(0)}%. A simulation, not a prediction.`);
    const h = ctx.hist;
    if (h && !h.error) {
      if (h.trades < 15) add("CAUTION", "history", `only ${h.trades} past trade(s) for this rule: too few to trust`);
      else if (h.avgNet < 0) add("CAUTION", "history", `the real record for this rule averages ${(h.avgNet * 100).toFixed(2)}% a trade after costs`);
      else add("PASS", "history", `real record: ${h.trades} trades, ${(h.pTarget * 100).toFixed(0)}% reached the target first`);
      if (h.last12m && h.last12m.trades >= 5 && h.last12m.avgNet < 0 && h.avgNet >= 0)
        add("CAUTION", "recent", "the last 12 months were worse than the full record for this rule");
    }
    if (ctx.regime && ctx.regime.above_ema50 === false) add("CAUTION", "regime", "Nifty is below its 50-day average");
    if (ctx.held) add("CAUTION", "held", `already held (${ctx.held}): this adds to an open position`);
    if (ctx.mcapCr != null && ctx.mcapCr < s.minMcapCr) add("CAUTION", "mcap", `market cap about Rs ${Math.round(ctx.mcapCr).toLocaleString("en-IN")} cr, below your Rs ${s.minMcapCr.toLocaleString("en-IN")} cr`);
    const c = ctx.cycle;
    if (c) {
      const g = String(c.grade || "").toLowerCase();
      if (c.phase === "SELL_WINDOW") add("CAUTION", "cycle", `Cycles: ${g} stock in its sell window`);
      else if (c.grade === "STRONG" && c.wf_worked === false) add("CAUTION", "cycle", "Cycles: failed its latest test");
      else if (c.phase === "BUY_WINDOW" || c.phase === "IN_SEASON") add("PASS", "cycle", `Cycles: ${g} stock, ${c.phase === "BUY_WINDOW" ? "in its buy window" : "in season"}`);
    }
    if (ctx.openCount != null && ctx.openCount >= s.maxOpen) add("BLOCK", "open", `${ctx.openCount} paper trade(s) already open in this account (limit ${s.maxOpen})`);
    const result = checks.some((x) => x.status === "BLOCK") ? "BLOCK" : checks.some((x) => x.status === "CAUTION") ? "CAUTION" : "PASS";
    return { result, checks };
  }

  return { CHARGES, legCharges, roundTrip, costFraction, rng, prepare, exitOnBar, simulate, RULES, firingToday, history, size, sizeFut, riskCheck, BREAK_LOW, BREAK_HIGH };
});
