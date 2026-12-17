/**
 * NSE Price Proxy — Cloudflare Worker (NSE ONLY, never BSE)
 *
 * Three endpoints:
 *   /backtest?start=YYYY-MM-DD&end=YYYY-MM-DD&symbols=A,B,C
 *       -> full OHLC (open, high, low, close) per symbol per day, EQ series
 *          only, from the securities bhavcopy. Widened from close-only.
 *   /indices?start=YYYY-MM-DD&end=YYYY-MM-DD&indices=NIFTY 50,NIFTY BANK,...
 *       -> daily close for NSE indices (broad + sectoral), from the
 *          separate indices bhavcopy file.
 *   /symbols[?universe=all]
 *       -> without ?universe=all: current Nifty 500 constituent list (as
 *          before). With ?universe=all: EVERY EQ-series symbol seen in the
 *          most recent securities bhavcopy — i.e. the full NSE equity
 *          universe (~2000+ symbols, not just Nifty 500), which is what
 *          lets stocks like WALCHANNAG (not in Nifty 500) be tracked.
 *
 * Live single-symbol quote endpoint (?symbols=...) unchanged from before.
 *
 * Optional on /backtest and /symbols?universe=all (added 12 Nov 2026):
 *   &series=EQ,BE   which bhavcopy SERIES to include (default EQ only, so every
 *                   existing caller gets byte-identical answers). SM / ST are NSE
 *                   SME (EMERGE) stocks; BE / BZ are trade-to-trade, where small
 *                   caps sit while under surveillance. If a symbol appears in two
 *                   requested series on one day, the EQ row wins.
 *   &extra=1        also return series, volume (TTL_TRD_QNTY) and turnover_lacs per
 *                   bar — on by default when SM or ST is requested, since an SME
 *                   price means little without its volume.
 *
 * Per-day status on /backtest and /indices (16 Dec 2026). A day whose NSE file could not be
 * read used to be counted in trading_days_failed and nothing else, so a caller could not tell
 * which days to ask for again. The answer now also carries
 *   &also=2026-11-08  Saturdays / Sundays to read too (special sessions); weekend files are skipped otherwise
 *   days:        { "2026-12-14": "ok", "2026-12-15": "http_503", "2026-12-16": "no_file", ... }
 *                one entry per weekday of the range. "ok" = read and merged; "no_file" = NSE has
 *                no file for that date (holiday, or not published yet); "wrong_date" = the file
 *                NSE sent belongs to another session; anything else (http_NNN, timeout,
 *                fetch_error, bad_file, not_tried) is worth asking for again later.
 *   days_failed: the dates worth asking for again.
 *   worker_version
 * A slow or failed read is tried again once or twice here (short pause; never after 401/403/404),
 * within a budget of 45 reads and 55 seconds per request; days beyond the budget come back as
 * "not_tried". The old fields are unchanged.
 *
 * Shared key (17 Dec 2026). When the secret PROXY_KEY is set on this worker, every request except the
 * CORS preflight (OPTIONS, which carries no data) must send it in the X-Proxy-Key header; anything else
 * gets an empty 401, including the help text at the root and unknown paths. The key is never read from
 * the address, never logged and never sent back or on to NSE. With no PROXY_KEY secret (or an empty
 * one) the worker answers exactly as before.
 */

const WORKER_VERSION = "2026-12-17.2";
const READ_TIMEOUT_MS = 15000;
const READ_BUDGET = 45;         // Cloudflare's free plan allows 50 outgoing requests per call
const TIME_BUDGET_MS = 55000;   // callers wait 90 s
const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

const ARCH = "https://nsearchives.nseindia.com";
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};
const H = {
  "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
  "Accept": "text/csv, text/plain, */*",
  "Referer": "https://www.nseindia.com/",
};

function ddmmyyyy(date) {
  const p = (n) => String(n).padStart(2, "0");
  return p(date.getDate()) + p(date.getMonth() + 1) + date.getFullYear();
}

// ── Securities (equity) bhavcopy — now returns full OHLC ──
async function fetchSecBhav(date) {
  const url = `${ARCH}/products/content/sec_bhavdata_full_${ddmmyyyy(date)}.csv`;
  try {
    const r = await fetch(url, { headers: H });
    if (!r.ok) return null;
    const t = await r.text();
    if (!t || !t.includes("LAST_PRICE")) return null;
    return t;
  } catch { return null; }
}

// Read one archive file for a date range request. Returns { text, status }: status "ok" with the text,
// or why not. Tried again (after 0.6 s, then 1.5 s) only when the failure looks passing: a timeout, a
// network error, HTTP 429 or 5xx, or a body that is not the expected file. Never after 404 (no file for
// that date) or 401/403 (NSE said no: the caller may ask again later, this request does not insist).
async function readArchive(url, looksRight, budget) {
  let status = "not_tried";
  for (let attempt = 0; attempt < 3; attempt++) {
    if (budget.reads <= 0 || Date.now() > budget.deadline) return { text: null, status };
    if (attempt) await sleep(attempt === 1 ? 600 : 1500);
    budget.reads--;
    try {
      const signal = (typeof AbortSignal !== "undefined" && AbortSignal.timeout) ? AbortSignal.timeout(READ_TIMEOUT_MS) : undefined;
      const r = await fetch(url, { headers: H, signal });
      if (r.status === 404) return { text: null, status: "no_file" };
      if (!r.ok) {
        status = `http_${r.status}`;
        if (r.status === 429 || r.status >= 500) continue;
        return { text: null, status };
      }
      const t = await r.text();
      if (t && looksRight(t)) return { text: t, status: "ok" };
      status = "bad_file";
    } catch (e) {
      status = (e && (e.name === "TimeoutError" || e.name === "AbortError")) ? "timeout" : "fetch_error";
    }
  }
  return { text: null, status };
}

// ?also=2026-11-08,2025-02-01 -> Saturdays / Sundays to read as well (special sessions: Muhurat, budget day).
// Weekend files are otherwise never asked for. At most 8 dates, each YYYY-MM-DD.
function alsoFromQuery(url) {
  const raw = (url.searchParams.get("also") || "").split(",").map((s) => s.trim());
  return new Set(raw.filter((s) => /^\d{4}-\d{2}-\d{2}$/.test(s)).slice(0, 8));
}

function dayReport(days) {
  const settled = new Set(["ok", "no_file", "wrong_date"]);
  return {
    worker_version: WORKER_VERSION,
    days,
    days_failed: Object.keys(days).filter((d) => !settled.has(days[d])).sort(),
  };
}

const DEFAULT_SERIES = new Set(["EQ"]);

// DATE1 of the file ("04-Dec-2026") as YYYY-MM-DD; null if absent or in an unknown format (then not checked).
function fileDate(lines, i) {
  if (i < 0 || lines.length < 2) return null;
  const v = ((lines[1].split(",")[i]) || "").trim();
  const M = { JAN: 1, FEB: 2, MAR: 3, APR: 4, MAY: 5, JUN: 6, JUL: 7, AUG: 8, SEP: 9, OCT: 10, NOV: 11, DEC: 12 };
  let m = /^(\d{1,2})-([A-Za-z]{3})-(\d{4})$/.exec(v);
  if (m && M[m[2].toUpperCase()]) return `${m[3]}-${String(M[m[2].toUpperCase()]).padStart(2, "0")}-${m[1].padStart(2, "0")}`;
  m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(v);
  return m ? v : null;
}

function parseSecCSV(text, wanted, seriesSet, extra, expectIso) {
  const accept = seriesSet || DEFAULT_SERIES;
  const lines = text.split("\n");
  const header = lines[0].split(",").map(h => h.trim());
  const idx = (name) => header.indexOf(name);
  // NSE can serve another session's file for a holiday or a not-yet-published day: refuse it (review R02)
  const fd = expectIso ? fileDate(lines, idx("DATE1")) : null;
  if (fd && fd !== expectIso) return null;
  const symI = idx("SYMBOL"), serI = idx("SERIES");
  const openI = idx("OPEN_PRICE"), highI = idx("HIGH_PRICE"), lowI = idx("LOW_PRICE");
  const closeI = idx("CLOSE_PRICE"), lastI = idx("LAST_PRICE");
  const qtyI = idx("TTL_TRD_QNTY"), turnI = idx("TURNOVER_LACS");
  const out = {}, seenSeries = {};
  for (let i = 1; i < lines.length; i++) {
    const row = lines[i].split(",");
    if (row.length <= closeI) continue;
    const series = (row[serI] || "").trim();
    if (!accept.has(series)) continue;
    const sym = (row[symI] || "").trim();
    if (wanted && !wanted.has(sym)) continue;
    if (out[sym] && seenSeries[sym] === "EQ") continue;   // EQ row wins over another series
    const num = (v) => { const n = parseFloat((v||"").replace(/,/g,"")); return isFinite(n) ? n : null; };
    const o = num(row[openI]), h = num(row[highI]), l = num(row[lowI]);
    const c = num(row[closeI]) || num(row[lastI]);
    if (sym && c > 0) {
      const bar = { open: o, high: h, low: l, close: c };
      if (extra) {
        bar.series = series;
        if (qtyI >= 0) bar.volume = num(row[qtyI]);
        if (turnI >= 0) bar.turnover_lacs = num(row[turnI]);
      }
      out[sym] = bar;
      seenSeries[sym] = series;
    }
  }
  return out;
}

// ?series=EQ,BE -> Set of series codes; absent -> null (= EQ only, as always).
function seriesFromQuery(url) {
  const raw = (url.searchParams.get("series") || "").trim();
  if (!raw) return null;
  const s = new Set(raw.split(",").map(x => x.trim().toUpperCase()).filter(Boolean));
  return s.size ? s : null;
}

// Extra per-bar fields: asked for with ?extra=1, or implied by SME series.
function extraFromQuery(url, seriesSet) {
  if (url.searchParams.get("extra") === "1") return true;
  return !!(seriesSet && (seriesSet.has("SM") || seriesSet.has("ST")));
}

// ── Indices bhavcopy — separate NSE file, daily close (+ OHLC where present) for indices ──
async function fetchIndexBhav(date) {
  // NSE's daily indices close file. Path confirmed against NSE's archives
  // naming convention (content/indices/ind_close_all_DDMMYYYY.csv).
  const url = `${ARCH}/content/indices/ind_close_all_${ddmmyyyy(date)}.csv`;
  try {
    const r = await fetch(url, { headers: H });
    if (!r.ok) return null;
    const t = await r.text();
    if (!t || t.length < 50) return null;
    return t;
  } catch { return null; }
}

function parseIndexCSV(text, wanted) {
  const lines = text.split("\n").filter(l => l.trim());
  if (lines.length < 2) return {};
  const header = lines[0].split(",").map(h => h.trim().replace(/"/g, ""));
  const idx = (name) => header.findIndex(h => h.toUpperCase() === name.toUpperCase());
  const nameI = idx("Index Name");
  const closeI = idx("Closing Index Value");
  const openI = idx("Open Index Value");
  const highI = idx("High Index Value");
  const lowI = idx("Low Index Value");
  const out = {};
  for (let i = 1; i < lines.length; i++) {
    const row = lines[i].split(",").map(c => c.trim().replace(/"/g, ""));
    if (row.length <= closeI) continue;
    const name = row[nameI];
    if (wanted && !wanted.has(name)) continue;
    const num = (v) => { const n = parseFloat((v||"").replace(/,/g,"")); return isFinite(n) ? n : null; };
    const c = num(row[closeI]);
    if (name && c) {
      out[name] = { open: num(row[openI]), high: num(row[highI]), low: num(row[lowI]), close: c };
    }
  }
  return out;
}

async function fetchLatestBhav(fetchFn) {
  const now = new Date();
  for (let back = 0; back <= 5; back++) {
    const d = new Date(now.getTime() - back * 86400000);
    const res = await fetchFn(d);
    if (res) return { text: res, date: ddmmyyyy(d) };
  }
  return null;
}

// The secret this worker expects, or null when none is set (then nothing is asked of the caller).
function expectedKey(env) {
  const k = env && typeof env.PROXY_KEY === "string" ? env.PROXY_KEY.trim() : "";
  return k ? k : null;
}

// Compare without leaking where two values differ or how long they are: both are hashed (SHA-256)
// and the two 32-byte results are compared in full, with no early exit.
async function sameKey(given, expected) {
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(typeof given === "string" ? given : "")),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let diff = (typeof given === "string" && given.length) ? 0 : 1;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: CORS });
    const expected = expectedKey(env);
    if (expected !== null) {
      let ok = false;
      try { ok = await sameKey(request.headers.get("X-Proxy-Key"), expected); } catch { ok = false; }
      if (!ok) return new Response(null, { status: 401, headers: { "Cache-Control": "no-store" } });
    }
    const url = new URL(request.url);

    // ── /symbols — Nifty 500 list, or full EQ universe with ?universe=all ──
    if (url.pathname === "/symbols") {
      const wantAll = url.searchParams.get("universe") === "all";
      const isDebug = url.searchParams.get("debug") === "1";
      if (wantAll) {
        const debugLog = isDebug ? [] : null;
        let bhav = null;
        const now = new Date();
        for (let back = 0; back <= 5; back++) {
          const d = new Date(now.getTime() - back * 86400000);
          try {
            const testUrl = `${ARCH}/products/content/sec_bhavdata_full_${ddmmyyyy(d)}.csv`;
            const r = await fetch(testUrl, { headers: H });
            if (debugLog) debugLog.push(`${ddmmyyyy(d)}: HTTP ${r.status}`);
            if (r.ok) {
              const t = await r.text();
              if (t && t.includes("LAST_PRICE")) {
                bhav = { text: t, date: ddmmyyyy(d) };
                break;
              } else if (debugLog) {
                debugLog.push(`${ddmmyyyy(d)}: 200 but missing LAST_PRICE marker (len=${t.length})`);
              }
            }
          } catch (e) {
            if (debugLog) debugLog.push(`${ddmmyyyy(d)}: fetch error ${e}`);
          }
        }
        if (!bhav) {
          const body = { error: "Could not fetch bhavcopy for full universe (tried last 6 days)" };
          if (isDebug) body.debug = debugLog;
          return new Response(JSON.stringify(body),
            { headers: { ...CORS, "Content-Type": "application/json" } });
        }
        const ser = seriesFromQuery(url);
        const all = parseSecCSV(bhav.text, null, ser, false);
        const symbols = Object.keys(all).sort();
        const body = { count: symbols.length, as_of: bhav.date, symbols };
        if (isDebug) body.debug = debugLog;
        return new Response(JSON.stringify(body),
          { headers: { ...CORS, "Content-Type": "application/json" } });
      }
      // Nifty 500 constituent list (unchanged behavior)
      try {
        const r = await fetch(`${ARCH}/content/indices/ind_nifty500list.csv`, { headers: H });
        if (!r.ok) return new Response(JSON.stringify({ error: `HTTP ${r.status}` }), { headers: { ...CORS, "Content-Type": "application/json" } });
        const text = await r.text();
        const lines = text.split("\n").map(l => l.trim()).filter(Boolean);
        const header = lines[0].split(",").map(h => h.trim());
        const symIdx = header.findIndex(h => h.toLowerCase().includes("symbol"));
        const symbols = lines.slice(1).map(l => l.split(",")[symIdx]).filter(Boolean).map(s => s.trim().replace(/"/g, ""));
        return new Response(JSON.stringify({ count: symbols.length, symbols }), { headers: { ...CORS, "Content-Type": "application/json" } });
      } catch (e) {
        return new Response(JSON.stringify({ error: String(e) }), { headers: { ...CORS, "Content-Type": "application/json" } });
      }
    }

    // ── /security_names — full official NSE security names, for a
    // STABLE, authoritative ETF signal that does NOT depend on Kite's
    // (sometimes-wrong) instrument classification or ticker-pattern
    // guessing. Genuine ETFs' official listed name always says "ETF"
    // (e.g. MOBANK10's real name is "Motilal Oswal BSE Top 10 Banks ETF"),
    // even when the ticker itself gives no hint. This is a plain static
    // archive file (like the bhavcopy above) — no anti-bot session needed,
    // unlike /marketcap's live API. Changes rarely (only on new listings),
    // so callers should cache this and refetch infrequently, not daily.
    if (url.pathname === "/security_names") {
      try {
        const r = await fetch(`${ARCH}/content/equities/EQUITY_L.csv`, { headers: H });
        if (!r.ok) {
          return new Response(JSON.stringify({ error: `HTTP ${r.status} fetching EQUITY_L.csv` }),
            { headers: { ...CORS, "Content-Type": "application/json" } });
        }
        const text = await r.text();
        const lines = text.trim().split("\n").map(l => l.split(","));
        const header = lines[0].map(h => h.trim().toUpperCase());
        const symI = header.indexOf("SYMBOL");
        const nameI = header.findIndex(h => h.includes("NAME OF COMPANY") || h.includes("NAME"));
        if (symI === -1 || nameI === -1) {
          return new Response(JSON.stringify({ error: "unexpected CSV header", header }),
            { headers: { ...CORS, "Content-Type": "application/json" } });
        }
        const names = {};
        for (let i = 1; i < lines.length; i++) {
          const row = lines[i];
          if (row.length <= Math.max(symI, nameI)) continue;
          const sym = (row[symI] || "").trim();
          const name = (row[nameI] || "").trim();
          if (sym) names[sym] = name;
        }
        return new Response(JSON.stringify({ count: Object.keys(names).length, names }),
          { headers: { ...CORS, "Content-Type": "application/json" } });
      } catch (e) {
        return new Response(JSON.stringify({ error: String(e) }),
          { headers: { ...CORS, "Content-Type": "application/json" } });
      }
    }

    // ── /sectors — constituent lists for each sectoral index, so we can
    // map a stock to its sector for relative-strength comparisons. NSE
    // publishes these as the same style of CSV as the Nifty 500 list, kept
    // current automatically at each index rebalance (no hardcoded list to
    // go stale).
    if (url.pathname === "/sectors") {
      const SECTOR_FILES = {
        "Nifty Bank": "ind_niftybanklist.csv",
        "Nifty IT": "ind_niftyitlist.csv",
        "Nifty Auto": "ind_niftyautolist.csv",
        "Nifty Pharma": "ind_niftypharmalist.csv",
        "Nifty FMCG": "ind_niftyfmcglist.csv",
        "Nifty Metal": "ind_niftymetallist.csv",
        "Nifty Realty": "ind_niftyrealtylist.csv",
        "Nifty Energy": "ind_niftyenergylist.csv",
        "Nifty Media": "ind_niftymedialist.csv",
        "Nifty PSU Bank": "ind_niftypsubanklist.csv",
        "Nifty Private Bank": "ind_niftyprivatebanklist.csv",
        "Nifty Financial Services": "ind_niftyfinancelist.csv",
        "Nifty Healthcare Index": "ind_niftyhealthcarelist.csv",
        "Nifty Consumer Durables": "ind_niftyconsumerdurableslist.csv",
        "Nifty Oil & Gas": "ind_niftyoilgaslist.csv",
      };
      const isDebug = url.searchParams.get("debug") === "1";
      const debugLog = isDebug ? [] : null;
      const sectorMap = {};
      for (const [name, filename] of Object.entries(SECTOR_FILES)) {
        try {
          const r = await fetch(`${ARCH}/content/indices/${filename}`, { headers: H });
          if (debugLog) debugLog.push(`${name}: HTTP ${r.status}`);
          if (!r.ok) continue;
          const text = await r.text();
          const lines = text.split("\n").map(l => l.trim()).filter(Boolean);
          if (lines.length < 2) continue;
          const header = lines[0].split(",").map(h => h.trim());
          const symIdx = header.findIndex(h => h.toLowerCase().includes("symbol"));
          if (symIdx < 0) continue;
          const symbols = lines.slice(1).map(l => l.split(",")[symIdx]).filter(Boolean).map(s => s.trim().replace(/"/g, ""));
          sectorMap[name] = symbols;
        } catch (e) {
          if (debugLog) debugLog.push(`${name}: error ${e}`);
        }
      }
      const body = { sectors: sectorMap };
      if (isDebug) body.debug = debugLog;
      return new Response(JSON.stringify(body), { headers: { ...CORS, "Content-Type": "application/json" } });
    }

    // ── /indices — daily OHLC for NSE indices over a date range ──
    if (url.pathname === "/indices") {
      const startParam = url.searchParams.get("start");
      const endParam = url.searchParams.get("end");
      if (!startParam || !endParam) {
        return new Response(JSON.stringify({ error: "start and end (YYYY-MM-DD) required" }), { headers: { ...CORS, "Content-Type": "application/json" } });
      }
      const startDate = new Date(startParam + "T00:00:00Z");
      const endDate = new Date(endParam + "T00:00:00Z");
      const calendarDays = Math.round((endDate - startDate) / 86400000);
      if (calendarDays > 46) {
        return new Response(JSON.stringify({ error: `Range too large (${calendarDays} days). Keep ≤46 days.` }), { headers: { ...CORS, "Content-Type": "application/json" } });
      }
      const indicesParam = url.searchParams.get("indices") || "";
      const wanted = indicesParam ? new Set(indicesParam.split(",").map(s => s.trim())) : null;

      const dailyValues = {}; // { indexName: [{date, open, high, low, close}, ...] }
      const also = alsoFromQuery(url);
      let daysFetched = 0, daysFailed = 0;
      const days = {}, budget = { reads: READ_BUDGET, deadline: Date.now() + TIME_BUDGET_MS };
      for (let d = 0; d <= calendarDays; d++) {
        const date = new Date(startDate.getTime() + d * 86400000);
        const dateStr = date.toISOString().slice(0, 10);
        if ((date.getUTCDay() === 0 || date.getUTCDay() === 6) && !also.has(dateStr)) continue;
        const got = await readArchive(`${ARCH}/content/indices/ind_close_all_${ddmmyyyy(date)}.csv`,
                                      (t) => t.length >= 50, budget);
        days[dateStr] = got.status;
        const text = got.text;
        if (!text) { daysFailed++; continue; }
        daysFetched++;
        const dayData = parseIndexCSV(text, wanted);
        for (const [name, bar] of Object.entries(dayData)) {
          if (!dailyValues[name]) dailyValues[name] = [];
          dailyValues[name].push({ date: dateStr, ...bar });
        }
      }
      return new Response(JSON.stringify({
        exchange: "NSE", source: "nsearchives.nseindia.com (indices bhavcopy)",
        chunk_start: startParam, chunk_end: endParam,
        trading_days_fetched: daysFetched, trading_days_failed: daysFailed,
        ...dayReport(days),
        indices: dailyValues,
      }), { headers: { ...CORS, "Content-Type": "application/json" } });
    }

    // ── /backtest — equity OHLC over a date range (was close-only) ──
    if (url.pathname === "/backtest") {
      const startParam = url.searchParams.get("start");
      const endParam = url.searchParams.get("end");
      if (!startParam || !endParam) {
        return new Response(JSON.stringify({ error: "start and end (YYYY-MM-DD) required" }), { headers: { ...CORS, "Content-Type": "application/json" } });
      }
      const startDate = new Date(startParam + "T00:00:00Z");
      const endDate = new Date(endParam + "T00:00:00Z");
      const calendarDays = Math.round((endDate - startDate) / 86400000);
      if (calendarDays > 46) {
        return new Response(JSON.stringify({ error: `Range too large (${calendarDays} days). Keep ≤46 days.` }), { headers: { ...CORS, "Content-Type": "application/json" } });
      }
      const symbolsParam = url.searchParams.get("symbols") || "";
      const wanted = symbolsParam ? new Set(symbolsParam.split(",").map(s => s.trim().toUpperCase())) : null;

      const ser = seriesFromQuery(url), extra = extraFromQuery(url, ser);
      const ohlc = {}; // { SYMBOL: [{date, open, high, low, close}, ...] }
      const also = alsoFromQuery(url);
      let daysFetched = 0, daysFailed = 0;
      const days = {}, budget = { reads: READ_BUDGET, deadline: Date.now() + TIME_BUDGET_MS };
      for (let d = 0; d <= calendarDays; d++) {
        const date = new Date(startDate.getTime() + d * 86400000);
        const dateStr = date.toISOString().slice(0, 10);
        if ((date.getUTCDay() === 0 || date.getUTCDay() === 6) && !also.has(dateStr)) continue;
        const got = await readArchive(`${ARCH}/products/content/sec_bhavdata_full_${ddmmyyyy(date)}.csv`,
                                      (t) => t.includes("LAST_PRICE"), budget);
        days[dateStr] = got.status;
        const dayData = got.text ? parseSecCSV(got.text, wanted, ser, extra, dateStr) : null;
        if (got.text && !dayData) days[dateStr] = "wrong_date";
        if (!dayData) { daysFailed++; continue; }
        daysFetched++;
        for (const [sym, bar] of Object.entries(dayData)) {
          if (!ohlc[sym]) ohlc[sym] = [];
          ohlc[sym].push({ date: dateStr, ...bar });
        }
      }
      return new Response(JSON.stringify({
        chunk_start: startParam, chunk_end: endParam,
        trading_days_fetched: daysFetched, trading_days_failed: daysFailed,
        ...dayReport(days),
        ohlc,
      }), { headers: { ...CORS, "Content-Type": "application/json" } });
    }

    return new Response(JSON.stringify({
      error: "Use /backtest, /indices, or /symbols",
      endpoints: {
        backtest: "/backtest?start=YYYY-MM-DD&end=YYYY-MM-DD&symbols=A,B,C",
        indices: "/indices?start=YYYY-MM-DD&end=YYYY-MM-DD&indices=NIFTY 50,NIFTY BANK",
        symbols: "/symbols  or  /symbols?universe=all",
      },
    }), { headers: { ...CORS, "Content-Type": "application/json" } });
  },
};