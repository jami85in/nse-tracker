#!/usr/bin/env python3
"""
Fetches sector-membership lists (which stocks belong to which sectoral
index) via the Worker's /sectors endpoint, and writes
data/backtest/sector_membership.json — a simple {symbol: [sector names]}
map (a stock can belong to more than one sectoral index, e.g. a bank that's
in both Nifty Bank and Nifty Private Bank).

This is a light, infrequent job — sector composition only changes at
semi-annual rebalances — so it just runs once and refreshes occasionally,
not on the 5-min collector schedule.
"""
import re, json, os, urllib.request

WORKER_URL = os.environ.get("BACKTEST_WORKER_URL", "").rstrip("/")

# Shared key of the price proxy (17 Dec 2026). When the BACKTEST_PROXY_KEY secret is set it goes out as the
# X-Proxy-Key header: only to the worker address, only over https, never on to a redirect target (urllib does
# not copy an "unredirected" header), never in the address and never printed. Not set = not sent, as before.
_PROXY_KEY = os.environ.get("BACKTEST_PROXY_KEY", "").strip()
if _PROXY_KEY and not re.fullmatch(r"[!-~]+", _PROXY_KEY):
    print("::warning::BACKTEST_PROXY_KEY holds a space or a character that cannot go in a header: key not sent.")
    _PROXY_KEY = ""


def _keyed(req):
    u = req.full_url
    if (_PROXY_KEY and WORKER_URL and u.startswith(WORKER_URL + "/")
            and u.startswith(("https://", "http://127.0.0.1:", "http://localhost:"))):
        req.add_unredirected_header("X-Proxy-Key", _PROXY_KEY)
    return req


class _KeyRefused(urllib.request.BaseHandler):
    """A 401 from the worker means the shared key is missing or wrong. Asking again cannot help, and the
    callers would count it as days without data, so the run stops at once: exit 78, nothing marked."""
    def http_error_401(self, req, fp, code, msg, hdrs):
        if WORKER_URL and req.full_url.startswith(WORKER_URL + "/"):
            print("::error::The price proxy refused this run (HTTP 401, "
                  + ("a key was sent" if _PROXY_KEY else "no key was sent")
                  + "): the GitHub secret BACKTEST_PROXY_KEY is missing or differs from the PROXY_KEY secret "
                  "of the Cloudflare worker. Stopped; no day was marked as failed. Enter the same value in "
                  "both, or delete PROXY_KEY on the worker to reopen it.", flush=True)
            raise SystemExit(78)


urllib.request.install_opener(urllib.request.build_opener(_KeyRefused()))
OUT_PATH = "data/backtest/sector_membership.json"


def main():
    if not WORKER_URL:
        print("ERROR: BACKTEST_WORKER_URL not set.")
        return

    url = f"{WORKER_URL}/sectors"
    req = urllib.request.Request(url, headers={"User-Agent": "nse-tracker-sectors/1.0"})
    try:
        with urllib.request.urlopen(_keyed(req), timeout=60) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        print(f"ERROR fetching sector lists: {e}")
        return

    sectors = data.get("sectors", {})
    print(f"Fetched {len(sectors)} sector lists:")
    for name, syms in sectors.items():
        print(f"  {name}: {len(syms)} stocks")

    # Invert to symbol -> [sectors]
    membership = {}
    for sector_name, symbols in sectors.items():
        for sym in symbols:
            membership.setdefault(sym, []).append(sector_name)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "sector_lists": sectors,       # sector -> [symbols], for reference
            "symbol_to_sectors": membership,  # symbol -> [sectors], for lookup
        }, f)
    print(f"\nWritten {OUT_PATH}: {len(membership)} symbols mapped to at least one sector.")


if __name__ == "__main__":
    main()
