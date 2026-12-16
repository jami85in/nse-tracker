#!/usr/bin/env python3
"""
Shared helper: fetch today's Kite access token from the private secrets
repo at runtime. Import this from scan.py / prices.py.

Required environment variables (set as GitHub Actions secrets on the
PUBLIC repo):
  SECRETS_REPO_PAT   — GitHub PAT for the private repo (contents read AND write:
                       the price loop also saves alert state, links and trades there)
  SECRETS_REPO       — "yourusername/nse-tracker-secrets"
  KITE_API_KEY       — needed alongside the access_token to auth with Kite
"""
import json, os, base64, urllib.request, urllib.error, datetime

TOKEN_FILE_PATH = "kite_token.json"


def get_kite_token(allow_overnight=False):
    """
    allow_overnight=True (the minute-candle backfill only): between midnight and
    ~05:50 IST, yesterday's login still counts — Kite keeps it working until the
    06:00 reset — so overnight runs aren't wasted.

    Returns (access_token, is_stale) or (None, None) if unavailable.
    is_stale=True if the token was generated on a date earlier than today
    (IST), or before Zerodha's ~06:00 IST daily reset when it is now past it —
    a signal that today's login hasn't happened yet.
    """
    secrets_repo = os.environ.get("SECRETS_REPO", "")
    pat = os.environ.get("SECRETS_REPO_PAT", "")
    if not secrets_repo or not pat:
        return None, None

    url = f"https://api.github.com/repos/{secrets_repo}/contents/{TOKEN_FILE_PATH}"
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "nse-tracker-kite-reader",
    }
    req = urllib.request.Request(url, headers=headers)
    req.add_unredirected_header("Authorization", f"Bearer {pat}")   # token never follows a redirect (review-20 R07-5)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            envelope = json.loads(resp.read().decode())
        token_data = json.loads(base64.b64decode(envelope["content"]).decode())
        _cache(token_data)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, KeyError, ValueError) as e:
        # GitHub API outage/timeout (not a missing file): keep using today's token from this
        # runner's last good read, so a GitHub hiccup doesn't stop live prices (review E8)
        token_data = None if isinstance(e, urllib.error.HTTPError) and e.code == 404 else _cache()
        if not token_data or token_is_stale(token_data):
            return None, None
        print("::warning::Kite token file unreadable - using this run's copy from earlier today")

    access_token = token_data.get("access_token")
    stale = token_is_stale(token_data)
    if stale and allow_overnight and still_valid_overnight(token_data):
        stale = False
    return access_token, stale


_RT = os.environ.get("RUNNER_TEMP")
_CACHE = os.path.join(_RT, "kite-token-cache.json") if _RT else None   # no on-disk copy outside Actions


def _cache(token_data=None):
    """Save (with an argument) or load this runner's last good copy of the token file
    (only on an Actions runner, in its job temp dir, mode 0600, never through a symlink - review E9)."""
    if not _CACHE:
        return token_data
    try:
        if token_data is not None:
            fd = os.open(_CACHE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(token_data, f)
            return token_data
        with open(_CACHE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# Zerodha cancels every Kite access token in its daily reset at about 06:00 IST,
# so a token from a login between midnight and 06:00 carries today's date but
# stops working that morning (11 Nov 2026: a 02:10 login looked "fresh" all day
# while every price request was refused).
KITE_RESET = datetime.time(6, 0)


def token_is_stale(token_data, now=None):
    """True if the token can't be today's working token: generated on an earlier
    date, or before today's ~06:00 IST reset when it is now past it."""
    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now = now or datetime.datetime.now(ist)
    if token_data.get("generated_date") != now.date().isoformat():
        return True
    try:
        hm = str(token_data.get("generated_at", ""))[11:16]          # "YYYY-MM-DD HH:MM IST"
        made = datetime.time(int(hm[:2]), int(hm[3:5]))
    except (ValueError, IndexError):
        return False                                                # older files: date check only
    return made < KITE_RESET <= now.time()


def still_valid_overnight(token_data, now=None):
    """True if it's before ~05:50 IST and the token is from yesterday's login
    made after yesterday's 06:00 reset, i.e. Kite hasn't cancelled it yet."""
    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now = now or datetime.datetime.now(ist)
    if now.time() >= datetime.time(5, 50):
        return False
    if token_data.get("generated_date") != (now.date() - datetime.timedelta(days=1)).isoformat():
        return False
    hm = str(token_data.get("generated_at", ""))[11:16]
    return not (hm and hm < "06:00")


if __name__ == "__main__":
    token, stale = get_kite_token()
    if token is None:
        print("No token available (check SECRETS_REPO / SECRETS_REPO_PAT env vars).")
    else:
        print(f"Token found. Stale (not from today): {stale}")
        print("Token present (not printed).")
