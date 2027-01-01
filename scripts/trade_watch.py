#!/usr/bin/env python3
"""
trade_watch.py — keeps the trade ledger current DURING the day.

Runs inside the price loop (every 2 minutes until it ends at 15:50). For
each Kite-connected account that has logged in today (HUF, and wife/mother
once their Kite apps are set up) it asks Kite for today's trades and, when
there is a trade the private repo hasn't seen yet, merges them into that
account's daily file there (ledger/daily/<today>.json for the HUF,
ledger/accounts/<name>/daily/<today>.json for the others): the same file, format and merge-by-trade-id
that the evening kite_capture.py uses, so the two never conflict. The price loop
then starts ledger_run.yml (mode sync) on this repo's runner, which rebuilds the
private ledger, so the dashboard shows the trade within minutes. A rebuild that
never arrives is asked for again (see _ask_again).

Only trades are written. The holdings snapshot stays with the evening capture:
during the day Kite still lists today's buys under positions, not holdings.

PRIVACY: this runs in the PUBLIC repo, whose logs anyone can read, so it
prints nothing about trades: no symbols, quantities, prices, counts or even
whether anything changed. Only a failure is reported, by its type.
"""
import base64, datetime as dt, hashlib, json, os, sys, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
STATE = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "trade_watch.sig")


def _clean(x):
    return {k: (v.isoformat() if isinstance(v, (dt.datetime, dt.date)) else v) for k, v in x.items()}


def _key(t):
    # BSE numbers its fills from 1 for each scrip every day: the stock is part of the key (review-20 R16-1;
    # 26 Nov 2026: fills of two BSE stocks shared an id and one replaced the other in the day's file)
    return (str(t.get("exchange")), str(t.get("tradingsymbol")), str(t.get("trade_id")))


def signature(trades):
    return hashlib.sha256("|".join(sorted(":".join(_key(t)) for t in trades)).encode()).hexdigest()


class GitHub:
    """Minimal contents API client for the private repo."""

    def __init__(self, repo, pat):
        self.base = f"https://api.github.com/repos/{repo}/contents/"
        self.hdr = {"Authorization": f"Bearer {pat}", "Accept": "application/vnd.github+json",
                    "User-Agent": "nse-tracker-trade-watch"}

    def get(self, path):
        """(parsed_json, sha), or (None, None) if the file doesn't exist yet."""
        try:
            rq = urllib.request.Request(self.base + path, headers={k: v for k, v in self.hdr.items() if k != "Authorization"})
            rq.add_unredirected_header("Authorization", self.hdr["Authorization"])   # token never follows a redirect (R07-5)
            with urllib.request.urlopen(rq, timeout=30) as r:
                env = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404 and (e.geturl() or rq.full_url) == rq.full_url:   # a 404 after a redirect is not "no file yet"
                return None, None
            raise
        return json.loads(base64.b64decode(env.get("content") or b"e30=").decode() or "{}"), env.get("sha")

    def put(self, path, obj, sha, message):
        body = {"message": message, "content": base64.b64encode(json.dumps(obj, indent=0).encode()).decode()}
        if sha:
            body["sha"] = sha
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="PUT",
                                     headers={k: v for k, v in self.hdr.items() if k != "Authorization"})
        req.add_unredirected_header("Authorization", self.hdr["Authorization"])
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status


# Each write here starts a ledger rebuild (ledger_run.yml, on this public repo's free minutes since
# 1 Jan 2027). With a hold, write at most once per HOLD_MIN: a newer trade waits for a later round. Nothing
# is lost - every round asks Kite again and compares with the private file - and the after-close
# capture rebuilds everything anyway. The day's first trade goes out at once (owner, 18 Dec 2026).
HOLD_MIN = 0    # owner, 18 Dec 2026 08:58: every trade synced again (a sync then cost ~1 billed minute); 25 = the hold


def _held(cur, now_str):
    """True when the private daily file was written less than HOLD_MIN minutes ago. Any time it
    cannot read (another format, a clock change) means "not held": write as before."""
    try:
        last = dt.datetime.strptime(str((cur or {}).get("captured_at") or "")[:16], "%Y-%m-%d %H:%M")
        now = dt.datetime.strptime(str(now_str)[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return False
    return dt.timedelta(0) <= now - last < dt.timedelta(minutes=HOLD_MIN)


def _mark():
    mark = os.environ.get("TRADE_SYNC_MARK", "")      # the price loop then starts the ledger run (ledger_run.yml)
    if mark:
        try:
            open(mark, "w").close()
        except OSError:
            pass


AGAIN_MIN, AGAIN_MAX = 10, 3    # ask again after 10 minutes without a rebuild, at most 3 times; then report it


def _ask_again(gh, cur, now_str, daily_dir):
    """The day's trades are saved: was the ledger rebuilt since? If not (failed or cancelled run, a request lost when
    the price loop handed over, a save whose answer was lost), ask for the run again. Still none after AGAIN_MAX
    requests: raises, so the price loop's 3-rounds-in-a-row notice reaches the phone."""
    if not os.environ.get("TRADE_SYNC_MARK"):
        return
    note = f"{STATE}-{daily_dir.replace('/', '-')}"      # on the runner only: one line per request, "HH:MM"
    try:
        saved = dt.datetime.strptime(str((cur or {}).get("captured_at") or "")[:16], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        now = dt.datetime.strptime(now_str[:16], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        if now - saved < dt.timedelta(minutes=AGAIN_MIN):
            return
        digest, _ = gh.get("ledger/digest.json")
        built = dt.datetime.fromisoformat(str((digest or {}).get("generated_at")).replace("Z", "+00:00"))
        if built >= saved:
            if os.path.exists(note):
                os.remove(note)
            return
        asked = open(note).read().split() if os.path.exists(note) else []
        if asked and now - now.replace(hour=int(asked[-1][:2]), minute=int(asked[-1][3:])) < dt.timedelta(minutes=AGAIN_MIN):
            return
        if len(asked) < AGAIN_MAX:
            with open(note, "a") as f:
                f.write(f"{now:%H:%M}\n")
            _mark()
            return
    except Exception:      # unreadable digest or dates: nothing is known, so nothing is asked or reported
        return
    raise RuntimeError("no ledger rebuild")


def sync(trades, gh, today, now_str, daily_dir="ledger/daily"):
    """Merge `trades` into <daily_dir>/<today>.json in the private repo.
    Returns True if the file was written, False if it already had them all or the write is held (HOLD_MIN)."""
    path = f"{daily_dir}/{today}.json"
    for attempt in range(3):
        cur, sha = gh.get(path)
        have = {_key(t): t for t in ((cur or {}).get("trades") or [])}
        new = [t for t in trades if _key(t) not in have]
        if not new:
            _ask_again(gh, cur, now_str, daily_dir)
            return False
        if _held(cur, now_str):
            return False
        for t in trades:                     # refresh rows Kite re-sends, add the new ones
            have[_key(t)] = t
        doc = dict(cur or {})
        doc.update({"date": today, "captured_at": now_str, "trades": list(have.values())})
        try:
            gh.put(path, doc, sha, f"trades: sync during the session, {now_str}")
            _mark()
            return True
        except urllib.error.HTTPError as e:
            if e.code in (409, 422) and attempt < 2:   # the evening capture wrote at the same moment
                time.sleep(3)
                continue
            raise
    return False


# Kite-connected accounts: (name, token file in the private repo, API-key env var,
# folder for the day's trades in the private repo). An account is skipped
# until its key is set and it has logged in today.
ACCOUNTS = [
    ("huf",    "kite_token.json",    "KITE_API_KEY",        "ledger/daily"),
    ("wife",   "tokens/wife.json",   "KITE_API_KEY_WIFE",   "ledger/accounts/wife/daily"),
    ("mother", "tokens/mother.json", "KITE_API_KEY_MOTHER", "ledger/accounts/mother/daily"),
]


def watch(name, token_path, api_key, daily_dir, gh):
    from kite_token_reader import token_is_stale
    tok, _ = gh.get(token_path)
    if not tok or not tok.get("access_token") or token_is_stale(tok):
        return
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(tok["access_token"])
    trades = [_clean(t) for t in (kite.trades() or [])]
    if not trades:
        return
    # No local "already synced" cache: sync() compares with what the private file
    # really holds, so a fill dropped by a concurrent ledger merge is written back
    # in the next round.
    now = dt.datetime.now(IST)
    sync(trades, gh, now.date().isoformat(), f"{now:%Y-%m-%d %H:%M} IST", daily_dir)


def main():
    repo, pat = os.environ.get("SECRETS_REPO", ""), os.environ.get("SECRETS_REPO_PAT", "")
    if not (repo and pat):
        print("::error::no trade sync: SECRETS_REPO / SECRETS_REPO_PAT not set")
        return 3
    gh = GitHub(repo, pat)
    failed = 0
    for name, token_path, key_env, daily_dir in ACCOUNTS:
        api_key = os.environ.get(key_env, "")
        if not api_key:
            continue
        try:
            watch(name, token_path, api_key, daily_dir, gh)
        except Exception as e:                # one account failing mustn't stop the others
            print(f"::warning::trade sync skipped one account this round ({type(e).__name__})")
            # A login Kite refuses has its own phone alert (notify.py). Anything else (private repo not
            # readable or writable, Kite down) must reach the loop's 3-rounds-in-a-row notice: with exit 0
            # the day's trade sync could fail every round unseen (review-40 L17).
            if type(e).__name__ != "TokenException":
                failed += 1
    if failed:
        print(f"::error::trade sync incomplete this round: {failed} account(s) failed")
        return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                    # never print the payload — only what kind of failure
        print(f"::error::trade sync skipped this round ({type(e).__name__})")
        sys.exit(3)   # the price loop counts failed rounds and alerts after 3 in a row (review 27 Nov 2026)
