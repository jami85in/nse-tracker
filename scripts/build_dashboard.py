#!/usr/bin/env python3
"""
build_dashboard.py — turn the editable dashboard source (app.src.html) into
the page GitHub Pages serves (index.html).

Why: the source keeps its React code as JSX in a <script type="text/babel">
block and ships Babel Standalone (3.1 MB) so the browser compiles it on
every visit. Measured on 12 Nov 2026 at phone-class CPU speed, that took
about 5 seconds before anything appeared; precompiled, the same page shows
in about 0.4 s and the file drops from 3.6 MB to 0.5 MB.

So: edit app.src.html (it still runs on its own, Babel included, for
testing), and this script compiles the JSX once with esbuild, removes the
Babel bundle and writes index.html. The "Build dashboard" workflow runs it
on every change to app.src.html.

Safety checks before index.html is replaced: esbuild must succeed, the
output must keep BUILD_VERSION and the root element, must not still contain
a text/babel block or any Babel script (inline or from a CDN), and must be
under 1.5 MB. Any failure leaves the current index.html untouched (exit 1).
The inline Babel bundle is found by the "Babel Standalone" banner near the
top of its <script> block; if that banner ever changes the bundle stays in,
and the "text/babel" / size checks fail the build rather than ship it.

index.html is generated: don't upload it by hand — edit app.src.html.

It also writes version.json next to the output, {"build": "<BUILD_VERSION>"}: the page polls that tiny
file to offer a reload when a newer build is live (a phone otherwise keeps running an old build for days).
It is written only after index.html has been replaced, so it never names a build that isn't served.

Calendar check: the app's NSE_HOLIDAYS / NSE_SPECIAL_SESSIONS are a hand copy of scripts/market_session.py. The
build stops when their dates from today (IST) onward differ (the same comparison as watchdog.calendar_drift), so a
holiday added on one side only can't ship. Past dates are not compared. It only warns (does not stop) when the
calendar has no holiday at all for a year that starts within 45 days: the list for that year has to come from
NSE's circular via scripts/market_session.py, never from this script. BUILD_TODAY=YYYY-MM-DD overrides "today" for tests.

Usage: python scripts/build_dashboard.py [src] [out]   (defaults: app.src.html index.html)
Needs no node or npm. esbuild is ONE pinned file: the npm package of its Linux x64 program, downloaded from the
npm registry and checked against the sha512 below BEFORE it is unpacked or run. A file that does not match stops the
build (exit 1) with index.html untouched. Nothing else is fetched. To build offline, set ESBUILD_TARBALL to a local copy
of the same .tgz (it gets the same check). To change the esbuild version, change ESBUILD_VERSION and ESBUILD_SHA512
together (the value is `npm view @esbuild/linux-x64@<version> dist.integrity`) and confirm index.html comes out right.
"""
import base64
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

# ---- PINNED BUILD TOOL: the only thing this build downloads. Change the three values together. ----
ESBUILD_VERSION = "0.24.0"
ESBUILD_URL = f"https://registry.npmjs.org/@esbuild/linux-x64/-/linux-x64-{ESBUILD_VERSION}.tgz"
ESBUILD_SHA512 = "sha512-vbutsFqQ+foy3wSSbmjBXXIJ6PL3scghJoM8zCL142cGaZKAdCZHyf+Bpu/MmX9zT9Q0zFBVKb36Ma5Fzfa8xA=="
# ---------------------------------------------------------------------------------------------------
ESBUILD_MAX_TGZ = 30_000_000
MAX_BYTES = 1_500_000


def fail(msg):
    print(f"::error::{msg}")
    sys.exit(1)


def verified_esbuild(tmp):
    """Fetch the pinned esbuild package, check its sha512, and only then unpack the one program file. Returns its path."""
    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "amd64"):
        fail(f"the pinned esbuild is the Linux x64 program; this machine is {sys.platform} {os.uname().machine}")
    local = os.environ.get("ESBUILD_TARBALL")
    try:
        if local:
            with open(local, "rb") as f:
                blob = f.read(ESBUILD_MAX_TGZ + 1)
        else:
            with urllib.request.urlopen(ESBUILD_URL, timeout=60) as resp:
                blob = resp.read(ESBUILD_MAX_TGZ + 1)
    except Exception as e:
        fail(f"could not get the pinned esbuild package ({type(e).__name__})")
    if len(blob) > ESBUILD_MAX_TGZ:
        fail("the esbuild package is larger than expected: not used")
    got = "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode()
    if got != ESBUILD_SHA512:
        fail(f"esbuild package failed its integrity check: expected {ESBUILD_SHA512}, got {got}. Nothing was run; index.html is unchanged.")
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            member = tar.getmember("package/bin/esbuild")
            if not member.isfile():
                raise ValueError("not a regular file")
            data = tar.extractfile(member).read()
    except Exception as e:
        fail(f"the esbuild package could not be unpacked ({type(e).__name__})")
    path = os.path.join(tmp, "esbuild")
    with open(path, "wb") as f:
        f.write(data)
    os.chmod(path, 0o700)
    return path


def calendar_check(html, src):
    """Compare the app's calendar with scripts/market_session.py for today-or-later dates. Returns (errors, warnings)."""
    errors, warnings = [], []
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import market_session as ms
    except Exception as e:   # the check can't run: say so, don't block an unrelated dashboard fix
        return errors, [f"calendar check skipped: scripts/market_session.py could not be loaded ({type(e).__name__})"]
    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    today = os.environ.get("BUILD_TODAY") or datetime.datetime.now(ist).date().isoformat()
    special = set(ms.SPECIAL_SESSIONS)
    want = {"NSE_HOLIDAYS": {d for d in ms.HOLIDAYS if d >= today} - special,
            "NSE_SPECIAL_SESSIONS": {d for d in special if d >= today}}
    got_all = set()
    for name in ("NSE_HOLIDAYS", "NSE_SPECIAL_SESSIONS"):
        m = re.search(r"const " + name + r" = \{([^}]*)\}", html)
        if not m:
            errors.append(f"{name} not found in {src} (it must stay one object literal: the watchdog reads it the same way)")
            continue
        dates = set(re.findall(r'"(\d{4}-\d{2}-\d{2})"', m.group(1)))
        got_all |= dates
        got = {d for d in dates if d >= today}
        if name == "NSE_HOLIDAYS":
            got -= special
        if got != want[name]:
            only_app, only_ms = sorted(got - want[name]), sorted(want[name] - got)
            errors.append(f"{name} in {src} differs from scripts/market_session.py for dates from {today}: "
                          f"only in the app {only_app or 'none'}; only in market_session.py {only_ms or 'none'}")
    soon = (datetime.date.fromisoformat(today) + datetime.timedelta(days=45)).year
    for year in sorted({int(today[:4]), soon}):
        if year > int(today[:4]) and not any(d.startswith(str(year)) for d in got_all | set(ms.HOLIDAYS)):
            warnings.append(f"no NSE holidays for {year} in the app or in scripts/market_session.py yet: add NSE's {year} "
                            f"list to market_session.py and the same dates to {src} (and agents.html) before 1 January")
    return errors, warnings


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "app.src.html"
    out = sys.argv[2] if len(sys.argv) > 2 else "index.html"
    html = open(src, encoding="utf-8").read()

    cal_errors, cal_warnings = calendar_check(html, src)
    for w in cal_warnings:
        print(f"::warning::{w}")
    if cal_errors:
        fail("; ".join(cal_errors))

    scripts = list(re.finditer(r"<script([^>]*)>(.*?)</script>", html, re.S))
    babel_lib = [m for m in scripts if "Babel Standalone" in m.group(2)[:400]]
    jsx = [m for m in scripts if "text/babel" in m.group(1)]
    if len(jsx) != 1:
        fail(f"expected exactly one <script type=\"text/babel\"> block, found {len(jsx)}")
    if len(babel_lib) > 1:
        fail("found more than one Babel Standalone block")

    with tempfile.TemporaryDirectory() as tmp:
        src_js = os.path.join(tmp, "app.jsx")
        out_js = os.path.join(tmp, "app.js")
        open(src_js, "w", encoding="utf-8").write(jsx[0].group(2))
        cmd = [verified_esbuild(tmp), src_js, "--loader:.jsx=jsx", "--jsx=transform",
               "--target=es2018", "--charset=utf8", f"--outfile={out_js}", "--log-level=warning"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            fail("esbuild failed:\n" + (r.stderr or r.stdout)[-3000:])
        if r.stderr.strip():
            print(r.stderr.strip()[-2000:])
        js = open(out_js, encoding="utf-8").read()

    if "</script" in js.lower():
        js = re.sub(r"</(script)", r"<\\/\1", js, flags=re.I)   # never end the inline block early

    # Splice back to front so earlier offsets stay valid.
    page = html
    edits = [(jsx[0].start(), jsx[0].end(), "<script>\n" + js + "</script>")]
    if babel_lib:
        edits.append((babel_lib[0].start(), babel_lib[0].end(), ""))
    for start, end, text in sorted(edits, reverse=True):
        page = page[:start] + text + page[end:]
    page = page.replace("<!-- built from app.src.html -->\n", "")
    page = page.replace("<head>", "<head>\n<!-- built from app.src.html by scripts/build_dashboard.py — edit that file, not this one -->", 1)

    ver = re.search(r'BUILD_VERSION\s*=\s*"([^"]+)"', page)
    checks = [
        (ver is not None, "BUILD_VERSION missing from the output"),
        ('id="root"' in page or "id='root'" in page, "root element missing from the output"),
        ("text/babel" not in page, "a text/babel block is still present"),
        (not re.search(r"<script[^>]+src=[^>]*babel", page, re.I), "a Babel <script src> is still present"),
        (len(page.encode()) < MAX_BYTES, f"output is {len(page.encode()):,} bytes (limit {MAX_BYTES:,})"),
    ]
    for ok, msg in checks:
        if not ok:
            fail(msg)

    tmp_out = out + ".tmp"
    open(tmp_out, "w", encoding="utf-8").write(page)
    os.replace(tmp_out, out)
    vfile = os.path.join(os.path.dirname(out) or ".", "version.json")
    open(vfile + ".tmp", "w", encoding="utf-8").write(json.dumps({"build": ver.group(1)}) + "\n")
    os.replace(vfile + ".tmp", vfile)
    print(f"Built {out} from {src}: build {ver.group(1)}, {len(html.encode()):,} -> {len(page.encode()):,} bytes; wrote {vfile}")


if __name__ == "__main__":
    main()
