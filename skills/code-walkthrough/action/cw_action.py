"""Request a hosted walkthrough for a PR and link it in one sticky comment or the PR description. Stdlib only; inputs come from env."""

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

MARKER = "<!-- code-walkthrough -->"
BOT = "github-actions[bot]"
POLL_SECONDS = 15
RETRY_CODES = (502, 503, 504, 524)
ATTEMPTS = 4
SUFFIXES = {"done": "", "failed": " (latest build failed)", "interrupted": " (latest build failed)"}
UPDATING = " (updating)"
OWN_LINE = re.compile(r"^📖 \[Code walkthrough\]\(([^()\s]+)\)(?: \(latest build failed\)| \(updating\))? "
                      + re.escape(MARKER) + r"(?=\r?\n|\Z)", re.MULTILINE)
SLEEP = time.sleep
NOW = time.monotonic


class GHError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib carries Authorization to whatever host a redirect names, so a 3xx is an error instead."""

    def redirect_request(self, *args):
        return None


_OPEN = urllib.request.build_opener(_NoRedirect).open


def http(method, url, headers, body=None, send=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"User-Agent": "code-walkthrough-action", **headers})
    try:
        with (send or urllib.request.urlopen)(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"null"), r.headers
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read()), e.headers
        except ValueError:
            return e.code, {}, e.headers


def note(level, msg):
    print(f"::{level}::{msg}", flush=True)


def write_outputs(**kv):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.writelines(f"{k.replace('_', '-')}={v}\n" for k, v in kv.items())


def cw_call(cfg, method, path, body=None):
    return http(method, cfg["server"] + path, {"Authorization": f"Bearer {cfg['secret']}"}, body, send=_OPEN)[:2]


def post_build(cfg):
    """(code, data) from the server, or None when it stayed unreachable through every retry."""
    body = {"repo": cfg["repo"], "pr": cfg["pr"], "head_sha": cfg["sha"]}
    for attempt in range(ATTEMPTS):
        try:
            code, data = cw_call(cfg, "POST", "/api/ci/build", body)
            if code not in RETRY_CODES:
                return code, data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            pass
        if attempt < ATTEMPTS - 1:
            SLEEP(5 * 2**attempt)
    return None


def gh(cfg, method, url, body=None):
    """(data, headers) of a 2xx GitHub answer; anything else raises GHError (callers also catch LookupError/TypeError for odd shapes)."""
    try:
        code, data, headers = http(method, url, {"Authorization": f"Bearer {cfg['gh_token']}",
                                                 "Accept": "application/vnd.github+json"}, body)
    except (OSError, ValueError) as e:
        raise GHError(f"{method} {url}: {e}")
    if not 200 <= code < 300:
        raise GHError(f"{method} {url} answered {code}")
    return data, headers


def pr_head(cfg):
    return gh(cfg, "GET", f"{cfg['api']}/repos/{cfg['repo']}/pulls/{cfg['pr']}")[0]["head"]["sha"]


def wait_for(cfg, key, build_id):
    """Final status at our head, 'superseded' when the PR moved on, 'timeout' when neither happened in time."""
    deadline = NOW() + cfg["wait_minutes"] * 60
    while NOW() < deadline:
        SLEEP(POLL_SECONDS)
        try:
            code, st = cw_call(cfg, "GET", f"/api/ci/build/{key}/{build_id}")
        except (OSError, ValueError):
            continue
        if code != 200 or not isinstance(st, dict) or st.get("status") in (None, "building", "queued"):
            continue
        if st.get("head_sha") == cfg["sha"]:
            return st["status"]
        # a follow-up build is about to start and status briefly shows the old head, so only the PR's own head decides
        try:
            if pr_head(cfg) != cfg["sha"]:
                return "superseded"
        except (GHError, LookupError, TypeError):
            continue
    return "timeout"


def find_comment(cfg):
    url = f"{cfg['api']}/repos/{cfg['repo']}/issues/{cfg['pr']}/comments?per_page=100"
    while url:
        items, headers = gh(cfg, "GET", url)
        for c in items:
            if MARKER in c["body"] and c["user"]["login"] == BOT:
                return c["id"]
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", ""))
        url = m and m.group(1)


def upsert_comment(cfg, url, status):
    """`status` is None without wait: the build state would be stale the moment it is posted, so only the link goes in."""
    text = {"done": "ready", "timeout": "still building, not ready yet"}.get(status, status) if status else None
    body = f"{MARKER}\n[Code walkthrough]({url}) for `{cfg['sha'][:7]}`" + (f": {text}" if text else "")
    cid = find_comment(cfg)
    base = f"{cfg['api']}/repos/{cfg['repo']}/issues"
    if cid:
        gh(cfg, "PATCH", f"{base}/comments/{cid}", {"body": body})
    else:
        gh(cfg, "POST", f"{base}/{cfg['pr']}/comments", {"body": body})


def with_line(body, line):
    """`body` with our one line at the top; the author's own text is never altered."""
    nl = "\r\n" if "\r\n" in body else "\n"
    m = OWN_LINE.search(body)
    if m and m.start() == 0:
        return line + body[m.end():]
    if m:
        end = body.find("\n", m.end())
        body = body[:m.start()] + (body[end + 1:] if end >= 0 else "")
    return line + nl + nl + body if body else line


def update_description(cfg, url, status):
    """`status` is None without wait: no later run would clear a suffix. `url` None re-marks an existing line only."""
    pull_url = f"{cfg['api']}/repos/{cfg['repo']}/pulls/{cfg['pr']}"
    pull = gh(cfg, "GET", pull_url)[0]
    if pull["head"]["sha"] != cfg["sha"]:
        return
    suffix = SUFFIXES.get(status, UPDATING) if status else ""
    old = pull["body"] or ""
    if url is None:
        m = OWN_LINE.search(old)
        if not m:
            return
        url = m.group(1)
    new = with_line(old, f"📖 [Code walkthrough]({url}){suffix} {MARKER}")
    if new != old:
        gh(cfg, "PATCH", pull_url, {"body": new})


def publish(cfg, url, status):
    if not cfg["comment"] or status == "superseded":
        return
    in_description = cfg.get("link_in") == "description"
    try:
        (update_description if in_description else upsert_comment)(cfg, url, status)
    except (GHError, LookupError, TypeError) as e:
        note("warning", f"could not update the PR {'description' if in_description else 'comment'}: {e}")


def mark_unbuilt(cfg):
    """No build for this head, and the run that wrote "(updating)" may be cancelled: nothing else would clear it."""
    if cfg.get("link_in") == "description":
        publish(cfg, None, "failed")


def run(cfg):
    res = post_build(cfg)
    if res is None:
        note("warning", "code-walkthrough server unreachable; skipping")
        mark_unbuilt(cfg)
        return 0
    code, data = res
    if code == 409:
        note("notice", f"head moved to {data.get('head_sha')}; a newer push runs its own workflow")
        write_outputs(status="stale", head_sha=cfg["sha"])
        return 0
    if code == 429:
        note("warning", "code-walkthrough rate limit reached; skipping")
        mark_unbuilt(cfg)
        return 0
    if code != 202:
        note("error", f"code-walkthrough server answered {code}: {data.get('error')} {data.get('remedy', '')}".strip())
        mark_unbuilt(cfg)
        return 1
    url, status = data["url"], data["status"]
    if cfg["wait"]:
        if cfg.get("link_in") == "description":
            publish(cfg, url, status)
        status = wait_for(cfg, data["key"], data["id"])
    if status == "timeout":
        message = (f"Walkthrough wait expired after {cfg['wait_minutes']:g} minutes. "
                   "Completion unconfirmed. Check the linked page for progress.")
        note("error" if cfg.get("fail_on_timeout") else "warning", message)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
                summary.write(f"**{message}**\n")
    elif status in ("failed", "interrupted"):
        note("warning", f"Walkthrough build {status}. Check the linked page for details.")
    write_outputs(url=url, status=status, head_sha=cfg["sha"])
    publish(cfg, url, status if cfg["wait"] else None)
    return 1 if status == "timeout" and cfg.get("fail_on_timeout") else 0


def config(env):
    server = env["CW_SERVER"].rstrip("/")
    url = urllib.parse.urlsplit(server)
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1")):
        sys.exit("::error::server-url must be https://")
    try:
        minutes = float(env.get("CW_WAIT_MINUTES") or 30)
    except ValueError:
        sys.exit("::error::wait-minutes must be a positive number")
    if not math.isfinite(minutes * 60) or minutes <= 0:
        sys.exit("::error::wait-minutes must be a positive number")
    link_in = env.get("CW_LINK_IN") or "comment"
    if link_in not in ("comment", "description"):
        sys.exit("::error::link-in must be comment or description")
    return {
        "server": server,
        "secret": env["CW_SECRET"],
        "repo": env["CW_REPO"],
        "pr": int(env["CW_PR"]),
        "sha": env["CW_HEAD_SHA"],
        "wait": env.get("CW_WAIT") == "true",
        "wait_minutes": minutes,
        "fail_on_timeout": env.get("CW_FAIL_ON_TIMEOUT") == "true",
        "comment": env.get("CW_COMMENT", "true") == "true",
        "link_in": link_in,
        "gh_token": env.get("GITHUB_TOKEN", ""),
        "api": env.get("GITHUB_API_URL", "https://api.github.com").rstrip("/"),
    }


if __name__ == "__main__":
    sys.exit(run(config(os.environ)))
