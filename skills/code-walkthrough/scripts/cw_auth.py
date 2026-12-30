#!/usr/bin/env python3
"""Hosted-mode GitHub sign-in (classic OAuth App, `repo` scope) and in-memory sessions.

The user's token lives in the Session and nowhere else: not on disk, not in env. Stdlib only.
"""

import hmac
import http.client
import json
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.cookies import SimpleCookie
from pathlib import Path

SESSION_COOKIE = "__Host-cw_s"
STATE_COOKIE = "__Host-cw_st"
SESSION_TTL_S = 24 * 3600
STATE_TTL_S = 600
ACCESS_TTL_S = 300
PRUNE_AT = 1000
NO_ACCESS = {"read": False, "thread": False}
UNKNOWN_ACCESS = {"read": False, "thread": False, "unknown": True}


class AuthError(Exception):
    pass


@dataclass
class Session:
    user_id: int
    login: str
    token: str
    csrf: str
    expires: float


class Sessions:
    def __init__(self):
        self._lock = threading.Lock()
        self._by_sid = {}
        self._used_states = {}
        self._access = {}

    def create(self, user_id, login, token):
        """-> sid. Expired sessions are pruned once the table passes PRUNE_AT, so it stays bounded by 24h of logins."""
        now = time.time()
        sid = secrets.token_urlsafe(32)
        session = Session(user_id, login, token, secrets.token_urlsafe(32), now + SESSION_TTL_S)
        with self._lock:
            if len(self._by_sid) > PRUNE_AT:
                self._by_sid = {k: s for k, s in self._by_sid.items() if s.expires > now}
            self._by_sid[sid] = session
        return sid

    def use_state(self, state):
        """True once per fresh state. The state cookie is stateless, so a captured copy would replay
        without this; the issue time inside the state bounds the table to STATE_TTL_S. Called only
        after GitHub accepted the code, so a forged state cannot take a slot, and real single-use
        codes bound the table."""
        now = time.time()
        fresh = state_fresh(state)
        with self._lock:
            if len(self._used_states) > PRUNE_AT:
                self._used_states = {s: t for s, t in self._used_states.items() if now - t <= STATE_TTL_S}
            if not fresh or state in self._used_states:
                return False
            self._used_states[state] = now
            return True

    def repo_access(self, session, repo):
        """-> {"read", "thread"} for this reviewer on owner/name, from one GET /repos/{repo} with their own
        token, cached per (user, repo) for ACCESS_TTL_S. A refusal from GitHub is cached; a network
        error is not. Threads need push or triage, so strangers on a public repo can only read."""
        key, now = (session.user_id, repo.lower()), time.time()
        with self._lock:
            hit = self._access.get(key)
        if hit and now - hit[0] < ACCESS_TTL_S:
            return hit[1]
        try:
            info = _github("GET", f"https://api.github.com/repos/{repo}", token=session.token)
            perms = info.get("permissions") if isinstance(info, dict) else None
            perms = perms if isinstance(perms, dict) else {}
            access = {"read": isinstance(info, dict), "thread": bool(perms.get("push") or perms.get("triage"))}
        except urllib.error.HTTPError as e:
            if not _is_denial(e):
                return UNKNOWN_ACCESS
            access = NO_ACCESS
        except (OSError, ValueError, http.client.HTTPException):
            return UNKNOWN_ACCESS
        with self._lock:
            if len(self._access) > PRUNE_AT:
                self._access = {k: v for k, v in self._access.items() if now - v[0] < ACCESS_TTL_S}
            self._access[key] = (now, access)
        return access

    def get(self, sid):
        with self._lock:
            session = self._by_sid.get(sid)
        return session if session and session.expires > time.time() else None


def _is_denial(e):
    """A real refusal, not a rate limit or a GitHub outage, so it is safe to cache."""
    if e.code == 404:
        return True
    if e.code not in (401, 403):
        return False
    headers = e.headers or {}
    if headers.get("x-ratelimit-remaining") == "0" or headers.get("retry-after"):
        return False
    try:
        return b"rate limit" not in (e.read() or b"").lower()
    except (OSError, ValueError):
        return True


def state_fresh(state):
    try:
        return 0 <= time.time() - int(state.split("~", 1)[0]) <= STATE_TTL_S
    except ValueError:
        return False


def _github(method, url, data=None, token=None):
    """The only network call in this module; tests replace it. -> parsed JSON."""
    headers = {"Accept": "application/json", "User-Agent": "code-walkthrough"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as resp:
        return json.loads(resp.read())


def safe_next(value):
    """An in-site path only: no scheme, no host, no backslash (browsers read `/\\evil` as `//evil`)."""
    parts = urllib.parse.urlsplit(value or "")
    if (value and value.isascii() and value.isprintable() and value.startswith("/") and not value.startswith("//")
            and "\\" not in value and not parts.scheme and not parts.netloc):
        return value
    return "/"


def _cookie(name, value, max_age):
    return ("Set-Cookie", f"{name}={value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age={max_age}")


def cookie_value(cookie_header, name):
    jar = SimpleCookie()
    try:
        jar.load(cookie_header or "")
    except Exception:
        return None
    morsel = jar.get(name)
    return morsel.value if morsel else None


def login_redirect(hosted, next_url):
    """-> (location, set_cookie_headers). State and next ride in a short-lived cookie, so there is no
    pending-login table to grow."""
    state = f"{int(time.time())}~{secrets.token_urlsafe(24)}"
    query = urllib.parse.urlencode({
        "client_id": hosted["github_client_id"], "scope": "repo", "state": state,
        "redirect_uri": hosted["public_url"] + "/auth/callback"})
    packed = f"{state}.{urllib.parse.quote(safe_next(next_url), safe='')}"
    return "https://github.com/login/oauth/authorize?" + query, [_cookie(STATE_COOKIE, packed, STATE_TTL_S)]


def callback(hosted, sessions, qs, cookie_header):
    """-> (location, set_cookie_headers); raises AuthError. The state in the query must equal the one
    in the cookie this browser got at /auth/login."""
    packed = cookie_value(cookie_header, STATE_COOKIE) or ""
    state, _, next_quoted = packed.partition(".")
    given = (qs.get("state") or [""])[0]
    code = (qs.get("code") or [""])[0]
    if not code and qs.get("error"):
        raise AuthError("sign-in cancelled")
    if not code or not state_fresh(state) or not hmac.compare_digest(given.encode(), state.encode()):
        raise AuthError("bad state")
    try:
        secret = Path(hosted["github_client_secret_file"]).read_text().strip()
        grant = _github("POST", "https://github.com/login/oauth/access_token", {
            "client_id": hosted["github_client_id"], "client_secret": secret, "code": code,
            "redirect_uri": hosted["public_url"] + "/auth/callback"})
        token = grant.get("access_token") if isinstance(grant, dict) else None
        user = _github("GET", "https://api.github.com/user", token=token) if token else None
    except (OSError, ValueError, http.client.HTTPException) as e:
        print(f"github sign-in failed: {e}", file=sys.stderr, flush=True)
        raise AuthError("GitHub sign-in failed") from e
    if not token or not isinstance(user, dict) or not isinstance(user.get("id"), int) or not user.get("login"):
        raise AuthError("GitHub sign-in failed")
    if not sessions.use_state(state):
        raise AuthError("bad state")
    sid = sessions.create(user["id"], user["login"], token)
    return safe_next(urllib.parse.unquote(next_quoted)), [
        _cookie(SESSION_COOKIE, sid, SESSION_TTL_S), _cookie(STATE_COOKIE, "", 0)]
