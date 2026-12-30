"""Hosted CI build endpoint helpers: Bearer secret by owner, body check, per-repo rate limit.
Pure functions and one small class; the routes live in cw_server."""

import hmac
import json
import re
import threading
import time
from collections import deque
from pathlib import Path

import cw_store

LIMIT = 30
WINDOW_S = 3600
SHA_RE = re.compile(r"[0-9a-f]{40}")
BODY_REMEDY = 'send {"repo": "owner/name", "pr": <positive int>, "head_sha": <40 lowercase hex>}'


def parse_body(raw):
    """-> (repo, pr, head_sha); ValueError with a message for the 400 body. Unknown fields are ignored."""
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    repo, pr, sha = body.get("repo"), body.get("pr"), body.get("head_sha")
    if not isinstance(repo, str) or not cw_store.NAME_RE.fullmatch(repo):
        raise ValueError("repo must be owner/name")
    if not isinstance(pr, int) or isinstance(pr, bool) or pr < 1:
        raise ValueError("pr must be a positive integer")
    if not isinstance(sha, str) or not SHA_RE.fullmatch(sha):
        raise ValueError("head_sha must be 40 lowercase hex characters")
    return repo, pr, sha


def secret_for(hosted, owner):
    """The secret for this owner, or None (fails closed on a missing, empty or unreadable file).
    A per-owner entry replaces the global one even when its file is bad. Read per call so a
    rotation needs no restart."""
    owners = hosted.get("ci_owner_secret_files") or {}
    key = (owner or "").lower()
    path = owners[key] if key in owners else hosted.get("ci_secret_file")
    if not path:
        return None
    try:
        return Path(path).read_text().strip() or None
    except OSError:
        return None


def authorized(header, hosted, owner):
    """True when `Authorization: Bearer <token>` matches the owner's secret. `owner` None means the global one."""
    secret = secret_for(hosted, owner)
    scheme, _, token = (header or "").partition(" ")
    return bool(secret) and scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), secret.encode())


class RateLimiter:
    """LIMIT accepted requests per repo per rolling WINDOW_S, in memory."""

    # ponytail: a restart resets the counts; persist them if a restart loop could be abused
    def __init__(self, limit=LIMIT, window=WINDOW_S, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits = {}
        self._lock = threading.Lock()

    def take(self, repo):
        """Counts one request. -> 0 when accepted, else the seconds until the oldest hit leaves the window."""
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(repo.lower(), deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(hits[0] + self.window - now) + 1)
            hits.append(now)
            return 0
