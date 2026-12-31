#!/usr/bin/env python3
"""Shared helpers for the daemon, MCP bridge and run driver: paths under $CODE_WALKTHROUGH_HOME,
atomic JSON read/write, a per-meta.json in-process lock, config loading and the one daemon lock
that keeps a single `cw_server.py serve` alive at a time.

Stdlib only, no network.
"""

import copy
import fcntl
import functools
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import tempfile
import threading
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from state import _stable_id  # noqa: E402  one owner of the localStorage id

PROTOCOL = 1


@functools.lru_cache(maxsize=1)
def code_id():
    """Tells a daemon from an older install apart from the bridge's own code; a path would break when the same version is installed in two places."""
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for sub in ("scripts", "assets", "prompts"):
        for f in sorted((root / sub).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("test_"):
                digest.update(f.relative_to(root).as_posix().encode())
                digest.update(f.read_bytes())
    return digest.hexdigest()[:16]


ID_RE = re.compile(r"^(pr-\d+-[0-9a-f]{4}|cmp-[0-9a-f]{8})$")
KEY_RE = re.compile(r"^[A-Za-z0-9._-]+-[0-9a-f]{6}$")
SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")  # the slug becomes a filename
REF_OPEN_RE = re.compile(r"(`{3,})ref (.*)")


def replace_ref_fences(text, repl):
    """Replace each closed ```ref fence with repl(header); an unclosed open stays text.

    A line scanner, not a regex: many unclosed opens made the regex quadratic."""
    lines = text.split("\n")
    out = []
    i = 0
    min_failed = None  # a run of this length found no closer, so no longer run can either
    while i < len(lines):
        m = REF_OPEN_RE.fullmatch(lines[i])
        if m and (min_failed is None or len(m.group(1)) < min_failed):
            n = len(m.group(1))
            for j in range(i + 1, len(lines)):
                tail = lines[j].rstrip(" \t")
                if len(tail) >= n and not tail.strip("`"):
                    out.append(repl(m.group(2)))
                    i = j + 1
                    break
            else:
                min_failed = n
                out.append(lines[i])
                i += 1
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def strip_ref_fences(text):
    return replace_ref_fences(text, lambda _header: "")


DEFAULTS = {
    "profiles": {},
    "roles": {},
    "max_concurrency": 4,
    "timeout_s": 300,
    "max_conversation_tokens": 200000,
    "small_diff_lines": 1500,
    "batch_max_lines": 400,
    "batch_max_count": 8,
    "visual_workers": 0,  # inherit the global model limit
    "initial_visual_groups": 0,  # all eligible groups unless explicitly staged
    "batch_max_tokens": 32000,
    "batch_max_chars": 120000,
    "trust": {"repos": [], "orgs": []},
    "repos": {},
    "port": 27183,
}

_META_LOCKS = {}
_META_LOCKS_GUARD = threading.Lock()

_DIR_LOCKS = {}
_DIR_LOCKS_GUARD = threading.Lock()


class CWError(Exception):
    def __init__(self, message, remedy=None):
        super().__init__(message)
        self.remedy = remedy


def cli_guard(fn, *args):
    """Run a CLI entry whose config or daemon checks can raise CWError: one error line, exit 1."""
    try:
        return fn(*args)
    except CWError as e:
        print(f"error: {e}" + (f"\n  remedy: {e.remedy}" if e.remedy else ""), file=sys.stderr)
        return 1


def home():
    env = os.environ.get("CODE_WALKTHROUGH_HOME")
    path = Path(env) if env else Path.home() / ".code-walkthrough"
    if not path.exists():
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    return path


def store_root():
    return home() / "w"


def server_json_path():
    return home() / "server.json"


def lock_path():
    return home() / "server.lock"


def log_path():
    return home() / "server.log"


def config_path():
    return home() / "config.json"


def token_path():
    return home() / "token"


TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,}$")


def load_or_create_token():
    """Load the daemon auth token from token_path(), minting and persisting a fresh one if
    missing or malformed. Kept stable across daemon restarts so a page tab opened before a
    restart can still save its drafts."""
    path = token_path()
    try:
        token = path.read_text().strip()
    except OSError:
        token = ""
    if TOKEN_RE.fullmatch(token):
        if stat.S_IMODE(path.stat().st_mode) != 0o600:
            os.chmod(path, 0o600)
        return token
    return _mint_token(path)


def _mint_token(path):
    token = secrets.token_urlsafe(32)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    return token


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def repo_key(toplevel):
    basename = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(toplevel)) or "repo"
    digest = hashlib.sha256(toplevel.encode()).hexdigest()[:6]
    return f"{basename}-{digest}"


def walkthrough_id(target, pr=None, repo=None):
    return _stable_id(repo, pr, target)


def walkthrough_dir(key, wid, create=False):
    if not KEY_RE.fullmatch(key) or not ID_RE.fullmatch(wid):
        raise ValueError(f"bad key or id: {key!r}/{wid!r}")
    base = store_root().resolve()
    resolved = (base / key / wid).resolve()
    if base not in resolved.parents:
        raise ValueError(f"escapes store root: {key!r}/{wid!r}")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def atomic_write(path, text, mode=None):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        os.unlink(tmp)
        raise


def write_json(path, obj, mode=None):
    atomic_write(path, json.dumps(obj, indent=2), mode)


def update_meta(d, fn):
    """Mutate meta.json under a per-directory lock. In-process only: the daemon is the one
    writer, so this does not need to span processes (ponytail: upgrade to flock if that stops
    being true)."""
    d = Path(d)
    key = str(d)
    with _META_LOCKS_GUARD:
        lock = _META_LOCKS.setdefault(key, threading.Lock())
    with lock:
        meta = read_meta(d) or {}
        fn(meta)
        meta["updated_at"] = now_iso()
        write_json(d / "meta.json", meta)
        return copy.deepcopy(meta)


def read_meta(d):
    return read_json(Path(d) / "meta.json", default=None)


def dir_lock(d):
    """Per-walkthrough-directory in-process lock, module dict keyed by str(d) like
    update_meta's own lock. Held by cw_run._final_build from prepare through render, and by
    phase 5's /post* server handlers -- lives here, not in cw_run, so cw_server tests that
    inject a fake runner still serialize against the same lock."""
    key = str(d)
    with _DIR_LOCKS_GUARD:
        return _DIR_LOCKS.setdefault(key, threading.Lock())


def user_dir(d, session):
    """Where one reviewer's own notes live: d itself on localhost (no session), d/users/<GitHub id> hosted.
    session is a session or a bare GitHub id."""
    return Path(d) if session is None else Path(d) / "users" / str(getattr(session, "user_id", session))


def pr_authored_by(meta, login):
    """Hosted own_pr: whether this reviewer's login is the PR author recorded at build time; None when unknown."""
    author = meta.get("pr_author")
    return author.lower() == login.lower() if author and login else None


def _is_user_note(n):
    return n.get("origin") == "local" and n.get("state") in ("draft", "in_review")


def _overlay(shared, mine, keep=None):
    """shared plus the notes in `mine` (those passing keep) whose id shared does not already have."""
    ids = {n.get("id") for n in shared}
    return shared + [n for n in mine if (keep is None or keep(n)) and n.get("id") not in ids]


def user_notes(d, session):
    """Shared posted and GitHub notes plus this reviewer's own in_review notes and drafts."""
    shared = (read_json(Path(d) / "state.json", default=None) or {}).get("notes", [])
    if session is None:
        return shared
    mine = (read_json(user_dir(d, session) / "state.json", default=None) or {}).get("notes", [])
    return _overlay(shared, mine)


def merge_user_state(d, session):
    """Hosted: writes users/<id>/state.json as the shared meta and notes plus the user's own, the
    shape notes.py works on unchanged. Under dir_lock. -> its path."""
    split_user_state(d, session, recover=True)
    ud = user_dir(d, session)
    ud.mkdir(parents=True, exist_ok=True)
    shared = read_json(Path(d) / "state.json", default=None) or {}
    mine = (read_json(ud / "state.json", default=None) or {}).get("notes", [])
    write_json(ud / "state.json", {"meta": shared.get("meta") or {},
                                   "notes": _overlay(shared.get("notes", []), mine, _is_user_note)})
    return ud / "state.json"


def split_user_state(d, session, recover=False):
    """Undo merge_user_state, under dir_lock: notes that are no longer draft or in_review go to the
    shared state.json (upserted by id; a posted note drops the shared GitHub copy with its gh_id),
    the rest stay in the user's file. Safe to call twice. recover (a merged file left by a crash)
    moves only local notes, so a stale copy never overwrites GitHub notes a sync has since updated."""
    ud = user_dir(d, session)
    merged = read_json(ud / "state.json", default=None)
    if not isinstance(merged, dict) or "meta" not in merged:
        return
    notes = merged.get("notes", [])
    shared = read_json(Path(d) / "state.json", default=None) or {}
    gh_ids = {n.get("gh_id") for n in notes if n.get("origin") == "local" and n.get("gh_id") is not None
              and not _is_user_note(n)}
    dupe = lambda n: n.get("origin") == "github" and n.get("gh_id") in gh_ids  # noqa: E731
    moved = {n.get("id"): n for n in notes if not _is_user_note(n) and not dupe(n)
             and not (recover and n.get("origin") != "local")}
    kept = [moved.pop(n.get("id"), n) for n in shared.get("notes", []) if not dupe(n)]
    merged_notes = kept + list(moved.values())
    if merged_notes != shared.get("notes"):
        shared["notes"] = merged_notes
        write_json(Path(d) / "state.json", shared)
    write_json(ud / "state.json", {"notes": [n for n in notes if _is_user_note(n)]})


def usage_total(meta):
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = None
    for role_usage in (meta or {}).get("usage", {}).values():
        prompt_tokens += role_usage.get("prompt_tokens", 0)
        completion_tokens += role_usage.get("completion_tokens", 0)
        role_cost = role_usage.get("cost_usd")
        if role_cost is not None:
            cost_usd = (cost_usd or 0.0) + role_cost
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cost_usd": cost_usd}


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config():
    path = config_path()
    if not path.exists():
        return copy.deepcopy(DEFAULTS)
    data = read_json(path, default=None)
    if data is None:
        raise CWError(f"invalid config: {path}", remedy=f"fix {path}")
    return _deep_merge(DEFAULTS, data)


_CONFIG_LOCK = threading.Lock()


def update_config(fn):
    """Mutate the raw config.json (not DEFAULTS-merged) under a lock and write it back atomically.
    ponytail: in-process lock only, a concurrent hand edit can be lost."""
    path = config_path()
    with _CONFIG_LOCK:
        if path.exists():
            raw = read_json(path, default=None)
            if not isinstance(raw, dict):
                raise CWError(f"invalid config: {path}", remedy=f"fix {path}")
        else:
            raw = {}
        trust = raw.get("trust")
        bad = trust is not None and (
            not isinstance(trust, dict)
            or any(
                not isinstance(trust.get(n, []), list) or not all(isinstance(x, str) for x in trust.get(n, []))
                for n in ("repos", "orgs")
            )
        )
        if bad:
            raise CWError("invalid config: trust must be {repos: [str], orgs: [str]}",
                          remedy="fix trust in config.json")
        fn(raw)
        write_json(path, raw, mode=0o600)


def role_profile(config, role, agent=None):
    """agent: a validated {config_dir, model} the user picked; it overrides a claude-code profile only."""
    roles = config.get("roles", {})
    name = roles.get(role)
    if name is None and role == "escalate":
        name = roles.get("prose")
    if name is None and role == "thread":
        name = roles.get("ask")
    if name is None and role == "glossary":
        name = roles.get("prose")
    if name is None:
        return None
    profile = config.get("profiles", {}).get(name)
    kind = (profile or {}).get("kind", "openai")
    if kind not in ("openai", "claude-code"):
        raise CWError(
            f"profile {name!r}: unknown kind {kind!r}",
            remedy=f"kind is openai or claude-code in {config_path()}",
        )
    need = ("model",) if kind == "claude-code" else ("base_url", "model")
    missing = [key for key in need if not (profile or {}).get(key)]
    if missing:
        raise CWError(
            f"profile {name!r} for role {role!r} has no {'/'.join(missing)}",
            remedy=f"fix profiles.{name} in {config_path()}",
        )
    if kind == "claude-code":
        if profile.get("effort") not in (None, "low", "medium", "high"):
            raise CWError(f"invalid Claude effort for profile {name!r}: use low, medium or high")
        model = profile["model"]
        if agent:
            model, profile = agent["model"], {**profile, "config_dir": agent["config_dir"]}
        if role == "glossary":
            model = profile["model"] if roles.get("glossary") else "haiku"
        profile = {**profile, "model": model}
    return {**profile, "name": name}


NAME_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/([A-Za-z0-9._][A-Za-z0-9._-]{0,99})$")
HOSTED_KEYS = ("public_url", "github_client_id", "github_client_secret_file", "pat_dir")
_ASKPASS = """#!/bin/sh
case "$1" in
  Username*) echo x-access-token ;;
  *[@/]github.com\\'*) printf '%s\\n' "$GH_TOKEN" ;;
esac
"""


def valid_port(p):
    return isinstance(p, int) and not isinstance(p, bool) and 0 < p < 65536


@functools.cache
def hosted():
    """The validated `hosted` config block, or None when hosted mode is off. Read once per process:
    a later config edit or breakage cannot flip a running process's mode."""
    raw = read_json(config_path(), default=None)
    block = _validate_hosted(raw.get("hosted"), raw.get("port")) if isinstance(raw, dict) else None
    if block is None and os.environ.get("CW_HOSTED") == "1":
        raise CWError("CW_HOSTED=1 but config.json has no valid hosted block",
                      remedy=f"fix or restore {config_path()}")
    return block


def _validate_hosted(block, port):
    if block is None:
        return None
    fix = f"fix hosted in {config_path()}: public_url, github_client_id, github_client_secret_file, pat_dir"
    if not isinstance(block, dict) or any(not isinstance(block.get(k), str) or not block[k] for k in HOSTED_KEYS):
        raise CWError("invalid hosted config: all four keys must be non-empty strings", remedy=fix)
    bad_url = CWError("invalid hosted config: public_url must be https://host[:port], no path or credentials",
                      remedy=fix)
    url = urllib.parse.urlsplit(block["public_url"].rstrip("/"))
    try:
        url_port = url.port
    except ValueError:
        raise bad_url from None
    if (url.scheme != "https" or not url.hostname or url.path or url.query or url.fragment
            or url.username is not None or url.password is not None):
        raise bad_url
    ci_files = block.get("ci_owner_secret_files", {})
    if not isinstance(ci_files, dict):
        raise CWError("invalid hosted config: ci_owner_secret_files must be an object of owner -> absolute path",
                      remedy=fix)
    optional = {"ci_secret_file": block["ci_secret_file"]} if "ci_secret_file" in block else {}
    for key, path in {"github_client_secret_file": block["github_client_secret_file"], "pat_dir": block["pat_dir"],
                      **optional, **{f"ci_owner_secret_files[{o}]": p for o, p in ci_files.items()}}.items():
        if not isinstance(path, str) or not os.path.isabs(path):
            raise CWError(f"invalid hosted config: {key} must be an absolute path", remedy=fix)
    if not valid_port(port):  # DEFAULTS would mask a missing port, and hosted mode never falls back
        raise CWError("hosted mode needs an integer `port` in config.json", remedy="set `port` in config.json")
    if len({str(o).lower() for o in ci_files}) != len(ci_files):
        raise CWError("invalid hosted config: ci_owner_secret_files has owners that differ only in case", remedy=fix)
    extra = block.get("instructions", {})
    if (not isinstance(extra, dict)
            or any(not (k == "*" or NAME_RE.fullmatch(k)) or not isinstance(v, str) or not v.strip()
                   for k, v in extra.items())
            or len({k.lower() for k in extra}) != len(extra)):
        raise CWError('invalid hosted config: instructions must be an object of "*" or owner/name '
                      "(unique ignoring case) -> non-empty string", remedy=fix)
    host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
    netloc = host + (f":{url_port}" if url_port and url_port != 443 else "")
    return {**{k: block[k] for k in HOSTED_KEYS}, "public_url": f"https://{netloc}", "netloc": netloc,
            "ci_secret_file": block.get("ci_secret_file"),
            "ci_owner_secret_files": {str(o).lower(): p for o, p in ci_files.items()},
            "instructions": {k.lower(): v.strip() for k, v in extra.items()}}


def server_instructions(gh_repo):
    """The admin's hosted.instructions for owner/name: the "*" text, then the repo's. "" in localhost mode."""
    extra = (hosted() or {}).get("instructions") or {}
    keys = ["*"] + ([gh_repo.lower()] if gh_repo else [])
    return "\n\n".join(extra[k] for k in keys if k in extra)


@functools.cache
def _hosted_files():
    """-> (empty gh config dir, askpass script), made once per process; nothing secret in either."""
    empty = home() / "gh-empty"
    empty.mkdir(mode=0o700, exist_ok=True)
    askpass = home() / "askpass"
    if not os.access(askpass, os.X_OK) or askpass.read_text() != _ASKPASS:
        atomic_write(askpass, _ASKPASS, 0o700)
    return str(empty), str(askpass)


def hardened_vars():
    """Env that keeps host gh config and git credential helpers out of every subprocess. Nothing secret."""
    return {"GH_CONFIG_DIR": _hosted_files()[0], "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "credential.helper",
            "GIT_CONFIG_VALUE_0": "", "GIT_TERMINAL_PROMPT": "0"}


def harden_env():
    """Hosted daemon start: refuse an ambient token, then apply hardened_vars to os.environ."""
    if os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"):
        raise CWError("hosted mode: GH_TOKEN/GITHUB_TOKEN is set in the daemon environment",
                      remedy="unset it; PATs live in pat_dir files")
    os.environ.update(hardened_vars())


def read_env(gh_repo):
    """Env for one GitHub read or fetch of owner/name. Hosted adds that owner's PAT as GH_TOKEN,
    in the returned dict only (never os.environ)."""
    env = {k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN")}
    cfg = hosted()
    if cfg is None:
        return env
    match = NAME_RE.fullmatch(gh_repo) if isinstance(gh_repo, str) else None
    if not match:
        raise CWError(f"bad repo for a hosted read: {gh_repo!r}", remedy="use owner/name")
    pat = Path(cfg["pat_dir"]) / match.group(1).lower()
    remedy = f"add {pat} (a read-only PAT for {match.group(1).lower()}), chmod 600"
    try:
        st = os.lstat(pat)
    except OSError:
        raise CWError(f"no PAT for owner {match.group(1)}", remedy=remedy) from None
    if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600 or st.st_uid != os.getuid():
        raise CWError(f"{pat} must be a regular file, mode 0600, owned by the daemon user",
                      remedy=f"chmod 600 {pat}")
    token = pat.read_text().strip()
    if not token:
        raise CWError(f"{pat} is empty", remedy=remedy)
    if not os.access(_hosted_files()[1], os.X_OK):  # deleted or chmod'd since the cached write
        _hosted_files.cache_clear()
    return {**env, **hardened_vars(), "GH_TOKEN": token, "GIT_ASKPASS": _hosted_files()[1]}


def acquire_daemon_lock():
    """A lock file holding a dead pid but no live flock is simply unlocked, so the next
    daemon takes it over (8.6): the pid field is diagnostics only, the kernel-held flock is
    the real lock and a killed process always drops it."""
    f = open(lock_path(), "a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f
