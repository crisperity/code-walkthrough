#!/usr/bin/env python3
"""Hosted-mode daemon: route allowlist, sign-in, sessions, CSRF, Host/Origin, page payload.
No network and no real credentials: cw_auth._github is replaced, secrets are temp files."""

import http.client
import inspect
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_auth  # noqa: E402
import cw_ci  # noqa: E402
import cw_index  # noqa: E402
import cw_mcp  # noqa: E402
import cw_server  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402
from test_cw_server import KEY, WID, FakeRunner  # noqa: E402
from test_cw_server import _make_walkthrough as _make_local  # noqa: E402


def _make_walkthrough(home, **kw):
    """A walkthrough of o/r: hosted mode only serves walkthroughs of a GitHub repo."""
    d, meta = _make_local(home, **kw)
    meta["gh_repo"] = "o/r"
    cw_store.write_json(d / "meta.json", meta)
    return d, meta


PUBLIC = "https://cw.test"
HOST = "cw.test"
PAGE = f"/walkthrough/{KEY}/{WID}/"
Resp = namedtuple("Resp", "status headers body")


class FakeGitHub:
    def __init__(self):
        self.calls = []
        self.used_codes = set()

    def __call__(self, method, url, data=None, token=None):
        self.calls.append((method, url, data, token))
        if url.endswith("/access_token"):
            if data["code"] in self.used_codes:
                return {"error": "bad_verification_code"}
            self.used_codes.add(data["code"])
            return {"access_token": "gho_fake"}
        return {"id": 42, "login": "alice"}


@contextmanager
def hosted_env(monkeypatch, port=1):
    with cw_testlib.temp_home() as home:
        cw_testlib.hosted_config(home, port=port)
        hardened = []
        monkeypatch.setattr(cw_store, "harden_env", lambda: hardened.append(1))
        github = FakeGitHub()
        monkeypatch.setattr(cw_auth, "_github", github)
        github.hardened = hardened
        yield home, github


@contextmanager
def hosted_daemon(monkeypatch):
    with hosted_env(monkeypatch) as (home, github):
        daemon = cw_server.Daemon(write_server_json=False).start()
        try:
            yield home, daemon, github
        finally:
            daemon.stop()


def call(daemon, method, path, *, host=HOST, **kw):
    return Resp(*cw_testlib.request(daemon, method, path, host=host, return_headers=True, **kw))


def header(resp, name):
    return next((v for k, v in resp.headers if k.lower() == name.lower()), None)


def set_cookies(resp):
    return {v.split("=", 1)[0]: v for k, v in resp.headers if k.lower() == "set-cookie"}


def _assert_cookie_flags(cookie):
    for flag in ("HttpOnly", "Secure", "SameSite=Lax", "Path=/"):
        assert flag in cookie


def sign_in(daemon, next_="/walkthrough"):
    """Full login round trip. -> (callback response, Cookie header for the new session)."""
    login = call(daemon, "GET", "/auth/login?next=" + urllib.parse.quote(next_, safe=""))
    state = urllib.parse.parse_qs(urllib.parse.urlsplit(header(login, "Location")).query)["state"][0]
    packed = set_cookies(login)["__Host-cw_st"].split(";")[0].split("=", 1)[1]
    cb = call(daemon, "GET", f"/auth/callback?code={state}&state={state}", headers={"Cookie": f"__Host-cw_st={packed}"})
    sid = set_cookies(cb).get("__Host-cw_s", "").split(";")[0]
    return cb, sid


def live_blob(body):
    html = body.decode()
    start = html.index("window.CW_LIVE=") + len("window.CW_LIVE=")
    return json.loads(html[start:html.index(";</script>", start)])


def sse_snapshot(daemon, cookie):
    sock = socket.create_connection(("127.0.0.1", daemon.port), timeout=5)
    try:
        sock.sendall(f"GET /api/walkthrough/{KEY}/{WID}/events HTTP/1.1\r\nHost: {HOST}\r\nCookie: {cookie}\r\n\r\n".encode())
        raw = cw_testlib.sse_read_until(sock, b"}\n\n")
    finally:
        sock.close()
    return raw.decode()


def _sample(rx):
    groups = {"[^/]+": "x", "t?q-[0-9a-f]{8}": "q-0123abcd", "o-[0-9a-f]{8}": "o-0123abcd"}
    path = re.sub(r"\(([^()]*)\)", lambda m: groups.get(m.group(1), m.group(1).split("|")[0]), rx.pattern)
    return path.strip("^$").replace("/?", "")


def _probes():
    regexes = [v for k, v in vars(cw_server).items()
               if k.endswith("_RE") and isinstance(v, re.Pattern) and v.pattern.startswith("^/")]
    sources = "".join(inspect.getsource(getattr(cw_server._Handler, f"do_{m}")) for m in ("GET", "PUT", "POST"))
    literals = set(re.findall(r'"(/[^"]*)"', sources)) | {cw_server._SETUPS_PATH, "/walkthrough", "/health"}
    return [_sample(rx) for rx in regexes] + sorted(literals)


def _allowed(method, path):
    if method == "PUT":
        return bool(cw_server._NOTES_RE.match(path))
    if method == "POST":
        return path == "/api/ci/build" or any(
            rx.match(path) for rx in (cw_server._POST_PREVIEW_RE, cw_server._POST_RE, cw_server._PUBLISH_ONE_RE,
                                      cw_server._HOSTED_THREADS["POST"]))
    return method == "GET" and (cw_server._QA_RE.match(path) or
        path in {"/health", "/auth/login", "/auth/callback", "/walkthrough", "/walkthrough/", "/api/walkthroughs",
                 *cw_server._PWA_ASSETS} or cw_server._PAGE_RE.match(path) or cw_server._EVENTS_RE.match(path)
        or cw_server._CI_STATUS_RE.match(path))


def test_deny_by_default_for_every_known_route(monkeypatch):
    probes = _probes()
    assert len(probes) > 20
    with hosted_daemon(monkeypatch) as (_, daemon, _gh):
        for method in ("GET", "PUT", "POST"):
            for path in probes:
                status = call(daemon, method, path).status
                if _allowed(method, path):
                    assert status != 404, (method, path)
                else:
                    assert status == 404, (method, path, status)


def test_master_token_rejected_everywhere(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        t = daemon.token
        assert call(daemon, "GET", f"{PAGE}?k={t}").status == 302
        assert call(daemon, "GET", PAGE, headers={"Cookie": f"cw_k_{daemon.port}={t}"}).status == 302
        assert call(daemon, "GET", "/walkthrough", headers={"X-CW-Token": t}).status == 302
        assert call(daemon, "GET", f"/api/walkthroughs?k={t}").status == 401
        assert call(daemon, "GET", "/api/walkthroughs", headers={"X-CW-Token": t}).status == 401
        assert call(daemon, "GET", "/api/walkthroughs", headers={"Cookie": f"cw_k_{daemon.port}={t}"}).status == 401
        assert call(daemon, "GET", f"/api/walkthrough/{KEY}/{WID}/events?k={t}").status == 401


def test_master_token_never_in_a_response_body(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie = sign_in(daemon)
        bodies = [call(daemon, "GET", PAGE, headers={"Cookie": cookie}).body.decode(),
                  call(daemon, "GET", "/walkthrough", headers={"Cookie": cookie}).body.decode(),
                  call(daemon, "GET", "/api/walkthroughs", headers={"Cookie": cookie}).body.decode(),
                  sse_snapshot(daemon, cookie)]
        assert all("snapshot" in bodies[3] and "CW_LIVE" in b for b in bodies[:2])
        assert all(daemon.token not in b for b in bodies)


def test_login_flow_sets_session_and_redirects_to_next(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, github):
        _make_walkthrough(home, status="done", page="final")
        login = call(daemon, "GET", "/auth/login?next=" + urllib.parse.quote(PAGE, safe=""))
        assert login.status == 302
        loc = urllib.parse.urlsplit(header(login, "Location"))
        q = urllib.parse.parse_qs(loc.query)
        assert f"{loc.scheme}://{loc.netloc}{loc.path}" == "https://github.com/login/oauth/authorize"
        assert (q["client_id"], q["scope"], q["redirect_uri"]) == (["cid"], ["repo"], [PUBLIC + "/auth/callback"])
        _assert_cookie_flags(set_cookies(login)["__Host-cw_st"])
        cb, cookie = sign_in(daemon, PAGE)
        assert cb.status == 302 and header(cb, "Location") == PAGE
        _assert_cookie_flags(set_cookies(cb)["__Host-cw_s"])
        assert "Domain=" not in set_cookies(cb)["__Host-cw_s"]  # a __Host- cookie is invalid with a Domain
        (_, _, exchange, _), (_, _, _, user_token) = github.calls[-2:]
        assert exchange["client_secret"] == "s3cret" and user_token == "gho_fake"
        assert call(daemon, "GET", PAGE, headers={"Cookie": cookie}).status == 200


def test_unsigned_page_redirects_to_login_and_api_gets_401(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        r = call(daemon, "GET", PAGE)
        assert r.status == 302 and header(r, "Location") == "/auth/login?next=" + urllib.parse.quote(PAGE, safe="")
        idx = call(daemon, "GET", "/walkthrough")
        assert idx.status == 302 and header(idx, "Location").startswith("/auth/login?next=")
        for path in ("/api/walkthroughs", f"/api/walkthrough/{KEY}/{WID}/events"):
            r = call(daemon, "GET", path)
            assert r.status == 401 and json.loads(r.body)["error"]


def test_expired_session_is_signed_out(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie = sign_in(daemon, PAGE)
        assert call(daemon, "GET", PAGE, headers={"Cookie": cookie}).status == 200
        for session in daemon.sessions._by_sid.values():
            session.expires = 0
        page = call(daemon, "GET", PAGE, headers={"Cookie": cookie})
        assert page.status == 302 and header(page, "Location").startswith("/auth/login?next=")
        assert call(daemon, "GET", "/api/walkthroughs", headers={"Cookie": cookie}).status == 401


@pytest.mark.parametrize("query,with_state_cookie,marker", [
    ("error=access_denied", False, b"cancelled"),
    ("code=abc&state=forged", True, b""),
    ("code=abc&state=forged", False, b""),
    ("code=abc&state=9999999999~x", "9999999999~x.", b""),
])
def test_callback_refuses_without_a_github_exchange(monkeypatch, query, with_state_cookie, marker):
    with hosted_daemon(monkeypatch) as (_, daemon, github):
        headers = {}
        if isinstance(with_state_cookie, str):
            headers["Cookie"] = "__Host-cw_st=" + with_state_cookie
        elif with_state_cookie:
            login = call(daemon, "GET", "/auth/login")
            headers["Cookie"] = "__Host-cw_st=" + set_cookies(login)["__Host-cw_st"].split(";")[0].split("=", 1)[1]
        r = call(daemon, "GET", "/auth/callback?" + query, headers=headers)
        assert r.status == 403 and marker in r.body
        assert "__Host-cw_s" not in set_cookies(r) and github.calls == []


@pytest.mark.parametrize("bad", ["//evil", "/\\evil", "https://evil", "/ok\r\nX: y", "/caf\u00e9"])
def test_bad_next_falls_back_to_root(monkeypatch, bad):
    with hosted_daemon(monkeypatch) as (_, daemon, _gh):
        cb, cookie = sign_in(daemon, bad)
        assert cookie and header(cb, "Location") == "/"


def test_write_needs_session_and_matching_csrf(monkeypatch):
    # No write route is allowlisted yet, so admit one for this test to reach the check.
    monkeypatch.setitem(cw_server._HOSTED, "PUT", re.compile(cw_server._NOTES_RE.pattern))
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie = sign_in(daemon)
        csrf = live_blob(call(daemon, "GET", PAGE, headers={"Cookie": cookie}).body)["token"]
        path = f"/api/walkthrough/{KEY}/{WID}/notes"
        assert call(daemon, "PUT", path).status == 401
        for sent in ({}, {"X-CW-Token": "wrong"}, {"X-CW-Token": daemon.token}):
            assert call(daemon, "PUT", path, headers={"Cookie": cookie, **sent}).status == 403, sent
        assert call(daemon, "PUT", path, headers={"X-CW-Token": csrf}).status == 401
        assert call(daemon, "PUT", path, headers={"Cookie": cookie, "X-CW-Token": csrf}).status not in (401, 403)


def test_host_and_origin_come_from_public_url(monkeypatch):
    with hosted_daemon(monkeypatch) as (_, daemon, _gh):
        _, cookie = sign_in(daemon)
        h = {"Cookie": cookie}
        assert call(daemon, "GET", "/api/walkthroughs", headers=h).status == 200
        assert call(daemon, "GET", "/api/walkthroughs", headers=h, host="evil.test").status == 403
        assert call(daemon, "GET", "/api/walkthroughs", headers=h, host=f"127.0.0.1:{daemon.port}").status == 403
        assert call(daemon, "GET", "/api/walkthroughs", headers=h, origin="https://evil.test").status == 403
        assert call(daemon, "GET", "/api/walkthroughs", headers=h, origin=f"http://127.0.0.1:{daemon.port}").status == 403
        assert call(daemon, "GET", "/api/walkthroughs", headers=h, origin=PUBLIC).status == 200
        loopback = call(daemon, "GET", "/health", host=f"127.0.0.1:{daemon.port}")
        assert loopback.status == 200 and json.loads(loopback.body) == {"ok": True, "version": cw_server._VERSION}
        public = call(daemon, "GET", "/health")
        assert public.status == 200 and json.loads(public.body) == {"ok": True, "version": cw_server._VERSION}
        assert call(daemon, "GET", "/health", host="evil.test").status == 403


def test_page_index_and_snapshot_carry_csrf_and_no_agent(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie = sign_in(daemon)
        h = {"Cookie": cookie}
        live = live_blob(call(daemon, "GET", PAGE, headers=h).body)
        assert live["agent"] is None and live["token"] and live["token"] != daemon.token
        idx = live_blob(call(daemon, "GET", "/walkthrough", headers=h).body)
        assert idx["token"] == live["token"] and idx["agents"] is None
        snap = json.loads(sse_snapshot(daemon, cookie).split("data: ", 1)[1])
        assert snap["agent"] is None


def test_links_use_public_url_without_token(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        assert daemon.url("/walkthrough") == PUBLIC + "/walkthrough"
        out = cw_server._tool_walkthrough_list(daemon, {})
        urls = [out["index"]] + [w["url"] for w in out["walkthroughs"]]
        assert out["walkthroughs"] and all(u.startswith(PUBLIC + "/walkthrough") and "k=" not in u for u in urls)
        sib = {"sibling_of": {"key": KEY, "id": WID}}
        live = cw_server._live_payload(KEY, WID, sib, home, "csrf", daemon.url)
        assert live["sibling"]["parent_url"] == PUBLIC + PAGE
        _, cookie = sign_in(daemon)
        rows = json.loads(call(daemon, "GET", "/api/walkthroughs", headers={"Cookie": cookie}).body)["rows"]
        assert rows and all(r["url"] == f"/walkthrough/{r['key']}/{r['id']}/" for r in rows)


def test_hosted_start_hardens_env_and_starts_no_idle_watchdog(monkeypatch):
    with hosted_env(monkeypatch) as (_, github):
        daemon = cw_server.Daemon(idle_s=1, write_server_json=False).start()
        try:
            assert daemon._watchdog is None and github.hardened == [1]
        finally:
            daemon.stop()


@pytest.mark.parametrize("mode,match", [
    ("missing", "integer `port`"), ("bool", "integer `port`"), ("busy", "unavailable")])
def test_hosted_needs_its_configured_port_and_never_falls_back(monkeypatch, mode, match):
    blocker = socket.socket()
    try:
        port = {"missing": None, "bool": True}.get(mode)
        if mode == "busy":
            blocker.bind(("127.0.0.1", 0))
            blocker.listen()
            port = blocker.getsockname()[1]
        with hosted_env(monkeypatch, port=port):
            with pytest.raises(cw_store.CWError, match=match):
                cw_server.Daemon(write_server_json=True).start()
    finally:
        blocker.close()


def test_hosted_server_json_names_no_token(monkeypatch):
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    with hosted_env(monkeypatch, port=port):
        daemon = cw_server.Daemon(write_server_json=True).start()
        try:
            raw = cw_store.server_json_path().read_text()
            info = json.loads(raw)
            assert info["hosted"] is True and info["port"] == port
            assert "token" not in info and daemon.token not in raw
        finally:
            daemon.stop()


def test_mcp_bridge_refuses_a_hosted_config(monkeypatch):
    spawned = []
    monkeypatch.setattr(cw_mcp, "_spawn_daemon", lambda: spawned.append(1))
    monkeypatch.setattr(cw_mcp, "_write_scripts_dir", lambda: None)
    with hosted_env(monkeypatch):
        with pytest.raises(cw_store.CWError, match="daemon is hosted"):
            cw_mcp.ensure_server()
        assert cw_mcp.cmd_stop() == 1
    assert spawned == []


def test_localhost_has_no_login_route():
    with cw_testlib.temp_home():
        with cw_testlib.running_daemon() as daemon:
            assert cw_testlib.request(daemon, "GET", "/auth/login")[0] == 404


def test_marker_with_broken_config_refuses_to_start_as_localhost(monkeypatch):
    with cw_testlib.temp_home() as home:
        (home / "config.json").write_text('{"hosted": {"public_')
        cw_store.hosted.cache_clear()
        monkeypatch.setenv("CW_HOSTED", "1")
        with pytest.raises(cw_store.CWError, match="CW_HOSTED=1"):
            cw_store.hosted()


def test_expired_session_closes_the_event_stream(monkeypatch):
    monkeypatch.setenv("CW_BEAT_S", "0.2")
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie = sign_in(daemon, PAGE)
        sock = socket.create_connection(("127.0.0.1", daemon.port), timeout=5)
        try:
            sock.sendall(f"GET /api/walkthrough/{KEY}/{WID}/events HTTP/1.1\r\nHost: {HOST}\r\nCookie: {cookie}\r\n\r\n".encode())
            cw_testlib.sse_read_until(sock, b"}\n\n")
            for session in daemon.sessions._by_sid.values():
                session.expires = 0
            sock.settimeout(5)
            while sock.recv(4096):
                pass  # drains buffered beats; recv returns b"" only when the server closed
        finally:
            sock.close()


def test_public_url_drops_default_port():
    block = {"public_url": "https://cw.test:443", "github_client_id": "c", "github_client_secret_file": "/s", "pat_dir": "/p"}
    assert cw_store._validate_hosted(block, 1)["public_url"] == PUBLIC


def test_state_is_single_use(monkeypatch):
    with hosted_daemon(monkeypatch) as (_, daemon, github):
        login = call(daemon, "GET", "/auth/login")
        state = urllib.parse.parse_qs(urllib.parse.urlsplit(header(login, "Location")).query)["state"][0]
        packed = set_cookies(login)["__Host-cw_st"].split(";")[0].split("=", 1)[1]
        replay = {"Cookie": f"__Host-cw_st={packed}"}
        assert call(daemon, "GET", f"/auth/callback?code=abc&state={state}", headers=replay).status == 302
        sessions = len(daemon.sessions._by_sid)
        r = call(daemon, "GET", f"/auth/callback?code=fresh&state={state}", headers=replay)  # GitHub accepts this code; only the state is spent
        assert r.status == 403 and len(daemon.sessions._by_sid) == sessions


def test_github_user_token_never_leaves_the_server(monkeypatch):
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        login = call(daemon, "GET", "/auth/login")
        cb, cookie = sign_in(daemon, PAGE)
        h = {"Cookie": cookie}
        seen = [v for _, v in login.headers + cb.headers] + [
            call(daemon, "GET", p, headers=h).body.decode() for p in (PAGE, "/walkthrough", "/api/walkthroughs")
        ] + [sse_snapshot(daemon, cookie)]
        assert not any("gho_fake" in x for x in seen)


def test_csrf_token_is_bound_to_its_session_and_origin(monkeypatch):
    monkeypatch.setitem(cw_server._HOSTED, "PUT", re.compile(cw_server._NOTES_RE.pattern))
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        _make_walkthrough(home, status="done", page="final")
        _, cookie_a = sign_in(daemon)
        _, cookie_b = sign_in(daemon)
        csrf_a = live_blob(call(daemon, "GET", PAGE, headers={"Cookie": cookie_a}).body)["token"]
        path = f"/api/walkthrough/{KEY}/{WID}/notes"
        assert call(daemon, "PUT", path, headers={"Cookie": cookie_b, "X-CW-Token": csrf_a}).status == 403
        own = {"Cookie": cookie_a, "X-CW-Token": csrf_a}
        assert call(daemon, "PUT", path, headers=own, origin="https://evil.test").status == 403


@pytest.mark.parametrize("reply", [["not", "a", "dict"], http.client.IncompleteRead(b"")])
def test_callback_maps_malformed_github_replies_to_a_refusal(monkeypatch, reply):
    def bad(*a, **k):
        if isinstance(reply, Exception):
            raise reply
        return reply

    with hosted_daemon(monkeypatch) as (_, daemon, _gh):
        monkeypatch.setattr(cw_auth, "_github", bad)
        r = call(daemon, "GET", "/auth/callback?code=abc&state=x", headers={"Cookie": "__Host-cw_st=x."})
        assert r.status == 403
        login = call(daemon, "GET", "/auth/login")
        state = urllib.parse.parse_qs(urllib.parse.urlsplit(header(login, "Location")).query)["state"][0]
        packed = set_cookies(login)["__Host-cw_st"].split(";")[0].split("=", 1)[1]
        r = call(daemon, "GET", f"/auth/callback?code=abc&state={state}", headers={"Cookie": f"__Host-cw_st={packed}"})
        assert r.status == 403 and "__Host-cw_s" not in set_cookies(r)


def test_cli_guard_prints_error_and_remedy_and_returns_one(capsys):
    def boom(arg):
        raise cw_store.CWError(f"bad {arg}", remedy="fix it")

    assert cw_store.cli_guard(boom, "x") == 1
    assert cw_store.cli_guard(lambda: 0) == 0
    err = capsys.readouterr().err
    assert err == "error: bad x\n  remedy: fix it\n"


def test_serve_reports_a_bad_hosted_port_in_one_line(monkeypatch, capsys):
    with hosted_env(monkeypatch, port=True):
        assert cw_server.serve() == 1
    err = capsys.readouterr().err
    assert err.startswith("error: hosted mode needs an integer `port`") and "Traceback" not in err


def test_forged_state_whose_exchange_fails_takes_no_slot(monkeypatch):
    with hosted_daemon(monkeypatch) as (_, daemon, github):
        github.used_codes.add("dead")
        forged = f"{int(time.time())}~x"
        for _ in range(2):
            r = call(daemon, "GET", f"/auth/callback?code=dead&state={forged}", headers={"Cookie": f"__Host-cw_st={forged}."})
            assert r.status == 403 and b"GitHub sign-in failed" in r.body
        assert len(github.calls) == 2 and daemon.sessions._used_states == {}


# --- CI build endpoint ---

H1, H2, H3 = "1" * 40, "2" * 40, "3" * 40
CI = {"Authorization": "Bearer ci-s3cret"}


class CIRunner:
    """prepare_walkthrough/run for one PR walkthrough, keyed like the real ones: a running or already
    built head is reused, anything else starts a build. Runs wait on `gate`; `fail_runs` runs raise."""

    def __init__(self):
        self.runs = []
        self.fail_runs = 0
        self.started = threading.Event()
        self.gate = threading.Event()

    def prepare_walkthrough(self, params, is_running=lambda d: False, edit_guard=None):
        d = cw_store.walkthrough_dir(KEY, WID, create=True)
        meta = cw_store.read_meta(d)
        if is_running(d) or (meta and meta["head"] == params["head"] and meta["status"] == "done"):
            return d, meta, True
        meta = {"id": WID, "key": KEY, "status": "building", "head": params["head"], "gh_repo": "o/r",
                "pr": params["pr"], "steps": {}, "usage": {}, "batches_done": [], "batches": 0, "page": "partial",
                "rev": 0, "gate": [], "error": None, "remedy": None, "slug": "slug"}
        cw_store.write_json(d / "meta.json", meta)
        return d, meta, False

    def run(self, d, on_event):
        self.runs.append(cw_store.read_meta(d)["head"])
        self.started.set()
        self.gate.wait(5)
        if self.fail_runs:
            self.fail_runs -= 1
            raise RuntimeError("boom")
        cw_store.update_meta(d, lambda m: m.update(status="done"))


@contextmanager
def ci_daemon(monkeypatch, trust=("o/r",), owner_secret=None, fake_args=True):
    """A hosted daemon trusting `trust`, CIRunner as runner and, with fake_args, a PR head the test moves
    through the returned `pr` dict. -> (daemon, runner, pr, home)."""
    with hosted_env(monkeypatch) as (home, _github):
        over = {}
        if owner_secret is not None:
            (home / "own-secret").write_text(owner_secret)
            over["ci_owner_secret_files"] = {"O": str(home / "own-secret")}
        cw_testlib.hosted_config(home, **over)
        cfg = json.loads((home / "config.json").read_text())
        (home / "config.json").write_text(json.dumps({**cfg, "trust": {"repos": list(trust)}}))
        runner, pr = CIRunner(), {"head": H1, "repos": []}

        def start_args(parsed, repo, clone=False, **kw):
            pr["repos"].append((repo, clone))
            return {"repo": repo, "head": pr["head"], "pr": parsed["pr"]}

        monkeypatch.setattr(cw_server, "runner", runner)
        if fake_args:
            monkeypatch.setattr(cw_index, "start_args", start_args)
        daemon = cw_server.Daemon(write_server_json=False).start()
        daemon.pending = []  # one entry per run end whose follow-up has not finished; see quiesce
        release, follow_up = daemon._release_run, daemon._ci_follow_up

        def counted_release(d):
            daemon.pending.append(1)
            note = release(d)
            if not note:
                daemon.pending.pop()
            return note

        def counted_follow_up(*a):
            try:
                follow_up(*a)
            finally:
                daemon.pending.pop()

        monkeypatch.setattr(daemon, "_release_run", counted_release)
        verify = daemon._ci_verify

        def counted_verify(*a):
            daemon.pending.append(1)
            verify(*a)

        daemon._ci_retry_delays = (0, 0)
        monkeypatch.setattr(daemon, "_ci_follow_up", counted_follow_up)
        monkeypatch.setattr(daemon, "_ci_verify", counted_verify)
        try:
            yield daemon, runner, pr, home
        finally:
            runner.gate.set()
            daemon.stop()
            wait_for(lambda: not daemon._run_threads)


def wait_for(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.01)
    return cond()


def post(daemon, head=H1, *, repo="o/r", headers=CI, body=None):
    return call(daemon, "POST", "/api/ci/build", headers=headers,
                body=json.dumps(body if body is not None else {"repo": repo, "pr": 7, "head_sha": head, "x": 1}))


def jbody(resp):
    return json.loads(resp.body)


def quiesce(daemon):
    """No run live and no follow-up pending or in flight, so the callers' run counts are final."""
    assert wait_for(lambda: not daemon._run_threads and not daemon._ci_next and not daemon.pending)


def test_ci_build_accepts_and_starts_one_run(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        r = post(daemon)
        assert r.status == 202 and header(r, "Content-Type") == "application/json"
        assert jbody(r) == {"url": f"{PUBLIC}{PAGE}", "key": KEY, "id": WID, "status": "building",
                            "head_sha": H1, "queued": False}
        assert runner.started.wait(5) and pr["repos"] == [("o/r", True)]
        timing = cw_store.read_meta(cw_store.walkthrough_dir(KEY, WID))["pending_timing"]
        assert timing["ci"] and timing["received_ms"] > 0
        assert min(timing[k] for k in ("resolve_ms", "start_lock_ms", "prepare_ms")) >= 0
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1]


BAD = {"Authorization": "Bearer nope"}


@pytest.mark.parametrize("want, reqs", [
    (400, [{"body": ""}, {"body": "{"}, {"body": json.dumps({"repo": "o/r", "pr": 0, "head_sha": H1})}, {"body": "[1]"}]),
    (401, [{"headers": {}}, {"headers": BAD}, {"headers": {"Authorization": "ci-s3cret"}}]),
    (403, [{"repo": "o/other"}]),
    (409, [{}]),
])
def test_ci_build_error_codes(monkeypatch, want, reqs):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        if want == 409:
            pr["head"] = H2
        for req in reqs:
            r = post(daemon, **req)
            assert r.status == want and jbody(r)["error"] and jbody(r)["remedy"], req
        if want == 409:
            assert jbody(r)["head_sha"] == H2
        assert runner.runs == [] and not daemon._run_threads


@pytest.mark.parametrize("req, exhausted, moved, want", [
    ({"headers": BAD, "body": "{"}, None, False, 400),
    ({"headers": BAD, "repo": "o/other"}, None, False, 401),
    ({"repo": "o/other"}, None, False, 403),
    ({"repo": "o/other"}, "o/other", False, 403),
    ({}, "o/r", True, 429),
])
def test_ci_build_check_order(monkeypatch, req, exhausted, moved, want):
    """body, then secret, then allowlist, then rate limit, then PR head; a rejected request takes no rate token."""
    with ci_daemon(monkeypatch) as (daemon, _runner, pr, _home):
        daemon.ci_limit = cw_ci.RateLimiter(limit=1)
        if exhausted:
            assert daemon.ci_limit.take(exhausted) == 0
        if moved:
            pr["head"] = H2
        r = post(daemon, **req)
        assert r.status == want
        if want != 403:
            assert b"trusted" not in r.body  # the allowlist is not probeable before the secret passes
        if not exhausted:
            assert post(daemon).status == 202


def test_ci_owner_secret_replaces_the_global_one(monkeypatch):
    with ci_daemon(monkeypatch, owner_secret="own\n") as (daemon, _runner, _pr, _home):
        assert post(daemon).status == 401
        assert post(daemon, headers={"Authorization": "Bearer own"}).status == 202
    with ci_daemon(monkeypatch, owner_secret="\n") as (daemon, _runner, _pr, _home):
        assert post(daemon).status == 401 and post(daemon, headers={"Authorization": "Bearer "}).status == 401


def test_ci_build_rate_limit_returns_retry_after(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, _pr, _home):
        daemon.ci_limit = cw_ci.RateLimiter(limit=1)
        assert post(daemon).status == 202
        r = post(daemon)
        assert r.status == 429 and int(header(r, "Retry-After")) > 0 and jbody(r)["remedy"]
        runner.gate.set()


def test_ci_build_is_a_502_when_the_head_lookup_fails(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, _pr, _home):
        def boom(*a, **kw):
            raise cw_store.CWError("gh pr view failed", remedy="check the PAT")

        monkeypatch.setattr(cw_index, "start_args", boom)
        r = post(daemon)
        assert r.status == 502 and jbody(r) == {"error": "gh pr view failed", "remedy": "check the PAT"}
        assert runner.runs == []


def test_two_pushes_mid_build_give_exactly_one_follow_up(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        d = cw_store.walkthrough_dir(KEY, WID)
        assert post(daemon, H1).status == 202 and runner.started.wait(5)
        pr["head"] = H2
        for _ in range(2):
            r = post(daemon, H2)
            assert r.status == 202 and jbody(r)["status"] == "queued" and jbody(r)["queued"] is True
        assert str(d) in daemon._ci_next
        assert cw_store.read_json(d / "ci-next.json")["head"] == H2
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1, H2] and cw_store.read_meta(d)["status"] == "done"
        assert not (d / "ci-next.json").exists()


def test_restart_recovers_claimed_ci_follow_up(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        pr["head"] = H2
        d, _, _ = runner.prepare_walkthrough({"head": H2, "pr": 7})
        cw_store.write_json(d / "ci-next.json", {"repo": "o/r", "pr": 7, "head": H2})
        with monkeypatch.context() as patch:
            patch.setattr(daemon, "start_run", lambda *args: None)  # crash immediately after claim
            assert post(daemon, H2).status == 202
        assert not (d / "ci-next.json").exists()
        cw_store.update_meta(d, lambda m: m.update(status="interrupted"))
        daemon.recover_ci()
        assert runner.started.wait(5)
        assert (d / "ci-active.json").exists()
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H2] and not (d / "ci-active.json").exists()


def test_same_head_mid_build_gives_no_follow_up(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        post(daemon, H1)
        assert runner.started.wait(5)
        r = post(daemon, H1)
        assert r.status == 202 and jbody(r)["queued"] is False and jbody(r)["status"] == "building"
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1]


def test_follow_up_skips_a_head_that_is_already_built(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        post(daemon, H1)
        assert runner.started.wait(5)
        pr["head"] = H2
        assert jbody(post(daemon, H2))["queued"] is True
        pr["head"] = H1  # force-pushed back before the build ended
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1]


def test_stale_ci_verification_keeps_newer_follow_up(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        d, _, _ = runner.prepare_walkthrough({"head": H1, "pr": 7})
        cw_store.update_meta(d, lambda m: m.update(status="done"))
        pending = d / "ci-next.json"
        cw_store.write_json(pending, {"repo": "o/r", "pr": 7, "head": H2})

        def overlapping_push(repo, pr):
            cw_store.write_json(pending, {"repo": repo, "pr": pr, "head": H3})
            return {"head": H1}

        monkeypatch.setattr(cw_server, "_ci_args", overlapping_push)
        daemon.recover_ci()
        quiesce(daemon)
        assert cw_store.read_json(pending)["head"] == H3


def test_failed_build_still_runs_the_follow_up(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        runner.fail_runs = 1
        post(daemon, H1)
        assert runner.started.wait(5)
        pr["head"] = H2
        post(daemon, H2)
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1, H2]
        assert cw_store.read_meta(cw_store.walkthrough_dir(KEY, WID))["status"] == "done"


def test_follow_up_rechecks_the_allowlist(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, home):
        post(daemon, H1)
        assert runner.started.wait(5)
        pr["head"] = H2
        post(daemon, H2)
        cfg = json.loads((home / "config.json").read_text())
        (home / "config.json").write_text(json.dumps({**cfg, "trust": {"repos": []}}))
        runner.gate.set()
        quiesce(daemon)
        assert runner.runs == [H1]


def test_older_head_checked_before_a_newer_build_started_does_not_rebuild(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        checked = time.monotonic()
        pr["head"] = H2
        runner.gate.set()
        assert post(daemon, H2).status == 202
        quiesce(daemon)
        cw_server._tool_walkthrough_start(daemon, {"repo": "o/r", "head": H1, "pr": 7}, ci=("o/r", 7, checked))
        quiesce(daemon)
        d = cw_store.walkthrough_dir(KEY, WID)
        assert runner.runs == [H2] and cw_store.read_meta(d)["head"] == H2 and daemon._ci_next == {}


def test_newer_request_still_builds_when_the_older_one_took_the_lock_first(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        runner.gate.set()
        t1 = time.monotonic()
        for head, checked in ((H1, t1), (H2, t1 + 1)):  # H1 read first but reaches START_LOCK, builds and ends first
            cw_server._tool_walkthrough_start(daemon, {"repo": "o/r", "head": head, "pr": 7}, ci=("o/r", 7, checked))
            quiesce(daemon)
        assert runner.runs == [H1, H2]
        assert cw_store.read_meta(cw_store.walkthrough_dir(KEY, WID))["head"] == H2


def test_older_stamped_request_with_a_newer_head_is_verified_not_dropped(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        runner.gate.set()
        t1 = time.monotonic()
        cw_server._tool_walkthrough_start(daemon, {"repo": "o/r", "head": H1, "pr": 7}, ci=("o/r", 7, t1 + 1))
        quiesce(daemon)
        pr["head"] = H2  # the request that read H2 got a slow API response, so it carries the older stamp
        res = cw_server._tool_walkthrough_start(daemon, {"repo": "o/r", "head": H2, "pr": 7}, ci=("o/r", 7, t1))
        assert res["queued"] is True
        quiesce(daemon)
        assert runner.runs == [H1, H2]


def test_stale_request_returns_202_queued(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        runner.gate.set()
        assert post(daemon, H1).status == 202
        quiesce(daemon)
        pr["head"] = H2
        seen = str(cw_store.walkthrough_dir(KEY, WID))
        daemon._ci_seen[seen] = time.monotonic() + 3600  # a later-read request already reached this walkthrough
        r = post(daemon, H2)
        assert r.status == 202 and jbody(r)["queued"] is True and jbody(r)["status"] == "queued"
        with cw_server.START_LOCK:  # the verify thread re-stamps under this lock, so reset under it too
            daemon._ci_seen[seen] = 0
        quiesce(daemon)
        assert runner.runs == [H1, H2]


def test_follow_up_retries_after_a_transient_read_failure(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        post(daemon, H1)
        assert runner.started.wait(5)
        pr["head"] = H2
        post(daemon, H2)
        real, calls = cw_index.start_args, []

        def flaky(*a, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise cw_store.CWError("gh down", remedy="retry")
            return real(*a, **kw)

        monkeypatch.setattr(cw_index, "start_args", flaky)
        runner.gate.set()
        quiesce(daemon)
        assert len(calls) == 2 and runner.runs == [H1, H2]


def test_follow_up_gives_up_after_three_failures(monkeypatch, capsys):
    with ci_daemon(monkeypatch) as (daemon, runner, pr, _home):
        post(daemon, H1)
        assert runner.started.wait(5)
        pr["head"] = H2
        post(daemon, H2)
        calls = []

        def down(*a, **kw):
            calls.append(1)
            raise cw_store.CWError("gh down", remedy="retry")

        monkeypatch.setattr(cw_index, "start_args", down)
        runner.gate.set()
        quiesce(daemon)
        assert len(calls) == 3 and runner.runs == [H1]
        assert "not started: gh down" in capsys.readouterr().err


def test_hosted_daemon_never_links_a_ticket(monkeypatch):
    with ci_daemon(monkeypatch) as (daemon, runner, _pr, _home):
        runner.gate.set()
        post(daemon)
        quiesce(daemon)
        d = cw_store.walkthrough_dir(KEY, WID)
        cw_store.update_meta(d, lambda m: m.update(ticket_hint={"key": "ABC-1"}))
        turns = []
        monkeypatch.setattr(daemon, "start_ticket_turn", lambda *a, **kw: turns.append(a))
        assert daemon.maybe_link_ticket(KEY, WID, d) is None and turns == []


OWN = {"Authorization": "Bearer own"}


@pytest.mark.parametrize("owner_secret, ok", [(None, CI), ("own\n", OWN)], ids=["global-secret", "owner-secret"])
def test_ci_status_route(monkeypatch, owner_secret, ok):
    with ci_daemon(monkeypatch, owner_secret=owner_secret) as (daemon, runner, pr, _home):
        path = f"/api/ci/build/{KEY}/{WID}"
        assert call(daemon, "GET", path, headers=CI).status == 404  # unknown walkthrough: the global secret decides
        post(daemon, H1, headers=ok)
        assert runner.started.wait(5)
        for headers in ({}, BAD, *([CI] if owner_secret else [])):
            assert call(daemon, "GET", path, headers=headers).status == 401
        assert call(daemon, "GET", "/api/ci/build/bad%20key/x", headers=CI).status == 404
        r = call(daemon, "GET", path, headers=ok)
        assert r.status == 200
        assert jbody(r) == {"url": f"{PUBLIC}{PAGE}", "status": "building", "head_sha": H1, "queued": False}
        pr["head"] = H2
        post(daemon, H2, headers=ok)
        assert jbody(call(daemon, "GET", path, headers=ok))["queued"] is True
        runner.gate.set()
        quiesce(daemon)
        assert jbody(call(daemon, "GET", path, headers=ok)) == {
            "url": f"{PUBLIC}{PAGE}", "status": "done", "head_sha": H2, "queued": False}
        cw_store.update_meta(cw_store.walkthrough_dir(KEY, WID), lambda m: m.update(elapsed_ms=1234))
        assert jbody(call(daemon, "GET", path, headers=ok))["elapsed_ms"] == 1234


def test_ci_path_only_reads_github_with_the_bot_pat(monkeypatch, tmp_path):
    info = {"baseRefName": "main", "headRefName": "f", "headRefOid": H1, "title": "t", "isCrossRepository": False}
    with cw_testlib.fake_gh(tmp_path, pr_info=info) as gh, \
            ci_daemon(monkeypatch, fake_args=False) as (daemon, runner, _pr, home):
        pat = home / "pats" / "o"
        pat.write_text("bot-pat")
        os.chmod(pat, 0o600)
        assert post(daemon).status == 202
        runner.gate.set()
        quiesce(daemon)
        calls = gh.log()
        assert calls and all(c["argv"][:2] == ["pr", "view"] and c["gh_token_value"] == "bot-pat" for c in calls)


def test_ci_routes_are_404_on_localhost():
    with cw_testlib.temp_home(), cw_testlib.running_daemon() as daemon:
        hdr = {**CI, "X-CW-Token": daemon.token}
        assert cw_testlib.request(daemon, "POST", "/api/ci/build", headers=hdr, body="{}")[0] == 404
        assert cw_testlib.request(daemon, "GET", f"/api/ci/build/{KEY}/{WID}", headers=hdr)[0] == 404


def test_localhost_run_teardown_does_not_take_start_lock():
    with cw_testlib.temp_home() as home, cw_testlib.running_daemon() as daemon:
        runner = FakeRunner()
        runner.release.set()
        d = cw_store.walkthrough_dir(KEY, WID)
        _make_walkthrough(home, status="building")
        old, cw_server.runner = cw_server.runner, runner
        try:
            with cw_server.START_LOCK:
                daemon.start_run(KEY, WID, d)
                assert wait_for(lambda: not daemon.is_running(d))
        finally:
            cw_server.runner = old


def test_metrics_needs_the_token_and_reports_lifetime_counters(monkeypatch):
    monkeypatch.delenv("CW_METRICS_TOKEN", raising=False)
    auth = {"Authorization": "Bearer m-token"}
    with hosted_daemon(monkeypatch) as (home, daemon, _gh):
        d, meta = _make_walkthrough(home, status="done", page="final")
        cw_store.write_json(d / "meta.json", {**meta, "gh_repo": 'o/r"\\\n', "pr": 7, "lifetime": {
            "input": 11, "output": 5, "cache_read": 3, "cache_write": 2, "cost_usd": 0.25,
            "builds": {"full": 2, "incremental": 4}}})
        assert call(daemon, "GET", "/metrics", headers=auth).status == 404
        monkeypatch.setenv("CW_METRICS_TOKEN", "m-token")
        assert call(daemon, "GET", "/metrics").status == 401
        assert call(daemon, "GET", "/metrics", headers={"Authorization": "Bearer nope"}).status == 401
        resp = call(daemon, "GET", "/metrics", host="cw.internal:8080", headers=auth)
        assert resp.status == 200
        assert header(resp, "Content-Type") == "text/plain; version=0.0.4; charset=utf-8"
        lines = resp.body.decode().splitlines()
        labels = f'repo="o/r\\"\\\\\\n",pr="7",walkthrough="{KEY}/{WID}"'
        assert "# TYPE cw_cost_usd_total counter" in lines
        assert f"cw_cost_usd_total{{{labels}}} 0.25" in lines
        for kind, n in (("input", 11), ("output", 5), ("cache_read", 3), ("cache_write", 2)):
            assert f'cw_tokens_total{{{labels},type="{kind}"}} {n}' in lines
        for kind, n in (("full", 2), ("incremental", 4)):
            assert f'cw_builds_total{{{labels},kind="{kind}"}} {n}' in lines


def test_metrics_is_hosted_only(monkeypatch):
    monkeypatch.setenv("CW_METRICS_TOKEN", "m-token")
    with cw_testlib.temp_home(), cw_testlib.running_daemon() as daemon:
        assert cw_testlib.request(daemon, "GET", "/metrics", headers={"Authorization": "Bearer m-token"})[0] == 404
