#!/usr/bin/env python3
"""Hosted-mode daemon: route allowlist, sign-in, sessions, CSRF, Host/Origin, page payload.
No network and no real credentials: cw_auth._github is replaced, secrets are temp files."""

import http.client
import inspect
import json
import re
import socket
import sys
import time
import urllib.parse
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_auth  # noqa: E402
import cw_mcp  # noqa: E402
import cw_server  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402
from test_cw_server import KEY, WID, _make_walkthrough  # noqa: E402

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
    return method == "GET" and (
        path in {"/health", "/auth/login", "/auth/callback", "/walkthrough", "/walkthrough/", "/api/walkthroughs",
                 *cw_server._PWA_ASSETS} or cw_server._PAGE_RE.match(path) or cw_server._EVENTS_RE.match(path))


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
        assert loopback.status == 200 and json.loads(loopback.body) == {"ok": True}
        public = call(daemon, "GET", "/health")
        assert public.status == 200 and json.loads(public.body) == {"ok": True}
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
