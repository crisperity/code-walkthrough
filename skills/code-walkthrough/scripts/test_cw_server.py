#!/usr/bin/env python3
"""Self-check for cw_server.py. Assert-based, no framework; also collected by pytest. Every
Daemon runs in-process on an ephemeral port and is always stopped in a finally block, so no
test leaks a thread or a bound socket."""

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cw_ask  # noqa: E402
import cw_server  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402

KEY = "repo-abcdef"
WID = "cmp-01234567"

# test_cw_task, test_cw_handover and test_cw_sibling reach these through `import test_cw_server as srv`.
running_daemon = cw_testlib.running_daemon
_request = cw_testlib.request
_rpc = cw_testlib.rpc
_sse_connect = cw_testlib.sse_connect
_sse_read_until = cw_testlib.sse_read_until


class FakeRunner:
    """Enough of cw_run.py's public interface (section 5 of the phase 2 spec) for the daemon
    tests: a run() that the test controls the pace of, via an Event."""

    def __init__(self):
        self.run_count = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def prepare_walkthrough(self, params, is_running=lambda d: False, edit_guard=None):
        d = cw_store.walkthrough_dir(params["key"], params["wid"], create=True)
        meta = cw_store.read_meta(d)
        reused = is_running(d)
        if meta is None:
            meta = {"id": params["wid"], "key": params["key"], "status": "building", "steps": {},
                     "usage": {}, "batches_done": [], "batches": 0, "page": "partial", "rev": 0,
                     "gate": [], "error": None, "remedy": None, "slug": "slug"}
            cw_store.write_json(d / "meta.json", meta)
        return d, meta, reused

    def run(self, d, on_event):
        self.run_count += 1
        self.started.set()
        self.release.wait(timeout=5)
        cw_store.update_meta(d, lambda m: m.update(status="done"))
        on_event("step", {"name": "run", "status": "done"})


def _set_meta(d, **fields):
    """Bypass cw_store.update_meta's own updated_at stamping, for tests that need to
    backdate a walkthrough."""
    meta = cw_store.read_meta(d)
    meta.update(fields)
    cw_store.write_json(d / "meta.json", meta)


def _make_walkthrough(home, *, key=KEY, wid=WID, page="partial", status="done"):
    d = cw_store.walkthrough_dir(key, wid, create=True)
    meta = {
        "id": wid, "key": key, "status": status, "slug": "my-slug", "page": page, "rev": 1,
        "steps": {}, "usage": {"analysis": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5,
                                             "cost_usd": 0.01}},
        "batches_done": [1], "batches": 2, "gate": [], "error": None, "remedy": None,
        "created_at": cw_store.now_iso(), "updated_at": cw_store.now_iso(), "target": "main...HEAD",
        "repo": str(home), "base": "a", "head": "b", "route": "fanout",
    }
    cw_store.write_json(d / "meta.json", meta)
    (d / "partial.html").write_text("<html><head><title>t</title></head><body>partial</body></html>")
    (d / "my-slug.html").write_text("<html><head><title>t</title></head><body>final</body></html>")
    return d, meta


# -- guards -------------------------------------------------------------

def test_guards_host_token_origin_and_page_token():
    # /health only checks Host; the token and Origin guards apply to /api/ and the page route.
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            port = daemon.port
            body = json.dumps({"tool": "walkthrough_list", "args": {}})
            page = f"/walkthrough/{KEY}/{WID}/"
            rows = [
                ("health wrong host", dict(method="GET", path="/health", host="evil.example:9999"), 403),
                ("health 127.0.0.1", dict(method="GET", path="/health"), 200),
                ("health localhost", dict(method="GET", path="/health", host=f"localhost:{port}"), 200),
                ("rpc wrong token", dict(method="POST", path="/api/rpc", token="wrong", body=body), 403),
                ("rpc empty token", dict(method="POST", path="/api/rpc", token="", body=body), 403),
                ("rpc no token", dict(method="POST", path="/api/rpc", body=body), 403),
                ("rpc good token", dict(method="POST", path="/api/rpc", token=daemon.token, body=body), 200),
                ("rpc attacker origin", dict(method="POST", path="/api/rpc", token=daemon.token, body=body,
                                             origin="http://attacker.example"), 403),
                ("rpc own origin", dict(method="POST", path="/api/rpc", token=daemon.token, body=body,
                                        origin=f"http://127.0.0.1:{port}"), 200),
                ("page no token", dict(method="GET", path=page), 403),
                ("page header token but no ?k=", dict(method="GET", path=page, token=daemon.token), 403),
                ("page wrong ?k=", dict(method="GET", path=f"{page}?k=wrong"), 403),
                ("page good ?k=", dict(method="GET", path=f"{page}?k={daemon.token}"), 200),
            ]
            for name, kwargs, want in rows:
                status, _ = _request(daemon, kwargs.pop("method"), kwargs.pop("path"), **kwargs)
                assert status == want, (name, status)


def test_traversal_in_id_or_key_gives_400():
    with cw_testlib.temp_home():
        with running_daemon() as daemon:
            # `..` as the key segment matches _PAGE_RE, so walkthrough_dir's guard is what answers
            status, _ = _request(daemon, "GET", f"/walkthrough/../{WID}/?k={daemon.token}")
            assert status == 400, status
            status, body = _rpc(daemon, "walkthrough_get", {"id": "../../etc/passwd", "key": KEY})
            assert status == 200, status
            assert body["ok"] is False


# -- page serving and injection -----------------------------------------

def test_injection_round_trip():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home, status="done", page="final")
        with running_daemon() as daemon:
            status, body = _request(daemon, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            assert status == 200, status
            html = body.decode()
            assert "window.CW_LIVE" in html
            stripped = html.replace(
                html[html.index("<script>window.CW_LIVE="):html.index("</script>") + len("</script>")], ""
            )
            on_disk = (d / "my-slug.html").read_text()
            assert stripped == cw_server._splice_nav(on_disk)


def test_splice_nav_leaves_placeholder_text_in_walkthrough_body():
    page = ('<html><head><title>t</title></head><body><pre>CW_FAVICON_HREF <!-- CW_NAV --> rel="icon"</pre>'
            '</body></html>')
    out = cw_server._splice_nav(page)
    assert "<pre>CW_FAVICON_HREF <!-- CW_NAV --> rel=\"icon\"</pre>" in out
    assert out.index(cw_server._FAVICON_LINK) < out.index("</head>")
    assert out.count('<link rel="icon"') == 1 and out.count(cw_server._NAV_OPEN) == 1
    assert out.index(cw_server._NAV_OPEN) > out.index("</pre>")


def test_version_footer_and_health(tmp_path):
    manifest = json.loads((Path(__file__).resolve().parents[3] / ".claude-plugin" / "marketplace.json").read_text())
    version = manifest["plugins"][0]["version"]
    assert cw_server._read_version() == version
    assert cw_server._read_version(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{}")
    assert cw_server._read_version(tmp_path / "bad.json") is None
    assert cw_server._footer(None) == ""
    index = cw_server._splice_nav("<body><!-- CW_NAV --><main></main></body>", index=True)
    page = cw_server._splice_nav("<body></body>")
    for out in (index, page):
        assert out.count('<footer class="cw-ver">') == 1 and out.endswith(f"{version}</footer></body>")
    with cw_testlib.temp_home():
        with running_daemon() as daemon:
            _, body = _request(daemon, "GET", "/health")
            assert json.loads(body)["version"] == version


def test_page_route_mermaid():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home, status="done", page="final")
        raw = "<html><head></head><body><script><!-- MERMAID_JS --></script></body></html>"
        spliced = "<html><head></head><body><script>var m=1;</script></body></html>"
        with running_daemon() as daemon:
            url = f"/walkthrough/{KEY}/{WID}/?k={daemon.token}"
            (d / "my-slug.html").write_text(raw)
            status, body = _request(daemon, "GET", url)
            assert status == 200, status
            html = body.decode()
            assert "<!-- MERMAID_JS -->" not in html
            assert "mermaid" in html and len(html) > 1_000_000
            assert (d / "my-slug.html").read_text() == raw

            (d / "my-slug.html").write_text(spliced)
            status, body = _request(daemon, "GET", url)
            assert status == 200, status
            assert len(body) < 100_000
            assert b"<script>var m=1;</script>" in body


def test_hostile_draft_shows_up_only_as_lt():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home)
        cw_store.write_json(d / "page-notes.json", {"notes": [
            {"id": "n1", "origin": "local", "state": "draft", "text": "<script>alert(1)</script>"}
        ]})
        with running_daemon() as daemon:
            status, body = _request(daemon, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            assert status == 200, status
            html = body.decode()
            assert "<script>alert" not in html
            assert "\\u003cscript>alert(1)\\u003c/script>" in html


def test_page_not_built_yet_gives_503():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home, page="final")
        (d / "my-slug.html").unlink()
        with running_daemon() as daemon:
            status, body = _request(daemon, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            assert status == 503, status
            assert b"page not built yet" in body


# -- notes PUT ------------------------------------------------------------

def test_put_notes_filters_and_413():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home)
        with running_daemon() as daemon:
            notes = [
                {"id": "ok-1", "origin": "local", "state": "draft", "text": "keep"},
                {"id": "ok-2", "origin": "github", "state": "draft", "text": "drop, wrong origin"},
                {"id": "ok-3", "origin": "local", "state": "posted", "text": "drop, wrong state"},
                {"id": "bad id!", "origin": "local", "state": "draft", "text": "drop, bad id"},
            ]
            status, body = _request(daemon, "PUT", f"/api/walkthrough/{KEY}/{WID}/notes",
                                     token=daemon.token, body=json.dumps({"notes": notes}))
            assert status == 200, body
            reply = json.loads(body)
            assert reply == {"ok": True, "count": 1}
            saved = cw_store.read_json(d / "page-notes.json")
            assert [n["id"] for n in saved["notes"]] == ["ok-1"]

            big = json.dumps({"notes": [{"id": "x", "origin": "local", "state": "draft",
                                          "text": "y" * 1_100_000}]})
            status, _ = _request(daemon, "PUT", f"/api/walkthrough/{KEY}/{WID}/notes",
                                  token=daemon.token, body=big)
            assert status == 413, status


def test_reject_closes_connection_instead_of_leaking_body_into_next_request():
    # Regression: an early-reject 403 used to leave the PUT body unread on the keep-alive
    # socket, so Chrome's pooled connection fed it to the server as the next request line
    # (a stale-token notes PUT followed by a page GET came back 400/501 instead of 200).
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            put_body = json.dumps({"notes": []})
            req = (
                f"PUT /api/walkthrough/{KEY}/{WID}/notes HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{daemon.port}\r\n"
                "X-CW-Token: wrong\r\n"
                f"Content-Length: {len(put_body)}\r\n"
                "Content-Type: application/json\r\n"
                "Connection: keep-alive\r\n\r\n"
                f"{put_body}"
                f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{daemon.port}\r\n\r\n"
            )
            sock = socket.create_connection(("127.0.0.1", daemon.port), timeout=5)
            try:
                sock.sendall(req.encode())
                sock.settimeout(5)
                buf = b""
                try:
                    while True:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                except socket.timeout:
                    pass
            finally:
                sock.close()
            assert buf.startswith(b"HTTP/1.1 403"), buf
            assert b"Connection: close" in buf, buf
            # Exactly one response: the leftover body+GET bytes were never parsed as a
            # second request (which would show up as a 400 or 501 status line).
            assert buf.count(b"HTTP/1.1") == 1, buf


# -- restart on a new port ------------------------------------------------

def test_drafts_survive_restart_on_new_port():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home)
        cw_store.write_json(d / "page-notes.json", {"notes": [
            {"id": "n1", "origin": "local", "state": "draft", "text": "still here"}
        ]})
        cw_store.write_json(cw_store.config_path(), {"port": _free_port()})
        daemon = cw_server.Daemon(write_server_json=True)
        daemon.start()
        held_port = daemon.port
        daemon.stop()

        # Hold the old port so the next daemon must fall back to a fresh one.
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", held_port))
        blocker.listen(1)
        try:
            daemon2 = cw_server.Daemon(write_server_json=True)
            daemon2.start()
            try:
                assert daemon2.port != held_port
                status, body = _request(daemon2, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon2.token}")
                assert status == 200, status
                assert "still here" in body.decode()
            finally:
                daemon2.stop()
        finally:
            blocker.close()


# -- stable port ------------------------------------------------------------

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_configured_port_used_when_free_else_random_fallback():
    with cw_testlib.temp_home():
        port = _free_port()
        cw_store.write_json(cw_store.config_path(), {"port": port})
        daemon = cw_server.Daemon(write_server_json=True).start()
        try:
            assert daemon.port == port
        finally:
            daemon.stop()

        blocker = socket.socket()
        blocker.bind(("127.0.0.1", port))
        blocker.listen(1)
        try:
            daemon = cw_server.Daemon(write_server_json=True).start()
            try:
                assert daemon.port != port
            finally:
                daemon.stop()
        finally:
            blocker.close()


# -- cookie auth -------------------------------------------------------------

def test_pwa_routes_serve_manifest_icons_and_sw_on_host_check_only():
    paths = {"/manifest.webmanifest": "application/manifest+json", "/icon.svg": "image/svg+xml",
             "/icon-maskable.svg": "image/svg+xml", "/sw.js": "text/javascript"}
    with running_daemon() as daemon:
        got = {}
        for path, ctype in paths.items():
            conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=5)
            try:
                conn.request("GET", path)
                resp = conn.getresponse()
                got[path] = resp.read()
                assert resp.status == 200 and resp.getheader("Content-Type") == ctype, path
            finally:
                conn.close()
            assert _request(daemon, "GET", path, host="evil.example:1")[0] == 403, path
        m = json.loads(got["/manifest.webmanifest"])
        assert (m["id"], m["start_url"], m["scope"], m["display"]) == ("/walkthrough", "/walkthrough", "/", "standalone")
        assert (m["name"], m["short_name"]) == ("code-walkthrough", "Walkthroughs")
        assert m["background_color"] == m["theme_color"] == "#0f1115"
        assert [(i["src"], i["purpose"]) for i in m["icons"]] == [("/icon.svg", "any"), ("/icon-maskable.svg", "maskable")]
        assert b"#7aa2f7" in got["/icon.svg"] and b"#7aa2f7" in got["/icon-maskable.svg"]
        cw_testlib.require_node()
        proc = subprocess.run(["node", "-e", "new (require('vm').Script)(require('fs').readFileSync(0,'utf8'))"],
                              input=got["/sw.js"], capture_output=True, timeout=30)
        assert proc.returncode == 0, proc.stderr


def test_page_k_sets_cookie_and_cookie_alone_authorizes_gets_only():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            page = f"/walkthrough/{KEY}/{WID}/"
            name = f"cw_k_{daemon.port}"
            conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=5)
            try:
                conn.request("GET", f"{page}?k={daemon.token}")
                resp = conn.getresponse()
                resp.read()
                cookie = resp.getheader("Set-Cookie")
            finally:
                conn.close()
            assert resp.status == 200
            assert cookie.startswith(f"{name}={daemon.token};"), cookie
            for attr in ("HttpOnly", "SameSite=Strict", "Path=/"):
                assert attr in cookie, (attr, cookie)
            assert "Max-Age" not in cookie and "Expires" not in cookie

            good = {"Cookie": f"{name}={daemon.token}"}
            status, _ = _request(daemon, "GET", page, headers=good)
            assert status == 200
            for bad in (f"{name}=wrong", f"cw_k={daemon.token}", "garbage", name, f'{name}="', f"{name}=\xe9"):
                status, _ = _request(daemon, "GET", page, headers={"Cookie": bad})
                assert status == 403, bad
            status, _ = _request(daemon, "GET", page, headers=good, host="evil.example:1")
            assert status == 403
            body = json.dumps({"tool": "walkthrough_list", "args": {}})
            status, _ = _request(daemon, "POST", "/api/rpc", headers=good, body=body)
            assert status == 403
            notes = f"/api/walkthrough/{KEY}/{WID}/notes"
            assert _request(daemon, "PUT", notes, token="\xe9", body="{}")[0] == 403
            assert _request(daemon, "PUT", notes, headers=good, body="{}")[0] == 403


def test_invalid_or_unpersisted_configured_port_falls_back():
    free = _free_port()
    for bad, persist in (("27183", True), (True, True), (70000, True), (free, False)):
        with cw_testlib.temp_home():
            cw_store.write_json(cw_store.config_path(), {"port": bad})
            daemon = cw_server.Daemon(write_server_json=persist).start()
            try:
                assert daemon.port not in (bad, 27183)
            finally:
                daemon.stop()


# -- SSE -------------------------------------------------------------------

def test_sse_snapshot_and_broadcast_to_two_clients():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            sock_a = _sse_connect(daemon, KEY, WID)
            sock_b = _sse_connect(daemon, KEY, WID)
            try:
                buf_a = _sse_read_until(sock_a, b"event: snapshot")
                buf_b = _sse_read_until(sock_b, b"event: snapshot")
                assert b"event: snapshot" in buf_a, buf_a
                assert b"event: snapshot" in buf_b, buf_b

                # wait for both tabs to register before broadcasting
                deadline = time.monotonic() + 5
                while daemon.hub.client_count() < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert daemon.hub.client_count() == 2

                daemon.hub.emit(KEY, WID, "step", {"name": "run", "status": "ok"})
                more_a = _sse_read_until(sock_a, b"event: step")
                more_b = _sse_read_until(sock_b, b"event: step")
                assert b"event: step" in more_a, more_a
                assert b"event: step" in more_b, more_b
            finally:
                sock_a.close()
                sock_b.close()


# -- RPC: start/get/list ----------------------------------------------------

def test_second_start_does_not_spawn_second_run():
    with cw_testlib.temp_home():
        fake = FakeRunner()
        cw_server.runner = fake
        try:
            with running_daemon() as daemon:
                params = {"key": KEY, "wid": WID}
                status1, body1 = _rpc(daemon, "walkthrough_start", params)
                assert status1 == 200 and body1["ok"], body1
                assert fake.started.wait(timeout=5)

                status2, body2 = _rpc(daemon, "walkthrough_start", params)
                assert status2 == 200 and body2["ok"], body2

                time.sleep(0.2)
                assert fake.run_count == 1
                fake.release.set()
                d = cw_store.walkthrough_dir(KEY, WID)
                deadline = time.monotonic() + 5
                while (cw_store.read_meta(d) or {}).get("status") != "done" and time.monotonic() < deadline:
                    time.sleep(0.02)
        finally:
            cw_server.runner = None


def test_wait_s_returns_on_remedy_step_once_only():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home, status="building")
        meta["steps"] = {"symdelta": {"status": "remedy", "remedy": "run npm ci", "remedy_reported": False}}
        cw_store.write_json(d / "meta.json", meta)
        with running_daemon() as daemon:
            status, body = _rpc(daemon, "walkthrough_get", {"id": WID, "key": KEY, "wait_s": 5})
            reply = body
            assert reply["ok"], reply
            assert reply["result"]["status"] == "building"

            saved = cw_store.read_meta(d)
            assert saved["steps"]["symdelta"]["remedy_reported"] is True

            start = time.monotonic()
            status, body = _rpc(daemon, "walkthrough_get", {"id": WID, "key": KEY, "wait_s": 1})
            elapsed = time.monotonic() - start
            assert elapsed >= 0.9, elapsed  # the already-reported remedy no longer short-circuits


def test_walkthrough_list_newest_first_and_filtered():
    with cw_testlib.temp_home() as home:
        d1, _m1 = _make_walkthrough(home, key="repo-abcdef", wid="cmp-01234567")
        _set_meta(d1, updated_at="2020-01-01T00:00:00Z")
        d2, _m2 = _make_walkthrough(home, key="repo-abcdef", wid="cmp-89abcdef")
        _set_meta(d2, updated_at="2024-01-01T00:00:00Z")
        other_repo = str(home / "other-repo")
        other_key = cw_store.repo_key(other_repo)
        d3, _m3 = _make_walkthrough(home, key=other_key, wid="cmp-00000003")
        _set_meta(d3, updated_at="2022-01-01T00:00:00Z")
        with running_daemon() as daemon:
            def listed(**args):
                status, body = _rpc(daemon, "walkthrough_list", args)
                assert status == 200 and body["ok"], body
                return [w["id"] for w in body["result"]["walkthroughs"]]

            assert listed(limit=20) == ["cmp-89abcdef", "cmp-00000003", "cmp-01234567"]
            assert listed(limit=1) == ["cmp-89abcdef"]
            assert listed(repo=other_repo) == ["cmp-00000003"]


def test_failed_walkthrough_get_shows_gate_and_serves_partial():
    with cw_testlib.temp_home() as home:
        d, _ = _make_walkthrough(home, status="failed", page="partial")
        gate = ["analysis.json: missing key 'overview'"]
        _set_meta(d, gate=gate, remedy="fix the analysis")
        with running_daemon() as daemon:
            status, body = _rpc(daemon, "walkthrough_get", {"id": WID, "key": KEY})
            assert status == 200 and body["ok"], body
            assert body["result"]["status"] == "failed"
            assert body["result"]["summary"]["gate"] == gate, body["result"]
            status, page = _request(daemon, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            assert status == 200, status
            assert b"partial" in page and b"final" not in page


# -- startup housekeeping ---------------------------------------------------

def test_mark_interrupted_flips_building_status():
    with cw_testlib.temp_home() as home:
        d, meta = _make_walkthrough(home, status="building")
        cw_server._mark_interrupted()
        assert cw_store.read_meta(d)["status"] == "interrupted"


def test_prune(monkeypatch):
    # (state.json notes, page-notes.json notes, updated_at, expect_kept). A note with origin
    # "local" that has since been posted is not a draft: it must not keep an old walkthrough alive.
    old, recent = "2000-01-01T00:00:00Z", cw_store.now_iso()
    local = lambda state: [{"id": "n1", "origin": "local", "state": state}]
    rows = [
        ("old, no notes", None, None, old, False),
        ("old, page notes", None, [{"id": "n1"}], old, True),
        ("old, state local posted", local("posted"), None, old, False),
        ("old, state local draft", local("draft"), None, old, True),
        ("recent, no drafts", None, None, recent, True),
    ]
    monkeypatch.setenv("CW_PRUNE_DAYS", "30")
    with cw_testlib.temp_home() as home:
        dirs = []
        for i, (_name, state_notes, page_notes, updated_at, _kept) in enumerate(rows):
            d, _ = _make_walkthrough(home, key=KEY, wid=f"cmp-{i:08x}")
            _set_meta(d, updated_at=updated_at, repo=None)
            if state_notes:
                cw_store.write_json(d / "state.json", {"notes": state_notes})
            if page_notes:
                cw_store.write_json(d / "page-notes.json", {"notes": page_notes})
            dirs.append(d)
        cw_server._prune()
        for (name, *_rest, kept), d in zip(rows, dirs):
            assert d.exists() is kept, name


# -- in-flight turn buffers ----------------------------------------------------

def _sse_events(buf):
    events = []
    for block in buf.decode().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and not line.startswith(":"))
        if "event" in lines and "data" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def _sse_until_final(sock, timeout=10):
    """Read the stream until a non-pending thread turn arrives; returns the parsed events."""
    sock.settimeout(1)
    buf = b""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            break
        buf += chunk
        if any(ev == "thread" and d.get("kind") == "turn" and d["record"]["status"] != "pending"
               for ev, d in _sse_events(buf)):
            break
    return _sse_events(buf)


def _reduce(events):
    """What the page does: a snapshot replaces the buffers, a delta applies once per seq."""
    turns = {}
    for ev, data in events:
        if ev == "snapshot":
            turns = {t["qid"]: {"seq": t["seq"], "text": t["text"]} for t in data.get("turns", [])}
        elif ev == "delta":
            t = turns.setdefault(data["qid"], {"seq": 0, "text": ""})
            if data["seq"] > t["seq"]:
                t["seq"], t["text"] = data["seq"], t["text"] + data["text"]
    return {qid: t["text"] for qid, t in turns.items()}


def _streamed_turn_fixture(tmp, home, chunks, delay):
    import test_cw_ask as ask

    d = ask._claude_done(home)
    entry = cw_testlib.claude_stream_entry(chunks, delay=delay)
    tool = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "foo.py"}}]}}
    entry["stream"].insert(3, tool)
    return ask, d, entry


def test_snapshot_mid_turn_carries_buffer_and_late_client_converges():
    chunks = [f"w{i} " for i in range(10)]
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, chunks, 0.05)
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry]}), running_daemon() as daemon:
            key, wid = d.parent.name, d.name
            sock_a = _sse_connect(daemon, key, wid)
            sock_b = None
            try:
                _sse_read_until(sock_a, b"event: snapshot")
                status, raw = ask._post_comment(daemon, key, wid, ask.ANCHOR_SECTION, "why?")
                assert status == 202, raw
                qid = json.loads(raw)["qid"]
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    mid = daemon.inflight(key, wid)
                    if mid and mid[0]["seq"] >= 3:
                        break
                    time.sleep(0.02)
                assert mid and mid[0]["qid"] == qid and mid[0]["thread_id"] == qid, mid
                assert set(mid[0]) == {"qid", "thread_id", "seq", "text", "progress"}
                assert daemon.inflight(key, "cmp-ffffffff") == []

                sock_b = _sse_connect(daemon, key, wid)
                events_b = _sse_until_final(sock_b)
                events_a = _sse_until_final(sock_a)
            finally:
                sock_a.close()
                if sock_b:
                    sock_b.close()

            snap = next(data for ev, data in events_b if ev == "snapshot")
            assert [t["qid"] for t in snap["turns"]] == [qid]
            assert snap["turns"][0]["seq"] >= 3 and snap["turns"][0]["text"]

            kinds_a = [ev for ev, _ in events_a]
            assert "delta" in kinds_a and "progress" in kinds_a
            progress = next(data for ev, data in events_a if ev == "progress")
            assert progress["tool"] == "Read" and progress["qid"] == qid

            full = "".join(chunks)
            assert _reduce(events_a)[qid] == full
            assert _reduce(events_b)[qid] == full
            assert daemon.inflight(key, wid) == []
            assert "owner" not in cw_ask.read_qa(d)[0]


def test_events_registers_before_building_snapshot():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            real = daemon.inflight

            def inflight_then_emit(key, wid, owner=None):
                turns = real(key, wid, owner)
                daemon.hub.emit(key, wid, "delta", {"qid": "q-0", "thread_id": "q-0", "seq": 1, "text": "x"})
                return turns

            daemon.inflight = inflight_then_emit
            sock = _sse_connect(daemon, KEY, WID)
            try:
                buf = _sse_read_until(sock, b"event: delta")
            finally:
                sock.close()
            kinds = [ev for ev, _ in _sse_events(buf)]
            assert kinds[:2] == ["snapshot", "delta"], kinds


def test_stop_kills_in_flight_turn_group():
    chunks = [f"w{i} " for i in range(40)]
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, chunks, 0.15)
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry]}) as fc:
            daemon = cw_server.Daemon(idle_s=None, write_server_json=False).start()
            try:
                status, raw = ask._post_comment(daemon, d.parent.name, d.name, ask.ANCHOR_SECTION, "why?")
                assert status == 202, raw
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not (
                        fc.starts() and daemon.inflight(d.parent.name, d.name)
                        and daemon.inflight(d.parent.name, d.name)[0]["seq"] >= 1):
                    time.sleep(0.02)
                start = fc.starts()[0]
                os.kill(start["pid"], 0)
            finally:
                daemon.stop()

            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not _pgid_gone(start["pgid"]):
                time.sleep(0.05)
            assert _pgid_gone(start["pgid"])
            while time.monotonic() < deadline + 5 and daemon._asks:
                time.sleep(0.05)


# -- cancel, outcomes, turn cap ------------------------------------------------

def _post(daemon, path, body=None, **kw):
    kw.setdefault("token", daemon.token)
    status, raw = _request(daemon, "POST", path, body=json.dumps({} if body is None else body), **kw)
    return status, (json.loads(raw) if raw else None)


def _append_qa(d, *records):
    with open(d / "qa.jsonl", "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _guard_checks(daemon, path, body):
    assert _post(daemon, path, body, host="evil.example:9999")[0] == 403
    assert _post(daemon, path, body, token="")[0] == 403
    assert _post(daemon, path, body, origin="http://attacker.example")[0] == 403


def _wait_status(d, qid, want, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        turn = next((t for t in cw_ask.read_qa(d) if t["qid"] == qid), None)
        if turn and turn["status"] == want:
            return turn
        time.sleep(0.02)
    raise AssertionError(f"{qid} never reached {want}: {cw_ask.read_qa(d)}")


def _pgid_gone(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def test_cancel_route_guards_and_unknown_qid():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            path = f"/api/walkthrough/{KEY}/{WID}/comment/q-0123abcd/cancel"
            _guard_checks(daemon, path, {})
            status, body = _post(daemon, path)
            assert status == 404 and body == {"error": "turn not running"}, (status, body)


def test_cancel_running_streamed_turn_keeps_partial_and_kills_group():
    chunks = [f"w{i} " for i in range(40)]
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, chunks, 0.15)
        key, wid = d.parent.name, d.name
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry]}) as fc, running_daemon() as daemon:
            status, raw = ask._post_comment(daemon, key, wid, ask.ANCHOR_SECTION, "why?")
            assert status == 202, raw
            qid = json.loads(raw)["qid"]
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not (
                    fc.starts() and daemon.inflight(key, wid) and daemon.inflight(key, wid)[0]["seq"] >= 2):
                time.sleep(0.02)
            start = fc.starts()[0]
            status, body = _post(daemon, f"/api/walkthrough/{key}/{wid}/comment/{qid}/cancel")
            assert (status, body) == (200, {"ok": True}), (status, body)
            turn = _wait_status(d, qid, "cancelled")
            assert turn["answer"].startswith("w0 w1"), turn["answer"]
            assert "w39" not in turn["answer"]
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not _pgid_gone(start["pgid"]):
                time.sleep(0.05)
            assert _pgid_gone(start["pgid"])
            status, _ = _post(daemon, f"/api/walkthrough/{key}/{wid}/comment/{qid}/cancel")
            assert status == 404


def test_cancel_queued_turn_never_spawns():
    chunks = [f"w{i} " for i in range(40)]
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, chunks, 0.15)
        key, wid = d.parent.name, d.name
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry, entry]}) as fc, running_daemon() as daemon:
            status, raw = ask._post_comment(daemon, key, wid, ask.ANCHOR_SECTION, "first")
            first = json.loads(raw)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not fc.starts():
                time.sleep(0.02)
            status, raw = ask._post_comment(daemon, key, wid, ask.ANCHOR_SECTION, "second", first["thread_id"])
            assert status == 202, raw
            second = json.loads(raw)["qid"]
            base = f"/api/walkthrough/{key}/{wid}/comment"
            assert _post(daemon, f"{base}/{second}/cancel")[0] == 200
            assert _post(daemon, f"{base}/{first['qid']}/cancel")[0] == 200
            turn = _wait_status(d, second, "cancelled", timeout=5)
            assert turn["answer"] == "" and turn["thread_id"] == first["thread_id"]
            assert {"error", "remedy", "profile", "model", "session_id", "usage"} <= set(turn)
            assert turn["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": None}
            _wait_status(d, first["qid"], "cancelled", timeout=5)
            assert len(fc.starts()) == 1


def test_full_turns_queue_behind_each_other_review_turns_do_not(monkeypatch):
    import test_cw_ask as ask

    started, release = [], {}
    events = []

    def fake_answer(d, qid, anchor, question, on_event=None, thread_id=None, live=None, **kw):
        started.append(qid)
        release[qid].wait(5)

    def wait_for(pred):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not pred():
            time.sleep(0.02)
        assert pred(), (started, events)

    monkeypatch.setattr(cw_ask, "answer", fake_answer)
    with cw_testlib.temp_home() as home:
        d = ask._claude_done(home)
        key, wid = d.parent.name, d.name
        with running_daemon() as daemon:
            monkeypatch.setattr(daemon.hub, "emit", lambda k, w, ev, data, owner=None: events.append((ev, data)))

            def start(qid, thread, mode):
                release[qid] = threading.Event()
                daemon.start_ask(key, wid, d, qid, thread, ask.ANCHOR_SECTION, "x", mode=mode)

            start("q-00000001", "q-0000000a", "full")
            wait_for(lambda: started == ["q-00000001"])
            start("q-00000002", "q-0000000b", "full")
            wait_for(lambda: ("progress", {"qid": "q-00000002", "thread_id": "q-0000000b", "tool": "queued",
                                           "detail": "q-0000000a"}) in events)
            start("q-00000003", "q-0000000c", "review")
            wait_for(lambda: "q-00000003" in started)
            assert "q-00000002" not in started

            start("q-00000004", "q-0000000d", "full")
            wait_for(lambda: any(e[0] == "progress" and e[1]["qid"] == "q-00000004" for e in events))
            assert daemon.cancel(key, wid, "q-00000004")
            turn = _wait_status(d, "q-00000004", "cancelled", timeout=5)
            assert turn["answer"] == "" and "q-00000004" not in started

            release["q-00000001"].set()
            wait_for(lambda: "q-00000002" in started)
            for ev in release.values():
                ev.set()
            wait_for(lambda: daemon._asks == 0)
            assert not daemon.edit_lock(d).locked()
            assert "q-00000004" not in started


def test_turn_thread_failure_writes_an_error_record(monkeypatch):
    import test_cw_ask as ask

    def boom(*a, **k):
        raise RuntimeError("worktree exploded")

    monkeypatch.setattr(cw_ask, "answer", boom)
    with cw_testlib.temp_home() as home:
        d = ask._claude_done(home)
        with running_daemon() as daemon:
            daemon.start_ask(d.parent.name, d.name, d, "q-00000001", "q-00000001", ask.ANCHOR_SECTION, "x")
            turn = _wait_status(d, "q-00000001", "error", timeout=5)
            assert turn["error"] == "worktree exploded" and turn["mode"] == "review"
            wait_for = time.monotonic() + 5
            while daemon._asks and time.monotonic() < wait_for:
                time.sleep(0.02)
            assert daemon._asks == 0


OID = "o-0a1b2c3d"
OQID = "q-11223344"


def _outcome_fixture(home):
    d, _ = _make_walkthrough(home)
    (d / "turns").mkdir(exist_ok=True)
    cw_store.write_json(d / "turns" / f"{OQID}.anchor.json",
                        {"qid": OQID, "thread_id": OQID, "anchor": {},
                         "resolvable": [{"id": "gh-1", "path": "a.py", "line": 3, "author": "r", "body": "b"}]})
    _append_qa(d, {"qid": OQID, "thread_id": OQID, "status": "ok", "answer": "a", "comment": "c", "question": "c"},
               {"type": "outcome", "oid": OID, "qid": OQID, "thread_id": OQID, "outcome": "resolve",
                "payload": {"thread": "gh-1", "why": "fixed at a.py:3"}, "state": "proposed", "at": "t"})
    return d


def test_outcome_routes_guards_404_dismiss_and_conflict():
    with cw_testlib.temp_home() as home:
        d = _outcome_fixture(home)
        with running_daemon() as daemon:
            base = f"/api/walkthrough/{KEY}/{WID}/outcomes"
            _guard_checks(daemon, f"{base}/{OID}/dismiss", {})
            _guard_checks(daemon, f"{base}/{OID}/edit", {"payload": {"thread": "gh-1", "why": "x"}})
            assert _post(daemon, f"{base}/o-ffffffff/dismiss")[0] == 404
            assert _get_qa(daemon)["outcomes"][0]["state"] == "proposed"
            sock = _sse_connect(daemon, KEY, WID)
            try:
                status, body = _post(daemon, f"{base}/{OID}/dismiss")
                assert status == 200 and body["outcome"]["state"] == "dismissed", (status, body)
                buf = _sse_read_until(sock, b"event: outcome")
            finally:
                sock.close()
            ev = next(data for name, data in _sse_events(buf) if name == "outcome")
            assert ev["oid"] == OID and ev["state"] == "dismissed"
            assert _get_qa(daemon)["outcomes"][0]["state"] == "dismissed"
            status, body = _post(daemon, f"{base}/{OID}/dismiss")
            assert (status, body) == (409, {"error": "outcome is not open"})
            assert _post(daemon, f"{base}/{OID}/edit", {"payload": {"thread": "gh-1", "why": "x"}})[0] == 409


def test_outcome_edit_ok_and_bad_edit_gives_validator_text():
    with cw_testlib.temp_home() as home:
        _outcome_fixture(home)
        with running_daemon() as daemon:
            path = f"/api/walkthrough/{KEY}/{WID}/outcomes/{OID}/edit"
            status, body = _post(daemon, path, {"payload": {"thread": "gh-9", "why": "x"}})
            assert status == 400 and "gh-9 is not a review thread" in body["error"] and body["remedy"], body
            status, body = _post(daemon, path, {"payload": {"thread": "gh-1", "why": "  "}})
            assert status == 400 and body["error"] == "why is required", body
            assert _post(daemon, path, {})[0] == 400
            status, body = _post(daemon, path, {"payload": {"thread": "gh-1", "why": " better "}})
            assert status == 200 and body["outcome"]["payload"] == {"thread": "gh-1", "why": "better"}
            assert body["outcome"]["state"] == "proposed"


def test_outcome_summary_page_edit_titles():
    def summary(block):
        return cw_server._outcome_summary({"outcome": "page_edit", "payload": {"op": "replace", "target": "b:p1", "block": block}})
    assert summary({"type": "picture", "title": "Sketch", "html": "<svg></svg>"})["title"] == "Sketch"
    assert summary({"type": "graph", "graph": {"title": "Flow"}})["title"] == "Flow"


def test_page_edit_revert_reapply_routes():
    with cw_testlib.temp_home() as home:
        d = _outcome_fixture(home)
        _append_qa(d, {"type": "outcome", "oid": "o-0000feed", "qid": OQID, "thread_id": OQID,
                       "outcome": "page_edit", "state": "applied", "at": "t",
                       "payload": {"op": "replace", "target": "b:p1", "block": {"type": "prose", "text": "x"}}})
        pe = "o-0000feed"
        with running_daemon() as daemon:
            base = f"/api/walkthrough/{KEY}/{WID}/outcomes"
            _guard_checks(daemon, f"{base}/{pe}/revert", {})
            _guard_checks(daemon, f"{base}/{pe}/reapply", {})
            assert _post(daemon, f"{base}/o-ffffffff/revert")[0] == 404
            assert _post(daemon, f"{base}/{pe}/reapply")[0] == 409
            assert _post(daemon, f"{base}/{pe}/dismiss")[0] == 400
            assert _post(daemon, f"{base}/{pe}/edit", {"payload": {"thread": "gh-1", "why": "x"}})[0] == 400
            assert _post(daemon, f"{base}/{OID}/revert")[0] == 400
            sock = _sse_connect(daemon, KEY, WID)
            try:
                status, body = _post(daemon, f"{base}/{pe}/revert")
                assert status == 200 and body["outcome"]["state"] == "reverted", (status, body)
                buf = _sse_read_until(sock, b"event: outcome")
            finally:
                sock.close()
            ev = next(data for name, data in _sse_events(buf) if name == "outcome")
            assert ev["oid"] == pe and ev["state"] == "reverted" and ev["outcome"] == "page_edit"
            assert _post(daemon, f"{base}/{pe}/revert")[0] == 409
            status, body = _post(daemon, f"{base}/{pe}/reapply")
            assert status == 200 and body["outcome"]["state"] == "applied"


def _get_qa(daemon):
    status, raw = _request(daemon, "GET", f"/api/walkthrough/{KEY}/{WID}/qa", token=daemon.token)
    assert status == 200, raw
    return json.loads(raw)


def test_thread_turn_cap():
    with cw_testlib.temp_home() as home:
        anchor = {"kind": "section", "section": "Overview", "quote": "q"}
        ok_turn = lambda i: {"qid": f"q-{i:08x}", "thread_id": "q-00000000", "anchor": anchor, "status": "ok",
                             "answer": "a", "comment": "c", "question": "c"}
        full, _ = _make_walkthrough(home)
        _append_qa(full, *(ok_turn(i) for i in range(20)))
        # only ok and pending turns count: error and cancelled ones leave room for a 20th
        room, _ = _make_walkthrough(home, wid="cmp-89abcdef")
        _append_qa(room, *(ok_turn(i) for i in range(19)),
                   *({**ok_turn(i), "status": st, "answer": ""}
                     for i, st in ((100, "error"), (101, "cancelled"), (102, "error"))))
        body = {"anchor": anchor, "text": "more", "thread_id": "q-00000000"}
        with running_daemon() as daemon:
            status, reply = _post(daemon, f"/api/walkthrough/{KEY}/{WID}/comment", body)
            assert status == 409, (status, reply)
            assert reply == {"error": "thread has 20 turns", "remedy": "start a new thread"}
            assert len(cw_ask.read_qa(full)) == 20

            status, reply = _post(daemon, f"/api/walkthrough/{KEY}/cmp-89abcdef/comment", body)
            assert status == 202, (status, reply)
            _wait_turns_done(room)


def test_stopped_daemon_never_spawns_a_queued_turn():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, ["a "], 0)
        key, wid = d.parent.name, d.name
        tid = "q-00000000"
        _append_qa(d, {"qid": tid, "thread_id": tid, "anchor": ask.ANCHOR_SECTION, "status": "ok",
                       "answer": "a", "comment": "c", "question": "c"})
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry]}) as fc, running_daemon() as daemon:
            lock = daemon.ask_lock(d, tid)
            with lock:
                status, raw = ask._post_comment(daemon, key, wid, ask.ANCHOR_SECTION, "next", tid)
                assert status == 202, raw
                qid = json.loads(raw)["qid"]
                daemon.stop()
            _wait_status(d, qid, "cancelled", timeout=5)
            assert fc.starts() == []


def test_inflight_text_and_seq_are_consistent_under_the_live_lock():
    daemon = cw_server.Daemon(write_server_json=False)
    live = {"text": "", "seq": 0, "progress": None, "lock": threading.Lock()}
    daemon._turns["q-1"] = {"live": live, "key": KEY, "wid": WID, "thread_id": "q-1"}
    done = threading.Event()

    def writer():
        while not done.is_set():
            with live["lock"]:
                live["seq"] += 1
                time.sleep(0)
                live["text"] += "x"
            time.sleep(0.0002)

    th = threading.Thread(target=writer)
    th.start()
    try:
        for _ in range(300):
            (snap,) = daemon.inflight(KEY, WID)
            assert len(snap["text"]) == snap["seq"]
    finally:
        done.set()
        th.join()


GD_OID = "o-0000d0d0"


def _github_draft_fixture(home):
    d = _outcome_fixture(home)
    _append_qa(d, {"type": "outcome", "oid": GD_OID, "qid": OQID, "thread_id": OQID, "outcome": "github_draft",
                   "state": "proposed", "at": "t",
                   "payload": {"body": "b", "original": " orig\n", "verbatim": False,
                               "target": {"kind": "new", "path": "a.py", "line": 3}}})
    return d


def test_github_draft_routes_edit_verbatim_keep_dismiss_and_wrong_action():
    with cw_testlib.temp_home() as home:
        _github_draft_fixture(home)
        with running_daemon() as daemon:
            base = f"/api/walkthrough/{KEY}/{WID}/outcomes"
            for action, body in (("keep", {"note_id": "n-1"}), ("verbatim", {}), ("edit", {"payload": {"body": "x"}})):
                _guard_checks(daemon, f"{base}/{GD_OID}/{action}", body)
            assert _post(daemon, f"{base}/{GD_OID}/revert")[0] == 400
            assert _post(daemon, f"{base}/{OID}/keep", {"note_id": "n-1"})[0] == 400
            assert _post(daemon, f"{base}/{OID}/verbatim")[0] == 400
            assert _post(daemon, f"{base}/o-ffffffff/keep", {"note_id": "n-1"})[0] == 404
            assert _post(daemon, f"{base}/{GD_OID}/edit", {"payload": {"body": " "}})[0] == 400
            assert _post(daemon, f"{base}/{GD_OID}/keep", {})[0] == 400
            status, body = _post(daemon, f"{base}/{GD_OID}/edit", {"payload": {"body": " mine "}})
            assert status == 200 and body["outcome"]["payload"]["body"] == " mine "
            status, body = _post(daemon, f"{base}/{GD_OID}/verbatim")
            assert status == 200 and body["outcome"]["payload"]["body"] == " orig\n"
            status, body = _post(daemon, f"{base}/{GD_OID}/keep", {"note_id": "n-1"})
            assert status == 200 and body["outcome"]["state"] == "kept"
            assert body["outcome"]["payload"]["note_id"] == "n-1"
            for action, payload in (("dismiss", {}), ("keep", {"note_id": "n-2"}), ("verbatim", {}),
                                    ("edit", {"payload": {"body": "x"}})):
                assert _post(daemon, f"{base}/{GD_OID}/{action}", payload)[0] == 409


def test_comment_with_a_thread_anchor_needs_a_github_root_thread_note():
    with cw_testlib.temp_home() as home:
        d, _ = _make_walkthrough(home)
        root = {"id": "gh-1", "origin": "github", "gh_thread_id": "T1", "path": "a.py", "line": 3}
        cw_store.write_json(d / "state.json", {"notes": [
            root, {**root, "id": "gh-2", "reply_to": "gh-1"}, {**root, "id": "n-3", "origin": "local"},
            {**root, "id": "gh-4", "gh_thread_id": None}]})
        with running_daemon() as daemon:
            for note_id in ("gh-2", "n-3", "gh-4", "gh-9"):
                status, body = _post(daemon, f"/api/walkthrough/{KEY}/{WID}/comment", {
                    "anchor": {"kind": "thread", "note_id": note_id, "quote": "q"}, "text": "hi"})
                assert status == 400 and "not a GitHub review thread" in body["error"], (note_id, status, body)
            assert cw_ask.read_qa(d) == []


def _triage_setup(home, extra_notes=(), pr=7):
    d, _ = _make_walkthrough(home)
    root = {"origin": "github", "path": "a.py", "line": 3, "body": "please fix"}
    notes = [{**root, "id": f"gh-{i}", "gh_thread_id": f"T{i}"} for i in (1, 2, 3)]
    notes += [{**root, "id": "gh-4", "gh_thread_id": "T4", "resolved": True},
              {**root, "id": "gh-5", "gh_thread_id": "T1", "reply_to": "gh-1"}, *extra_notes]
    cw_store.write_json(d / "state.json", {"meta": {"pr": pr}, "notes": notes})
    return d


def _wait_turns_done(d):
    for _ in range(100):
        if not any(r.get("status") == "pending" for r in cw_ask.read_qa(d)):
            return
        time.sleep(0.05)
    raise AssertionError("turns still pending")


def test_triage_starts_one_source_triage_turn_per_open_root_thread_and_publishes_nothing():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp, \
            cw_testlib.fake_gh(tmp, comments=[], threads=[]) as gh:
        d = _triage_setup(home)
        before = (d / "state.json").read_text()
        path = f"/api/walkthrough/{KEY}/{WID}/triage"
        with running_daemon() as daemon:
            status, body = _post(daemon, path)
            assert status == 200 and (body["started"], body["skipped"], body["remaining"]) == (3, 0, 0), body
            assert sorted(t["note_id"] for t in body["threads"]) == ["gh-1", "gh-2", "gh-3"]
            _wait_turns_done(d)
            turns = cw_ask.read_qa(d)
            assert len(turns) == 3 and all(t["source"] == "triage" for t in turns), turns
            assert all(t["comment"] == cw_server.TRIAGE_COMMENT and len(t["comment"]) < 500 for t in turns)
            by_thread = {t["thread_id"]: t["anchor"] for t in turns}
            for info in body["threads"]:
                a = by_thread[info["thread_id"]]
                assert a["kind"] == "thread" and a["note_id"] == info["note_id"] and a["quote"] == "please fix"
            assert (d / "state.json").read_text() == before
            assert gh.log() == []
            status, body = _post(daemon, path)
            assert status == 200 and (body["started"], body["skipped"]) == (0, 3), body
            assert len(cw_ask.read_qa(d)) == 3


def test_triage_cap_leaves_the_rest_remaining():
    with cw_testlib.temp_home() as home:
        d = _triage_setup(home)
        old = cw_server.TRIAGE_CAP
        cw_server.TRIAGE_CAP = 2
        try:
            with running_daemon() as daemon:
                path = f"/api/walkthrough/{KEY}/{WID}/triage"
                status, body = _post(daemon, path)
                assert (status, body["started"], body["remaining"]) == (200, 2, 1), body
                _wait_turns_done(d)
                status, body = _post(daemon, path)
                assert (status, body["started"], body["skipped"], body["remaining"]) == (200, 1, 2, 0), body
                _wait_turns_done(d)
        finally:
            cw_server.TRIAGE_CAP = old


def test_triage_guards_and_409s():
    with cw_testlib.temp_home() as home:
        d = _triage_setup(home)
        path = f"/api/walkthrough/{KEY}/{WID}/triage"
        with running_daemon() as daemon:
            assert _request(daemon, "POST", path, body="{}")[0] == 403
            assert _post(daemon, path, token="wrong")[0] == 403
            assert _post(daemon, path, origin="http://evil.example")[0] == 403
            assert _post(daemon, path, host="evil.example:9")[0] == 403
            assert cw_ask.read_qa(d) == []
            cw_store.write_json(d / "state.json", {"meta": {"pr": None}, "notes": []})
            status, body = _post(daemon, path)
            assert status == 409 and body["error"] == cw_server.NO_PR_MSG, body
            daemon.is_running = lambda _d: True
            status, body = _post(daemon, path)
            assert status == 409 and body["error"] == cw_server.STILL_BUILDING_MSG, body


def _resolve_thread_setup(home, resolutions=None):
    d, _ = _make_walkthrough(home)
    cw_store.write_json(d / "threads.json", {"threads": [{"thread_id": "T1", "first_comment_at": "2000-01-01T00:00:00Z"}]})
    cw_store.write_json(d / "state.json", {"meta": {"pr": 7}, "notes": [], "resolutions": resolutions or {}})
    return d


def test_resolve_thread_guards_409_and_404():
    with cw_testlib.temp_home() as home:
        _resolve_thread_setup(home)
        path = f"/api/walkthrough/{KEY}/{WID}/resolve-thread"
        with running_daemon() as daemon:
            assert _request(daemon, "POST", path, body="{}")[0] == 403
            assert _post(daemon, path, {"thread_id": 5})[0] == 400
            status, body = _post(daemon, path, {"thread_id": "nope"})
            assert status == 404 and body["error"] == "thread not found", body
            daemon.is_running = lambda _d: True
            status, body = _post(daemon, path, {"thread_id": "T1"})
            assert status == 409 and body["error"] == cw_server.STILL_BUILDING_MSG, body


def test_resolve_thread_applied_resolution_is_done_at_once_without_a_worker_and_rerenders(monkeypatch):
    with cw_testlib.temp_home() as home:
        _resolve_thread_setup(home, {"T1": {"thread_id": "T1", "outcome": "none"}})
        monkeypatch.setattr(cw_server.cw_run, "resolve_one_thread",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("worker ran")))
        monkeypatch.setattr(cw_server, "render_page", lambda daemon, d, meta, key, wid: ({"rev": 9}, None))
        with running_daemon() as daemon:
            sock = _sse_connect(daemon, KEY, WID)
            try:
                _sse_read_until(sock, b"event: snapshot")
                status, body = _post(daemon, f"/api/walkthrough/{KEY}/{WID}/resolve-thread", {"thread_id": "T1"})
                assert status == 200 and body["status"] == "done" and body["resolution"]["outcome"] == "none", body
                buf = _sse_read_until(sock, b"event: rebuilt").decode()
            finally:
                sock.close()
        assert buf.index('"status": "done"') < buf.index("event: rebuilt")


def test_resolve_thread_runs_worker_in_background_emits_events_and_rerenders(monkeypatch):
    resolution = {"thread_id": "T1", "outcome": "commits"}
    with cw_testlib.temp_home() as home:
        _resolve_thread_setup(home)
        monkeypatch.setattr(cw_server.cw_run, "resolve_one_thread", lambda *a, **k: resolution)
        monkeypatch.setattr(cw_server, "render_page", lambda daemon, d, meta, key, wid: ({"rev": 9}, None))
        with running_daemon() as daemon:
            sock = _sse_connect(daemon, KEY, WID)
            try:
                _sse_read_until(sock, b"event: snapshot")
                status, body = _post(daemon, f"/api/walkthrough/{KEY}/{WID}/resolve-thread", {"thread_id": "T1"})
                assert status == 202 and body["status"] == "running", body
                buf = _sse_read_until(sock, b"event: rebuilt").decode()
            finally:
                sock.close()
        assert buf.index('"status": "running"') < buf.index('"status": "done"') < buf.index("event: rebuilt")
        assert "event: thread_resolution" in buf and '"outcome": "commits"' in buf


def _resolve_thread_failure(monkeypatch, resolve, render):
    with cw_testlib.temp_home() as home:
        _resolve_thread_setup(home)
        monkeypatch.setattr(cw_server.cw_run, "resolve_one_thread", resolve)
        monkeypatch.setattr(cw_server, "render_page", render)
        with running_daemon() as daemon:
            sock = _sse_connect(daemon, KEY, WID)
            try:
                _sse_read_until(sock, b"event: snapshot")
                assert _post(daemon, f"/api/walkthrough/{KEY}/{WID}/resolve-thread", {"thread_id": "T1"})[0] == 202
                return _sse_read_until(sock, b'"status": "failed"').decode()
            finally:
                sock.close()


def test_resolve_thread_worker_error_is_sent_as_a_failed_event_with_the_message(monkeypatch):
    def boom(*a, **k):
        raise cw_store.CWError("model said no")

    buf = _resolve_thread_failure(monkeypatch, boom, lambda *a: ({"rev": 1}, None))
    assert '"error": "model said no"' in buf and "event: rebuilt" not in buf


def test_resolve_thread_render_failure_is_failed_not_done(monkeypatch):
    buf = _resolve_thread_failure(monkeypatch, lambda *a, **k: {"thread_id": "T1"},
                                  lambda daemon, d, meta, key, wid: (None, "gate rejected"))
    assert "page re-render failed: gate rejected" in buf and '"status": "done"' not in buf


def test_notes_put_works_while_idle_and_waits_for_the_walkthrough_lock():
    with cw_testlib.temp_home() as home:
        d, _ = _make_walkthrough(home)
        note = {"id": "n-1", "origin": "local", "state": "draft", "path": "a.py", "line": 1, "side": "RIGHT"}
        with running_daemon() as daemon:
            put = lambda: _request(daemon, "PUT", f"/api/walkthrough/{KEY}/{WID}/notes",
                                    token=daemon.token, body=json.dumps({"notes": [note]}))
            assert put()[0] == 200
            result = []
            with cw_store.dir_lock(d):
                t = threading.Thread(target=lambda: result.append(put()[0]))
                t.start()
                t.join(0.3)
                assert t.is_alive() and result == []
            t.join(5)
            assert result == [200]



DC_OID = "o-0000dc01"
NOTE_IDS = ["n-0000dc01-0", "n-0000dc01-1"]


def _draft_comments_fixture(home):
    d = _outcome_fixture(home)
    _append_qa(d, {"type": "outcome", "oid": DC_OID, "qid": OQID, "thread_id": OQID, "outcome": "draft_comments",
                   "state": "applied", "at": "t",
                   "payload": {"comments": [{"path": "a.py", "line": 3, "end_line": None, "side": "RIGHT", "body": "b"}]}})
    return d


def test_draft_comments_keep_and_dismiss_routes():
    with cw_testlib.temp_home() as home:
        d = _draft_comments_fixture(home)
        with running_daemon() as daemon:
            base = f"/api/walkthrough/{KEY}/{WID}/outcomes/{DC_OID}"
            for bad in ({"note_ids": "n-1"}, {"note_ids": ["bad id"]}, {"note_ids": [5]}, {"note_ids": ["n-1"] * 31}):
                assert _post(daemon, f"{base}/keep", bad)[0] == 400, bad
            assert _post(daemon, f"{base}/verbatim")[0] == 400
            status, body = _post(daemon, f"{base}/keep", {"note_ids": NOTE_IDS})
            assert status == 200 and body["outcome"]["state"] == "kept"
            assert body["outcome"]["payload"]["note_ids"] == NOTE_IDS
            assert _post(daemon, f"{base}/keep", {})[0] == 409
            status, body = _post(daemon, f"{base}/dismiss")
            assert status == 200 and body["outcome"]["state"] == "dismissed"
            assert _post(daemon, f"{base}/dismiss")[0] == 409
            assert cw_server._outcome_summary(body["outcome"]) == "1 draft comment"
            assert "removed the 1 draft comments" in cw_ask._outcome_updates_text(d, OQID)
        d = _draft_comments_fixture(home)
        with running_daemon() as daemon:
            status, body = _post(daemon, f"/api/walkthrough/{KEY}/{WID}/outcomes/{DC_OID}/dismiss")
            assert status == 200 and body["outcome"]["state"] == "dismissed"


# -- trust route ----------------------------------------------------------------

def _trust_setup(home, **meta):
    d, _ = _make_walkthrough(home)
    cw_store.update_meta(d, lambda m: m.update(gh_repo="Acme/Widgets", **meta))
    return d, f"/api/walkthrough/{KEY}/{WID}/trust"


def _config(home):
    return json.loads((home / "config.json").read_text())


def test_trust_route_guards_and_bad_bodies():
    with cw_testlib.temp_home() as home:
        _d, path = _trust_setup(home)
        with running_daemon() as daemon:
            body = {"scope": "repo", "action": "add"}
            _guard_checks(daemon, path, body)
            for bad in ({}, {"scope": "repo"}, {"scope": "team", "action": "add"},
                        {"scope": "repo", "action": "drop"}, {**body, "value": "x/y"}, []):
                assert _post(daemon, path, bad)[0] == 400, bad
            status, raw = _request(daemon, "POST", path, token=daemon.token, body="{nope")
            assert status == 400
        assert not (home / "config.json").exists()


def test_trust_route_sibling_and_non_github_conflict():
    with cw_testlib.temp_home() as home:
        d, path = _trust_setup(home, sibling_of={"key": "k", "id": "w"})
        with running_daemon() as daemon:
            assert _post(daemon, path, {"scope": "repo", "action": "add"})[0] == 409
            cw_store.update_meta(d, lambda m: (m.pop("sibling_of"), m.pop("gh_repo"), m.update(origin_repo="")))
            status, body = _post(daemon, path, {"scope": "org", "action": "add"})
            assert status == 409 and body["error"] == "not a github.com repo"
        assert not (home / "config.json").exists()


def test_trust_route_edits_config_and_emits_agent_event():
    with cw_testlib.temp_home() as home:
        _d, path = _trust_setup(home)
        (home / "config.json").write_text(json.dumps({"limits": {"x": 1}, "trust": {"repos": ["Other/Repo"]}}))
        with running_daemon() as daemon:
            q = daemon.hub.register(KEY, WID)
            status, body = _post(daemon, path, {"scope": "org", "action": "add"})
            assert status == 200 and body["agent"]["trusted"] == {"by": "org", "value": "Acme"}
            event, data = q.get(timeout=2)
            assert event == "agent" and data == body["agent"]
            assert _post(daemon, path, {"scope": "org", "action": "add"})[0] == 200
            assert _post(daemon, path, {"scope": "repo", "action": "add"})[0] == 200
            assert _post(daemon, path, {"scope": "repo", "action": "add"})[0] == 200
            cfg = _config(home)
            assert cfg["limits"] == {"x": 1} and "profiles" not in cfg and "roles" not in cfg
            assert cfg["trust"] == {"repos": ["Other/Repo", "Acme/Widgets"], "orgs": ["Acme"]}
            cfg["trust"]["repos"].append("ACME/widgets")
            (home / "config.json").write_text(json.dumps(cfg))
            status, body = _post(daemon, path, {"scope": "repo", "action": "remove"})
            assert status == 200
            assert _config(home)["trust"]["repos"] == ["Other/Repo"]


def test_trust_route_invalid_config_is_400_and_untouched():
    with cw_testlib.temp_home() as home:
        _d, path = _trust_setup(home)
        (home / "config.json").write_text("{not json")
        with running_daemon() as daemon:
            status, body = _post(daemon, path, {"scope": "repo", "action": "add"})
            assert status == 400 and "invalid config" in body["error"] and body["remedy"]
        assert (home / "config.json").read_text() == "{not json"


def test_trust_route_wrong_shaped_trust_is_400_and_untouched():
    with cw_testlib.temp_home() as home:
        _d, path = _trust_setup(home)
        with running_daemon() as daemon:
            for trust in ("yes", {"repos": "Acme/Widgets"}, {"repos": ["ok", 3]}, {"orgs": {"a": 1}}):
                text = json.dumps({"trust": trust})
                (home / "config.json").write_text(text)
                status, body = _post(daemon, path, {"scope": "repo", "action": "add"})
                assert status == 400 and "invalid config: trust" in body["error"] and body["remedy"], trust
                assert (home / "config.json").read_text() == text


def test_trust_route_write_failure_is_400_with_remedy():
    from unittest import mock
    with cw_testlib.temp_home() as home:
        _d, path = _trust_setup(home)
        with running_daemon() as daemon, mock.patch.object(cw_store, "write_json", side_effect=PermissionError("/x")):
            status, body = _post(daemon, path, {"scope": "repo", "action": "add"})
            assert status == 400 and body["error"] == "could not write config.json" and body["remedy"]


# -- index API ----------------------------------------------------------------

def _pr_walkthrough(home, key, wid, pr, repo, **fields):
    d, _ = _make_walkthrough(home, key=key, wid=wid)
    _set_meta(d, pr=pr, gh_repo="o/r", repo=repo, title=f"AB-{pr} t", **fields)
    return d


def _get_json(daemon, path, **kw):
    status, data = _request(daemon, "GET", path, **kw)
    return status, json.loads(data)


def test_api_walkthroughs_list_resolve_and_auth():
    with cw_testlib.temp_home() as home:
        _pr_walkthrough(home, "r-aaaaaa", "pr-7-aaaa", 7, "/w/a")
        _pr_walkthrough(home, "r-bbbbbb", "pr-8-bbbb", 8, "/w/b", status="failed")
        with running_daemon() as daemon:
            k = f"?k={daemon.token}"
            status, body = _get_json(daemon, f"/api/walkthroughs{k}")
            assert status == 200 and body["counts"] == {"all": 2, "building": 0, "done": 1, "failed": 1}
            assert {r["id"]: r["url"] for r in body["rows"]} == {
                "pr-7-aaaa": "/walkthrough/r-aaaaaa/pr-7-aaaa/", "pr-8-bbbb": "/walkthrough/r-bbbbbb/pr-8-bbbb/"}
            assert body["rows"][0]["label"] and "bucket" in body["rows"][0]

            q = "q=" + "https://github.com/o/r/pull/7"
            assert _get_json(daemon, f"/api/walkthroughs/resolve?{q}", token=daemon.token)[1]["matches"][0]["url"] \
                == "/walkthrough/r-aaaaaa/pr-7-aaaa/"
            cookie = {"Cookie": f"cw_k_{daemon.port}={daemon.token}"}
            status, body = _get_json(daemon, f"/api/walkthroughs/resolve?{q.replace('7', '9')}", headers=cookie)
            assert status == 200 and body["kind"] == "pr" and body["label"] == "o/r#9" and body["matches"] == []
            assert {r["repo"] for r in body["repos"]} == {"/w/a", "/w/b"}
            status, body = _get_json(daemon, "/api/walkthroughs/resolve?q=sovrn", headers=cookie)
            assert body == {"kind": None, "label": None, "matches": [], "repos": []}

            for path, kw in (("/api/walkthroughs", {}), ("/api/walkthroughs?k=bad", {}),
                             ("/api/walkthroughs/resolve?q=x", {"headers": {"Cookie": f"cw_k_{daemon.port}=bad"}}),
                             (f"/api/walkthroughs{k}", {"host": "evil.example:1"}),
                             (f"/api/walkthroughs{k}", {"origin": "http://evil.example"})):
                assert _request(daemon, "GET", path, **kw)[0] == 403, (path, kw)
            assert _request(daemon, "GET", "/api/walkthroughs", token=daemon.token)[0] == 200

            status, body = _request(daemon, "GET", "/walkthrough")
            assert status == 403 and b"cw_mcp.py open" in body
            assert _request(daemon, "GET", f"/walkthrough{k}", host="evil.example:1")[0] == 403


class CapturingRunner:
    def __init__(self):
        self.params = []

    def prepare_walkthrough(self, params, is_running=lambda d: False, edit_guard=None):
        self.params.append(params)
        d = cw_store.walkthrough_dir("r-cccccc", "pr-5-cccc", create=True)
        return d, {"key": "r-cccccc", "id": "pr-5-cccc", "status": "done"}, True

    def run(self, d, on_event):
        pass


def _start(daemon, body, **kw):
    kw.setdefault("token", daemon.token)
    status, data = _request(daemon, "POST", "/api/walkthroughs/start", body=json.dumps(body), **kw)
    return status, json.loads(data)


def test_api_walkthroughs_start_builds_args_for_pr_range_commit():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base_sha, head_sha = cw_testlib.make_repo(tmp, {"a": "1"}, {"a": "2"})
        _pr_walkthrough(home, "r-aaaaaa", "pr-7-aaaa", 7, str(repo))
        fake = CapturingRunner()
        cw_server.runner = fake
        try:
            with cw_testlib.fake_gh(tmp, pr_info={"baseRefName": "dev", "headRefName": "feat", "headRefOid": "b" * 40,
                                                  "title": "AB-9 x", "isCrossRepository": True}), \
                    running_daemon() as daemon:
                status, body = _start(daemon, {"input": "https://github.com/o/r/pull/9/files", "repo": "o/r",
                                               "clone": True, "fresh": True}, origin=f"http://127.0.0.1:{daemon.port}")
                assert status == 200 and body == {"ok": True, "result": {
                    "url": "/walkthrough/r-cccccc/pr-5-cccc/", "reused": True, "id": "pr-5-cccc",
                    "key": "r-cccccc", "status": "done"}}
                assert fake.params[-1] == {"repo": "o/r", "base": "origin/dev", "head": "b" * 40, "pr": 9,
                                           "target": "https://github.com/o/r/pull/9", "slug": "pr-9", "title": "AB-9 x",
                                           "clone": True, "fresh": True}
                # no repo given: the known checkout of o/r is the default
                _pr_walkthrough(home, "r-dddddd", "pr-3-dddd", 3, "/not/a/real/checkout")
                status, body = _start(daemon, {"input": f"{base_sha[:8]}"})
                assert status == 200 and body["ok"], body
                assert fake.params[-1]["base"] == f"{base_sha[:8]}^" and fake.params[-1]["head"] == base_sha[:8]
                status, body = _start(daemon, {"input": "main...feat", "repo": str(repo)})
                assert fake.params[-1] == {"repo": str(repo), "base": "main", "head": "feat", "target": "main...feat",
                                           "slug": "main...feat"}
        finally:
            cw_server.runner = None


def test_api_walkthroughs_start_guards_and_errors():
    with cw_testlib.temp_home():
        fake = CapturingRunner()
        cw_server.runner = fake
        try:
            with running_daemon() as daemon:
                good = {"input": "abc1234", "repo": "/w/x"}
                cookie = {"Cookie": f"cw_k_{daemon.port}={daemon.token}"}
                assert _start(daemon, good, token=None, headers=cookie)[0] == 403
                assert _start(daemon, good, token="bad")[0] == 403
                assert _start(daemon, good, origin="http://evil.example")[0] == 403
                assert _start(daemon, good, host="evil.example:1")[0] == 403
                assert not fake.params
                status, body = _start(daemon, {"input": "sovrn"})
                assert status == 200 and body["ok"] is False and body["remedy"] and "error" in body
                status, body = _start(daemon, {"input": "https://github.com/o/r/pull/9"})
                assert body["ok"] is False and not fake.params
        finally:
            cw_server.runner = None


def test_walkthrough_list_keeps_old_fields_and_adds_index():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            status, body = _rpc(daemon, "walkthrough_list", {})
            assert status == 200
            res = body["result"]
            assert set(res["walkthroughs"][0]) == {"id", "key", "repo", "target", "status", "updated_at", "url"}
            assert res["walkthroughs"][0]["url"].endswith(f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            assert res["index"] == f"http://127.0.0.1:{daemon.port}/walkthrough?k={daemon.token}"


# -- index page and nav splice ------------------------------------------------

def _node_parses(scripts):
    cw_testlib.require_node()
    check = ("const vm=require('vm');JSON.parse(require('fs').readFileSync(0,'utf8')).forEach((src,i)=>{"
             "try{new vm.Script(src)}catch(e){console.error('script '+i+': '+e);process.exit(1)}})")
    proc = subprocess.run(["node", "-e", check], input=json.dumps(scripts), capture_output=True,
                          text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def _live_blob(html):
    return json.loads(html.split("window.CW_LIVE=", 1)[1].split(";</script>", 1)[0])


def test_index_page_sets_cookie_splices_nav_once_and_parses():
    import re
    with cw_testlib.temp_home():
        with running_daemon() as daemon:
            conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=5)
            try:
                conn.request("GET", f"/walkthrough?k={daemon.token}")
                resp = conn.getresponse()
                html = resp.read().decode()
                cookie = resp.getheader("Set-Cookie")
            finally:
                conn.close()
            assert resp.status == 200 and cookie.startswith(f"cw_k_{daemon.port}=") and "HttpOnly" in cookie
            assert '<link rel="manifest" href="/manifest.webmanifest">' in html
            assert html.count("window.CWNav=") == 1 and html.count("<style>") == 4
            for placeholder in ("<!-- CW_NAV -->", "CW_FAVICON_HREF"):
                assert placeholder not in html
            assert 'rel="icon" href="data:image/svg+xml;base64,' in html
            blob = _live_blob(html)
            assert {k: blob[k] for k in ("token", "nav")} == {"token": daemon.token, "nav": None}
            assert blob["agents"]["models"] == ["haiku", "sonnet", "opus"]
            _node_parses(re.findall(r"<script>(.*?)</script>", html, re.S))
            assert _request(daemon, "GET", "/walkthrough/", headers={"Cookie": f"cw_k_{daemon.port}={daemon.token}"})[0] == 200


def _stack_walkthrough(home, pr, base_ref, head_ref):
    d, _ = _make_walkthrough(home, key=f"r-{pr:06d}", wid=f"pr-{pr}-aaaa")
    _set_meta(d, pr=pr, gh_repo="o/r", repo="/w/a", title=f"AB-{pr} t", base_ref=base_ref, head_ref=head_ref,
              base=f"{pr}0" * 4, head=f"{pr}1" * 4)
    return d


def test_walkthrough_page_gets_stack_nav_spliced_once():
    with cw_testlib.temp_home() as home:
        for pr, base, head in ((59, "dev", "AO-149"), (60, "AO-149", "AO-150"), (61, "AO-150", "AO-151")):
            _stack_walkthrough(home, pr, base, head)
        with running_daemon() as daemon:
            status, body = _request(daemon, "GET", f"/walkthrough/r-000060/pr-60-aaaa/?k={daemon.token}")
            html = body.decode()
            nav = _live_blob(html)["nav"]
            assert status == 200 and (nav["pos"], nav["n"]) == (1, 3)
            assert nav["prev"]["url"] == "/walkthrough/r-000059/pr-59-aaaa"
            assert nav["next"]["url"] == "/walkthrough/r-000061/pr-61-aaaa"
            assert html.count("window.CWNav=") == 1 and html.rfind("window.CWNav=") < html.rfind("</body>")
            assert html.count('rel="icon"') == 1


def test_walkthrough_page_without_stack_has_lone_nav():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon:
            _, body = _request(daemon, "GET", f"/walkthrough/{KEY}/{WID}/?k={daemon.token}")
            nav = _live_blob(body.decode())["nav"]
            assert nav["n"] == 1 and nav["prev"] is None and nav["next"] is None


def test_static_render_has_no_nav():
    import test_render as tr
    order, files = tr.parsed()
    out = tr.render_html(tr.ANALYSIS, files, tr._real_template(), now=tr.FROZEN, order=order)
    assert "cwn-" not in out and "CWNav" not in out


def test_setups_route_names_hides_and_validates_added_folders(tmp_path, monkeypatch):
    work, other = tmp_path / ".claude", tmp_path / ".claude-x"
    for p in (work, other):
        p.mkdir()
        (p / "settings.json").write_text("{}")
    monkeypatch.setattr(cw_server.cw_llm.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(cw_server.cw_llm, "setup_info",
                        lambda d: {"email": None, "org": None, "plan": None, "logged_in": False, "skills": []})
    with cw_testlib.temp_home(), cw_testlib.running_daemon() as daemon:
        def post(body):
            status, raw = cw_testlib.request(daemon, "POST", "/api/setups", token=daemon.token, body=json.dumps(body))
            return status, json.loads(raw)
        assert cw_testlib.request(daemon, "POST", "/api/setups", body="{}")[0] == 403
        status, out = post({})
        assert status == 200 and out["agents"]["setup_due"] is True
        status, out = post({"setups": {str(work): {"name": " Acme "}, str(other): {"hidden": True}}, "seen": True})
        assert status == 200 and out["agents"]["setup_due"] is False
        assert [(s["label"], s["hidden"]) for s in out["agents"]["setups"]] == [("Acme", False), (".claude-x", True)]
        assert post({"setups": {"/etc": {"name": "x"}}})[0] == 400
        assert post({"setups": {str(work): {"name": "x" * 41}}})[0] == 400
        assert post({"add": str(tmp_path)})[0] == 400          # no settings.json there
        extra = tmp_path / "elsewhere"
        extra.mkdir()
        (extra / ".credentials.json").write_text("{}")
        status, out = post({"add": str(extra)})
        assert status == 200 and str(extra) in [s["config_dir"] for s in out["agents"]["setups"]]


def test_a_page_older_than_the_template_is_re_rendered_once_and_a_failed_render_keeps_it(monkeypatch):
    calls = []
    codes = iter([0, 1])
    monkeypatch.setattr(cw_server.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, next(codes)))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cw_store.write_json(d / "meta.json", {"status": "done", "page": "final", "slug": "pr-1", "rev": 1})
        page = d / "pr-1.html"
        page.write_text("old")
        old = cw_server._TEMPLATE.stat().st_mtime - 100
        os.utime(page, (old, old))
        meta = cw_server._refresh_stale_page(None, "k", "w", d, cw_store.read_meta(d), page)
        assert meta["rev"] == 2 and len(calls) == 1 and "render" in calls[0]
        os.utime(page, (old, old))
        meta = cw_server._refresh_stale_page(None, "k", "w", d, meta, page)
        assert meta["status"] == "done" and meta["rev"] == 2 and len(calls) == 2
        assert page.stat().st_mtime > old  # touched, so the next load does not retry
        assert cw_server._refresh_stale_page(None, "k", "w", d, meta, page) is meta and len(calls) == 2


def test_resolve_thread_confines_the_worker_only_for_a_hosted_owner(monkeypatch):
    seen = []
    monkeypatch.setattr(cw_server.cw_llm, "valid_agent", lambda agent: {"config_dir": "/cfg", "model": "sonnet"})
    monkeypatch.setattr(cw_server.cw_llm, "hosted_confine_prefix",
                        lambda d, ud, qid=None: ["bwrap", str(ud)])
    monkeypatch.setattr(cw_server.cw_run, "resolve_one_thread",
                        lambda d, meta, config, tid, on_event=None, confine=None: seen.append(confine) or {"outcome": "none"})
    with cw_testlib.temp_home() as home:
        d = _resolve_thread_setup(home)
        with running_daemon() as daemon:
            for owner in (None, 7):
                daemon.start_resolve_thread(KEY, WID, d, f"T{owner}", lambda m: ({"rev": 9}, None), owner=owner)
                deadline = time.monotonic() + 5
                while len(seen) < (1 if owner is None else 2) and time.monotonic() < deadline:
                    time.sleep(0.02)
    assert seen == [None, ["bwrap", str(d / "users" / "_resolve")]]  # never a reviewer's own drafts


def test_resolve_thread_tells_every_waiting_reviewer_it_is_done(monkeypatch):
    release, events = threading.Event(), []
    monkeypatch.setattr(cw_server.cw_llm, "hosted_confine_prefix", lambda d, ud, qid=None: [])
    monkeypatch.setattr(cw_server.cw_run, "resolve_one_thread",
                        lambda *a, **k: release.wait(5) and {"outcome": "none"})
    with cw_testlib.temp_home() as home:
        d = _resolve_thread_setup(home)
        with running_daemon() as daemon:
            monkeypatch.setattr(daemon.hub, "emit", lambda key, wid, ev, data, owner=None: events.append((ev, data, owner)))
            for owner in (7, 8):
                daemon.start_resolve_thread(KEY, WID, d, "T1", lambda m: ({"rev": 9}, None), owner=owner)
            release.set()
            done = lambda: {o for ev, data, o in events if data.get("status") == "done"}  # noqa: E731
            deadline = time.monotonic() + 5
            while done() != {7, 8} and time.monotonic() < deadline:
                time.sleep(0.02)
            assert done() == {7, 8}


def test_negative_content_length_is_rejected_without_reading_the_body():
    with cw_testlib.temp_home() as home:
        _make_walkthrough(home)
        with running_daemon() as daemon, socket.create_connection(("127.0.0.1", daemon.port), timeout=5) as sock:
            sock.sendall(f"PUT /api/walkthrough/{KEY}/{WID}/notes HTTP/1.1\r\nHost: 127.0.0.1:{daemon.port}\r\n"
                         f"X-CW-Token: {daemon.token}\r\nContent-Length: -1\r\n\r\n".encode())
            assert sock.recv(100).startswith(b"HTTP/1.1 400")


def test_a_stalled_client_is_timed_out():
    assert 0 < cw_server._Handler.timeout <= 120
