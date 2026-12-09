"""Hosted access: the per-repo check with the reviewer's own token, thread permission, thread ownership,
per-user SSE, and the daily thread budget. Real daemon; the GitHub seam `cw_auth._github` is faked."""

import json
import socket
import sys
import threading
import time
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_agent  # noqa: E402
import cw_ask  # noqa: E402
import cw_auth  # noqa: E402
import cw_llm  # noqa: E402
import cw_server  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402
from test_cw_hosted_review import HOST, Reviewer, _fake_github, call, hosted  # noqa: E402,F401
from test_cw_post import done_pr  # noqa: E402,F401
from test_cw_server import _sse_events  # noqa: E402

ANCHOR = {"kind": "line", "path": "foo.py", "side": "RIGHT", "line": 2, "quote": "X"}


class Repos:
    """GET /repos/o/r as each token's owner would see it: `perms[login]` is the permissions dict, absent means 404."""

    def __init__(self):
        self.perms = {"alice": {"push": True}, "bob": {"push": True}}
        self.gets = 0
        self.outage = False

    def __call__(self, method, url, data=None, token=None):
        if "/repos/" not in url:
            return _fake_github(method, url, data, token)
        self.gets += 1
        if self.outage:
            raise urllib.error.HTTPError(url, 502, "bad gateway", {}, None)
        perms = self.perms.get(token[len("gho_"):])
        if perms is None:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return {"full_name": "o/r", "permissions": perms}


@pytest.fixture
def repos(hosted, monkeypatch):
    fake = Repos()
    monkeypatch.setattr(cw_auth, "_github", fake)
    return fake


@pytest.fixture
def threads_open(monkeypatch, tmp_path, hosted):
    _d, daemon, _gh = hosted
    monkeypatch.setattr(cw_llm, "hosted_confinement_available", lambda *a, **k: True)
    monkeypatch.setattr(cw_llm, "hosted_confine_prefix", lambda *a, **k: [])
    monkeypatch.setattr(cw_server.cw_store, "role_profile", lambda *a, **k: {"kind": "claude-code", "model": "sonnet"})
    with cw_testlib.fake_claude(tmp_path / "c", {"sonnet": [cw_testlib.claude_stream_entry(["because"])]}):
        yield
        deadline = time.monotonic() + 10
        while daemon._turns and time.monotonic() < deadline:
            time.sleep(0.02)
        if daemon._turns:
            raise AssertionError("thread turns still running")


def _comment(who, thread_id=None, text="why?"):
    return who.api("POST", "comment", {"anchor": ANCHOR, "text": text, **({"thread_id": thread_id} if thread_id else {})})


def _wait_final(d, qid):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if next(t for t in cw_ask.read_qa(d) if t["qid"] == qid)["status"] != "pending":
            return
        time.sleep(0.05)
    raise AssertionError("turn never finished")


def _rows(who):
    resp = call(who.daemon, "GET", "/api/walkthroughs", headers={"Cookie": who.cookie})
    return json.loads(resp.body)["rows"]


def test_no_repo_access_is_404_everywhere_and_the_answer_is_cached_five_minutes(hosted, repos, monkeypatch):
    d, daemon, _gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    assert len(_rows(alice)) == 1 and len(_rows(bob)) == 1

    del repos.perms["bob"]
    daemon.sessions._access.clear()
    repos.gets = 0
    assert bob.page_resp().status == 404
    assert bob.api("PUT", "notes", {"notes": []})[0] == 404
    assert bob.api("POST", "post/preview", {"resolve": []})[0] == 404
    assert _rows(bob) == [] and len(_rows(alice)) == 1
    assert repos.gets == 2, "one GET per reviewer for the repo, however many routes"

    real, offset = time.time, [301]
    monkeypatch.setattr(cw_auth.time, "time", lambda: real() + offset[0])
    repos.perms["bob"] = {}
    assert bob.page_resp().status == 200, "the denial is not remembered past the TTL"


def test_threads_are_refused_without_bwrap(hosted, repos, monkeypatch):
    d, daemon, _gh = hosted
    monkeypatch.setattr(cw_llm, "hosted_confinement_available", lambda *a, **k: False)
    alice = Reviewer(daemon, "alice", d)
    assert _comment(alice) == (503, {"error": "threads need bwrap on this host"})
    assert alice.api("POST", "resolve-thread", {"thread_id": "t"})[0] == 503
    assert not cw_ask.read_qa(d)


def test_threads_are_refused_without_a_claude_code_profile(hosted, repos, threads_open, monkeypatch):
    d, daemon, _gh = hosted
    monkeypatch.setattr(cw_server.cw_store, "role_profile", lambda *a, **k: {"kind": "openai", "model": "m"})
    alice = Reviewer(daemon, "alice", d)
    assert _comment(alice) == (503, {"error": "hosted threads need a claude-code profile"})
    assert not cw_ask.read_qa(d)


def test_only_push_or_triage_can_start_threads(hosted, repos, threads_open):
    d, daemon, _gh = hosted
    repos.perms = {"alice": {"push": True}, "bob": {"pull": True}, "carol": {"triage": True}}
    cw_auth_users = {"carol": (44, "carol")}
    import test_cw_hosted_review as hr
    hr.USERS.update(cw_auth_users)
    try:
        alice, bob, carol = (Reviewer(daemon, w, d) for w in ("alice", "bob", "carol"))
    finally:
        hr.USERS.pop("carol")
    assert _comment(alice)[0] == 202 and _comment(carol)[0] == 202
    status, body = _comment(bob)
    assert status == 403 and not [r for r in cw_ask.read_qa(d) if r.get("owner") == 43]
    assert bob.page_resp().status == 200, "read access is unchanged"


def test_a_thread_belongs_to_the_reviewer_who_started_it(hosted, repos, threads_open):
    d, daemon, _gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    status, body = _comment(alice)
    assert status == 202
    tid, qid = body["thread_id"], body["qid"]
    _wait_final(d, qid)
    assert [r["owner"] for r in cw_ask.read_qa(d)] == [42]

    assert _comment(bob, tid)[0] == 404
    assert bob.api("POST", f"threads/{tid}/resolve", {"resolved": True})[0] == 404
    assert bob.api("POST", f"comment/{qid}/cancel")[0] == 404
    cw_ask.append_outcome(d, qid, tid, "github_draft", "pending", {"body": "x"})
    oid = cw_ask.read_outcomes(d)[0]["oid"]
    assert bob.api("POST", f"outcomes/{oid}/show")[0] == 404
    assert bob.api("POST", f"outcomes/{oid}/dismiss")[0] == 404
    assert cw_ask.read_outcomes(d)[0]["state"] == "pending"
    assert bob.api("GET", "qa")[1]["turns"] == []
    assert [t["qid"] for t in alice.api("GET", "qa")[1]["turns"]] == [qid]
    assert alice.api("POST", f"threads/{tid}/resolve", {"resolved": True})[0] == 200
    assert bob.api("GET", "qa")[1]["resolved"] == []


def _stream(who):
    sock = socket.create_connection(("127.0.0.1", who.daemon.port), timeout=5)
    sock.sendall((f"GET /api/walkthrough/{who.key}/{who.wid}/events HTTP/1.1\r\nHost: {HOST}\r\n"
                  f"Cookie: {who.cookie}\r\n\r\n").encode())
    return sock, _sse_events(cw_testlib.sse_read_until(sock, b"}\n\n"))[0][1]


def test_sse_is_default_deny_per_reviewer(hosted, repos):
    d, daemon, _gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    live = {"live": {"lock": threading.Lock(), "seq": 1, "text": "hi", "progress": None},
            "key": alice.key, "wid": alice.wid, "thread_id": "q-0", "owner": 42}
    with daemon._qids_lock:
        daemon._turns["q-0"] = live
    (sock_a, snap_a), (sock_b, snap_b) = _stream(alice), _stream(bob)
    try:
        assert [t["qid"] for t in snap_a["turns"]] == ["q-0"] and snap_b["turns"] == []
        emit = lambda ev, owner=None: daemon.hub.emit(alice.key, alice.wid, ev, {"ev": ev}, owner)  # noqa: E731
        emit("thread", 42)
        emit("thread_resolution", 42)
        emit("agent")
        emit("rebuilt")
        seen = {}
        for name, sock in (("alice", sock_a), ("bob", sock_b)):
            seen[name] = [ev for ev, _ in _sse_events(cw_testlib.sse_read_until(sock, b"event: rebuilt"))]
        assert seen == {"alice": ["thread", "thread_resolution", "rebuilt"], "bob": ["rebuilt"]}
    finally:
        sock_a.close()
        sock_b.close()
        with daemon._qids_lock:
            daemon._turns.pop("q-0")


def test_a_github_outage_keeps_the_stream_open_and_a_revocation_closes_it(hosted, repos, monkeypatch):
    d, daemon, _gh = hosted
    alice = Reviewer(daemon, "alice", d)
    sock, _snap = _stream(alice)
    try:
        monkeypatch.setattr(daemon, "beat_s", 0.05)
        monkeypatch.setattr(cw_auth, "ACCESS_TTL_S", 0)
        repos.outage = True
        gets = repos.gets
        assert b": beat" in cw_testlib.sse_read_until(sock, b": beat") and repos.gets > gets
        repos.outage = False
        del repos.perms["alice"]
        cw_testlib.sse_read_until(sock, b"never", timeout=2)
        assert sock.recv(4096) == b""
    finally:
        sock.close()


def _spent(owner, tokens, *, days_ago=0):
    started = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"qid": f"q-{owner}-{days_ago}-{tokens}", "thread_id": "t", "anchor": ANCHOR, "comment": "c", "question": "c",
            "source": "user", "mode": "review", "started_at": started, "status": "ok", "owner": owner,
            "usage": {"prompt_tokens": tokens - 7, "completion_tokens": 7, "cost_usd": None}}


def test_daily_token_budget_counts_only_this_reviewers_turns_today(hosted, repos, threads_open, monkeypatch):
    d, daemon, _gh = hosted
    monkeypatch.setattr(cw_ask, "DAILY_THREAD_TOKENS", 1000)
    alice = Reviewer(daemon, "alice", d)
    cw_ask._append_qa(d, _spent(43, 5000))
    cw_ask._append_qa(d, _spent(42, 5000, days_ago=2))
    status, body = _comment(alice)
    assert status == 202
    _wait_final(d, body["qid"])

    cw_ask._append_qa(d, _spent(42, 1000))
    status, body = _comment(alice)
    assert status == 429 and "budget" in body["error"]


def test_at_most_two_threads_in_flight_per_reviewer(hosted, repos, threads_open, monkeypatch):
    d, daemon, _gh = hosted
    release = threading.Event()
    monkeypatch.setattr(cw_ask, "answer", lambda *a, **kw: release.wait(10))
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    try:
        assert [_comment(alice)[0] for _ in range(3)] == [202, 202, 429]
        assert _comment(bob)[0] == 202
    finally:
        release.set()


def test_a_rejected_comment_leaves_a_resolved_thread_resolved(hosted, repos, threads_open, monkeypatch):
    d, daemon, _gh = hosted
    release = threading.Event()
    monkeypatch.setattr(cw_ask, "answer", lambda *a, **kw: release.wait(10))
    alice = Reviewer(daemon, "alice", d)
    try:
        tid = _comment(alice)[1]["thread_id"]
        assert _comment(alice)[0] == 202
        assert alice.api("POST", f"threads/{tid}/resolve", {"resolved": True})[0] == 200
        assert _comment(alice, tid)[0] == 429
        assert cw_ask.read_threads(d)[tid]["resolved"]
    finally:
        release.set()


def test_a_github_outage_is_not_cached_as_no_access(monkeypatch):
    answers = [urllib.error.HTTPError("u", 502, "bad gateway", {}, None), {"permissions": {"push": True}}]

    def fake(*a, **kw):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cw_auth, "_github", fake)
    sessions = cw_auth.Sessions()
    session = cw_auth.Session(1, "alice", "t", "c", time.time() + 60)
    assert sessions.repo_access(session, "o/r") == cw_auth.UNKNOWN_ACCESS
    assert sessions.repo_access(session, "o/r")["thread"] is True


def test_own_pr_ignores_a_stale_cached_value_hosted(hosted):
    d, daemon, _gh = hosted
    meta = {"gh_repo": "o/r", "own_pr": True, "pr_author": "bob"}
    assert cw_agent.trusted_by(meta, {}, login="alice") is None
    assert cw_agent.trusted_by(meta, {}) is None
    assert cw_agent.trusted_by({**meta, "own_pr": False, "pr_author": "Alice"}, {}, login="alice") == "own_pr"
    assert cw_agent.trusted_by({"gh_repo": "o/r", "own_pr": True}, {}, login="alice") is None


def test_localhost_threads_stream_without_a_session():
    import tempfile
    from test_cw_server import _sse_connect, _sse_read_until, _streamed_turn_fixture, running_daemon
    chunks = [f"w{i} " for i in range(4)]
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        ask, d, entry = _streamed_turn_fixture(tmp, home, chunks, 0.02)
        with cw_testlib.fake_claude(tmp, {"sonnet": [entry]}), running_daemon() as daemon:
            sock = _sse_connect(daemon, d.parent.name, d.name)
            try:
                _sse_read_until(sock, b"event: snapshot")
                status, raw = ask._post_comment(daemon, d.parent.name, d.name, ask.ANCHOR_SECTION, "why?")
                assert status == 202, raw
                from test_cw_server import _sse_until_final
                kinds = {ev for ev, _ in _sse_until_final(sock)}
            finally:
                sock.close()
            assert {"thread", "delta"} <= kinds
            assert "owner" not in cw_ask.read_qa(d)[0]
