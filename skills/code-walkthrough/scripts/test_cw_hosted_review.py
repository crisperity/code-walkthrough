"""Hosted per-reviewer review state: each signed-in reviewer's drafts and in-review comments live under
users/<GitHub id>/, GitHub writes carry that reviewer's own token, and the shared state.json only ever
holds posted and synced notes. Real daemon, notes.py and cw_run; fake `gh` and a fake GitHub sign-in."""

import json
import os
import re
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_auth  # noqa: E402
import cw_run  # noqa: E402
import cw_server  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402
from test_cw_hosted_server import HOST, PUBLIC, call, header, live_blob, set_cookies  # noqa: E402
from test_cw_post import _add_notes, _note, done_pr  # noqa: E402,F401

USERS = {"alice": (42, "alice"), "bob": (43, "bob")}
RAW_DIFF_SHIFTED = "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1,3 +1,5 @@\n+p\n+q\n a\n-b\n+x_value = 1\n c\n"


def _fake_github(method, url, data=None, token=None):
    if url.endswith("/access_token"):
        return {"access_token": "gho_" + data["code"]}
    uid, login = USERS[token[len("gho_"):]]
    return {"id": uid, "login": login}


class Reviewer:
    def __init__(self, daemon, who, d):
        self.daemon, self.who, self.uid = daemon, who, USERS[who][0]
        self.token = "gho_" + who
        self.key, self.wid = d.parent.name, d.name
        login = call(daemon, "GET", "/auth/login?next=%2Fwalkthrough")
        state = urllib.parse.parse_qs(urllib.parse.urlsplit(header(login, "Location")).query)["state"][0]
        packed = set_cookies(login)["__Host-cw_st"].split(";")[0].split("=", 1)[1]
        cb = call(daemon, "GET", f"/auth/callback?code={who}&state={state}",
                  headers={"Cookie": f"__Host-cw_st={packed}"})
        self.cookie = set_cookies(cb)["__Host-cw_s"].split(";")[0]
        self.csrf = self.page_blob()["token"]

    def page_resp(self):
        return call(self.daemon, "GET", f"/walkthrough/{self.key}/{self.wid}/", headers={"Cookie": self.cookie})

    def page_blob(self):
        return live_blob(self.page_resp().body)

    def api(self, method, suffix, body=None):
        resp = call(self.daemon, method, f"/api/walkthrough/{self.key}/{self.wid}/{suffix}", origin=PUBLIC,
                    headers={"Cookie": self.cookie, "X-CW-Token": self.csrf}, body=json.dumps(body or {}))
        return resp.status, json.loads(resp.body or b"{}")

    def put_drafts(self, *drafts):
        status, body = self.api("PUT", "notes", {"notes": list(drafts)})
        assert status == 200, body

    def preview_nonce(self, ids=None):
        status, body = self.api("POST", "post/preview", {"resolve": [], **({} if ids is None else {"ids": ids})})
        assert status == 200, body
        return body["nonce"]

    def post(self, **extra):
        return self.api("POST", "post", {"nonce": self.preview_nonce(), "resolve": [], **extra})

    def drafts_on_disk(self, d):
        page = cw_store.read_json(d / "users" / str(self.uid) / "page-notes.json", default=None) or {}
        return [n["id"] for n in page.get("notes", [])]

    def user_notes_on_disk(self, d):
        st = cw_store.read_json(d / "users" / str(self.uid) / "state.json", default=None) or {}
        return st.get("notes", [])


def _shared_notes(d):
    return cw_store.read_json(d / "state.json")["notes"]


def _bodies(d, body):
    """Every copy of a comment body anywhere on disk: shared state plus every reviewer's files."""
    files = [d / "state.json", *d.glob("users/*/state.json")]
    return [n["id"] for f in files for n in (cw_store.read_json(f, default=None) or {}).get("notes", [])
            if n.get("body") == body]


def _deliveries(gh):
    return [(e["variables"]["body"], e["gh_token_value"]) for e in gh.log() if e["op"] == "NewThread"]


@pytest.fixture
def hosted(done_pr, monkeypatch, tmp_path):
    home = Path(os.environ["CODE_WALKTHROUGH_HOME"])
    cw_testlib.hosted_config(home)
    cw_store.hosted.cache_clear()
    cw_store._hosted_files.cache_clear()
    (home / "pats" / "o").write_text("ghp_bot\n")
    (home / "pats" / "o").chmod(0o600)
    monkeypatch.setattr(cw_store, "harden_env", lambda: None)
    monkeypatch.setattr(cw_auth, "_github", _fake_github)
    with cw_testlib.fake_gh(tmp_path, comments=[], threads=[]) as gh:
        daemon = cw_server.Daemon(write_server_json=False).start()
        try:
            yield done_pr.d, daemon, gh
        finally:
            daemon.stop()
            cw_store.hosted.cache_clear()
            cw_store._hosted_files.cache_clear()


def _draft(nid, body, **kw):
    return _note(id=nid, body=body, **{"anchor_text": "X", **kw})


def test_two_reviewers_keep_separate_drafts_that_follow_a_rebuild(hosted):
    d, daemon, _gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    alice.put_drafts(_draft("n-a", "alice draft", anchor_text="+x_value = 1"))
    bob.put_drafts(_draft("n-b", "bob draft", anchor_text="+x_value = 1"))

    assert [n["id"] for n in alice.page_blob()["drafts"]] == ["n-a"]
    assert [n["id"] for n in bob.page_blob()["drafts"]] == ["n-b"]
    assert alice.page_blob()["user"] == 42 and bob.page_blob()["user"] == 43
    for who in (alice, bob):
        page = who.page_resp().body.decode()
        assert ("alice draft" in page) == (who is alice) and ("bob draft" in page) == (who is bob)
    assert not any(n["id"] in ("n-a", "n-b") for n in _shared_notes(d))

    before = {u: (d / "users" / u / "page-notes.json").read_bytes() for u in ("42", "43")}
    cw_run.sync_pr(d, cw_store.read_meta(d))
    assert {u: (d / "users" / u / "page-notes.json").read_bytes() for u in ("42", "43")} == before
    assert not any(n["id"] in ("n-a", "n-b") for n in _shared_notes(d))

    (d / "raw.diff").write_text(RAW_DIFF_SHIFTED)
    with cw_store.dir_lock(d):
        cw_run._reanchor_users(d)
    assert [(n["id"], n["line"], n["stale"]) for n in cw_store.read_json(d / "users/42/page-notes.json")["notes"]] == [("n-a", 4, False)]
    assert [(n["id"], n["line"], n["stale"]) for n in cw_store.read_json(d / "users/43/page-notes.json")["notes"]] == [("n-b", 4, False)]


def test_concurrent_posts_serialise_and_each_carries_its_own_token(hosted, monkeypatch):
    d, daemon, gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    alice.put_drafts(_draft("n-a1", "a one"), _draft("n-a2", "a two", line=3, anchor_line=3, anchor_text="c"))
    bob.put_drafts(_draft("n-b1", "b one"))
    nonces = {"alice": alice.preview_nonce(["n-a1"]), "bob": bob.preview_nonce()}

    started, alice_inside, release = [], threading.Event(), threading.Event()
    real = cw_run._notes

    def gated(meta, args, *, stdin=None, token=None):
        if args[0] == "deliver":
            started.append(token)
            if token == alice.token and not alice_inside.is_set():
                alice_inside.set()
                assert release.wait(10)
        return real(meta, args, stdin=stdin, token=token)

    monkeypatch.setattr(cw_run, "_notes", gated)
    out = {}

    def run(who, ids):
        out[who.who] = who.api("POST", "post", {"nonce": nonces[who.who], "resolve": [], "ids": ids})

    ta = threading.Thread(target=run, args=(alice, ["n-a1"]))
    ta.start()
    assert alice_inside.wait(10)
    tb = threading.Thread(target=run, args=(bob, None))
    tb.start()
    time.sleep(0.5)
    assert started == [alice.token], "bob's notes.py started while alice still held the walkthrough lock"
    release.set()
    ta.join(15)
    tb.join(15)

    assert out["alice"][0] == 200 and out["alice"][1]["ok"], out["alice"]
    assert out["bob"][0] == 200 and out["bob"][1]["ok"], out["bob"]
    assert sorted(_deliveries(gh)) == sorted([("a one", alice.token), ("b one", bob.token)])
    shared = {n["body"]: n["state"] for n in _shared_notes(d) if n["origin"] == "local"}
    assert shared == {"a one": "posted", "b one": "posted"}
    assert alice.drafts_on_disk(d) == ["n-a2"] and bob.drafts_on_disk(d) == []
    assert [n["id"] for n in alice.user_notes_on_disk(d)] == ["n-a2"]
    assert _bodies(d, "a one") != [] and len(_bodies(d, "a one")) == 1 and len(_bodies(d, "b one")) == 1


def test_a_comment_left_in_review_by_a_failed_post_is_posted_once_after_a_bot_sync(hosted, monkeypatch):
    d, daemon, gh = hosted
    alice = Reviewer(daemon, "alice", d)
    alice.put_drafts(_draft("n-1", "only once"))
    real = cw_run._notes
    monkeypatch.setattr(cw_run, "_notes", lambda meta, args, **kw: (
        __import__("subprocess").CompletedProcess(args, 1, "", "submit refused") if args[0] == "submit"
        else real(meta, args, **kw)))
    status, body = alice.post()
    assert status == 200 and body["partial"] is True, body
    assert [n["state"] for n in alice.user_notes_on_disk(d)] == ["in_review"]

    cw_run.sync_pr(d, cw_store.read_meta(d))
    monkeypatch.setattr(cw_run, "_notes", real)
    status, body = alice.post()
    assert status == 200 and body["ok"], body
    assert len(_deliveries(gh)) == 1
    assert len(_bodies(d, "only once")) == 1
    assert [n["state"] for n in _shared_notes(d) if n["body"] == "only once"] == ["posted"]
    assert alice.user_notes_on_disk(d) == []


def test_one_reviewers_post_does_not_duplicate_through_the_bot_sync_into_the_next_reviewers_post(hosted):
    d, daemon, gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    alice.put_drafts(_draft("n-a", "from alice"))
    bob.put_drafts(_draft("n-b", "from bob", line=3, anchor_line=3, anchor_text="c"))
    assert alice.post()[1]["ok"]
    cw_run.sync_pr(d, cw_store.read_meta(d))
    assert bob.post()[1]["ok"]
    assert sorted(_deliveries(gh)) == [("from alice", alice.token), ("from bob", bob.token)]
    for body in ("from alice", "from bob"):
        assert len(_bodies(d, body)) == 1, body
        assert [n["state"] for n in _shared_notes(d) if n["body"] == body] == ["posted"]


def test_without_a_github_token_post_publish_one_and_resolve_refuse_before_notes_py_starts(hosted, monkeypatch):
    d, daemon, gh = hosted
    alice = Reviewer(daemon, "alice", d)
    alice.put_drafts(_draft("n-1", "never sent"))
    nonce = alice.preview_nonce()
    monkeypatch.setattr(cw_auth.Session, "token", property(lambda self: ""), raising=False)
    spawned = []
    real = cw_run._notes
    monkeypatch.setattr(cw_run, "_notes", lambda meta, args, **kw: (spawned.append(args[0]), real(meta, args, **kw))[1])

    for suffix, body in (("post", {"nonce": nonce, "resolve": []}), ("publish-one", {"id": "n-1"}),
                         ("post", {"nonce": nonce, "resolve": ["gh-1"]})):
        status, resp = alice.api("POST", suffix, body)
        assert status == 401 and "token" in resp["error"], (suffix, status, resp)
    assert not [a for a in spawned if a in cw_run._WRITE_CMDS]


def test_prune_keeps_a_walkthrough_whose_only_drafts_are_one_reviewers(monkeypatch):
    monkeypatch.setenv("CW_PRUNE_DAYS", "30")
    old = "2000-01-01T00:00:00Z"
    with cw_testlib.temp_home() as home:
        from test_cw_server import _make_walkthrough, _set_meta
        kept, gone, in_review = (_make_walkthrough(home, wid=w)[0]
                                 for w in ("cmp-00000001", "cmp-00000002", "cmp-00000003"))
        for d in (kept, gone, in_review):
            _set_meta(d, updated_at=old, repo=None)
            (d / "users/42").mkdir(parents=True)
        cw_store.write_json(kept / "users/42/state.json", {"notes": [{"id": "n", "origin": "local", "state": "draft"}]})
        cw_store.write_json(gone / "users/42/state.json", {"notes": [{"id": "n", "origin": "local", "state": "posted"}]})
        cw_store.write_json(gone / "state.json", {"notes": [{"id": "n", "origin": "local", "state": "in_review"}]})
        cw_store.write_json(in_review / "users/42/state.json", {"notes": [{"id": "n", "origin": "local", "state": "in_review"}]})
        cw_server._prune()
        assert kept.exists() and in_review.exists() and not gone.exists()


def test_a_draft_matching_another_reviewers_github_comment_is_still_delivered(hosted):
    d, daemon, gh = hosted
    alice, bob = Reviewer(daemon, "alice", d), Reviewer(daemon, "bob", d)
    alice.put_drafts(_draft("n-a", "same words"))
    bob.put_drafts(_draft("n-b", "same words"))
    alice.preview_nonce(), bob.preview_nonce()
    _add_notes(d, [_note(id="gh-99", origin="github", state="posted", body="same words", author="Alice", gh_id=99)])
    assert bob.post()[1]["ok"]
    assert _deliveries(gh) == [("same words", bob.token)]


def test_a_merged_user_file_left_by_a_crash_is_folded_back_before_the_next_merge(tmp_path):
    from types import SimpleNamespace
    session = SimpleNamespace(user_id=42, login="alice")
    cw_store.write_json(tmp_path / "state.json", {"meta": {}, "notes": [
        {"id": "g-1", "origin": "github", "state": "resolved"}]})
    (tmp_path / "users/42").mkdir(parents=True)
    cw_store.write_json(tmp_path / "users/42/state.json", {"meta": {}, "notes": [
        {"id": "g-1", "origin": "github", "state": "posted"},
        {"id": "n-p", "origin": "local", "state": "posted", "gh_id": 7},
        {"id": "n-d", "origin": "local", "state": "draft"}]})
    cw_store.merge_user_state(tmp_path, session)
    shared = cw_store.read_json(tmp_path / "state.json")["notes"]
    assert [(n["id"], n["state"]) for n in shared] == [("g-1", "resolved"), ("n-p", "posted")]
    assert [n["id"] for n in cw_store.read_json(tmp_path / "users/42/state.json")["notes"] if n["origin"] == "local" and n["state"] == "draft"] == ["n-d"]


def test_a_draft_with_a_broken_anchor_is_refused_and_cannot_break_a_rebuild(hosted):
    d, daemon, _gh = hosted
    alice = Reviewer(daemon, "alice", d)
    bad = _draft("n-bad", "no path", anchor_text="+x_value = 1")
    del bad["path"]
    alice.put_drafts(bad, _draft("n-bad2", "bad side", side="UP"), _draft("n-ok", "fine", anchor_text="+x_value = 1"))
    assert alice.drafts_on_disk(d) == ["n-ok"]

    page = d / "users/42/page-notes.json"
    cw_store.write_json(page, {"notes": [bad, _draft("n-ok", "fine", anchor_text="+x_value = 1")]})
    (d / "raw.diff").write_text(RAW_DIFF_SHIFTED)
    with cw_store.dir_lock(d):
        cw_run._reanchor_users(d)
    assert [n["line"] for n in cw_store.read_json(page)["notes"] if n["id"] == "n-ok"] == [4]


def test_own_pr_is_unknown_without_a_pr_author_and_ignores_login_case(hosted):
    d, daemon, _gh = hosted
    alice = Reviewer(daemon, "alice", d)
    alice.put_drafts(_draft("n-a", "x"))
    seen = {}
    for author in (None, "Alice", "bob"):
        cw_store.update_meta(d, lambda m: m.pop("pr_author", None) if author is None else m.update(pr_author=author))
        seen[author] = alice.api("POST", "post/preview", {"resolve": []})[1]["own_pr"]
    assert seen == {None: None, "Alice": True, "bob": False}


@pytest.mark.parametrize("fail, want", [(False, "carol"), (True, None)])
def test_a_hosted_final_build_records_the_pr_author_and_never_own_pr(hosted, tmp_path, fail, want):
    d, _daemon, _gh = hosted
    cw_store.update_meta(d, lambda m: (m.pop("own_pr", None), m.update(pr_author="stale")))
    with cw_testlib.fake_gh(tmp_path / "g2", comments=[], threads=[], pr_author="carol",
                            fail_ops=("pr-author",) if fail else ()):
        assert cw_run._final_build(d, cw_store.read_meta(d), cw_store.load_config(), None)
    meta = cw_store.read_meta(d)
    assert meta["pr_author"] == want and "own_pr" not in meta


def test_hosted_render_never_imports_page_notes_into_the_shared_state(hosted):
    import pipeline
    d, _daemon, _gh = hosted
    cw_store.write_json(d / "page-notes.json", {"notes": [_draft("n-x", "leaked?")]})
    before = (d / "state.json").read_bytes()
    assert pipeline._import_page_notes(d, d / "state.json") is True
    assert (d / "state.json").read_bytes() == before
