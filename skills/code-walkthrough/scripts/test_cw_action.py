"""CI Action logic against fake walkthrough and GitHub servers on localhost; a fake clock replaces real waiting."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ACTION = Path(__file__).resolve().parent.parent / "action"
sys.path.insert(0, str(ACTION))
import cw_action  # noqa: E402

SHA = "a" * 40
OLD = "b" * 40
BOT = {"login": "github-actions[bot]"}
ACCEPTED = {"url": "http://cw/w/1", "key": "k", "id": "i", "status": "building", "head_sha": SHA, "queued": False}


class Fake:
    """handler(method, path, body) -> (code, json, headers); every call is logged."""

    def __init__(self, handler):
        self.calls = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def serve(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                outer.calls.append((self.command, self.path, body, self.headers.get("Authorization")))
                code, data, headers = handler(self.command, self.path, body)
                raw = json.dumps(data).encode()
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PATCH = serve

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def methods(self, prefix=""):
        return [m for m, p, *_ in self.calls if p.startswith(prefix)]


def seq(*responses):
    """Answer each call with the next response, repeating the last."""
    left = list(responses)
    return lambda *_: left.pop(0) if len(left) > 1 else left[0]


def status(st, head=SHA):
    return 200, {"url": "http://cw/w/1", "status": st, "head_sha": head, "queued": False}, {}


class Env:
    def __init__(self, tmp_path, monkeypatch, cw_handler, comments=None, pr_head=SHA):
        self.write_code = 201
        self.body = ""
        self.comments = comments if comments is not None else {"": []}  # page query -> list
        self.out = tmp_path / "out"
        self.out.touch()
        monkeypatch.setenv("GITHUB_OUTPUT", str(self.out))
        clock = [0.0]
        monkeypatch.setattr(cw_action, "SLEEP", lambda s: clock.__setitem__(0, clock[0] + s))
        monkeypatch.setattr(cw_action, "NOW", lambda: clock[0])
        self.cw = Fake(cw_handler)
        self.gh = Fake(lambda m, p, b: self.github(m, p, b, pr_head))

    def github(self, method, path, body, pr_head):
        u = urlsplit(path)
        if u.path.endswith("/pulls/7"):
            if method == "PATCH":
                self.body = body["body"]
            return 200, {"head": {"sha": pr_head}, "body": self.body}, {}
        if method == "GET":
            page = parse_qs(u.query).get("page", [""])[0]
            link = {"Link": f'<{self.gh.url}{u.path}?per_page=100&page=2>; rel="next"'} if page == "" and "2" in self.comments else {}
            return 200, self.comments.get("2" if page == "2" else "", []), link
        return self.write_code, {}, {}

    def run(self, **over):
        cfg = {"server": self.cw.url, "secret": "s3cret", "repo": "o/r", "pr": 7, "sha": SHA, "wait": True, "wait_minutes": 20,
               "comment": True, "gh_token": "tok", "api": self.gh.url, **over}
        return cw_action.run(cfg)

    def outputs(self):
        return dict(line.split("=", 1) for line in self.out.read_text().splitlines())

    def written(self):
        return [(m, p, b) for m, p, b, _ in self.gh.calls if m in ("POST", "PATCH")]


def make(tmp_path, monkeypatch, polls, post=(202, ACCEPTED, {}), **kw):
    cw = lambda m, p, b: post if m == "POST" else polls()  # noqa: E731
    return Env(tmp_path, monkeypatch, cw, **kw)


def test_done_comments_once_and_rerun_patches(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, lambda: status("done"))
    assert e.run() == 0
    (m, p, body), = e.written()
    assert (m, p.endswith("/issues/7/comments")) == ("POST", True)
    assert body["body"].startswith(cw_action.MARKER) and "http://cw/w/1" in body["body"] and "aaaaaaa" in body["body"] and "ready" in body["body"]
    assert e.outputs() == {"url": "http://cw/w/1", "status": "done", "head-sha": SHA}
    assert {a for *_, a in e.cw.calls} == {"Bearer s3cret"} and {a for *_, a in e.gh.calls} == {"Bearer tok"}

    e.comments = {"": [{"id": 5, "body": body["body"], "user": BOT}]}
    e.gh.calls.clear()
    assert e.run() == 0
    (m, p, _), = e.written()
    assert (m, p.endswith("/issues/comments/5")) == ("PATCH", True)


def test_human_comment_with_marker_is_not_edited(tmp_path, monkeypatch):
    human = {"id": 5, "body": cw_action.MARKER + " copied", "user": {"login": "mallory"}}
    e = make(tmp_path, monkeypatch, lambda: status("done"), comments={"": [human]})
    e.run()
    assert [m for m, *_ in e.written()] == ["POST"]


def test_marker_on_second_page_is_found(tmp_path, monkeypatch):
    mine = {"id": 9, "body": cw_action.MARKER, "user": BOT}
    e = make(tmp_path, monkeypatch, lambda: status("done"), comments={"": [{"id": 1, "body": "x", "user": BOT}], "2": [mine]})
    e.run()
    (m, p, _), = e.written()
    assert (m, p.endswith("/comments/9")) == ("PATCH", True)


def test_failed_build_comments_status(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, lambda: status("failed"))
    e.run()
    assert "failed" in e.written()[0][2]["body"] and e.outputs()["status"] == "failed"


def test_superseded_exits_without_comment(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, lambda: status("done", OLD), pr_head=OLD)
    assert e.run() == 0
    assert e.written() == [] and e.outputs()["status"] == "superseded"


def test_old_head_while_pr_head_is_ours_keeps_polling(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, seq(status("done", OLD), status("building"), status("done")))
    e.run()
    assert e.cw.methods("/api/ci/build/k").count("GET") == 3
    assert "ready" in e.written()[0][2]["body"]


@pytest.mark.parametrize("strict", [False, True])
def test_timeout_is_not_reported_as_ready(tmp_path, monkeypatch, strict):
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    e = make(tmp_path, monkeypatch, lambda: status("done", OLD), post=(202, {**ACCEPTED, "status": "queued"}, {}))
    assert e.run(wait_minutes=1, fail_on_timeout=strict) == int(strict)
    assert "Completion unconfirmed" in summary.read_text()
    body = e.written()[0][2]["body"]
    assert "not ready" in body and "ready:" not in body
    assert e.outputs()["status"] == "timeout"
    assert e.cw.methods("/api/ci/build/k").count("GET") == 60 // cw_action.POLL_SECONDS


def test_without_wait_the_comment_has_only_the_link(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, lambda: status("done"))
    e.run(wait=False)
    body = e.written()[0][2]["body"]
    assert body.endswith("`aaaaaaa`") and "building" not in body and e.cw.methods("/api/ci/build/k") == []


def test_github_failure_warns_and_still_writes_outputs(tmp_path, monkeypatch, capsys):
    e = make(tmp_path, monkeypatch, lambda: status("done"))
    e.write_code = 403
    assert e.run() == 0
    assert e.outputs()["status"] == "done" and "::warning::" in capsys.readouterr().out


@pytest.mark.parametrize("code, rc", [(409, 0), (429, 0), (401, 1), (403, 1)])
def test_rejected_post_exit_codes(tmp_path, monkeypatch, code, rc):
    e = make(tmp_path, monkeypatch, lambda: status("done"), post=(code, {"error": "no", "head_sha": OLD}, {}))
    assert e.run() == rc and e.written() == []
    assert e.outputs() == ({"status": "stale", "head-sha": SHA} if code == 409 else {})


def test_unreachable_server_warns_and_exits_zero_after_all_attempts(tmp_path, monkeypatch, capsys):
    e = make(tmp_path, monkeypatch, lambda: status("done"), post=(503, {}, {}))
    assert e.run() == 0
    assert e.cw.methods("/api/ci/build").count("POST") == cw_action.ATTEMPTS
    assert "::warning::" in capsys.readouterr().out and e.written() == []


def test_wait_survives_a_failed_status_poll(tmp_path, monkeypatch):
    e = make(tmp_path, monkeypatch, seq((500, {}, {}), (200, "garbage", {}), status("done")))
    assert e.run() == 0
    assert e.outputs()["status"] == "done" and e.cw.methods("/api/ci/build/k").count("GET") == 3


def test_the_secret_only_goes_to_the_https_server_named():
    env = {"CW_SERVER": "http://cw.example", "CW_SECRET": "s", "CW_REPO": "o/r", "CW_PR": "7", "CW_HEAD_SHA": SHA}
    with pytest.raises(SystemExit):
        cw_action.config(env)

    other = Fake(lambda *_: (200, {}, {}))
    first = Fake(lambda *_: (302, {}, {"Location": other.url}))
    assert cw_action.cw_call({"server": first.url, "secret": "s"}, "GET", "")[0] == 302
    assert other.calls == []
    assert cw_action.gh({"gh_token": "t"}, "GET", first.url)[0] == {}  # GitHub's rename redirects still work


def test_5xx_is_retried_until_accepted(tmp_path, monkeypatch):
    posts = seq((502, {}, {}), (503, {}, {}), (202, ACCEPTED, {}))
    e = Env(tmp_path, monkeypatch, lambda m, p, b: posts() if m == "POST" else status("done"))
    assert e.run() == 0
    assert e.cw.methods("/api/ci/build").count("POST") == 3 and len(e.written()) == 1


PLAIN = f"📖 [Code walkthrough](http://cw/w/1) {cw_action.MARKER}"
UPDATING = PLAIN.replace(") <", ") (updating) <")
FAILED = PLAIN.replace(") <", ") (latest build failed) <")


def describe(tmp_path, monkeypatch, body, st="done", **kw):
    e = make(tmp_path, monkeypatch, lambda: status(st), **kw)
    e.body = body
    return e


def bodies(e):
    assert all(m == "PATCH" and p.endswith("/pulls/7") for m, p, _ in e.written())
    return [b["body"] for *_, b in e.written()]


@pytest.mark.parametrize("st, final", [("done", PLAIN), ("failed", FAILED), ("interrupted", FAILED)])
def test_description_shows_updating_then_the_result(tmp_path, monkeypatch, st, final):
    e = describe(tmp_path, monkeypatch, "Text", st)
    assert e.run(link_in="description") == 0
    assert bodies(e) == [UPDATING + "\n\nText", final + "\n\nText"]


def test_description_without_wait_is_the_plain_link_and_rerun_writes_nothing(tmp_path, monkeypatch):
    e = describe(tmp_path, monkeypatch, None)
    e.run(link_in="description", wait=False)
    e.run(link_in="description", wait=False)
    assert bodies(e) == [PLAIN]


@pytest.mark.parametrize("before, after", [
    ("", PLAIN),
    ("a\r\nb\r\n", PLAIN + "\r\n\r\na\r\nb\r\n"),
    (f"see {cw_action.MARKER}\n{PLAIN} mine\n", f"{PLAIN}\n\nsee {cw_action.MARKER}\n{PLAIN} mine\n"),
    (UPDATING + "\r\n\r\nText  \n", PLAIN + "\r\n\r\nText  \n"),
    (f"Intro\r\n{FAILED}\r\nMore", PLAIN + "\r\n\r\nIntro\r\nMore"),
    (f"Intro\n{FAILED}", PLAIN + "\n\nIntro\n"),
])
def test_description_line_placement(before, after):
    assert cw_action.with_line(before, PLAIN) == after


def test_description_of_a_moved_head_is_left_alone(tmp_path, monkeypatch):
    e = describe(tmp_path, monkeypatch, "newer", pr_head=OLD)
    assert e.run(link_in="description", wait=False) == 0
    assert e.written() == []


def test_superseded_leaves_the_newer_line(tmp_path, monkeypatch):
    e = describe(tmp_path, monkeypatch, "Text")

    def moved(*_):
        e.body = "newer"
        return "superseded"

    monkeypatch.setattr(cw_action, "wait_for", moved)
    e.run(link_in="description")
    assert e.body == "newer" and len(e.written()) == 1


def test_link_in_config():
    env = {"CW_SERVER": "https://cw", "CW_SECRET": "s", "CW_REPO": "o/r", "CW_PR": "7", "CW_HEAD_SHA": SHA}
    assert cw_action.config(env)["link_in"] == "comment"
    assert cw_action.config(env)["wait_minutes"] == 30
    assert cw_action.config({**env, "CW_WAIT_MINUTES": "12.5"})["wait_minutes"] == 12.5
    with pytest.raises(SystemExit, match="wait-minutes"):
        cw_action.config({**env, "CW_WAIT_MINUTES": "inf"})
    with pytest.raises(SystemExit, match="::error::link-in"):
        cw_action.config({**env, "CW_LINK_IN": "body"})


@pytest.mark.parametrize("code", [429, 503, 401])
def test_no_build_marks_only_an_existing_line_failed(tmp_path, monkeypatch, code):
    e = make(tmp_path, monkeypatch, lambda: status("done"), post=(code, {}, {}))
    e.body = "author text"
    e.run(link_in="description")
    assert e.written() == []

    e.body = f"📖 [Code walkthrough](http://cw/w/0) (updating) {cw_action.MARKER}\n\nauthor text"
    e.run(link_in="description")
    assert e.body == f"📖 [Code walkthrough](http://cw/w/0) (latest build failed) {cw_action.MARKER}\n\nauthor text"
