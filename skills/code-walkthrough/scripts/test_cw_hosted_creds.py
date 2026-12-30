"""Hosted-mode bot credentials: the per-owner PAT reaches GitHub reads only, never writes, os.environ or workers.
Sentinel PAT files in a temp home, fake gh, no network."""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_index  # noqa: E402
import cw_llm  # noqa: E402
import cw_mcp  # noqa: E402
import cw_repo  # noqa: E402
import cw_run  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402

SENTINEL = "ghp_SENTINEL_pat_0123456789"
HARDENED = ("GH_CONFIG_DIR", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0", "GIT_TERMINAL_PROMPT")


@pytest.fixture
def hosted_home(monkeypatch):
    for k in ("GH_TOKEN", "GITHUB_TOKEN", *HARDENED):
        monkeypatch.delenv(k, raising=False)
    with cw_testlib.temp_home() as home:
        cw_testlib.hosted_config(home)
        for owner in ("acme", "other"):  # "other" has a PAT so only the origin check can refuse it
            (home / "pats" / owner).write_text(SENTINEL + "\n")
            (home / "pats" / owner).chmod(0o600)
        yield home
        for k in HARDENED:
            os.environ.pop(k, None)  # harden_env writes os.environ directly, past monkeypatch


@pytest.mark.parametrize("patch,ok", [
    ({}, True),
    ({"public_url": "https://cw.test/"}, True),
    ({"public_url": "https://CW.Test"}, True),
    ({"public_url": "https://cw.test:443"}, True),
    ({"public_url": "https://user:pw@cw.test"}, False),
    ({"public_url": "http://cw.test"}, False),
    ({"public_url": "https://cw.test/app"}, False),
    ({"pat_dir": "pats"}, False),
    ({"github_client_secret_file": "secret"}, False),
    ({"github_client_id": ""}, False),
    ({"instructions": {"*": "a", "acme/widgets": "b"}}, True),
    ({"instructions": "a"}, False),
    ({"instructions": {"acme": "a"}}, False),
    ({"instructions": {"*": " "}}, False),
    ({"instructions": {"Acme/w": "a", "acme/w": "b"}}, False),
])
def test_hosted_validation(tmp_path, patch, ok):
    block = {**cw_testlib.hosted_config(tmp_path), **patch}
    if not ok:
        with pytest.raises(cw_store.CWError) as e:
            cw_store._validate_hosted(block, 1)
        assert e.value.remedy
        return
    block = cw_store._validate_hosted(block, 1)
    assert block["public_url"] == "https://cw.test"
    assert block["pat_dir"] == str(tmp_path / "pats")


@pytest.mark.parametrize("repo,expected", [("Acme/Widgets", "GLOBAL\n\nREPO"), ("other/x", "GLOBAL")])
def test_admin_instructions_reach_the_system_prompt(hosted_home, tmp_path, repo, expected):
    cw_testlib.hosted_config(hosted_home, instructions={"*": "GLOBAL", "acme/widgets": "REPO"})
    cw_store.write_json(tmp_path / "meta.json", {"gh_repo": repo})
    config = {"profiles": {"p": {"kind": "claude-code", "model": "m"}}, "roles": {"thread": "p"}}
    profile = cw_run._role_profile(tmp_path, config, "thread")
    argv = cw_llm.thread_argv(profile, "BASE", mcp_config={}, add_dir=tmp_path, session_id="s")
    assert f"--system-prompt=BASE\n\nInstructions from the server admin:\n{expected}" in argv


def _credential_fill(env, host):
    return subprocess.run(["git", "credential", "fill"], input=f"protocol=https\nhost={host}\n\n", env=env,
                          capture_output=True, text=True, timeout=30)


def _git_env(hosted_home):
    helper = hosted_home / "gitconfig"
    helper.write_text('[credential]\n\thelper = "!f() { echo username=fake; echo password=fakepw; }; f"\n')
    return {**cw_store.read_env("Acme/Widget"), "GIT_CONFIG_GLOBAL": str(helper), "GIT_CONFIG_NOSYSTEM": "1"}


def test_git_credential_fill_uses_askpass_not_host_helper(hosted_home):
    out = _credential_fill(_git_env(hosted_home), "github.com")
    assert out.returncode == 0, out.stderr
    assert "username=x-access-token" in out.stdout and f"password={SENTINEL}" in out.stdout
    assert "fake" not in out.stdout


@pytest.mark.parametrize("host", ["evil.example.com", "github.com.evil.test"])
def test_git_credential_fill_gives_no_token_to_other_hosts(hosted_home, host):
    out = _credential_fill(_git_env(hosted_home), host)
    assert SENTINEL not in out.stdout + out.stderr
    assert not re.search(r"password=\S", out.stdout)


def test_read_env_refuses_loose_pat_mode(hosted_home):
    (hosted_home / "pats" / "acme").chmod(0o644)
    with pytest.raises(cw_store.CWError, match="0600") as e:
        cw_store.read_env("acme/widget")
    assert "chmod 600" in e.value.remedy


@pytest.mark.parametrize("repo", ["nobody/widget", "../etc/x", None])
def test_read_env_refuses_unknown_owner(hosted_home, repo):
    with pytest.raises(cw_store.CWError):
        cw_store.read_env(repo)


def test_notes_writes_carry_only_the_users_token_never_the_pat(hosted_home, tmp_path):
    repo = tmp_path / "work"
    repo.mkdir()
    meta = {"repo": str(repo), "gh_repo": "acme/widget", "pr": 7}
    state = repo / "state.json"
    note = {"id": "n-1", "origin": "local", "target": "pr", "state": "draft", "path": "foo.py", "line": 2,
            "side": "RIGHT", "hunk_id": None, "anchor_text": None, "anchor_line": 2, "stale": False,
            "body": "b", "order": 1, "author": "", "created_at": "2000-01-01T00:00:00Z", "gh_id": None,
            "gh_url": None, "reply_to": None}
    state.write_text(json.dumps({"meta": {"repo": "acme/widget", "pr": 7, "head_sha": "abc"}, "pr_node_id": "PR1", "notes": [note, {**note, "id": "n-2", "order": 2}]}))
    (repo / "raw.diff").write_text("diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1,3 +1,3 @@\n a\n-b\n+X\n c\n")
    body = repo / "body.txt"
    body.write_text("verdict")
    writes = [["deliver", "--state", str(state), "--id", "n-1"], ["publish", "--state", str(state), "--id", "n-2"],
              ["resolve", "--state", str(state), "--thread-id", "T1"],
              ["submit", "--state", str(state), "--event", "COMMENT", "--body-file", str(body), "--open"],
              ["review-info", "--state", str(state)]]
    with cw_testlib.fake_gh(tmp_path, threads=[]) as gh:
        for args in writes:
            before = len(gh.log())
            with pytest.raises(cw_store.CWError):
                cw_run._notes(meta, args)
            assert len(gh.log()) == before, f"{args[0]} reached gh without a user token"
            cw_run._notes(meta, args, token="gho_user")
            assert len(gh.log()) > before, f"{args[0]} never reached gh, the check proves nothing"
        assert {e["gh_token_value"] for e in gh.log()} == {"gho_user"}
        assert not any(SENTINEL in json.dumps(e) for e in gh.log())

        assert cw_run._gh(meta, ["api", "repos/acme/widget/pulls/7/comments"]).returncode == 0
        assert gh.log()[-1]["gh_token_value"] == SENTINEL
        assert SENTINEL not in os.environ.values()
        assert "CW_PAT_FILE" not in os.environ


def test_read_env_is_referenced_only_by_read_paths():
    # Structural lint: the bot PAT must never reach a write path, so no function outside this list may name read_env.
    allowed = {("cw_run.py", "_gh"), ("cw_repo.py", "resolve"), ("cw_repo.py", "fetch_env")}
    found = set()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name.startswith("test_") or path.name == "cw_store.py":
            continue
        tree = ast.parse(path.read_text())
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr == "read_env" or \
                        isinstance(node, ast.Name) and node.id == "read_env":
                    found.add((path.name, fn.name))
    assert found <= allowed, found - allowed


def test_harden_env_sets_empty_gh_config_and_workers_inherit_it(hosted_home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cw_store.harden_env()
    env = cw_llm.claude_env()
    assert "GH_TOKEN" not in env and "GITHUB_TOKEN" not in env
    empty = Path(env["GH_CONFIG_DIR"])
    assert empty == hosted_home / "gh-empty" and empty.is_dir() and not list(empty.iterdir())
    assert env["GIT_CONFIG_COUNT"] == "1" and env["GIT_CONFIG_KEY_0"] == "credential.helper"
    assert env["GIT_CONFIG_VALUE_0"] == "" and env["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.parametrize("var", ["GH_TOKEN", "GITHUB_TOKEN"])
def test_harden_env_refuses_ambient_token(hosted_home, monkeypatch, var):
    monkeypatch.setenv(var, "x")
    with pytest.raises(cw_store.CWError):
        cw_store.harden_env()


def test_localhost_survives_a_broken_config(tmp_path):
    meta = {"repo": str(tmp_path), "gh_repo": "acme/widget", "pr": 7}
    with cw_testlib.temp_home() as home, cw_testlib.fake_gh(tmp_path) as gh:
        (home / "config.json").write_text("{bad")
        assert cw_store.hosted() is None
        assert cw_run.gh_env(meta)[0] == str(tmp_path)
        assert "GH_CONFIG_DIR" not in cw_run.gh_env(meta)[1]
        cw_run.own_pr(meta)
        assert gh.log(), "localhost own_pr must still reach gh, not short-circuit as hosted"
        assert "GH_TOKEN" not in cw_store.read_env("acme/widget")


def test_no_agent_token_or_own_pr_in_hosted(hosted_home, tmp_path):
    meta = {"repo": str(tmp_path), "gh_repo": "acme/widget", "pr": 7}
    with cw_testlib.fake_gh(tmp_path) as gh:
        assert cw_run.agent_gh_token(meta) is None
        assert cw_run.own_pr(meta) is None
        assert gh.log() == []


@pytest.mark.parametrize("setup,ok", [
    ([["remote", "add", "origin", "https://github.com/acme/widget.git"]], True),
    ([["remote", "add", "origin", "https://evil.example.com/acme/widget"]], False),
    ([["remote", "add", "origin", "https://github.com/other/widget"]], False),
    ([["remote", "add", "origin", "https://evil.example.com/acme/widget"],
      ["remote", "set-url", "--add", "origin", "https://github.com/acme/widget"]], False),
    ([["remote", "add", "origin", "git@github.com:acme/widget.git"]], False),
    ([["remote", "add", "origin", "https://github.com/acme/widget"],
      ["config", "credential.https://github.com.helper", "!gh auth git-credential"]], False),
    ([["remote", "add", "origin", "https://github.com/acme/widget"],
      ["config", "remote.origin.partialclonefilter", "blob:none"]], False),
])
def test_fetch_env_checks_remote_and_clone_config(hosted_home, tmp_path, setup, ok):
    clone = tmp_path / "clone"
    subprocess.run(["git", "init", "-q", str(clone)], check=True)
    for args in setup:
        subprocess.run(["git", "-C", str(clone), *args], check=True)
    if ok:
        assert cw_repo.fetch_env(clone, expected="Acme/Widget")["GH_TOKEN"] == SENTINEL
    else:
        with pytest.raises(cw_store.CWError):
            cw_repo.fetch_env(clone, expected="Acme/Widget")


@pytest.mark.parametrize("call,raises", [
    (cw_repo.fetch_env, True),
    (lambda path: cw_index._git_fetch(str(path), ["x"], lambda *a, **k: None), False)])
def test_git_config_timeout_is_a_cwerror_and_a_failed_fetch(hosted_home, monkeypatch, tmp_path, call, raises):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired("git", 30)
    monkeypatch.setattr(cw_repo.subprocess, "run", boom)
    if raises:
        with pytest.raises(cw_store.CWError):
            call(tmp_path)
    else:
        assert call(tmp_path) is False


def test_read_env_rewrites_a_deleted_or_non_executable_askpass(hosted_home):
    askpass = Path(cw_store.read_env("acme/widget")["GIT_ASKPASS"])
    askpass.chmod(0o600)
    assert os.access(cw_store.read_env("acme/widget")["GIT_ASKPASS"], os.X_OK)
    askpass.unlink()
    assert os.access(cw_store.read_env("acme/widget")["GIT_ASKPASS"], os.X_OK)


def test_hosted_claude_runs_only_on_the_servers_own_credential(hosted_home, monkeypatch, tmp_path):
    for k in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cw_llm.subprocess, "Popen", lambda *a, **k: pytest.fail("claude was spawned"))
    profile = {"model": "sonnet", "config_dir": str(tmp_path / "personal")}
    for spawn in (lambda: cw_llm.claude_call(profile, "s", "p", cwd=tmp_path, tools=""),
                  lambda: cw_llm.claude_stream(["claude"], "p", cwd=tmp_path, timeout=1, on_line=print)):
        with pytest.raises(cw_llm.LLMError) as e:
            spawn()
        assert e.value.kind == "auth" and e.value.remedy

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
    for k in ("ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_PROFILE"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.test")
    env = cw_llm.claude_env(profile)
    assert env["CLAUDE_CONFIG_DIR"] == str(hosted_home / "claude-hosted")
    assert env["ANTHROPIC_BASE_URL"] == "https://gateway.test"
    assert not [k for k in env if k.startswith("CLAUDE_CODE_USE_") or k in cw_llm._HOSTED_AUTH_DROP]


def test_service_install_aborts_on_a_broken_hosted_config(hosted_home, monkeypatch, capsys):
    cw_testlib.hosted_config(hosted_home, port=None)
    cw_store.hosted.cache_clear()
    monkeypatch.setattr(cw_mcp.sys, "platform", "linux")
    monkeypatch.setattr(cw_mcp.shutil, "which", lambda _: "/bin/true")
    monkeypatch.setattr(cw_mcp, "cmd_stop", lambda: pytest.fail("install went on past a broken config"))
    assert cw_mcp.cmd_service("install") == 1
    assert "error:" in capsys.readouterr().err
