#!/usr/bin/env python3
"""Self-check for cw_llm.py. Assert-based; run with pytest. Uses the loopback StubLLM from
cw_testlib, never a real network. conftest.py zeroes BACKOFF_S so the retry tests stay fast."""

import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cw_llm  # noqa: E402
import cw_run  # noqa: E402
import cw_testlib  # noqa: E402

PING_TOOLS = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]


def _expect_llm_error(fn):
    try:
        fn()
    except cw_llm.LLMError as e:
        return e
    raise AssertionError("expected cw_llm.LLMError")


def test_server_error_retries_three_times_then_fails():
    with cw_testlib.StubLLM({"m": [cw_testlib.http_error(500)] * 3}) as stub:
        profile = stub.profile("m")
        error = _expect_llm_error(lambda: cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS))
        assert error.kind == "server"
        assert stub.count("m") == 3


def test_http_error_kinds(monkeypatch):
    script = {
        "ctx": [cw_testlib.http_error(400, body="context_length_exceeded: too long")],
        "auth": [cw_testlib.http_error(401)],
        "nf": [cw_testlib.http_error(404)],
    }
    monkeypatch.setenv("MY_KEY", "secret")
    rows = [
        ("ctx", {}, "context", "ctx", 1),
        ("auth", {"api_key_env": "MY_KEY"}, "auth", "MY_KEY", None),
        ("nf", {"name": "prof-nf"}, "notfound", "prof-nf", None),
    ]
    with cw_testlib.StubLLM(script) as stub:
        for model, extra, kind, remedy_part, count in rows:
            profile = stub.profile(model, **extra)
            error = _expect_llm_error(lambda: cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS))
            assert error.kind == kind, model
            assert remedy_part in error.remedy, (model, error.remedy)
            if count is not None:
                assert stub.count(model) == count


def test_closed_port_gives_connect():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    profile = {"base_url": f"http://127.0.0.1:{port}/v1", "model": "m"}
    error = _expect_llm_error(lambda: cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS))
    assert error.kind == "connect"


def test_header_env_expansion_and_refusal_when_unset():
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("ping", {})]}) as stub:
        profile = stub.profile("m", headers={"X-Custom": "${CW_TEST_HEADER}"})
        os.environ["CW_TEST_HEADER"] = "abc"
        try:
            cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS)
        finally:
            del os.environ["CW_TEST_HEADER"]
        assert stub.requests[-1]["_headers"].get("X-Custom") == "abc"

        error = _expect_llm_error(lambda: cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS))
        assert error.kind == "config"


def test_token_cap_raises_on_second_round():
    usage = {"prompt_tokens": 150000, "completion_tokens": 0}
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("ping", {}, usage=usage)]}) as stub:
        profile = stub.profile("m")
        messages = [{"role": "user", "content": "go"}]
        error = _expect_llm_error(
            lambda: cw_llm.run_tools(profile, messages, PING_TOOLS, {"ping": lambda a: "pong"}, max_tokens=200000)
        )
        assert error.kind == "tokens"


def test_rounds_cap_raises():
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("ping", {})]}) as stub:
        profile = stub.profile("m")
        messages = [{"role": "user", "content": "go"}]
        error = _expect_llm_error(
            lambda: cw_llm.run_tools(profile, messages, PING_TOOLS, {"ping": lambda a: "pong"}, max_rounds=2)
        )
        assert error.kind == "rounds"


def test_retry_after_sleep_holds_no_semaphore_slot(monkeypatch):
    monkeypatch.setattr(cw_llm, "RETRY_AFTER_MAX_S", 0.5)
    cw_llm.configure(1)
    try:
        script = {
            "a": [cw_testlib.http_error(429, headers={"retry-after": "2"}), cw_testlib.tool_call("ping", {})],
            "b": [cw_testlib.delayed(0.2, cw_testlib.tool_call("ping", {}))],
        }
        with cw_testlib.StubLLM(script) as stub:
            results = {}
            timings = {"a": [], "b": []}

            def run(name):
                start = time.time()
                cw_llm.chat(stub.profile(name, _timings=timings[name]), [{"role": "user", "content": "hi"}], PING_TOOLS)
                results[name] = time.time() - start

            ta = threading.Thread(target=run, args=("a",))
            ta.start()
            time.sleep(0.1)
            tb = threading.Thread(target=run, args=("b",))
            tb.start()
            ta.join(timeout=10)
            tb.join(timeout=10)

            assert timings["a"][0]["backoff_ms"] == 500
            assert results["a"] >= 0.5, results
            assert results["b"] < results["a"], results
    finally:
        cw_llm.configure(4)


def test_peak_in_flight_matches_configured_concurrency():
    cw_llm.configure(2)
    try:
        with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("ping", {})]}, delay=0.1) as stub:
            threads = [
                threading.Thread(target=cw_llm.chat, args=(stub.profile("m"), [{"role": "user", "content": "hi"}], PING_TOOLS))
                for _ in range(6)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            assert stub.peak_in_flight == 2
    finally:
        cw_llm.configure(4)


def test_missing_usage_gives_estimated():
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("ping", {}, usage=False)]}) as stub:
        profile = stub.profile("m")
        _message, usage = cw_llm.chat(profile, [{"role": "user", "content": "hi"}], PING_TOOLS)
        assert usage["estimated"] is True
        assert usage["prompt_tokens"] > 0


def test_run_tools_unknown_tool_then_bad_json_then_done():
    def script(_body, n):
        if n == 0:
            return cw_testlib.tool_call("mystery", {})
        if n == 1:
            message = {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c2", "type": "function",
                                 "function": {"name": "known", "arguments": "{bad"}}],
            }
            return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return cw_testlib.tool_call("known", {"x": 1})

    with cw_testlib.StubLLM(script) as stub:
        profile = stub.profile("m")
        messages = [{"role": "user", "content": "go"}]
        tools = [{"type": "function", "function": {"name": "known", "parameters": {}}}]
        result = cw_llm.run_tools(
            profile, messages, tools, {"known": lambda args: cw_llm.Done({"ok": True, "args": args})}
        )
        assert result == {"ok": True, "args": {"x": 1}}

        tool_messages = [m for m in messages if m.get("role") == "tool"]
        assert any(m["content"] == "unknown tool mystery" for m in tool_messages)
        assert any(isinstance(m["content"], str) and m["content"].startswith("invalid JSON arguments")
                   for m in tool_messages)


def test_run_tools_nudges_until_a_tool_call_arrives():
    def script(_body, n):
        if n == 0:
            return cw_testlib.text("thinking out loud")
        return cw_testlib.tool_call("known", {})

    with cw_testlib.StubLLM(script) as stub:
        profile = stub.profile("m")
        messages = [{"role": "user", "content": "go"}]
        tools = [{"type": "function", "function": {"name": "known", "parameters": {}}}]
        result = cw_llm.run_tools(
            profile, messages, tools, {"known": lambda a: cw_llm.Done("done")},
            nudge="Reply only by calling one of the tools.",
        )
        assert result == "done"
        assert any(m.get("role") == "user" and m.get("content") == "Reply only by calling one of the tools."
                   for m in messages)


def test_run_tools_nudge_none_returns_text():
    with cw_testlib.StubLLM({"m": [cw_testlib.text("final answer")]}) as stub:
        profile = stub.profile("m")
        messages = [{"role": "user", "content": "go"}]
        result = cw_llm.run_tools(profile, messages, [], {}, nudge=None)
        assert result == "final answer"


def test_check_raises_no_tools_on_text_reply():
    with cw_testlib.StubLLM({"m": [cw_testlib.text("no tools for you")]}) as stub:
        profile = stub.profile("m")
        error = _expect_llm_error(lambda: cw_llm.check(profile))
        assert error.kind == "no_tools"


# --- claude-code backend (section 2A) ---------------------------------------


def test_claude_env_drops_session_vars_keeps_anthropic_and_home():
    os.environ["CLAUDE_CODE_SESSION_ID"] = "abc"
    os.environ["ANTHROPIC_API_KEY"] = "key"
    try:
        env = cw_llm.claude_env()
    finally:
        del os.environ["CLAUDE_CODE_SESSION_ID"]
        del os.environ["ANTHROPIC_API_KEY"]
    assert "CLAUDE_CODE_SESSION_ID" not in env
    assert env.get("ANTHROPIC_API_KEY") == "key"
    assert "HOME" in env


def test_claude_call_large_prompt_survives_stdin():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(result="ok")]}
        script["sonnet"][0]["_cw_read_delay"] = 1.2
        with cw_testlib.fake_claude(tmp, script) as fc:
            big = "x" * 200_000
            cw_llm.claude_call({"model": "sonnet", "_cancelled": lambda: False}, "sys", big,
                               cwd=Path(tmp), tools="", timeout=5)
            assert fc.log()[-1]["stdin"] == big


def test_claude_call_passes_the_system_prompt_through_a_private_file_it_removes():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(result="ok")]}
        with cw_testlib.fake_claude(tmp, script) as fc:
            seen = Path(tmp) / "confine.json"
            shim = [sys.executable, "-c",
                    "import json,os,stat,sys; a=sys.argv[1:]; i=a.index('--'); "
                    f"json.dump([a[:i], stat.S_IMODE(os.stat(a[1]).st_mode)], open({str(seen)!r}, 'w')); "
                    "os.execvp(a[i+1], a[i+1:])", "--"]
            cw_llm.claude_call({"model": "sonnet"}, "secret diff", "go", cwd=Path(tmp), tools="", confine=shim)
            entry = fc.log()[-1]
            path = next(a for a in entry["argv"] if a.startswith("--system-prompt-file=")).split("=", 1)[1]
            assert entry["system_file_text"] == "secret diff" and not Path(path).exists()
            assert not any("secret diff" in a for a in entry["argv"])
            assert json.loads(seen.read_text()) == [["--ro-bind", path, path], 0o600]


def test_run_claude_tools_feedback_then_done_runs_two_processes():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [
            cw_testlib.claude_result(structured={"text": "draft"}),
            cw_testlib.claude_result(structured={"text": "final"}),
        ]}
        with cw_testlib.fake_claude(tmp, script) as fc:
            profile = {"kind": "claude-code", "model": "sonnet"}
            tools = [{"type": "function", "function": {
                "name": "submit",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
            }}]
            calls = {"n": 0}

            def handler(args):
                calls["n"] += 1
                if calls["n"] == 1:
                    return "needs more detail"
                return cw_llm.Done(args)

            messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
            result = cw_llm.run_tools(profile, messages, tools, {"submit": handler}, cwd=Path(tmp))
            assert result == {"text": "final"}
            assert fc.count("sonnet") == 2
            second_stdin = fc.log()[-1]["stdin"]
            assert "Your previous answer" in second_stdin
            assert "needs more detail" in second_stdin


STRINGIFIED = {
    "thread_id": "t1", "outcome": "fix", "why": "w", "confidence": "high",
    "commits": '["b30d79bf"]', "files": '[{"path": "a.py"}]',
    "closing_message": "null", "ticket": "null", "need_diffs_for": '["f6c8"]',
}
RESOLUTION_SCHEMA = cw_run._resolution_submit_tool()["function"]["parameters"]


def test_coerce_structured_decodes_stringified_resolution():
    got = cw_llm.coerce_structured(STRINGIFIED, RESOLUTION_SCHEMA)
    assert got["commits"] == ["b30d79bf"]
    assert got["files"] == [{"path": "a.py"}]
    assert got["closing_message"] is None and got["ticket"] is None
    assert got["need_diffs_for"] == ["f6c8"]
    assert got["why"] == "w" and got["thread_id"] == "t1"


def test_coerce_structured_string_field_keeps_literal_null():
    schema = {"properties": {"s": {"type": "string"}, "t": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}
    assert cw_llm.coerce_structured({"s": "null", "t": "[1]"}, schema) == {"s": "null", "t": "[1]"}
    assert cw_llm.coerce_structured({"t": "null"}, schema) == {"t": None}


def test_coerce_structured_leaves_unparseable_and_wrong_typed_strings():
    schema = {"properties": {"a": {"type": "array"}, "n": {"type": "integer"}, "o": {"type": "object"}}}
    payload = {"a": "not json", "n": "[1]", "o": "[1]", "extra": "[1]"}
    assert cw_llm.coerce_structured(payload, schema) == payload


def test_coerce_structured_correct_payload_unchanged():
    payload = {"thread_id": "t1", "commits": ["x"], "files": [], "ticket": None}
    assert cw_llm.coerce_structured(payload, RESOLUTION_SCHEMA) == payload


def test_run_claude_tools_coerces_stringified_args_before_handler():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(structured=STRINGIFIED)]}
        with cw_testlib.fake_claude(tmp, script):
            seen = {}

            def handler(args):
                seen.update(args)
                return cw_llm.Done(args)

            messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
            cw_llm.run_tools(
                {"kind": "claude-code", "model": "sonnet"}, messages,
                [cw_run._resolution_submit_tool()], {"submit_resolution": handler}, cwd=Path(tmp))
    assert seen["commits"] == ["b30d79bf"] and seen["files"] == [{"path": "a.py"}]
    assert seen["ticket"] is None and seen["closing_message"] is None
    assert json.loads(messages[-1]["content"])["commits"] == ["b30d79bf"]


def test_claude_call_usage_mapping_and_cost_none():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        usage = {"input_tokens": 10, "output_tokens": 5,
                  "cache_creation_input_tokens": 2, "cache_read_input_tokens": 3}
        script = {"sonnet": [cw_testlib.claude_result(result="ok", usage=usage, num_turns=4, duration_api_ms=23)]}
        with cw_testlib.fake_claude(tmp, script) as fc:
            profile = {"model": "sonnet", "effort": "medium", "_timings": []}
            _out, got = cw_llm.claude_call(profile, "sys", "go", cwd=Path(tmp), tools="")
            assert "--effort=medium" in fc.log()[-1]["argv"]
            row, = profile["_timings"]
            assert row["num_turns"] == 4 and row["duration_api_ms"] == 23
            assert got == {"prompt_tokens": 15, "completion_tokens": 5, "cache_read": 3, "cache_write": 2,
                           "cost_usd": 0.01, "estimated": False}
            assert cw_llm.cost_usd(profile, got) == 0.01  # no price configured: what claude reported
            assert cw_llm.cost_usd({**profile, "price_per_mtok": {"input": 1, "output": 2}}, got) == 25 / 1e6


def test_claude_call_error_kinds():
    cw_testlib.require_posix()
    not_found = cw_testlib.claude_result(is_error=True, result="bad model")
    not_found["stderr"] = "[claude-code:unrecognized_model] {}"
    script = {
        "auth": [cw_testlib.claude_result(is_error=True, result="no", api_error_status=401)],
        "rate": [cw_testlib.claude_result(is_error=True, result="rate limit hit", api_error_status=429)],
        "ctx": [cw_testlib.claude_result(is_error=True, result="Prompt is too long")],
        "nf": [not_found],
        "flag": [cw_testlib.claude_result(is_error=True, result="API Error: Sonnet 5.5's safeguards flagged this message")],
        "raw": [cw_testlib.claude_raw("not json", exit=1, stderr="boom")],
        "long": [cw_testlib.claude_result(is_error=True, result="z" * 500)],
    }
    with cw_testlib.temp_home() as tmp:
        with cw_testlib.fake_claude(tmp, script):
            def failure(model, **extra):
                return _expect_llm_error(lambda: cw_llm.claude_call(
                    {"model": model, **extra}, "sys", "go", cwd=Path(tmp), tools=""))

            assert failure("auth").kind == "auth"
            error = failure("rate")
            assert error.kind == "rate" and error.remedy is not None
            error = failure("ctx")
            assert error.kind == "context" and "ctx" in error.remedy
            error = failure("nf", name="prof-nf")
            assert error.kind == "notfound" and "prof-nf" in error.remedy
            error = failure("flag")
            assert error.kind == "flagged" and "safeguards" in error.remedy
            assert failure("raw").kind == "protocol"
            error = failure("long")
            assert error.kind == "error" and len(str(error)) == 300


def test_claude_call_missing_binary_is_config():
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = "/nonexistent"
    try:
        error = _expect_llm_error(
            lambda: cw_llm.claude_call({"model": "sonnet"}, "sys", "go", cwd=Path("."), tools=""))
    finally:
        os.environ["PATH"] = old_path
    assert error.kind == "config"


def test_claude_call_missing_cwd_is_config():
    error = _expect_llm_error(
        lambda: cw_llm.claude_call({"model": "sonnet"}, "sys", "go", cwd="/no/such/dir", tools=""))
    assert error.kind == "config"


def test_claude_call_timeout_kills_the_process_group():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_delayed(
            2, cw_testlib.claude_result(result="late"), spawn_child=True)]}
        with cw_testlib.fake_claude(tmp, script) as fc:
            start = time.time()
            error = _expect_llm_error(
                lambda: cw_llm.claude_call({"model": "sonnet"}, "sys", "go", cwd=Path(tmp),
                                            tools="", timeout=0.5))
            assert error.kind == "timeout"
            assert time.time() - start < 5
            pid = fc.child_pid()
            assert pid, "the fake never spawned its child"
            _assert_dies(pid)


@pytest.mark.parametrize("exit_parent", [False, True])
def test_superseded_claude_call_stops_the_process_group(exit_parent):
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_delayed(
            10, cw_testlib.claude_result(result="late"), spawn_child=True)]}
        script["sonnet"][0]["_cw_exit_parent"] = exit_parent
        with cw_testlib.fake_claude(tmp, script) as fc:
            profile = {"model": "sonnet", "_cancelled": lambda: bool(fc.child_pid())}
            error = _expect_llm_error(lambda: cw_llm.claude_call(
                profile, "sys", "go", cwd=Path(tmp), tools="", timeout=5))
            assert error.kind == "cancelled"
            _assert_dies(fc.child_pid())


def test_claude_call_concurrency_configure_one_serializes_calls():
    cw_testlib.require_posix()
    cw_llm.configure(1)
    try:
        with cw_testlib.temp_home() as tmp:
            script = {
                "a": [cw_testlib.claude_delayed(0.15, cw_testlib.claude_result(result="a"))],
                "b": [cw_testlib.claude_delayed(0.15, cw_testlib.claude_result(result="b"))],
            }
            with cw_testlib.fake_claude(tmp, script) as fc:
                def run(model):
                    cw_llm.claude_call({"model": model}, "sys", "go", cwd=Path(tmp), tools="")

                ta = threading.Thread(target=run, args=("a",))
                tb = threading.Thread(target=run, args=("b",))
                ta.start()
                time.sleep(0.05)
                tb.start()
                ta.join(timeout=10)
                tb.join(timeout=10)

                entries = {entry["model"]: entry for entry in fc.log()}
                # b's actual process can only start once a's claude_call releases the semaphore
                # slot, which happens right after a's process ends.
                assert entries["b"]["start"] >= entries["a"]["end"] - 0.05, entries
    finally:
        cw_llm.configure(4)


def test_check_claude_code_ok():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(structured={"ok": True})]}
        with cw_testlib.fake_claude(tmp, script):
            cw_llm.check({"kind": "claude-code", "model": "sonnet"})


def test_check_claude_code_not_logged_in():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        with cw_testlib.fake_claude(tmp, {}, auth={"loggedIn": False, "authMethod": None,
                                                     "apiProvider": None}):
            error = _expect_llm_error(
                lambda: cw_llm.check({"kind": "claude-code", "model": "sonnet"}))
            assert error.kind == "auth"


def test_check_claude_code_null_structured_output():
    cw_testlib.require_posix()
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(structured=None)]}
        with cw_testlib.fake_claude(tmp, script):
            error = _expect_llm_error(
                lambda: cw_llm.check({"kind": "claude-code", "model": "sonnet"}))
            assert error.kind == "no_tools"


# --- thread turns -----------------------------------------------------------


def test_thread_argv_first_turn_and_follow_up():
    mcp = {"mcpServers": {"cw": {"args": ["cw_mcp.py", "outcomes", "--dir", "/d", "--qid", "q1"]}}}
    argv = cw_llm.thread_argv({"model": "sonnet"}, "sys", mcp_config=mcp, add_dir="/d/ctx",
                              session_id="uuid-1")
    assert argv[argv.index("--session-id") + 1] == "uuid-1"
    assert "--resume" not in argv
    for flag in ("--restricted", "--strict-mcp-config", "--verbose", "--include-partial-messages",
                 "--allowedTools=" + cw_llm.THREAD_ALLOWED, "--add-dir=/d/ctx", "--model=sonnet"):
        assert flag in argv
    assert "stream-json" in argv
    assert "--safe-mode" not in argv and "--no-session-persistence" not in argv
    config = next(a for a in argv if a.startswith("--mcp-config="))
    assert json.loads(config.split("=", 1)[1]) == mcp
    follow = cw_llm.thread_argv({"model": "sonnet"}, "sys", mcp_config=mcp, add_dir="/d/ctx", resume="sid-9")
    assert follow[follow.index("--resume") + 1] == "sid-9"
    assert "--session-id" not in follow


def test_claude_call_argv_is_pinned():
    cw_testlib.require_posix()
    base = ["-p", "--safe-mode", "--restricted", "--tools=Read", "--strict-mcp-config",
            "--no-session-persistence", "--permission-prompts", "none", "--model=sonnet",
            "--output-format", "json"]
    schema = {"type": "object"}
    with cw_testlib.temp_home() as tmp:
        script = {"sonnet": [cw_testlib.claude_result(result="a")] * 2}
        with cw_testlib.fake_claude(tmp, script) as fc:
            cw_llm.claude_call({"model": "sonnet"}, "sys", "p", cwd=Path(tmp), tools="Read")
            cw_llm.claude_call({"model": "sonnet"}, "sys", "p", cwd=Path(tmp), tools="Read", schema=schema)
            log = fc.log()
            assert log[-2]["cwd"] == str(tmp) and log[-2]["stdin"] == "p"
            assert log[-2]["argv"][:-1] == base and log[-2]["system_file_text"] == "sys"
            assert log[-2]["argv"][-1].startswith("--system-prompt-file=")
            assert log[-1]["argv"][-1] == f"--json-schema={json.dumps(schema)}"
            assert log[-1]["argv"][:-2] == base


def _assert_dies(pid):
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("child survived the group kill")


def _script(tmp_path, body):
    path = tmp_path / "fake"
    path.write_text("#!" + sys.executable + "\nimport sys, time, os, json, subprocess\n" + body)
    path.chmod(0o755)
    return [str(path)]


def test_claude_stream_incremental_ordered_skips_non_json_and_calls_on_spawn(tmp_path):
    cw_testlib.require_posix()
    argv = _script(tmp_path, """
sys.stdin.read()
for i in range(3):
    print(json.dumps({"i": i}), flush=True)
    print("not json", flush=True)
    print("5", flush=True)
    print('"str"', flush=True)
    time.sleep(0.15)
""")
    got, spawned = [], []
    rc, _err = cw_llm.claude_stream(
        argv, "hi", cwd=tmp_path, timeout=10,
        on_line=lambda o: got.append((o["i"], time.monotonic())), on_spawn=spawned.append,
    )
    assert rc == 0
    assert [i for i, _ in got] == [0, 1, 2]
    assert got[1][1] - got[0][1] > 0.07 and got[2][1] - got[1][1] > 0.07
    assert len(spawned) == 1 and spawned[0].pid > 0


def test_claude_stream_timeout_kills_whole_group(tmp_path):
    cw_testlib.require_posix()
    pidfile = tmp_path / "child.pid"
    argv = _script(tmp_path, f"""
child = subprocess.Popen(["sleep", "60"])
open({str(pidfile)!r}, "w").write(str(child.pid))
print(json.dumps({{"up": 1}}), flush=True)
time.sleep(60)
""")
    error = _expect_llm_error(lambda: cw_llm.claude_stream(
        argv, "", cwd=tmp_path, timeout=0.6, on_line=lambda o: None))
    assert error.kind == "timeout"
    _assert_dies(int(pidfile.read_text()))


def test_reply_is_not_an_allowed_tool_of_a_turn():
    argv = cw_llm.thread_argv({"model": "sonnet"}, "SYS", mcp_config={"mcpServers": {}}, add_dir="/d", session_id="u")
    assert not any("walkthrough_reply" in a for a in argv)
    full = cw_llm.full_argv({"model": "sonnet"}, "SYS", mcp_config={"mcpServers": {}}, allowed="mcp__cw__propose_resolve",
                            add_dir="/d", session_id="u")
    assert not any("walkthrough_reply" in a and not a.startswith("--disallowedTools=") for a in full)
    disallowed = next(a for a in full if a.startswith("--disallowedTools=")).split("=", 1)[1].split(",")
    assert "mcp__code-walkthrough" in disallowed and "mcp__plugin_code-walkthrough_code-walkthrough" in disallowed


def test_full_argv_is_pinned():
    mcp = {"mcpServers": {"cw": {"args": ["cw_mcp.py", "outcomes", "--mode", "full"]}}}
    allowed = "mcp__cw__propose_resolve,mcp__cw__propose_page_edit,mcp__cw__propose_github_draft"
    kwargs = dict(mcp_config=mcp, allowed=allowed, add_dir="/d/ctx")
    expected = [
        "claude", "-p", "--setting-sources", "user", f"--mcp-config={json.dumps(mcp)}",
        f"--allowedTools={allowed}",
        f"--disallowedTools={cw_llm.FULL_DISALLOWED}",
        "--permission-mode", "acceptEdits", "--permission-prompts", "none", "--model=sonnet",
        "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        "--append-system-prompt=SYS", "--add-dir=/d/ctx",
    ]
    first = cw_llm.full_argv({"model": "sonnet"}, "SYS", session_id="uuid-1", **kwargs)
    assert first == expected + ["--session-id", "uuid-1"]
    follow = cw_llm.full_argv({"model": "sonnet"}, "SYS", resume="sid-9", **kwargs)
    assert follow == expected + ["--resume", "sid-9"]
    for absent in ("--restricted", "--strict-mcp-config", "--safe-mode"):
        assert absent not in first
    assert not any(a.startswith("--tools") for a in first)


def test_full_disallows_web_tools():
    assert {"WebFetch", "WebSearch"} <= set(cw_llm.FULL_DISALLOWED.split(","))


def test_confine_prefix(monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    h = "/home/u"
    assert cw_llm.confine_prefix("/w/d/agent", "/r", h, "/w/d/turns", sockets=["/run/docker.sock"],
                                 exists=lambda p: True, secrets=["/w/d/token"]) == [
        "bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
        "--die-with-parent", "--unshare-pid", "--new-session", "--cap-drop", "ALL",
        "--tmpfs", "/tmp",
        "--ro-bind", "/dev/null", "/run/docker.sock",
        "--overlay-src", "/r", "--tmp-overlay", "/r",
        "--tmpfs", "/run/user", "--tmpfs", "/home/u/.ssh", "--tmpfs", "/home/u/.gnupg",
        "--ro-bind", "/w/d", "/w/d",
        "--ro-bind", "/dev/null", "/w/d/token",
        "--bind", "/w/d/agent", "/w/d/agent", "--bind", "/w/d/turns", "/w/d/turns",
        "--bind-try", "/home/u/.claude/projects/-w-d-agent", "/home/u/.claude/projects/-w-d-agent",
        "--bind-try", "/home/u/.claude/session-env", "/home/u/.claude/session-env",
        "--bind-try", "/home/u/.claude/sessions", "/home/u/.claude/sessions",
        "--bind-try", "/home/u/.claude/.credentials.json", "/home/u/.claude/.credentials.json",
        "--bind-try", "/home/u/.local/share/rtk", "/home/u/.local/share/rtk",
        "--chdir", "/w/d/agent", "--",
    ]


def test_project_dir_matches_claude_codes_encoding(monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    assert cw_llm.project_dir("/home/u", "/home/u/.t3/work_trees/a b") == Path(
        "/home/u/.claude/projects/-home-u--t3-work-trees-a-b")


def test_claude_state_follows_claude_config_dir(monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/home/u/.claude-private")
    assert cw_llm.project_dir("/home/u", "/w/a") == Path("/home/u/.claude-private/projects/-w-a")
    argv = cw_llm.confine_prefix("/w/d/agent", "/r", "/home/u", "/w/d/turns", sockets=[], exists=lambda p: False)
    assert "/home/u/.claude-private/sessions" in argv and "/home/u/.claude/sessions" not in argv


def _setups(tmp_path):
    for name, marker in ((".claude", "settings.json"), (".claude-private", ".credentials.json"), (".claude-empty", "x")):
        (tmp_path / name).mkdir()
        (tmp_path / name / marker).write_text("{}")
    return str(tmp_path / ".claude"), str(tmp_path / ".claude-private")


def test_claude_profiles_names_hides_and_valid_agent(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    work, private = _setups(tmp_path)
    profiles = cw_llm.claude_profiles(tmp_path, config={})
    assert [p["label"] for p in profiles] == [".claude", ".claude-private"]
    config = {"setups": {work: {"name": "Acme"}, private: {"hidden": True}}}
    profiles = cw_llm.claude_profiles(tmp_path, config=config)
    assert [(p["label"], p["named"]) for p in profiles] == [("Acme", True)]
    assert len(cw_llm.claude_profiles(tmp_path, config=config, include_hidden=True)) == 2
    ok = {"config_dir": work, "model": "haiku"}
    assert cw_llm.valid_agent(ok, profiles) == ok
    assert cw_llm.valid_agent({**ok, "config_dir": private}, profiles) is None  # hidden
    assert cw_llm.valid_agent({**ok, "config_dir": "/etc"}, profiles) is None
    assert cw_llm.valid_agent({**ok, "model": "gpt"}, profiles) is None


def test_setup_skills_and_missing_skill(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(cw_llm.Path, "home", lambda: tmp_path)
    work, private = _setups(tmp_path)
    plugin = tmp_path / "cache" / "core"
    (plugin / "skills" / "check-pr").mkdir(parents=True)
    (plugin / "skills" / "check-pr" / "SKILL.md").write_text("x")
    (tmp_path / ".claude" / "settings.json").write_text('{"enabledPlugins": {"core@m": true, "off@m": false}}')
    (tmp_path / ".claude" / "plugins").mkdir()
    (tmp_path / ".claude" / "plugins" / "installed_plugins.json").write_text(
        '{"plugins": {"core@m": [{"installPath": "%s"}]}}' % plugin)
    (tmp_path / ".claude-private" / "commands").mkdir()
    (tmp_path / ".claude-private" / "commands" / "notes.md").write_text("x")
    assert cw_llm.setup_skills(work) == ["check-pr"] and cw_llm.setup_skills(private) == ["notes"]
    monkeypatch.setattr(cw_llm, "setup_info", lambda d: {"skills": cw_llm.setup_skills(d)})
    monkeypatch.setattr(cw_llm, "claude_profiles", lambda **k: [{"dir": work, "label": "Acme"}, {"dir": private, "label": "Me"}])
    assert cw_llm.missing_skill("run /core:check-pr, see /home/x", private) == {
        "skill": "check-pr", "alt": work, "alt_label": "Acme"}
    assert cw_llm.missing_skill("/check-pr", work) is None
    assert cw_llm.missing_skill("no slash here", private) is None


def test_confine_prefix_masks_only_existing_paths():
    argv = cw_llm.confine_prefix("/w/d/agent", "/r", "/home/u", "/w/d/turns", sockets=[],
                                 exists=lambda p: p == "/home/u/.ssh")
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"] == ["/tmp", "/home/u/.ssh"]


def test_confine_prefix_masks_existing_secret_files_only(tmp_path, monkeypatch):
    monkeypatch.setenv("CODE_WALKTHROUGH_HOME", str(tmp_path))
    (tmp_path / "token").write_text("t")
    (tmp_path / "config.json").write_text("{}")
    argv = cw_llm.confine_prefix("/w/d/agent", "/r", "/home/u", "/w/d/turns", sockets=[])
    masked = [argv[i + 2] for i, a in enumerate(argv) if a == "--ro-bind" and argv[i + 1] == "/dev/null"]
    assert masked == [str(tmp_path / "config.json"), str(tmp_path / "token")]


def test_confine_prefix_skips_missing_docker_socket(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    assert "docker.sock" not in " ".join(cw_llm.confine_prefix("/w/d/agent", "/r", "/home/u", "/w/d/turns"))


def test_confine_prefix_refuses_tmp_paths():
    for wt, root, turns in (("/tmp/x/agent", "/r", "/w/turns"), ("/w/agent", "/tmp/r", "/w/turns"),
                            ("/w/agent", "/r", "/tmp/w/turns")):
        with pytest.raises(cw_llm.cw_store.CWError, match="under /tmp"):
            cw_llm.confine_prefix(wt, root, "/home/u", turns, sockets=[])
    cw_llm.confine_prefix("/var/tmp/w/agent", "/r", "/home/u", "/var/tmp/w/turns", sockets=[])


def test_overlay_root():
    assert cw_llm.overlay_root("/r/.git") == Path("/r")
    assert cw_llm.overlay_root("/r/bare.git") == Path("/r/bare.git")


@pytest.fixture(autouse=True)
def _fresh_confinement_cache():
    cw_llm._confined.update(ok=False, failed_at=None)
    yield
    cw_llm._confined.update(ok=False, failed_at=None)


def test_confinement_available_probes_the_real_prefix():
    seen = []

    def run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    assert cw_llm.confinement_available(run=run) is True
    argv = seen[0]
    assert "--overlay-src" in argv and argv[-1] == "true"
    wt = argv[argv.index("--chdir") + 1]
    assert ["--bind", wt, wt] == argv[argv.index("--bind"):argv.index("--bind") + 3]


def test_confinement_available():
    def ok(argv, **kw):
        assert argv[0] == "bwrap" and "--tmp-overlay" in argv
        return subprocess.CompletedProcess(argv, 0)

    def missing(argv, **kw):
        raise FileNotFoundError("bwrap")

    def failing(argv, **kw):
        return subprocess.CompletedProcess(argv, 1)

    def timing_out(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 10)

    verdicts = []
    for run in (ok, missing, failing, timing_out):
        cw_llm._confined.update(ok=False, failed_at=None)
        verdicts.append(cw_llm.confinement_available(run=run))
    assert verdicts == [True, False, False, False]


def test_confinement_failure_is_retried_after_a_minute_and_success_is_final():
    now = [1000.0]
    calls = []

    def run(argv, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(argv, 10)
        return subprocess.CompletedProcess(argv, 0)

    clock = lambda: now[0]
    assert cw_llm.confinement_available(run=run, clock=clock) is False
    now[0] += 59
    assert cw_llm.confinement_available(run=run, clock=clock) is False and len(calls) == 1
    now[0] += 2
    assert cw_llm.confinement_available(run=run, clock=clock) is True and len(calls) == 2
    assert cw_llm.confinement_available(run=run, clock=clock) is True and len(calls) == 2


def test_no_push_env_blocks_git_transports(tmp_path):
    cw_testlib.require_posix()
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    url = f"file://{bare}"
    base = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    assert subprocess.run(["git", "ls-remote", url], env=base, capture_output=True).returncode == 0
    blocked = subprocess.run(["git", "ls-remote", url], env={**base, **cw_llm.no_push_env()},
                             capture_output=True, text=True)
    assert blocked.returncode != 0 and "not allowed" in blocked.stderr


def test_claude_stream_env_overlays_claude_env(tmp_path):
    cw_testlib.require_posix()
    out = tmp_path / "env.json"
    argv = _script(tmp_path, f"sys.stdin.read()\nopen({str(out)!r}, 'w').write(json.dumps(dict(os.environ)))\n")
    cw_llm.claude_stream(argv, "", cwd=tmp_path, timeout=10, on_line=lambda o: None, env={"CW_X": "1"})
    seen = json.loads(out.read_text())
    assert seen["CW_X"] == "1" and "PATH" in seen


def test_hosted_worker_cannot_read_anything_but_its_allowlist(tmp_path, monkeypatch):
    cw_testlib.require_posix()
    if not cw_llm._probe_hosted_confinement(subprocess.run):
        pytest.skip("bwrap unavailable or user namespaces disabled")
    home, store = tmp_path / "home", tmp_path / "store"
    d, other = store / "walkthroughs" / "k" / "w1", store / "walkthroughs" / "k" / "w2"
    secrets = {
        "pat": store / "pat" / "owner.pat", "oauth": store / "oauth-secret", "session": store / "server.json",
        "transcript": home / ".claude" / "projects" / "p" / "s.jsonl", "home": home / "notes.txt",
        "other walkthrough": other / "qa.jsonl", "other clone": other / "head" / "src.py",
        "other user": d / "users" / "2" / "state.json", "other user's turn": d / "turns" / "q-bbbbbbbb.outcomes.jsonl",
    }
    for path in secrets.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("secret")
    (home / ".claude" / ".credentials.json").write_text("cred")
    for rel in ("head", "ctx", "users/1"):
        (d / rel).mkdir(parents=True, exist_ok=True)
    (d / "head" / "a.py").write_text("code")
    (d / "ctx" / "analysis.json").write_text("{}")
    (d / "turns" / "q-aaaaaaaa.anchor.json").write_text("{}")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("GH_TOKEN", "ghp_secret")
    prefix = cw_llm.hosted_confine_prefix(d, d / "users" / "1", "q-aaaaaaaa")

    def run(script):
        return subprocess.run(prefix + ["sh", "-c", script], capture_output=True, text=True, timeout=20)

    for name, path in secrets.items():
        assert run(f"cat {path}").returncode != 0, name
    assert run(f"cat {home}/.claude/.credentials.json").returncode != 0
    mine = d / "users" / "1" / "claude"
    assert run(f"cat {mine}/.credentials.json").returncode != 0
    ok = run(f"cat {d}/head/a.py {d}/ctx/analysis.json && echo hi > {mine}/f "
             f"&& echo hi >> {d}/turns/q-aaaaaaaa.outcomes.jsonl && echo \"[${{GH_TOKEN-unset}}]\" && ls {d}/turns")
    assert ok.returncode == 0, ok.stderr
    assert "code" in ok.stdout and "[unset]" in ok.stdout
    assert "q-bbbbbbbb" not in ok.stdout
    assert (mine / "f").read_text() == "hi\n"
    assert run(f"echo x > {d}/head/a.py").returncode != 0
    assert run("cat /proc/1/comm").stdout != Path("/proc/1/comm").read_text()
    assert int(run("ls /proc | grep -c '^[0-9]'").stdout) < 10
    for gone in ("/run", "/root", "/home/*/.ssh"):
        assert run(f"ls {gone}").returncode != 0, gone
    (d / "head" / "pat").symlink_to(secrets["pat"])
    assert run(f"cat {d}/head/pat").returncode != 0


def test_hosted_confine_prefix_argv_binds_only_the_users_own_config_dir(tmp_path, monkeypatch):
    home, store = tmp_path / "home", tmp_path / "store"
    d = store / "walkthroughs" / "k" / "w1"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("GH_TOKEN", "ghp_secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ok")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.test")
    prefix = cw_llm.hosted_confine_prefix(d, d / "users" / "1")

    assert "--clearenv" in prefix and prefix.index("--clearenv") < prefix.index("--setenv")
    setenvs = [prefix[i + 1] for i, a in enumerate(prefix) if a == "--setenv"]
    assert "GH_TOKEN" not in setenvs and "ghp_secret" not in prefix and "ANTHROPIC_API_KEY" in setenvs
    assert prefix[prefix.index("ANTHROPIC_BASE_URL") + 1] == "https://gateway.test"
    binds = [(a, prefix[i + 1]) for i, a in enumerate(prefix) if a in ("--bind", "--ro-bind", "--ro-bind-try")]
    assert not [src for _flag, src in binds if src in (str(store), str(store / "walkthroughs"), str(d.parent))], \
        "the store root is never bound"
    rw = {src for flag, src in binds if flag == "--bind"}
    assert rw == {str(d / "users" / "1" / "claude")}

def test_superseded_job_never_reaches_provider():
    with cw_testlib.StubLLM({}) as stub:
        profile = {**stub.profile("m"), "_cancelled": lambda: True}
        error = _expect_llm_error(lambda: cw_llm.chat(profile, [{"role": "user", "content": "hi"}]))
        assert error.kind == "cancelled" and not stub.requests


def test_provider_window_throttles_and_recovers(monkeypatch):
    clock = [10]
    monkeypatch.setattr(cw_llm.time, "monotonic", lambda: clock[0])
    window = cw_llm._ProviderWindow(8)
    for _ in range(2):
        window.enter(None)
    for _ in range(2):
        window.leave(429, 5)
    assert window.limit == 4
    with pytest.raises(cw_llm.LLMError, match="superseded"):
        window.enter(lambda: True)
    clock[0] += 5
    for _ in range(8):
        window.enter(None)
        window.leave(200, 0)
    assert window.limit == 5 and window.active == 0


def test_output_limit_counts_truncated_usage_without_replaying_or_executing_partial_calls():
    cut = cw_testlib.tool_call("ping", {"text": "oversized"})
    cut["choices"][0]["finish_reason"] = "length"
    usage = []
    with cw_testlib.StubLLM({"m": [cut, cw_testlib.tool_call("ping", {"text": "ok"})]}) as stub:
        result = cw_llm.run_tools(stub.profile("m", max_completion_tokens=8192),
                                  [{"role": "user", "content": "hello"}], PING_TOOLS,
                                  {"ping": lambda args: cw_llm.Done(args["text"])}, on_usage=usage.append)
        assert result == "ok" and len(usage) == 2
        assert all(req["max_completion_tokens"] == 8192 for req in stub.requests)
        assert "oversized" not in json.dumps(stub.requests[1])
    with cw_testlib.StubLLM({"m": [cut]}) as stub:
        with pytest.raises(cw_llm.LLMError, match="truncated twice"):
            cw_llm.run_tools(stub.profile("m"), [], PING_TOOLS, {})
        assert stub.count("m") == 2 and "max_completion_tokens" not in stub.requests[0]
