#!/usr/bin/env python3
"""Self-check for cw_run.py. Assert-based; run with pytest. Uses the loopback StubLLM from
cw_testlib and real cw_llm, never a real network. conftest.py zeroes BACKOFF_S so retry tests
stay fast."""

import contextlib
import io
import json
import sys
import subprocess
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_llm  # noqa: E402
import cw_run  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402
import fanout  # noqa: E402
from validate_analysis import OMITTED_NOTE, WITHHELD_NOTE  # noqa: E402


def _config(**overrides):
    cfg = dict(cw_store.DEFAULTS)
    cfg.update(overrides)
    return cfg


def test_batch_target_tracks_slots_and_honors_smaller_limits():
    assert cw_run._batch_target(_config()) == 8
    assert cw_run._batch_target(_config(max_concurrency=2)) == 4
    assert cw_run._batch_target(_config(max_concurrency=12)) == 8
    assert cw_run._batch_target(_config(batch_max_count=3)) == 3
    assert cw_run._batch_target(_config(batch_max_count=0)) == 0


def _prepare_batches(tmp, repo, base, head, max_lines=1):
    """Capture + split a repo's base...head diff into a walkthrough dir's batches/, the way
    prepare_walkthrough would, without needing a model backend."""
    d = Path(tmp) / "work"
    d.mkdir(parents=True, exist_ok=True)
    diff_text = cw_testlib.git(repo, "diff", f"{base}...{head}")
    (d / "raw.diff").write_text(diff_text)
    batches_dir = d / "batches"
    batches_dir.mkdir()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fanout.do_split(types.SimpleNamespace(
            diff=str(d / "raw.diff"), out=str(batches_dir), max_lines=max_lines, max_batches=8,
            max_chars=1000000000))
    manifest = json.loads(buf.getvalue())
    (batches_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return d, manifest


def _passing_fragment(seed):
    return {"files": [
        {"path": f["path"], "role": "does a thing",
         "hunks": [{"header": h["header"], "note": ""} for h in f["hunks"]]}
        for f in seed["files"]
    ]}


# ---------------------------------------------------------------------------
# fragment gate: invented content, retry/escalate/seed, LLMError attempt-advance
# ---------------------------------------------------------------------------

def test_invented_file_or_hunk_cannot_reach_disk():
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        entry = manifest[0]
        seed = json.loads(Path(entry["seed"]).read_text())
        real_header = seed["files"][0]["hunks"][0]["header"]
        evil = {"files": [
            {"path": "evil.py", "role": "r", "hunks": [{"header": "@@ -1,1 +1,1 @@", "note": "n"}]},
            {"path": "foo.py", "role": "ok", "hunks": [
                {"header": real_header, "note": "real"},
                {"header": "@@ -99,1 +99,1 @@", "note": "invented hunk"},
            ]},
        ]}
        with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("submit_fragment", evil)] * 5}) as stub:
            config = _config(profiles={"a": stub.profile("m")}, roles={"analysis": "a"})
            _ok, fragment, _problems, _err = cw_run._run_fragment_conversation(d, 1, entry, config, None, "analysis")
        assert fragment is not None
        paths = [f["path"] for f in fragment["files"]]
        assert "evil.py" not in paths  # invented file dropped
        assert paths == ["foo.py"]
        headers = [h["header"] for h in fragment["files"][0]["hunks"]]
        assert "@@ -99,1 +99,1 @@" not in headers  # invented hunk dropped
        assert headers == [h["header"] for h in seed["files"][0]["hunks"]]  # only the seed's own hunks


@pytest.mark.parametrize("kind", ["http", "claude-code"])
def test_failing_fragment_gate_escalates(kind):
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        (d / "head").mkdir()
        entry = manifest[0]
        if kind == "http":
            always_bad = cw_testlib.tool_call("submit_fragment", {"files": []})
            stub = stack.enter_context(
                cw_testlib.StubLLM({"analysis-m": [always_bad] * 10, "escalate-m": [always_bad] * 10}))
            profiles = {"a": stub.profile("analysis-m"), "e": stub.profile("escalate-m")}
            first, second, count, log = "analysis-m", "escalate-m", stub.count, None
        else:
            always_bad = cw_testlib.claude_result(structured={"files": []})
            fc = stack.enter_context(
                cw_testlib.fake_claude(tmp, {"sonnet": [always_bad] * 10, "opus": [always_bad] * 10}))
            profiles = {"a": {"kind": "claude-code", "model": "sonnet"},
                        "e": {"kind": "claude-code", "model": "opus"}}
            first, second, count, log = "sonnet", "opus", fc.count, fc.log
        config = _config(profiles=profiles, roles={"analysis": "a", "escalate": "e"})
        ok = cw_run._run_batch(d, 1, entry, config, None)
        assert ok is False
        assert count(first) == 3
        assert count(second) == 3
        meta = json.loads((d / "meta.json").read_text())
        step = meta["steps"]["batch-1"]
        assert step["attempts"] == 2
        assert step["model"] == second
        assert step["status"] == "failed"
        assert not (d / "batches" / "fragment-1.json").exists()
        if log:
            assert all(Path(e["cwd"]).resolve() == (d / "head").resolve() for e in log())


def test_stubbed_long_line_file_reaches_the_model_headers_only_and_passes_with_the_canned_note():
    big = "x" * 5000
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": f"a\n{big}\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head, max_lines=50)
        (d / "head").mkdir()
        entry = manifest[0]
        seed = json.loads(Path(entry["seed"]).read_text())
        with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("submit_fragment", _passing_fragment(seed))]}) as stub:
            config = _config(profiles={"a": stub.profile("m")}, roles={"analysis": "a", "escalate": "a"})
            assert cw_run._run_batch(d, 1, entry, config, None) is True
            prompt = json.dumps(stub.requests)
        assert big not in prompt and "KB omitted" in prompt and seed["files"][0]["hunks"][0]["header"] in prompt
        frag = json.loads((d / "batches" / "fragment-1.json").read_text())
        assert {h["note"] for h in frag["files"][0]["hunks"]} == {OMITTED_NOTE}
        assert json.loads((d / "meta.json").read_text())["withheld"] == {"1": ["foo.py"]}


def test_flagged_error_skips_escalate_and_names_the_batch_files():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        (d / "head").mkdir()
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        fc = stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged] * 3, "opus": [flagged] * 3}))
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"},
                                    "e": {"kind": "claude-code", "model": "opus"}},
                          roles={"analysis": "a", "escalate": "e"})
        assert cw_run._run_batch(d, 1, manifest[0], config, None) is False
        assert fc.count("opus") == 0
        step = json.loads((d / "meta.json").read_text())["steps"]["batch-1"]
        assert step["attempts"] == 1
        assert "batch 1" in step["remedy"] and "foo.py" in step["remedy"]


def test_flagged_batch_retries_with_the_largest_file_stubbed():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(
            tmp, {"small.py": "a\nb\n", "large.py": "a\nb\n"},
            {"small.py": "a\nX\n", "large.py": "a\n" + "y = 1\n" * 200})
        d, manifest = _prepare_batches(tmp, repo, base, head, max_lines=1000)
        (d / "head").mkdir()
        entry = manifest[0]
        assert len(manifest) == 1
        seed = json.loads(Path(entry["seed"]).read_text())
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        good = cw_testlib.claude_result(structured=_passing_fragment(seed))
        fc = stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged, good], "opus": [good]}))
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"},
                                    "e": {"kind": "claude-code", "model": "opus"}},
                          roles={"analysis": "a", "escalate": "e"})
        events = []
        assert cw_run._run_batch(d, 1, entry, config, lambda k, v: events.append(v)) is True
        assert fc.count("sonnet") == 2 and fc.count("opus") == 0
        meta = json.loads((d / "meta.json").read_text())
        assert meta["withheld"] == {"1": ["large.py"]}
        assert meta["steps"]["batch-1"]["withheld"] == ["large.py"]
        frag = json.loads((d / "batches" / "fragment-1.json").read_text())
        by_path = {f["path"]: f for f in frag["files"]}
        assert all(h["note"] == WITHHELD_NOTE for h in by_path["large.py"]["hunks"])
        assert all(h["note"] != WITHHELD_NOTE for h in by_path["small.py"]["hunks"])


def test_batch_stays_failed_when_every_file_is_stubbed_and_still_flagged():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\n"}, {"foo.py": "a\nX\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        (d / "head").mkdir()
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        fc = stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged] * 5, "opus": [flagged] * 5}))
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"},
                                    "e": {"kind": "claude-code", "model": "opus"}},
                          roles={"analysis": "a", "escalate": "e"})
        assert cw_run._run_batch(d, 1, manifest[0], config, None) is False
        assert fc.count("sonnet") == 2 and fc.count("opus") == 0
        assert "foo.py" in json.loads((d / "meta.json").read_text())["steps"]["batch-1"]["remedy"]


def test_flagged_recovery_stops_after_five_stubbed_files():
    cw_testlib.require_posix()
    names = [f"f{i}.py" for i in range(7)]
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(
            tmp, {n: "a\nb\n" for n in names}, {n: "a\nX\n" for n in names})
        d, manifest = _prepare_batches(tmp, repo, base, head, max_lines=1000)
        (d / "head").mkdir()
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        fc = stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged] * 20, "opus": [flagged] * 20}))
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"},
                                    "e": {"kind": "claude-code", "model": "opus"}},
                          roles={"analysis": "a", "escalate": "e"})
        assert cw_run._run_batch(d, 1, manifest[0], config, None) is False
        assert fc.count("sonnet") == 6 and fc.count("opus") == 0


def test_small_route_stubs_and_retries_on_flagged_without_escalating():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(
            tmp, {"small.py": "a\nb\n", "large.py": "a\nb\n"},
            {"small.py": "a\nX\n", "large.py": "a\n" + "y = 1\n" * 200})
        d, manifest = _prepare_batches(tmp, repo, base, head, max_lines=1000)
        (d / "head").mkdir()
        seed = json.loads(Path(manifest[0]["seed"]).read_text())
        analysis = {**_passing_fragment(seed), "overview": "Overview text", "verdict": "v"}
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        good = cw_testlib.claude_result(structured=analysis)
        fc = stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged, good], "opus": [good]}))
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"},
                                    "e": {"kind": "claude-code", "model": "opus"}},
                          roles={"prose": "a", "escalate": "e"})
        assert cw_run._run_small(d, {"target": "t"}, config, None) is True
        assert fc.count("sonnet") == 2 and fc.count("opus") == 0
        assert json.loads((d / "meta.json").read_text())["withheld"] == {"1": ["large.py"]}
        by_path = {f["path"]: f for f in json.loads((d / "analysis.json").read_text())["files"]}
        assert all(h["note"] == WITHHELD_NOTE for h in by_path["large.py"]["hunks"])


def test_clean_pass_clears_a_stale_withheld_entry_and_reuse_recomputes_it():
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        entry = manifest[0]
        seed = json.loads(Path(entry["seed"]).read_text())
        cw_store.update_meta(d, lambda m: m.update({"withheld": {"1": ["foo.py"]}}))
        with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("submit_fragment", _passing_fragment(seed))]}) as stub:
            config = _config(profiles={"a": stub.profile("m")}, roles={"analysis": "a", "escalate": "a"})
            assert cw_run._run_batch(d, 1, entry, config, None) is True
        assert "1" not in json.loads((d / "meta.json").read_text())["withheld"]
        frag = _passing_fragment(seed)
        frag["files"][0]["hunks"][0]["note"] = WITHHELD_NOTE
        (d / "batches" / "fragment-1.json").write_text(json.dumps(frag))
        assert cw_run._run_batch(d, 1, entry, _config(), None) is True
        assert json.loads((d / "meta.json").read_text())["withheld"] == {"1": ["foo.py"]}


def test_routed_retry_passes_withheld_paths_and_keeps_the_fragment_when_flagged(monkeypatch):
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        repo, base, head = cw_testlib.make_repo(tmp, {"b.py": "x\ny\nz\n"}, {"b.py": "x\nB\nz\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        (d / "head").mkdir()
        seed = json.loads(Path(manifest[0]["seed"]).read_text())
        good = _passing_fragment(seed)
        (d / "batches" / "fragment-1.json").write_text(json.dumps(good))
        (d / "prose.json").write_text(json.dumps({"target": "t", "overview": "", "verdict": ""}))
        cw_store.update_meta(d, lambda m: m.update({"withheld": {"1": ["b.py"]}}))
        flagged = cw_testlib.claude_result(is_error=True, result="API Error: safeguards flagged this message")
        stack.enter_context(cw_testlib.fake_claude(tmp, {"sonnet": [flagged] * 3}))
        seen = []
        real = cw_run._run_fragment_conversation
        monkeypatch.setattr(cw_run, "_run_fragment_conversation",
                            lambda *a, **k: (seen.append(k.get("stub_paths")), real(*a, **k))[1])
        config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"}}, roles={"analysis": "a"})
        cw_run._route_and_finalize(d, {"target": "t"}, config, None, 1, manifest, ["b.py: role is empty"])
        assert seen == [{"b.py"}]
        assert json.loads((d / "batches" / "fragment-1.json").read_text()) == good
        assert "batch 1 (b.py)" in json.loads((d / "meta.json").read_text())["steps"]["routed"]["remedy"]


def test_llm_error_counts_as_one_failed_conversation_and_moves_on(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        entry = manifest[0]
        seed = json.loads(Path(entry["seed"]).read_text())
        good = _passing_fragment(seed)
        good["files"][0]["role"] = "does the X thing"
        with cw_testlib.StubLLM({
            "bad": [cw_testlib.http_error(500)] * 3,
            "good": [cw_testlib.tool_call("submit_fragment", good)],
        }) as stub:
            config = _config(profiles={"a": stub.profile("bad"), "e": stub.profile("good")},
                              roles={"analysis": "a", "escalate": "e"})
            ok = cw_run._run_batch(d, 1, entry, config, None)
        logs = capsys.readouterr().err
        calls = [json.loads(line.split(" ", 1)[1]) for line in logs.splitlines() if line.startswith("cw_call ")]
        assert [c["http"] for c in calls] == [500, 500, 500, 200]
        assert [c["attempt"] for c in calls] == [1, 2, 3, 1]
        assert calls[-1]["outcome"] == "ok" and calls[-1]["tool_calls"] == 1
        assert calls[0]["job_id"] != calls[-1]["job_id"]
        assert "does the X thing" not in logs and "foo.py" not in logs
        assert ok is True
        assert stub.count("bad") == 3
        assert stub.count("good") == 1
        meta = json.loads((d / "meta.json").read_text())
        step = meta["steps"]["batch-1"]
        assert step["attempts"] == 2
        # the "bad" role's three attempts all 500 before any usage-bearing response arrives
        assert meta["usage"]["escalate"]["calls"] == 1
        assert meta["usage"]["escalate"]["prompt_tokens"] > 0


def test_a_batch_thread_that_raises_is_recorded_as_a_failed_result_not_dropped():
    # A misconfigured profile makes cw_store.role_profile raise CWError from inside the batch
    # worker thread; run()'s per-batch thread wrapper must still record `results[n] = False`
    # instead of leaving the key missing (which would make the "did any batch fail" scan blind
    # to a thread that died).
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        entry = manifest[0]
        config = _config(profiles={"a": {"base_url": "", "model": ""}}, roles={"analysis": "a"})

        results = {}
        lock = threading.Lock()

        t = threading.Thread(target=cw_run._run_batch_guarded, args=(d, 1, entry, config, None, results, lock))
        t.start()
        t.join(timeout=10)
        assert results.get(1) is False


# ---------------------------------------------------------------------------
# claude-code backend: cwd=head, gate retry/escalate, mixed kinds, thread worker
# ---------------------------------------------------------------------------

def test_mixed_kinds_claude_code_analysis_fails_http_escalate_passes():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        d, manifest = _prepare_batches(tmp, repo, base, head)
        (d / "head").mkdir()
        entry = manifest[0]
        seed = json.loads(Path(entry["seed"]).read_text())
        good = _passing_fragment(seed)
        good["files"][0]["role"] = "does the X thing"
        with cw_testlib.fake_claude(
                tmp, {"sonnet": [cw_testlib.claude_result(is_error=True, result="boom")]}) as fc, \
                cw_testlib.StubLLM({"escalate-m": [cw_testlib.tool_call("submit_fragment", good)]}) as stub:
            config = _config(
                profiles={"a": {"kind": "claude-code", "model": "sonnet"}, "e": stub.profile("escalate-m")},
                roles={"analysis": "a", "escalate": "e"},
            )
            ok = cw_run._run_batch(d, 1, entry, config, None)
        assert ok is True
        assert fc.count("sonnet") == 1
        assert stub.count("escalate-m") == 1
        meta = json.loads((d / "meta.json").read_text())
        step = meta["steps"]["batch-1"]
        assert step["attempts"] == 2
        assert step["model"] == "escalate-m"
        assert Path(fc.log()[-1]["cwd"]).resolve() == (d / "head").resolve()


def test_thread_worker_need_diffs_for_sends_diffs_in_second_prompt():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "work"
        d.mkdir()
        (d / "head").mkdir()
        seed = {
            "thread_id": "t1",
            "thread": {"thread_id": "t1"},
            "commits": [{"sha": "abc123", "committed_at": "2024-01-01T00:00:00Z"}],
            "diffs": {},
            "cache_path_positive": str(d / "cache" / "positive.json"),
            "cache_path_null": str(d / "cache" / "null.json"),
        }
        diffs = {"abc123": "diff --git a/foo.py b/foo.py\n"}
        resolution = {
            "thread_id": "t1", "outcome": "none", "closing_message": "", "ticket": None,
            "commits": [], "files": [], "why": "no code change needed", "confidence": "high",
        }
        with cw_testlib.fake_claude(tmp, {"sonnet": [
            cw_testlib.claude_result(structured={"thread_id": "t1", "need_diffs_for": ["abc123"]}),
            cw_testlib.claude_result(structured=resolution),
        ]}) as fc:
            config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"}},
                              roles={"analysis": "a"})
            result = cw_run._thread_worker(d, 1, seed, diffs, config, on_event=None)
        assert result == resolution
        assert (d / "resolutions" / "thread-1.json").exists()
        second_stdin = fc.log()[-1]["stdin"]
        assert "Diffs:" in second_stdin
        assert all(Path(e["cwd"]).resolve() == (d / "head").resolve() for e in fc.log())


def test_thread_worker_accepts_need_diffs_for_as_a_json_encoded_string():
    cw_testlib.require_posix()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "work"
        d.mkdir()
        (d / "head").mkdir()
        seed = {
            "thread_id": "t1", "thread": {"thread_id": "t1"},
            "commits": [{"sha": "abc123", "committed_at": "2024-01-01T00:00:00Z"}], "diffs": {},
            "cache_path_positive": str(d / "cache" / "positive.json"),
            "cache_path_null": str(d / "cache" / "null.json"),
        }
        resolution = {
            "thread_id": "t1", "outcome": "none", "closing_message": "", "ticket": None,
            "commits": [], "files": [], "why": "no code change needed", "confidence": "high",
        }
        with cw_testlib.fake_claude(tmp, {"sonnet": [
            cw_testlib.claude_result(structured={"thread_id": "t1", "need_diffs_for": '["abc123"]'}),
            cw_testlib.claude_result(structured=resolution),
        ]}) as fc:
            config = _config(profiles={"a": {"kind": "claude-code", "model": "sonnet"}}, roles={"analysis": "a"})
            result = cw_run._thread_worker(d, 1, seed, {"abc123": "diff --git a/foo.py b/foo.py\n"}, config)
        assert result == resolution
        assert "Diffs:" in fc.log()[-1]["stdin"]


# ---------------------------------------------------------------------------
# small-diff route
# ---------------------------------------------------------------------------

def test_small_diff_makes_one_prose_conversation_and_no_batch_calls():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        with cw_testlib.StubLLM({"prose-m": [cw_testlib.tool_call("submit_analysis", {
            "files": [{"path": "foo.py", "role": "r", "hunks": []}],
            "overview": "o", "verdict": "v",
        })] * 10}) as stub:
            cw_testlib.write_config(
                home, {"a": stub.profile("analysis-m"), "p": stub.profile("prose-m")},
                {"analysis": "a", "prose": "p"}, small_diff_lines=1000000, batch_max_lines=1,
            )
            d, meta, _reused = cw_run.prepare_walkthrough({
                "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t",
            })
            assert meta["route"] == "small"
            cw_run.run(d)
        assert stub.count("analysis-m") == 0
        assert stub.count("prose-m") >= 1


GOOD_SVG = ("<svg viewBox='0 0 100 40' role='img' aria-label='x'>"
            "<rect x='1' y='1' width='50' height='20' fill='var(--card)'/></svg>")


def _visuals_dir(home, tmp, stub, symbols=True, groups=True):
    repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
    cw_testlib.write_config(home, {"p": stub.profile("prose-m")}, {"analysis": "p", "prose": "p"},
                            small_diff_lines=1000000, batch_max_lines=1)
    d, meta, _reused = cw_run.prepare_walkthrough({
        "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t"})
    analysis = {"target": "main...HEAD", "overview": "Overview text", "verdict": "v", "files": [],
                "groups": [{"title": "Core", "why": "the change", "paths": ["foo.py"]}] if groups else []}
    (d / "analysis.json").write_text(json.dumps(analysis))
    if symbols:
        (d / "symdelta.json").write_text(json.dumps({"language": "python", "nodes": [
            {"id": "foo.py:run", "label": "run", "kind": "symbol", "file": "foo.py",
             "state": "changed", "range": [2, 2]}]}))
    return d, meta


def _submit(args):
    return cw_testlib.tool_call("submit_visuals", args)


def _scope_of(body):
    text = cw_testlib.last_user_text(body)
    if "Author only `concepts`" in text:
        return "concepts"
    if "Author only the picture for concept " in text:
        return "concept-" + text.rsplit("Author only the picture for concept ", 1)[1].split(" ")[0]
    return "overview" if "Author only the overview" in text else "group-" + text.rsplit("Author only group ", 1)[1].split(":")[0]


def _scoped(**replies):
    """Scripted replies per visuals call (overview=[...], group_0=[...]); each call walks its own list."""
    seen, lock = {}, threading.Lock()
    replies.setdefault("concepts", [_submit({"concepts": []})])

    def script(body, _n):
        scope = _scope_of(body)
        with lock:
            n = seen[scope] = seen.get(scope, -1) + 1
        entry = replies[scope.replace("-", "_")]
        return entry[min(n, len(entry) - 1)]
    return script


def _requests_for(stub, scope):
    return [r for r in stub.requests if _scope_of(r) == scope]


def _system_text(req):
    return req["messages"][0]["content"]


def _tool_msgs(req):
    return [m["content"] for m in req["messages"] if m.get("role") == "tool"]


G0 = _submit({"groups": [{"index": 0, "html": "<p>g</p>"}]})


def test_visuals_pass_repairs_then_writes_visuals_json():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            bad = {"pr": {"title": "T", "html": "<img src='x'>"}, "groups": []}
            good = {"pr": {"title": "T", "html": GOOD_SVG}, "groups": []}
            stub.script = _scoped(overview=[_submit(bad), _submit(good)], group_0=[G0])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            gate = _tool_msgs(_requests_for(stub, "overview")[1])[-1]
            assert gate.startswith("gate:") and "<img> is not allowed" in gate
            assert gate.endswith("fix and call submit_visuals again")
            assert "foo.py:run | foo.py:2-2 | changed" in _system_text(_requests_for(stub, "overview")[0])
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["pr"]["title"] == "T" and saved["groups"] == [{"index": 0, "html": "<p>g</p>"}]
            assert cw_store.read_meta(d)["steps"]["visuals"]["status"] == "ok"


def _overview(ref="foo.py:X"):
    return {"title": "Foo changes", "nodes": [
        {"id": "a", "label": "Caller", "kind": "same", "group": 0},
        {"id": "b", "label": "Foo", "kind": "changed", "watch": True, "refs": [ref]}],
        "edges": [{"from": "a", "to": "b", "kind": "changed"}]}


def test_visuals_submit_tool_schema_has_overview_and_no_pr():
    props = cw_run._visuals_submit_tool()["function"]["parameters"]["properties"]
    assert "pr" not in props and set(props) == {"overview", "concepts", "groups"}
    node = props["overview"]["properties"]["nodes"]["items"]["properties"]
    assert node["kind"]["enum"] == ["same", "new", "changed", "guard", "removed"]
    assert node["label"]["maxLength"] == 22 and props["overview"]["properties"]["nodes"]["maxItems"] == 12


def test_visuals_pass_returns_overview_problems_and_writes_overview():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            bad = {"overview": _overview("bar.py:not_there"), "groups": []}
            good = {"overview": _overview("foo.py:X"), "groups": []}
            stub.script = _scoped(overview=[_submit(bad), _submit(good)], group_0=[G0])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            gate = _tool_msgs(_requests_for(stub, "overview")[1])[-1]
            assert gate.startswith("gate:") and "overview.nodes[1].refs[0]: bar.py:not_there not in diff" in gate
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["overview"]["title"] == "Foo changes" and len(saved["overview"]["nodes"]) == 2
            assert saved["groups"] == [{"index": 0, "html": "<p>g</p>"}] and saved["pr"] is None


def test_visuals_pass_prefers_the_visuals_role_over_prose():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            cw_testlib.write_config(home, {"p": stub.profile("prose-m"), "v": stub.profile("vis-m")},
                                    {"analysis": "p", "prose": "p", "visuals": "v"})
            stub.script = {"vis-m": [_submit({"pr": None, "groups": [{"index": 0, "html": "<p>n</p>"}]})]}
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert stub.count("vis-m") == 3 and stub.count("prose-m") == 0


def test_visuals_pass_keeps_the_clean_part_on_the_final_attempt():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            mixed = {"pr": {"title": "T", "html": "<img src='x'>"},
                     "groups": [{"index": 0, "html": "<p>g</p>"}]}
            stub.script = {"prose-m": [_submit(mixed)]}
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["pr"] is None and saved["groups"][0]["index"] == 0
            assert stub.count("prose-m") == 5


def test_visuals_pass_fails_when_nothing_clean_survives_the_final_attempt():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            bad = {"pr": {"title": "T", "html": "<img src='x'>"}, "groups": []}
            stub.script = {"prose-m": [_submit(bad)]}
            assert not cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert not (d / "visuals.json").exists()
            step = cw_store.read_meta(d)["steps"]["visuals"]
            assert step["status"] == "failed" and "<img> is not allowed" in step["error"]


CONCEPT = {"title": "Live config", "before": "Constants, redeploy to change",
           "after": "Config is read live", "why": "No deploy to tune a limit"}


def _concept_dir(home, tmp, stub, texts=(CONCEPT,), pics=("<p>pic</p>",)):
    d, meta = _visuals_dir(home, tmp, stub)
    stub.script = _scoped(
        concepts=[_submit({"concepts": [{**t, "html": "<p>ignored</p>"} for t in texts]})],
        group_0=[G0],
        concept_0=[_submit({"concepts": [{"index": 0, "html": pics[0]}]})] if pics else [_submit({})],
        concept_1=[_submit({"concepts": [{"index": 1, "html": pics[-1]}]})] if pics else [_submit({})])
    return d, meta


def test_concepts_are_drawn_after_their_text_and_stored_with_the_picture():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _concept_dir(home, tmp, stub, texts=(CONCEPT, {**CONCEPT, "title": "Two"}),
                                        pics=("<p>pic0</p>", "<p>pic1</p>"))
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["concepts"] == [{**CONCEPT, "html": "<p>pic0</p>"},
                                         {**CONCEPT, "title": "Two", "html": "<p>pic1</p>"}]
            assert "Live config" in cw_testlib.last_user_text(_requests_for(stub, "concept-0")[0])
            assert {p.name for p in (d / "runs").glob("visuals-concept-*")} == {
                "visuals-concept-0-1.json", "visuals-concept-1-1.json"}


def test_a_failed_concept_picture_keeps_the_text_as_fallback():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _concept_dir(home, tmp, stub, pics=("<img src='x'>",))
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["concepts"] == [CONCEPT]
            assert len(_requests_for(stub, "concept-0")) == 3


def test_bad_concept_text_leaves_the_groups_intact():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            bad = _submit({"concepts": [{**CONCEPT, "why": ""}]})
            stub.script = _scoped(concepts=[bad], group_0=[G0])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert "concepts" not in saved and saved["groups"] == [{"index": 0, "html": "<p>g</p>"}]
            assert not _requests_for(stub, "concept-0")


def test_a_concept_picture_is_taken_from_the_entry_with_its_own_index():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _concept_dir(home, tmp, stub)
            stub.script = _scoped(
                concepts=[_submit({"concepts": [CONCEPT]})], group_0=[G0],
                concept_0=[_submit({"concepts": [{"index": 1, "html": "<p>wrong</p>"},
                                                 {"index": 0, "html": "<p>right</p>"}]})])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert json.loads((d / "visuals.json").read_text())["concepts"][0]["html"] == "<p>right</p>"


def test_total_cap_evicts_the_biggest_picture_and_the_saved_file_reloads_clean(monkeypatch):
    import render
    monkeypatch.setattr(cw_run.visuals, "TOTAL_MAX", 15 * 1024)
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            big, small = "<p>" + "x" * 9000 + "</p>", "<p>" + "y" * 7000 + "</p>"
            stub.script = _scoped(
                concepts=[_submit({"concepts": [CONCEPT]})],
                concept_0=[_submit({"concepts": [{"index": 0, "html": big}]})],
                group_0=[_submit({"groups": [{"index": 0, "html": small}]})])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["concepts"] == [CONCEPT] and saved["groups"][0]["html"] == small
            clean, lines = render.load_visuals(d / "visuals.json", 1)
            assert clean["concepts"] == [CONCEPT] and lines == ["visuals: 2 kept, 0 dropped"]


def test_visuals_pass_skips_when_visuals_json_exists_unless_forced():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            (d / "visuals.json").write_text('{"pr": null, "groups": []}')
            stub.script = {"prose-m": [_submit({"pr": None, "groups": [{"index": 0, "html": "<p>n</p>"}]})]}
            assert not cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert stub.count("prose-m") == 0
            assert cw_store.read_meta(d)["steps"]["visuals"]["status"] == "skipped"
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None, force=True)
            assert json.loads((d / "visuals.json").read_text())["groups"][0]["html"] == "<p>n</p>"


def test_visuals_pass_runs_without_symbols_when_there_are_groups():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False)
            stub.script = {"prose-m": [_submit({"pr": None, "groups": [{"index": 0, "html": "<p>n</p>"}]})]}
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert "symbols (id" not in _system_text(stub.requests[0])
            assert "0 | Core | the change | foo.py" in _system_text(stub.requests[0])


def _two_group_dir(home, tmp, stub):
    d, meta = _visuals_dir(home, tmp, stub)
    analysis = json.loads((d / "analysis.json").read_text())
    analysis["groups"].append({"title": "Edge", "why": "w", "paths": ["foo.py"]})
    (d / "analysis.json").write_text(json.dumps(analysis))
    return d, meta


def _group(i):
    return _submit({"groups": [{"index": i, "html": f"<p>g{i}</p>"}]})


def test_visuals_groups_are_authored_in_parallel_calls_and_merged():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}, delay=0.2) as stub:
            d, meta = _two_group_dir(home, tmp, stub)
            stub.script = _scoped(overview=[_submit({"overview": _overview()})],
                                  group_0=[_group(0)], group_1=[_group(1)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert stub.peak_in_flight == 3  # the first call runs alone
            saved = json.loads((d / "visuals.json").read_text())
            assert set(saved) == {"overview", "pr", "groups"} and saved["overview"]["title"] == "Foo changes"
            assert saved["groups"] == [{"index": 0, "html": "<p>g0</p>"}, {"index": 1, "html": "<p>g1</p>"}]
            assert {p.name for p in (d / "runs").glob("visuals-*")} == {
                "visuals-concepts-1.json", "visuals-overview-1.json", "visuals-group-0-1.json",
                "visuals-group-1-1.json"}
            assert cw_store.read_meta(d)["usage"]["prose"]["calls"] == 4


def test_a_failing_group_is_dropped_and_the_rest_still_written():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _two_group_dir(home, tmp, stub)
            stub.script = _scoped(overview=[_submit({"overview": _overview()})], group_0=[_group(0)],
                                  group_1=[_submit({"groups": [{"index": 1, "html": "<img src='x'>"}]})])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert saved["groups"] == [{"index": 0, "html": "<p>g0</p>"}] and saved["overview"]
            assert cw_store.read_meta(d)["steps"]["visuals"]["status"] == "ok"


def test_a_group_call_that_errors_does_not_fail_the_others():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _two_group_dir(home, tmp, stub)
            stub.script = _scoped(overview=[_submit({"overview": _overview()})], group_0=[_group(0)],
                                  group_1=[cw_testlib.http_error(400, "nope")])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert [g["index"] for g in json.loads((d / "visuals.json").read_text())["groups"]] == [0]
            assert "nope" in json.loads((d / "runs" / "visuals-group-1-1.json").read_text())["error"]


def test_visuals_group_call_must_submit_its_own_index():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False)
            stub.script = _scoped(group_0=[_group(5), _group(0)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert "no picture for group 0" in _tool_msgs(_requests_for(stub, "group-0")[1])[-1]
            assert json.loads((d / "visuals.json").read_text())["groups"][0]["html"] == "<p>g0</p>"


def test_visuals_llm_error_marks_the_step_failed_and_never_raises():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            stub.script = {"prose-m": [cw_testlib.http_error(400, "nope")]}
            assert not cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert not (d / "visuals.json").exists()
            assert cw_store.read_meta(d)["steps"]["visuals"]["status"] == "failed"


def test_visuals_pass_runs_after_symdelta_joined_and_a_failed_pass_leaves_the_run_done(monkeypatch):
    order = []
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        with cw_testlib.StubLLM({}) as stub:
            cw_testlib.write_config(home, {"p": stub.profile("prose-m")}, {"analysis": "p", "prose": "p"},
                                    small_diff_lines=1000000, batch_max_lines=1)
            d, meta, _reused = cw_run.prepare_walkthrough({
                "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t"})
            seed = json.loads((d / "batches" / "fragment-1.seed.json").read_text())
            files = [{"path": f["path"], "role": "r",
                      "hunks": [{"header": h["header"], "note": "n"} for h in f["hunks"]]}
                     for f in seed["files"]]
            stub.script = {"prose-m": [cw_testlib.tool_call("submit_analysis", {
                "files": files, "overview": "o", "verdict": "v"})]}

            def slow_symdelta(d_, meta_, on_event):
                threading.Event().wait(0.3)
                order.append("symdelta")

            def failing_visuals(d_, meta_, config, on_event, force=False):
                order.append("visuals")
                return False

            monkeypatch.setattr(cw_run, "_run_symdelta", slow_symdelta)
            monkeypatch.setattr(cw_run, "_run_visuals", failing_visuals)
            monkeypatch.setattr(cw_run, "_final_build", lambda *a, **k: True)
            assert cw_run.run(d) == "done"
            assert cw_store.read_meta(d)["elapsed_ms"] >= 0
        assert order == ["symdelta", "visuals"]


def test_visuals_error_inside_the_pass_leaves_the_run_done(monkeypatch):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            monkeypatch.setattr(cw_run, "_visuals_shared_text", lambda *a: 1 / 0)
            assert not cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert cw_store.read_meta(d)["steps"]["visuals"]["status"] == "failed"


def test_submit_tools_no_longer_take_visuals():
    for tool in (cw_run._prose_submit_tool(), cw_run._analysis_submit_tool()):
        assert "visuals" not in tool["function"]["parameters"]["properties"]
    assert "visuals" in cw_run.STEPS and cw_run.STEPS.index("visuals") == cw_run.STEPS.index("symdelta") + 1


@pytest.mark.parametrize("route, small_diff_lines, generic", [
    ("small", 1000000, "small route failed the fragment gate"),
    ("fanout", 0, "batch 1 failed the fragment gate"),
])
def test_llm_error_reaches_run_failure(route, small_diff_lines, generic):
    cw_testlib.require_posix()
    # Regression for the real run that failed with the misleading generic "failed the fragment
    # gate" / re-run remedy while the actual cause (a bad model -> 403) only lived in
    # runs/prose-1.json. No gate problems are ever produced here (and no escalate role exists for
    # the fanout batch), so the run must carry the LLMError's own message and remedy out through
    # meta.json instead of the generic wording.
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        always_403 = cw_testlib.claude_result(
            is_error=True,
            result="Failed to authenticate. API Error: 403 team not allowed to access model sonnet",
            api_error_status=403,
        )
        with cw_testlib.fake_claude(tmp, {"sonnet": [always_403] * 10}):
            cw_testlib.write_config(
                home, {"p": {"kind": "claude-code", "model": "sonnet"}}, {"analysis": "p", "prose": "p"},
                small_diff_lines=small_diff_lines, batch_max_lines=1,
            )
            d, meta, _reused = cw_run.prepare_walkthrough({
                "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t",
            })
            assert meta["route"] == route
            status = cw_run.run(d)
        assert status == "failed"
        saved = json.loads((d / "meta.json").read_text())
        assert saved["status"] == "failed"
        assert "403" in saved["error"]
        assert saved["error"] != generic
        trace, = (d / "build-history").glob("*.json")
        assert cw_store.read_json(trace)["status"] == "failed"
        assert saved["remedy"] == cw_llm._CLAUDE_AUTH_REMEDY


# ---------------------------------------------------------------------------
# classifier and routing
# ---------------------------------------------------------------------------

def test_classify_prose_floor_file_fatal():
    diff_paths = {"a.py", "b.py"}
    assert cw_run._classify("missing top-level key: overview", diff_paths)[0] == "prose"
    assert cw_run._classify("overview is empty", diff_paths)[0] == "prose"
    assert cw_run._classify("verdict is empty", diff_paths)[0] == "prose"
    assert cw_run._classify("files must be a list", diff_paths)[0] == "prose"
    assert cw_run._classify("groups must be a list", diff_paths)[0] == "prose"
    assert cw_run._classify("a.py: in both group 0 and group 1", diff_paths)[0] == "prose"
    assert cw_run._classify("3/5 hunks (60%) have an empty note, above the 80% floor", diff_paths)[0] == "floor"
    assert cw_run._classify("a.py: role is empty", diff_paths) == ("file", "a.py")
    assert cw_run._classify("something unexpected happened", diff_paths)[0] == "fatal"
    assert cw_run._classify("groups[0] has no title", {"groups_helper.py"})[0] == "prose"


def test_file_problem_routes_to_its_owning_batch():
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(
            tmp, {"a.py": "1\n2\n3\n", "b.py": "x\ny\nz\n"},
            {"a.py": "1\nA\n3\n", "b.py": "x\nB\nz\n"},
        )
        d, manifest = _prepare_batches(tmp, repo, base, head)
        assert len(manifest) == 2
        path_to_n = {p: n for n, entry in enumerate(manifest, 1) for p in entry["files"]}
        b_n = path_to_n["b.py"]
        a_n = path_to_n["a.py"]

        for n, entry in enumerate(manifest, 1):
            seed = json.loads(Path(entry["seed"]).read_text())
            (d / "batches" / f"fragment-{n}.json").write_text(json.dumps(_passing_fragment(seed)))
        (d / "prose.json").write_text(json.dumps({"target": "t", "overview": "", "verdict": ""}))

        b_seed = json.loads(Path(manifest[b_n - 1]["seed"]).read_text())
        fixed = {"files": [{"path": "b.py", "role": "fixed role", "hunks": b_seed["files"][0]["hunks"]}]}
        with cw_testlib.StubLLM({"fix-m": [cw_testlib.tool_call("submit_fragment", fixed)]}) as stub:
            config = _config(profiles={"a": stub.profile("fix-m")}, roles={"analysis": "a"})
            cw_run._route_and_finalize(d, {"target": "t"}, config, None, 2, manifest, ["b.py: role is empty"])
        assert stub.count("fix-m") == 1
        frag_a_after = json.loads((d / "batches" / f"fragment-{a_n}.json").read_text())
        assert frag_a_after["files"][0]["role"] == "does a thing"  # untouched by routing


# ---------------------------------------------------------------------------
# final gate failure
# ---------------------------------------------------------------------------

def test_final_gate_failure_gives_failed_status_with_gate_lines():
    with tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\n"}, {"foo.py": "a\nX\n"})
        d = Path(tmp) / "work"
        d.mkdir()
        diff_text = cw_testlib.git(repo, "diff", f"{base}...{head}")
        (d / "raw.diff").write_text(diff_text)
        (d / "analysis.json").write_text(json.dumps({"files": []}))  # missing required top-level keys
        meta = {"repo": str(repo), "base": base, "head": head, "slug": "t", "paths": [], "explain": False}
        events = []
        ok = cw_run._final_build(d, meta, {}, lambda ev, data: events.append((ev, data)))
        assert ok is False
        saved = json.loads((d / "meta.json").read_text())
        assert saved["status"] == "failed"
        assert saved["gate"]
        assert saved["remedy"]
        # run() returns "failed" here without raising, so the step/run/failed event -- the
        # one SSE consumers watch to learn the run has ended -- must come from _final_build
        # itself, or it never fires at all.
        run_events = [data for ev, data in events if ev == "step" and data.get("name") == "run"]
        assert run_events and run_events[-1]["status"] == "failed"


# ---------------------------------------------------------------------------
# tool roots
# ---------------------------------------------------------------------------

def test_safe_path_refuses_every_escape():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "w"
        (d / "head").mkdir(parents=True)
        (d / "head" / "real.txt").write_text("ok")
        outside = Path(tmp) / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("nope")

        for bad in ("../../etc/passwd", "/etc/passwd", "walkthrough/../../server.json"):
            try:
                cw_run.safe_path(d, bad)
                raise AssertionError(f"expected refusal for {bad!r}")
            except cw_store.CWError:
                pass

        (d / "head" / "escape").symlink_to(outside)
        try:
            cw_run.safe_path(d, "escape/secret.txt")
            raise AssertionError("expected refusal for a symlink escaping the root")
        except cw_store.CWError:
            pass


def test_build_tools_cannot_reach_reviewer_drafts(tmp_path):
    cw_testlib.require_git()
    (tmp_path / "head").mkdir()
    (tmp_path / "users" / "7").mkdir(parents=True)
    (tmp_path / "users" / "7" / "state.json").write_text("private draft\n")
    (tmp_path / "notes.txt").write_text("private draft of the build\n")
    _tools, handlers = cw_run.read_tools(tmp_path)
    assert handlers["read_file"]({"path": "walkthrough/users/7/state.json"}).startswith("refused")
    assert handlers["list_dir"]({"path": "walkthrough/users"}).startswith("refused")
    assert handlers["grep"]({"pattern": "private draft", "path": "walkthrough"}) == "notes.txt:1:private draft of the build"


def test_grep_with_pathological_pattern_returns_within_timeout(monkeypatch):
    cw_testlib.require_git()
    monkeypatch.setattr(cw_run, "GREP_TIMEOUT", 0.3)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "w"
        d.mkdir(parents=True)
        (d / "f.txt").write_text("a" * 50000 + "!\n")
        _tools, handlers = cw_run.read_tools(d)
        assert handlers["grep"]({"pattern": "(a+)+$", "path": "walkthrough/f.txt"}) == "grep timed out"


def test_worktree_reads_a_file_at_head_not_the_dirty_working_tree():
    with tempfile.TemporaryDirectory() as tmp:
        repo, _base, head = cw_testlib.make_repo(tmp, {"foo.py": "committed\n"}, {"foo.py": "committed\nmore\n"})
        (repo / "foo.py").write_text("DIRTY UNCOMMITTED\n")
        d = Path(tmp) / "w"
        d.mkdir()
        cw_run.add_worktree(str(repo), head, d / "head")
        _tools, handlers = cw_run.read_tools(d)
        result = handlers["read_file"]({"path": "foo.py"})
        assert "DIRTY" not in result
        assert "committed" in result


# ---------------------------------------------------------------------------
# prepare_walkthrough
# ---------------------------------------------------------------------------

def test_no_backend_configured_raises_cwerror_with_remedy():
    with cw_testlib.temp_home(), tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\n"}, {"foo.py": "b\n"})
        try:
            cw_run.prepare_walkthrough({"repo": str(repo), "base": base, "head": head,
                                         "target": "main...HEAD", "slug": "t"})
            raise AssertionError("expected CWError")
        except cw_store.CWError as e:
            assert e.remedy


def test_pr_target_gives_cwerror():
    # Phase 3: a PR target no longer refuses outright, but it still needs a GitHub origin to
    # compute gh_repo from -- this repo has none, so it fails the same way a non-GitHub
    # remote would (test_cw_pr.py covers the full id/sig/refresh behaviour for a real origin).
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\n"}, {"foo.py": "b\n"})
        cw_testlib.write_config(home, {"p": {"base_url": "http://x", "model": "m"}},
                                 {"analysis": "p", "prose": "p"})
        try:
            cw_run.prepare_walkthrough({"repo": str(repo), "base": base, "head": head,
                                         "target": "t", "slug": "t", "pr": 5})
            raise AssertionError("expected CWError")
        except cw_store.CWError as e:
            assert "GitHub remote" in str(e)
            assert e.remedy


def test_fresh_rebuilds_a_done_run_and_keeps_user_state():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\n"}, {"foo.py": "b\n"})
        cw_testlib.write_config(home, {"p": {"base_url": "http://127.0.0.1:1", "model": "m"}},
                                 {"analysis": "p", "prose": "p"})
        params = {"repo": str(repo), "base": base, "head": head, "target": "t", "slug": "t"}
        d, _meta, _reused = cw_run.prepare_walkthrough(params)
        cw_store.update_meta(d, lambda m: m.update({"status": "done"}))
        gone = ("analysis.json", "visuals.json")
        kept = ("qa.jsonl", "page-notes.json", "threads.json", "state.json")
        for name in gone + kept:
            (d / name).write_text("{}")
        (d / "turns").mkdir(exist_ok=True)
        (d / "turns" / "1.json").write_text("{}")

        _d, _meta, reused = cw_run.prepare_walkthrough(params)
        assert reused is True
        assert all((d / name).exists() for name in gone)

        _d, meta, reused = cw_run.prepare_walkthrough({**params, "fresh": True})
        assert reused is True
        assert meta["status"] == "building"
        assert not any((d / name).exists() for name in gone)
        assert all((d / name).exists() for name in kept)
        assert (d / "turns" / "1.json").exists()


def test_reuse_keeps_a_passing_fragment_at_the_same_sig_a_new_head_clears_it():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, _head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\n"}, {"foo.py": "a\nX\n"})
        cw_testlib.write_config(home, {"p": {"base_url": "http://127.0.0.1:1", "model": "m"}},
                                 {"analysis": "p", "prose": "p"}, small_diff_lines=0, batch_max_lines=1)
        # target is a fixed label, independent of base/head, so the same walkthrough id is used
        # even after head moves (a real daemon resolves base/head from the agent's refs each call).
        params = {"repo": str(repo), "base": base, "head": "HEAD", "target": "main...HEAD", "slug": "t"}

        d, _meta, reused = cw_run.prepare_walkthrough(params)
        assert reused is False
        seed = json.loads((d / "batches" / "fragment-1.seed.json").read_text())
        frag = _passing_fragment(seed)
        (d / "batches" / "fragment-1.json").write_text(json.dumps(frag))
        cw_store.update_meta(d, lambda m: m.update({"status": "failed", "batches_done": [1]}))

        d2, _meta2, reused2 = cw_run.prepare_walkthrough(params)
        assert reused2 is True
        assert d2 == d
        assert json.loads((d2 / "batches" / "fragment-1.json").read_text()) == frag

        manifest = cw_store.read_json(d / "batches" / "manifest.json")
        config = _config(profiles={name: {"model": name, "base_url": "http://localhost"}
                                   for name in ("primary", "fallback", "other")},
                         roles={"analysis": "primary", "escalate": "fallback"})
        keys = cw_run._step_keys(d, _meta2, config)
        cw_run._checkpoint_batches(d, manifest, keys)
        saved = cw_run._step_keys(d, _meta2, cw_store.load_config())
        saved.update(notes=[saved["notes"]], escalate="old-fallback")
        cw_store.update_meta(d, lambda m: m.update(status="interrupted", step_keys=saved))
        _, retry_meta, _ = cw_run.prepare_walkthrough(params)
        assert not retry_meta["batches_done"] and not (d / "batches" / "fragment-1.json").exists()
        config["roles"]["escalate"] = "other"
        cw_run._resume_batches(d, manifest, cw_run._step_keys(d, _meta2, config))
        assert not (d / "batches" / "fragment-1.json").exists()
        cw_store.write_json(d / "batches" / "fragment-1.json", frag)
        cw_run._checkpoint_batches(d, manifest, keys)
        (d / "batches" / "fragment-1.json").unlink()
        cw_run._resume_batches(d, manifest, keys)
        assert cw_store.read_json(d / "batches" / "fragment-1.json") == frag
        cw_run._checkpoint_batches(d, manifest, keys)

        (repo / "foo.py").write_text("a\nY\n")
        cw_testlib.git(repo, "add", "-A")
        cw_testlib.git(repo, "commit", "-q", "--amend", "-m", "head2")

        d3, _meta3, _reused3 = cw_run.prepare_walkthrough(params)
        assert d3 == d
        cw_run._resume_batches(d, cw_store.read_json(d / "batches" / "manifest.json"), keys)
        assert not (d3 / "batches" / "fragment-1.json").exists()


@pytest.mark.parametrize("out,rc,expected", [("abc\n", 0, True), ("zzz\n", 0, False), ("abc\n", 1, False)])
def test_head_on_github_needs_gh_to_confirm_the_head_oid(monkeypatch, out, rc, expected):
    monkeypatch.setattr(cw_run, "_gh", lambda meta, args, **kw: types.SimpleNamespace(returncode=rc, stdout=out))
    assert cw_run._head_on_github({"pr": 5, "gh_repo": "o/r", "head": "abc"}) is expected


NULL_SYMDELTA = {"language": None, "reason": "no go toolchain", "remedy": "install go"}


def _calls_run(symdelta, groups=False):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False, groups=True)
            (d / "symdelta.json").write_text(json.dumps(symdelta))
            (d / "symdelta.model.json").write_text("stale")
            pic = [{"index": 0, "html": "<p>g</p>"}]
            bad = {"groups": pic, "calls": [{"from": "foo.py:nope", "to": "foo.py:X", "state": "new"}]}
            good = {"groups": pic, "calls": [{"from": "foo.py:X", "to": "foo.py:b", "state": "new"},
                                            {"from": "foo.py:b", "to": "foo.py:X", "state": "gone"}]}
            stub.script = _scoped(overview=[_submit(bad), _submit(good)], group_0=[_submit({"groups": pic})])
            ran = cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            model = d / "symdelta.model.json"
            return (model.read_text() if model.exists() else None), stub, ran


def test_null_language_asks_for_calls_and_writes_model_symdelta():
    model, stub, ran = _calls_run(NULL_SYMDELTA)
    assert ran
    first = _requests_for(stub, "overview")[0]
    assert "calls" in first["tools"][-1]["function"]["parameters"]["properties"]
    assert "also submit `calls`" in cw_testlib.last_user_text(first)
    group = _requests_for(stub, "group-0")[0]
    assert "also submit `calls`" not in cw_testlib.last_user_text(group)
    # every picture call sends the same system text and tools, so they share a prompt cache
    assert len({json.dumps([_system_text(r), r["tools"]]) for r in stub.requests}) == 1
    gate = _tool_msgs(_requests_for(stub, "overview")[1])[-1]
    assert "calls[0].from: foo.py:nope not in diff" in gate
    saved = json.loads(model)
    assert saved["resolver"] == "model" and saved["language"] == "model"
    assert saved["reason"] == "no go toolchain" and saved["moved"] == []
    assert {"target", "nodes", "edges", "presets", "counts"} <= set(saved)
    assert {n["label"] for n in saved["nodes"] if n["kind"] == "symbol"} == {"foo.X", "foo.b"}


def test_real_symdelta_never_asks_for_calls_or_writes_model_file():
    model, stub, _ran = _calls_run({"language": "python", "nodes": [
        {"id": "foo.py:X", "label": "X", "kind": "symbol", "file": "foo.py", "state": "changed"}]}, groups=True)
    assert "calls" not in stub.requests[0]["tools"][-1]["function"]["parameters"]["properties"]
    assert all("also submit `calls`" not in cw_testlib.last_user_text(r) for r in stub.requests)
    assert model is None


def test_the_first_picture_call_ends_before_the_others_start_even_when_it_fails(monkeypatch):
    events, lock = [], threading.Lock()
    real = cw_run.cw_llm.run_tools

    def run_tools(profile, messages, *a, **kw):
        scope = messages[1]["content"]
        with lock:
            first = not events
            events.append(("start", scope))
        try:
            if first:
                time.sleep(0.2)
                raise RuntimeError("boom")
            return real(profile, messages, *a, **kw)
        finally:
            with lock:
                events.append(("end", scope))

    monkeypatch.setattr(cw_run.cw_llm, "run_tools", run_tools)
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _two_group_dir(home, tmp, stub)
            stub.script = _scoped(overview=[_submit({"overview": _overview()})],
                                  group_0=[_group(0)], group_1=[_group(1)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert [kind for kind, _ in events[:2]] == ["start", "end"] and events[0][1] == events[1][1]
            assert len(events) == 8  # concepts, overview and two groups all ran


def test_glossary_defaults_to_haiku_unless_the_role_is_set():
    profiles = {"c": {"kind": "claude-code", "model": "opus"}, "o": {"base_url": "u", "model": "gpt"}}
    model = lambda roles, **kw: cw_store.role_profile(  # noqa: E731
        {"profiles": profiles, "roles": roles}, "glossary", **kw)["model"]
    assert model({"prose": "c"}) == "haiku"
    assert model({"prose": "c"}, agent={"model": "fable", "config_dir": "/x"}) == "haiku"
    assert model({"prose": "c", "glossary": "c"}) == "opus"
    assert model({"prose": "o"}) == "gpt"


def test_full_clean_keeps_lifetime_and_drops_usage():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        life = {"input": 7, "builds": {"full": 1, "incremental": 0}}
        carried = cw_run._full_clean(d, {"lifetime": life, "usage": {"prose": {}}}, d)
        assert carried == {"lifetime": life}


def test_full_clean_keeps_context_json():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "context.json").write_text("{}")
        (d / "analysis.json").write_text("{}")
        cw_run._full_clean(d, {}, d)
        assert (d / "context.json").exists() and not (d / "analysis.json").exists()


def test_render_partial_forwards_the_pr_title(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cw_run.subprocess, "run", fake_run)
    monkeypatch.setattr(cw_run.cw_store, "update_meta", lambda d, f: None)
    meta = {"repo": "r", "base": "b", "head": "h", "target": "t", "title": "Fix the widget"}
    cw_run.render_partial(Path("/x"), meta)
    assert seen["cmd"][-2:] == ["--title", "Fix the widget"]
    cw_run.render_partial(Path("/x"), {k: v for k, v in meta.items() if k != "title"})
    assert "--title" not in seen["cmd"]


def test_run_joins_the_visuals_thread_when_the_run_raises(monkeypatch):
    done = threading.Event()

    def slow_visuals(*a, **k):
        threading.Event().wait(0.3)
        done.set()
        return False

    monkeypatch.setattr(cw_run, "_run_visuals", slow_visuals)
    monkeypatch.setattr(cw_run, "_final_build", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        with cw_testlib.StubLLM({}) as stub:
            cw_testlib.write_config(home, {"p": stub.profile("prose-m")}, {"analysis": "p", "prose": "p"},
                                    small_diff_lines=1000000, batch_max_lines=1)
            d, meta, _reused = cw_run.prepare_walkthrough({
                "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t"})
            seed = json.loads((d / "batches" / "fragment-1.seed.json").read_text())
            files = [{"path": f["path"], "role": "r",
                      "hunks": [{"header": h["header"], "note": "n"} for h in f["hunks"]]} for f in seed["files"]]
            stub.script = {"prose-m": [cw_testlib.tool_call("submit_analysis", {
                "files": files, "overview": "o", "verdict": "v"})]}
            assert cw_run.run(d) == "failed"
        assert done.is_set()


def _hint_repo(tmp, message="head"):
    repo, base, head = cw_testlib.make_repo(tmp, {"a.txt": "1\n"}, {"a.txt": "2\n"})
    if message != "head":
        cw_testlib.git(repo, "commit", "-q", "--amend", "-m", message)
        head = cw_testlib.git(repo, "rev-parse", "HEAD").strip()
    return {"repo": str(repo), "base": base, "head": head, "head_ref": head}


def test_ticket_key_in_a_lowercase_branch_but_not_a_version():
    assert cw_run._ticket_key("feat/ai-915-fix", ignore_case=True) == "AI-915"
    assert cw_run._ticket_key("release/v2-3", ignore_case=True) is None
    assert cw_run._ticket_key("fixes ai-915") is None


def test_ticket_hint_comes_from_the_branch_name_without_a_ref_to_it():
    with tempfile.TemporaryDirectory() as tmp:
        meta = _hint_repo(tmp)
        cw_testlib.git(meta["repo"], "branch", "feature/TD-218-peer-review")

        assert cw_run.detect_ticket_hint(meta) == {"key": "TD-218", "found_in": "branch"}


def test_ticket_hint_falls_back_to_pr_text_then_commits_and_skips_lookalikes(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        meta = _hint_repo(tmp, "fix: decode UTF-8 with AES-256 (OPS-7)\n\nFixes #44")
        assert cw_run.detect_ticket_hint(meta) == {"key": "OPS-7", "found_in": "commit"}

        meta["pr"], meta["gh_repo"] = 5, "o/r"
        body = {"title": "t", "body": "Closes o/r#12"}
        monkeypatch.setattr(cw_run, "_gh", lambda m, args, **kw: types.SimpleNamespace(
            returncode=0, stdout=json.dumps(body)))
        assert cw_run.detect_ticket_hint(meta) == {"key": "OPS-7", "found_in": "commit"}
        meta["head_ref"] = "main"
        assert cw_run.detect_ticket_hint({**meta, "title": "ABC-1 PROJ-2 renamed"}) == {
            "key": "OPS-7", "found_in": "commit"}
        body["title"] = "RB-9 renamed"
        assert cw_run.detect_ticket_hint(meta) == {"key": "RB-9", "found_in": "pr_body"}


def test_ticket_hint_takes_a_repo_ref_before_a_closing_bare_number_and_ignores_stray_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        meta = _hint_repo(tmp, "chore: bump (#44)\n\nsee #45")
        assert cw_run.detect_ticket_hint(meta) is None
        cw_testlib.git(meta["repo"], "commit", "-q", "--amend", "-m", "chore: bump\n\nResolves #45")
        meta["head"] = cw_testlib.git(meta["repo"], "rev-parse", "HEAD").strip()
        assert cw_run.detect_ticket_hint(meta) == {"key": "#45", "found_in": "commit"}
        assert cw_run._ticket_gh_ref("Fixes #1 and o/r#2", bare=True) == "o/r#2"


def test_ticket_hint_thread_stores_the_hint_renders_once_and_clears_a_stale_one(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        meta = _hint_repo(tmp)
        d = Path(tmp) / "work"
        d.mkdir()
        cw_store.write_json(d / "meta.json", meta)
        renders = []
        renderer = types.SimpleNamespace(request=lambda: renders.append(1))
        monkeypatch.setattr(cw_run, "detect_ticket_hint", lambda m: {"key": "TD-1", "found_in": "branch"})

        cw_run._apply_ticket_hint(d, meta, renderer)
        assert cw_store.read_meta(d)["ticket_hint"]["key"] == "TD-1" and renders == []
        (d / "raw.diff").write_text("x")
        monkeypatch.setattr(cw_run, "detect_ticket_hint", lambda m: {"key": "TD-2", "found_in": "branch"})
        cw_run._apply_ticket_hint(d, meta, renderer)
        cw_run._apply_ticket_hint(d, meta, renderer)
        assert cw_store.read_meta(d)["ticket_hint"]["key"] == "TD-2" and len(renders) == 1

        meta_at = cw_store.read_meta(d)["ticket_hint"]["at"]
        threading.Event().wait(0.02)
        cw_run._apply_ticket_hint(d, meta, renderer)
        assert cw_store.read_meta(d)["ticket_hint"]["at"] > meta_at and len(renders) == 1

        renderer.closed = True
        monkeypatch.setattr(cw_run, "detect_ticket_hint", lambda m: {"key": "TD-3", "found_in": "branch"})
        cw_run._apply_ticket_hint(d, meta, renderer)
        assert cw_store.read_meta(d)["ticket_hint"]["key"] == "TD-3" and len(renders) == 1
        renderer.closed = False

        monkeypatch.setattr(cw_run, "detect_ticket_hint", lambda m: 1 / 0)
        cw_run._apply_ticket_hint(d, meta, renderer)
        assert "ticket_hint" not in cw_store.read_meta(d) and len(renders) == 2


def test_partial_renders_never_run_at_the_same_time(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        d, meta = Path(tmp), {"repo": "r", "base": "b", "head": "h", "target": "t", "ticket_hint": {"key": "A-1"}}
        cw_store.write_json(d / "meta.json", meta)
        active, peak, args_seen = [], [], []

        def fake_run(cmd, **kw):
            active.append(1)
            peak.append(len(active))
            args_seen.append(cmd)
            threading.Event().wait(0.05)
            active.pop()
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(cw_run.subprocess, "run", fake_run)
        threads = [threading.Thread(target=cw_run.render_partial, args=(d, meta)) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]

        assert max(peak) == 1 and all("--ticket-hint" in c for c in args_seen)


def test_ticket_hint_is_none_without_a_reference_or_in_explain_mode():
    with tempfile.TemporaryDirectory() as tmp:
        meta = _hint_repo(tmp, "fix: decode UTF-8")

        assert cw_run.detect_ticket_hint(meta) is None
        assert cw_run.detect_ticket_hint({**meta, "explain": True, "head_ref": "TD-1"}) is None



def test_agent_gh_token_is_the_repo_accounts_token(tmp_path):
    # The agent's worktree sits outside the repo and Full turns hide the keyring, so the
    # daemon resolves the repo's gh account itself and hands its token over.
    with cw_testlib.fake_gh(tmp_path, viewer="ozone-me"):
        assert cw_run.agent_gh_token({"repo": str(tmp_path)}) == "tok-ozone-me"
    with cw_testlib.fake_gh(tmp_path, fail_ops=["viewer"]):
        assert cw_run.agent_gh_token({"repo": str(tmp_path)}) is None
    assert cw_run.agent_gh_token({}) is None


def _two_groups(d):
    a = json.loads((d / "analysis.json").read_text())
    a["groups"] = [{"title": f"G{i}", "why": "w", "paths": ["foo.py"]} for i in range(2)]
    (d / "analysis.json").write_text(json.dumps(a))


def test_visuals_pass_survives_a_call_that_raises(monkeypatch):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False)
            _two_groups(d)
            real = cw_run._write_transcript

            def flaky(d_, role, *a, **k):
                if role == "visuals-group-0":
                    raise OSError("disk full")
                return real(d_, role, *a, **k)
            monkeypatch.setattr(cw_run, "_write_transcript", flaky)
            g = lambda i: _submit({"groups": [{"index": i, "html": "<p>g</p>"}]})
            stub.script = _scoped(group_0=[g(0)], group_1=[g(1)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert [x["index"] for x in saved["groups"]] == [1]
            assert any("disk full" in x for x in cw_store.read_meta(d)["steps"]["visuals"]["lines"])


def test_visuals_pass_reapplies_the_total_cap_across_groups(monkeypatch):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False)
            _two_groups(d)
            monkeypatch.setattr(cw_run.visuals, "TOTAL_MAX", 12)
            g = lambda i: _submit({"groups": [{"index": i, "html": "<p>g</p>"}]})
            stub.script = _scoped(group_0=[g(0)], group_1=[g(1)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            saved = json.loads((d / "visuals.json").read_text())
            assert len(saved["groups"]) == 1
            assert any("dropped, over" in x for x in cw_store.read_meta(d)["steps"]["visuals"]["lines"])


def test_visuals_pass_notes_groups_beyond_the_max():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub, symbols=False)
            n = cw_run.visuals.MAX_GROUPS + 2
            a = json.loads((d / "analysis.json").read_text())
            a["groups"] = [{"title": f"G{i}", "why": "w", "paths": ["foo.py"]} for i in range(n)]
            (d / "analysis.json").write_text(json.dumps(a))
            stub.script = _scoped(**{f"group_{i}": [_submit({"groups": [{"index": i, "html": "<p>g</p>"}]})]
                                     for i in range(n)})
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert any("2 dropped" in x for x in cw_store.read_meta(d)["steps"]["visuals"]["lines"])


def _glossary_dir(home, tmp, stub):
    d, meta = _visuals_dir(home, tmp, stub)
    (d / "analysis.json").write_text(json.dumps({
        "target": "main...HEAD", "verdict": "v", "overview": "The Order Book now rebalances lazily.",
        "groups": [{"title": "Core", "why": "Touches the settlement lane", "paths": ["foo.py"]}],
        "files": [{"path": "foo.py", "role": "r", "hunks": [{"header": "@@", "note": "Lane drain moved"}]}]}))
    return d, meta


def test_glossary_text_is_capped_and_drops_hunk_notes_first():
    big = "x" * 40_000
    a = {"overview": "Order Book.", "verdict": "v", "groups": [{"why": "Lane"}],
         "files": [{"role": "r", "hunks": [{"note": big}, {"note": "small note"}]}]}
    text = cw_run._glossary_text(a)
    assert len(text) <= cw_run.GLOSSARY_TEXT_MAX and text.startswith("Order Book.")
    assert "Lane" in text and "xxxx" not in text and text.endswith("small note")


def test_glossary_step_writes_terms_that_occur_in_the_page_text_and_drops_the_rest():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _glossary_dir(home, tmp, stub)
            stub.script = {"prose-m": [cw_testlib.tool_call("submit_glossary", {"terms": [
                {"term": "order book", "def": "The resting orders."},
                {"term": "Settlement lane", "def": "Where trades clear."},
                {"term": "flux capacitor", "def": "Not on the page."}]})]}
            assert cw_run._run_glossary(d, meta, cw_store.load_config(), None)
            assert json.loads((d / "glossary.json").read_text()) == [
                {"term": "order book", "def": "The resting orders."},
                {"term": "Settlement lane", "def": "Where trades clear."}]
            step = cw_store.read_meta(d)["steps"]["glossary"]
            assert step["status"] == "ok" and step["lines"] == ["glossary: 1 dropped"]
            assert "Touches the settlement lane" in cw_testlib.last_user_text(stub.requests[0])
            assert (d / "runs" / "glossary-1.json").exists()
            assert not cw_run._run_glossary(d, meta, cw_store.load_config(), None)
            assert cw_store.read_meta(d)["steps"]["glossary"]["status"] == "skipped"


def test_glossary_step_passes_the_head_checkout_as_cwd(monkeypatch):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _glossary_dir(home, tmp, stub)
            seen = {}
            monkeypatch.setattr(cw_llm, "run_tools", lambda *a, **k: seen.update(k))
            cw_run._run_glossary(d, meta, cw_store.load_config(), None)
            assert seen["cwd"] == d / "head"


def test_glossary_failure_is_isolated_and_leaves_no_file(monkeypatch):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _glossary_dir(home, tmp, stub)
            monkeypatch.setattr(cw_llm, "run_tools", lambda *a, **k: 1 / 0)
            assert not cw_run._run_glossary(d, meta, cw_store.load_config(), None)
            assert not (d / "glossary.json").exists()
            step = cw_store.read_meta(d)["steps"]["glossary"]
            assert step["status"] == "failed" and "division" in step["error"]


def test_glossary_step_runs_in_parallel_with_visuals_and_a_failure_leaves_the_run_done(monkeypatch):
    barrier, reached = threading.Barrier(2), []
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        repo, base, head = cw_testlib.make_repo(tmp, {"foo.py": "a\nb\nc\n"}, {"foo.py": "a\nX\nc\n"})
        with cw_testlib.StubLLM({}) as stub:
            cw_testlib.write_config(home, {"p": stub.profile("prose-m")}, {"analysis": "p", "prose": "p"},
                                    small_diff_lines=1000000, batch_max_lines=1)
            d, meta, _reused = cw_run.prepare_walkthrough({
                "repo": str(repo), "base": base, "head": head, "target": "main...HEAD", "slug": "t"})
            seed = json.loads((d / "batches" / "fragment-1.seed.json").read_text())
            files = [{"path": f["path"], "role": "r",
                      "hunks": [{"header": h["header"], "note": "n"} for h in f["hunks"]]}
                     for f in seed["files"]]
            stub.script = {"prose-m": [cw_testlib.tool_call("submit_analysis", {
                "files": files, "overview": "o", "verdict": "v"})]}

            def fake(name):
                def step(*a, **k):
                    try:
                        barrier.wait(timeout=10)
                        reached.append(name)
                    except threading.BrokenBarrierError:
                        pass
                    return False
                return step

            monkeypatch.setattr(cw_run, "_run_visuals", fake("visuals"))
            monkeypatch.setattr(cw_run, "_run_glossary", fake("glossary"))
            monkeypatch.setattr(cw_run, "_final_build", lambda *a, **k: True)
            assert cw_run.run(d) == "done"
            assert sorted(reached) == ["glossary", "visuals"]
            first = cw_store.read_meta(d)["build_id"]
            reached.clear()
            received = time.time_ns() // 1_000_000 - 1000
            cw_store.update_meta(d, lambda m: m.update(refresh=True, pending_timing={"received_ms": received}))
            assert cw_run.run(d) == "done"
            traces = [cw_store.read_json(p) for p in sorted((d / "build-history").glob("*.json"))]
            assert len(traces) == 2 and traces[0]["build_id"] == first != traces[1]["build_id"]
            assert traces[1]["refresh"] and traces[1]["total_ms"] >= traces[1]["elapsed_ms"] + 1000
            assert traces[1]["usage"]["output"] == 0
            assert traces[0]["coverage"]["files"] == 1
            assert all(e["build_id"] == first for e in traces[0]["events"])
            assert {"settings", "checkout", "call", "plan"} <= {e["event"] for e in traces[0]["events"]}
            assert "foo.py" not in json.dumps(traces)
        assert sorted(reached) == ["glossary", "visuals"]
        assert "glossary" in cw_run.STEPS


def test_fanout_visuals_scope_groups_and_render_concepts_without_picture_calls():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}, delay=0.15) as stub:
            d, meta = _two_group_dir(home, tmp, stub)
            meta["route"] = "fanout"
            stub.script = _scoped(concepts=[_submit({"concepts": [{**CONCEPT, "before": "a<b"}]})],
                                  overview=[_submit({"overview": _overview()})],
                                  group_0=[_group(0)], group_1=[_group(1)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert stub.peak_in_flight == 4
            assert len(stub.requests) == 4
            assert "1 | Edge |" not in _system_text(_requests_for(stub, "group-0")[0])
            assert "a&lt;b" in cw_store.read_json(d / "visuals.json")["concepts"][0]["html"]
            saved = cw_store.read_meta(d)
            assert saved["steps"]["visuals"]["progress"] == {"done": 4, "total": 4}
            assert len(saved["jobs"]) == 4
            assert all(job["attempts"] == 1 for job in saved["jobs"])
            assert all(job["calls"][0]["estimated"] is False for job in saved["jobs"])


def test_fanout_keeps_overview_when_only_the_call_edges_need_repair():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp:
        with cw_testlib.StubLLM({}) as stub:
            d, meta = _visuals_dir(home, tmp, stub)
            meta["route"] = "fanout"
            cw_store.write_json(d / "symdelta.json", NULL_SYMDELTA)
            bad = {"overview": _overview(), "calls": [{"from": "foo.py:nope", "to": "foo.py:X", "state": "new"}]}
            good = {"calls": [{"from": "foo.py:X", "to": "foo.py:b", "state": "new"}]}
            stub.script = _scoped(overview=[_submit(bad), _submit(good)], group_0=[_group(0)])
            assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
            assert cw_store.read_json(d / "visuals.json")["overview"]["title"] == "Foo changes"
            assert (d / "symdelta.model.json").exists()
            assert len(_requests_for(stub, "overview")) == 2


def test_repair_only_rejected_notes_and_resume_after_rebatching(tmp_path):
    repo, base, head = cw_testlib.make_repo(tmp_path, {"a.py": "alpha_count = 1\n", "b.py": "beta_size = 1\n"},
                                           {"a.py": "alpha_count = 2\n", "b.py": "beta_size = 2\n"})
    d, manifest = _prepare_batches(tmp_path, repo, base, head, max_lines=1000)
    entry, = manifest
    fragment = _passing_fragment(cw_store.read_json(Path(entry["seed"])))
    a, b = fragment["files"]
    a["hunks"][0]["note"] = "Increase alpha_count"
    b["hunks"][0]["note"] = "Increase unrelated_value"
    corrected = {"files": [{**f, "role": "overwrite", "hunks": [
        {**f["hunks"][0], "note": "Increase beta_size"}]} for f in (a, b)]}
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("submit_fragment", x)
                                   for x in (fragment, corrected)]}) as stub:
        cfg = _config(profiles={"a": stub.profile("m")}, roles={"analysis": "a"})
        ok, result, problems, _ = cw_run._run_fragment_conversation(d, 1, entry, cfg, None, "analysis")
        assert ok, problems
        assert len(stub.requests) == 2
        retry = cw_testlib.last_user_text(stub.requests[1])
        assert "beta_size" in retry and "alpha_count" not in retry
        assert result["files"][0] == a and result["files"][1]["role"] == b["role"]
    cw_run._checkpoint_batches(d, manifest, {})
    _, split = _prepare_batches(tmp_path / "other", repo, base, head)
    cw_run._resume_batches(d, split, {})
    assert [cw_store.read_json(Path(e["fragment"]))["files"][0] for e in split] == result["files"]
    Path(split[1]["fragment"]).unlink()
    cw_run._checkpoint_batches(d, split, {})
    Path(entry["fragment"]).unlink()
    cw_run._resume_batches(d, manifest, {})
    assert list(cw_store.read_meta(d)["carry"]["1"]["keep"]) == ["b.py"]
    assert cw_store.read_json(Path(entry["seed"]))["files"][0] == a


def test_staged_visuals_reuse_finished_work(monkeypatch, tmp_path):
    with cw_testlib.temp_home() as home, cw_testlib.StubLLM({}) as stub:
        d, meta = _two_group_dir(home, tmp_path, stub)
        meta = cw_store.update_meta(d, lambda m: m.update(route="fanout", status="done", title="Change flow"))
        graph = _overview()
        del graph["title"]
        stub.script = _scoped(concepts=[_submit({"concepts": [CONCEPT]})],
                              overview=[_submit({"overview": graph})],
                              group_0=[_group(0)], group_1=[_group(1)])
        config = dict(cw_store.load_config(), initial_visual_groups=1)
        assert cw_run._run_visuals(d, meta, config, None)
        assert cw_store.read_json(d / "visuals.json")["overview"]["title"] == "Change flow"
        assert len(stub.requests) == 3 and not _requests_for(stub, "group-1")
        assert cw_testlib.tool_names(_requests_for(stub, "group-0")[0]) == ["submit_visuals"]
        monkeypatch.setattr(cw_run, "_render_page", lambda *_: types.SimpleNamespace(returncode=0))
        assert cw_run.main(["visuals", "--dir", str(d), "--remaining"]) == 0
        assert len(stub.requests) == 4 and len(_requests_for(stub, "group-1")) == 1
        assert (d / "prior" / "visuals.json").read_bytes() == (d / "visuals.json").read_bytes()
        assert [g["html"] for g in cw_store.read_json(d / "visuals.json")["groups"]] == ["<p>g0</p>", "<p>g1</p>"]


@pytest.mark.parametrize("verdict", ["Review carefully", ""])
def test_prose_last_attempt_keeps_only_valid_groups_and_checks_required_fields(tmp_path, verdict, capsys):
    repo, base, head = cw_testlib.make_repo(tmp_path, {"a.py": "one\n"}, {"a.py": "two\n"})
    d, manifest = _prepare_batches(tmp_path, repo, base, head)
    entry, = manifest
    fragment = _passing_fragment(cw_store.read_json(Path(entry["seed"])))
    fragment["files"][0]["hunks"][0]["note"] = "Replace one with two"
    cw_store.write_json(Path(entry["fragment"]), fragment)
    bad = {"overview": "Review changes", "verdict": verdict, "groups": [
        {"title": "Bad"}, {"title": "Good", "paths": ["a.py", "invented"]},
        {"title": "Duplicate", "paths": ["a.py"]}]}
    with cw_testlib.StubLLM({"m": [cw_testlib.tool_call("submit_prose", bad)] * 3}) as stub:
        cfg = _config(profiles={"a": stub.profile("m")}, roles={"prose": "a"})
        status, lines = cw_run._run_prose(d, {"target": "t"}, cfg, None, 1)
        events = [json.loads(line.split(" ", 1)[1]) for line in capsys.readouterr().err.splitlines()
                  if line.startswith("cw_validation ")]
        assert [e["submission"] for e in events if e["retry"]] == [1, 2]
        assert "invented" not in json.dumps(events)
        assert len(stub.requests) == 3
        if verdict:
            assert status == "ok", lines
            assert cw_store.read_json(d / "analysis.json")["groups"] == [{"title": "Good", "paths": ["a.py"]}]
        else:
            assert status == "failed" and "verdict is empty" in lines
            assert not (d / "analysis.json").exists()


def test_independent_routed_repairs_overlap_and_merge_in_order(tmp_path, monkeypatch):
    repo, base, head = cw_testlib.make_repo(tmp_path, {"a.py": "a", "b.py": "b"},
                                            {"a.py": "aa", "b.py": "bb"})
    d, manifest = _prepare_batches(tmp_path, repo, base, head)
    barrier = threading.Barrier(2)

    def fix(d, n, entry, *args, **kwargs):
        barrier.wait(timeout=5)
        fragment = _passing_fragment(json.loads(Path(entry["seed"]).read_text()))
        fragment["files"][0]["hunks"][0]["note"] = "Double the original letter"
        cw_store.write_json(d / "batches" / f"fragment-{n}.json", fragment)
        return True, fragment, [], None

    monkeypatch.setattr(cw_run, "_run_fragment_conversation", fix)
    cw_store.write_json(d / "prose.json", {"target": "t", "overview": "o", "verdict": "v"})
    ok, problems = cw_run._route_and_finalize(d, {}, _config(max_concurrency=2), None, 2, manifest,
                                             ["b.py: role is empty", "a.py: role is empty"])
    assert ok, problems
    assert [f["path"] for f in cw_store.read_json(d / "analysis.json")["files"]] == ["a.py", "b.py"]


def test_effort_change_invalidates_only_affected_generation_keys(tmp_path):
    profile = {"kind": "claude-code", "model": "sonnet"}
    config = _config(profiles={"p": profile, "a": dict(profile)}, roles={"analysis": "a", "prose": "p"})
    before = cw_run._step_keys(tmp_path, {}, config)
    config["profiles"]["a"]["effort"] = "medium"
    after = cw_run._step_keys(tmp_path, {}, config)
    assert [k for k in before if before[k] != after[k]] == ["notes"]


@pytest.mark.parametrize("reply", ["arrow", "invented"])
def test_visual_patch_is_scoped_and_invalid_choice_falls_back(reply):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp, cw_testlib.StubLLM({}) as stub:
        d, meta = _visuals_dir(home, tmp, stub)
        meta["route"] = "fanout"
        broken = ('<svg width="100" height="50"><title>Keep this title</title>'
                  '<defs><marker id="arrow"/></defs><line marker-end="url(#arow)"/></svg>')
        graph = _overview()
        graph["edges"][0]["to"] = "missing"
        full = _scoped(overview=[_submit({"overview": graph})],
                       group_0=[_submit({"groups": [{"index": 0, "html": broken}]}), G0])

        def script(body, n):
            if body["tools"][0]["function"]["name"] == "repair_visual":
                assert len(body["tools"]) == 1
                prompt = cw_testlib.last_user_text(body)
                assert "Keep this title" not in prompt and "foo.py" not in prompt
                return cw_testlib.tool_call("repair_visual", {"id0": reply if "arow" in prompt else "b"})
            return full(body, n)

        stub.script = script
        assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
        result = cw_store.read_json(d / "visuals.json")
        assert result["overview"]["edges"][0]["to"] == "b"
        assert result["overview"]["nodes"][0]["label"] == "Caller"
        html = result["groups"][0]["html"]
        if reply == "arrow":
            assert 'marker-end="url(#cwv1-arrow)"' in html and "Keep this title" in html
            assert len(stub.requests) == 5
        else:
            assert html == "<p>g</p>" and len(stub.requests) == 6


def test_visual_local_repair_revalidates_and_never_relaxes_sanitizer():
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp, cw_testlib.StubLLM({}) as stub:
        d, meta = _two_group_dir(home, tmp, stub)
        meta["route"] = "fanout"
        raw = ('<div style="grid-gap: 4px"><svg width="100" width="100" height="50">'
               '<title>Flow &amp; state</title></svg></div>')
        def picture(i, html):
            return _submit({"groups": [{"index": i, "html": html}]})
        stub.script = _scoped(overview=[_submit({"overview": _overview()})], group_0=[picture(0, raw)],
                              group_1=[picture(1, raw.replace("<svg ", '<svg onload="bad" ')), _group(1)])
        assert cw_run._run_visuals(d, meta, cw_store.load_config(), None)
        first, second = cw_store.read_json(d / "visuals.json")["groups"]
        assert 'viewBox="0 0 100 50"' in first["html"] and 'aria-label="Flow &amp; state"' in first["html"]
        assert 'style="gap: 4px"' in first["html"] and first["html"].count('width="100"') == 1
        assert second["html"] == "<p>g1</p>"
        assert len(_requests_for(stub, "group-0")) == 1 and len(_requests_for(stub, "group-1")) == 2
