#!/usr/bin/env python3
"""Self-check for incremental rebuilds: what a rebuild of the same walkthrough sends to a model
after the diff moved. StubLLM records every call, so "only the changed hunk" is a number."""

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_run  # noqa: E402
import cw_store  # noqa: E402
import cw_testlib  # noqa: E402

A = "".join(f"a{i} = {i}\n" for i in range(40))
B = "".join(f"b{i} = {i}\n" for i in range(8))
A_HEAD = A.replace("a8 = 8", "a8 = 'TWO'").replace("a30 = 30", "a30 = 'THIRTY'")
B_HEAD = B.replace("b2 = 2", "b2 = 'BEE'")
ROUTES = {"small": 1_000_000, "batched": 0}
ROLES = {"analysis": "a", "prose": "p", "visuals": "v", "glossary": "g"}
GROUPS = [{"title": "A", "why": "w", "paths": ["a.py"]}, {"title": "B", "why": "w", "paths": ["b.py"]}]


CONCEPT = {"title": "Live config", "before": "Constants, redeploy to change",
           "after": "Config is read live", "why": "No deploy to tune a limit"}


class Model:
    def __init__(self):
        self.note, self.groups, self.prose_fails = "uses Alpha THIRTY DEUX WASP", GROUPS, False
        self.only_on = ""  # when set, `note` goes to this hunk alone
        self.overview, self.concepts = True, True

    def __call__(self, body, _n):
        names = cw_testlib.tool_names(body)
        user = cw_testlib.last_user_text(body)
        if "submit_glossary" in names:
            return cw_testlib.tool_call("submit_glossary", {"terms": [
                {"term": "Alpha", "def": "first"}, {"term": "Bravo", "def": "second"}]})
        if "submit_visuals" in names:
            if "Author only `concepts`" in user:
                return cw_testlib.tool_call("submit_visuals", {"concepts": [CONCEPT] if self.concepts else []})
            if "picture for concept" in user:
                return cw_testlib.tool_call("submit_visuals", {"concepts": [{"index": 0, "html": "<p>c</p>"}]})
            if "Author only group " in user:
                i = int(user.split("Author only group ", 1)[1].split(":")[0])
                system = body["messages"][0]["content"]
                path = next(p for p in ("a.py", "b.py") if f"{i} | {p[0].upper()} | w | {p}" in system)
                return cw_testlib.tool_call("submit_visuals", {"groups": [{"index": i, "html": f"<p>{path}</p>"}]})
            if not self.overview:
                return cw_testlib.tool_call("submit_visuals", {})
            return cw_testlib.tool_call("submit_visuals", {"overview": {"title": "T", "nodes": [
                {"id": "a", "label": "A", "kind": "changed", "refs": ["a.py"]},
                {"id": "b", "label": "B", "kind": "changed", "refs": ["b.py"]}],
                "edges": [{"from": "a", "to": "b", "kind": "changed"}]}})
        prose = {"overview": "Bravo overview", "verdict": "v", "groups": self.groups}
        if "submit_prose" in names:
            if self.prose_fails:
                return cw_testlib.http_error(400, "no")
            return cw_testlib.tool_call("submit_prose", prose)
        seed = cw_testlib.first_json_block(user)
        files = [{"path": f["path"], "role": "role " + f["path"],
                  "hunks": [{"header": h["header"], "note": h["note"] or (
                      self.note if self.only_on in h["header"] else "plain THIRTY DEUX WASP")} for h in f["hunks"]]}
                 for f in seed["files"]]
        if "submit_analysis" in names:
            return cw_testlib.tool_call("submit_analysis", {**prose, "files": files})
        return cw_testlib.tool_call("submit_fragment", {"files": files})


class Walk:
    def __init__(self, home, tmp, stub, route):
        self.home, self.stub, self.route = home, stub, route
        self.model = stub.script
        self.repo, self.base, _ = cw_testlib.make_repo(
            tmp, {"a.py": A, "b.py": B}, {"a.py": A_HEAD, "b.py": B_HEAD})
        self.config()

    def config(self, **models):
        models = {"a": "analysis-m", "p": "prose-m", "v": "visuals-m", "g": "glossary-m", **models}
        cw_testlib.write_config(
            self.home, {k: self.stub.profile(m) for k, m in models.items()}, ROLES,
            small_diff_lines=ROUTES[self.route], batch_max_lines=1)

    def commit(self, **files):
        for name, text in files.items():
            cw_testlib.write_file(self.repo, f"{name}.py", text)
        cw_testlib.commit_all(self.repo, "more")

    def rebase(self):
        """Same changes on a base where every line of a.py moved down."""
        head_a, head_b = (self.repo / "a.py").read_text(), (self.repo / "b.py").read_text()
        top = "".join(f"top{i} = {i}\n" for i in range(5))
        self.commit(a=top + A, b=B)
        self.base = cw_testlib.git(self.repo, "rev-parse", "HEAD").strip()
        self.commit(a=top + head_a, b=head_b)

    def build(self, status="done", **over):
        """-> (dir, meta, the requests this build made as [(tool, user text)])."""
        params = {"repo": str(self.repo), "base": self.base, "head": "HEAD", "target": "main...HEAD",
                  "slug": "t", **over}
        before = len(self.stub.requests)
        d, _, _ = cw_run.prepare_walkthrough(params)
        assert cw_run.run(d) == status, cw_store.read_meta(d)
        calls = [(next(n for n in cw_testlib.tool_names(r) if n.startswith("submit_")),
                  cw_testlib.last_user_text(r)) for r in self.stub.requests[before:]]
        return d, cw_store.read_meta(d), calls


@contextmanager
def walk(route="batched"):
    with cw_testlib.temp_home() as home, tempfile.TemporaryDirectory() as tmp, \
            cw_testlib.StubLLM(Model()) as stub:
        yield Walk(home, tmp, stub, route)


def _tools(calls):
    return sorted(tool for tool, _ in calls)


def _visuals(d):
    return {g["index"]: g["html"] for g in json.loads((d / "visuals.json").read_text())["groups"]}


def _notes(d):
    return {(f["path"], h["header"].split("@@")[1]): h["note"]
            for f in json.loads((d / "analysis.json").read_text())["files"] for h in f["hunks"]}


@pytest.mark.parametrize("route", ROUTES)
def test_one_changed_hunk_is_one_batch_call_and_one_prose_call(route):
    with walk(route) as w:
        d, first, _ = w.build()
        assert first["route"] == ("small" if route == "small" else "fanout")
        assert first["build"] == {"mode": "full", "hunks": 3, "changed": 3}
        w.model.note = "rewritten THIRTY DEUX WASP"
        w.commit(a=A_HEAD.replace("'TWO'", "'DEUX'"))
        _, meta, calls = w.build()

        fragments = [text for tool, text in calls if tool == "submit_fragment"]
        assert len(fragments) == 1 and "DEUX" in fragments[0]
        assert "THIRTY" not in fragments[0] and "BEE" not in fragments[0]
        (prose,) = [text for tool, text in calls if tool == "submit_prose"]
        assert "Previous prose" in prose and "DEUX" in prose and "THIRTY" not in prose
        assert "submit_analysis" not in _tools(calls) and "submit_glossary" not in _tools(calls)
        assert sorted(_notes(d).values()) == ["rewritten THIRTY DEUX WASP", "uses Alpha THIRTY DEUX WASP", "uses Alpha THIRTY DEUX WASP"]
        assert meta["build"] == {"mode": "incremental", "hunks": 3, "changed": 1}
        assert meta["lifetime"]["builds"] == {"full": 1, "incremental": 1}
        assert meta["lifetime"]["input"] > first["lifetime"]["input"]


@pytest.mark.parametrize("route", ROUTES)
def test_rebase_with_the_same_content_calls_no_model(route):
    with walk(route) as w:
        d, _, _ = w.build()
        pictures, notes = _visuals(d), sorted(_notes(d).values())
        w.rebase()
        _, meta, calls = w.build()
        assert calls == []
        assert meta["build"] == {"mode": "incremental", "hunks": 3, "changed": 0}
        assert _visuals(d) == pictures and sorted(_notes(d).values()) == notes
        assert json.loads((d / "glossary.json").read_text())
        assert meta["lifetime"]["builds"] == {"full": 1, "incremental": 1}


def test_a_removed_hunk_rewrites_the_file_role_and_the_prose():
    with walk() as w:
        w.build()
        w.commit(a=A_HEAD.replace("a30 = 'THIRTY'", "a30 = 30"))
        _, meta, calls = w.build()
        (fragment,) = [text for tool, text in calls if tool == "submit_fragment"]
        assert "a.py: role (previously: role a.py)" in fragment and "a.py: @@" not in fragment
        assert "\n@@ " in fragment and "'TWO'" in fragment
        (prose,) = [text for tool, text in calls if tool == "submit_prose"]
        assert "Removed hunks" in prose and "THIRTY" in prose
        assert meta["build"] == {"mode": "incremental", "hunks": 2, "changed": 0}


@pytest.mark.parametrize("change", ["most hunks", "explain", "paths", "fresh"])
def test_when_a_rebuild_is_full(change):
    with walk() as w:
        w.build()
        over = {}
        if change == "most hunks":
            w.commit(a=A_HEAD.replace("'TWO'", "1").replace("'THIRTY'", "3"))
        else:
            w.rebase()
            over = {"explain": {"explain": True}, "paths": {"paths": ["a.py", "b.py"]},
                    "fresh": {"fresh": True}}[change]
        _, meta, calls = w.build(**over)
        assert meta["build"]["mode"] == "full"
        assert _tools(calls).count("submit_fragment") >= 2
        assert meta["lifetime"]["builds"] == {"full": 2, "incremental": 0}


def test_a_failed_build_leaves_the_last_successful_one_to_start_from():
    with walk() as w:
        w.build()
        w.model.prose_fails = True
        w.commit(a=A_HEAD.replace("'TWO'", "'DEUX'"))
        _, meta, _ = w.build(status="failed")
        assert meta["lifetime"]["builds"] == {"full": 1, "incremental": 0}
        w.model.prose_fails = False
        w.commit(a=A_HEAD, b=B_HEAD.replace("'BEE'", "'WASP'"))  # a is back where the good build had it
        _, meta, calls = w.build()
        assert meta["build"] == {"mode": "incremental", "hunks": 3, "changed": 1}
        assert meta["lifetime"]["builds"] == {"full": 1, "incremental": 1}
        assert not any("THIRTY" in text for tool, text in calls if tool == "submit_fragment")


@pytest.mark.parametrize("profile,tools", [
    ("g", {"submit_glossary"}),
    ("v", {"submit_visuals"}),
    ("a", {"submit_fragment"}),
])
def test_a_changed_model_redoes_only_its_step(profile, tools):
    with walk() as w:
        w.build()
        w.config(**{profile: "other-m"})
        w.rebase()
        _, meta, calls = w.build()
        assert meta["build"]["mode"] == "incremental" and set(_tools(calls)) == tools


def test_a_changed_prompt_redoes_only_its_step(monkeypatch):
    with walk() as w:
        w.build()
        real = Path.read_text
        monkeypatch.setattr(Path, "read_text", lambda p, *a, **kw: real(p, *a, **kw) + (
            "\nchanged" if p.name == "glossary.md" else ""))
        w.rebase()
        _, _, calls = w.build()
        assert _tools(calls) == ["submit_glossary"]


def test_group_pictures_are_kept_moved_or_redone():
    with walk() as w:
        d, _, _ = w.build()
        assert _visuals(d) == {0: "<p>a.py</p>", 1: "<p>b.py</p>"}
        w.model.groups = GROUPS[::-1]
        w.commit(b=B_HEAD.replace("'BEE'", "'WASP'"))
        _, _, calls = w.build()
        drawn = [text for tool, text in calls if tool == "submit_visuals" and "Author only group" in text]
        assert len(drawn) == 1 and "group 0:" in drawn[0]  # b.py changed; a.py's picture only moved
        assert _visuals(d) == {0: "<p>b.py</p>", 1: "<p>a.py</p>"}


def test_carried_glossary_drops_terms_that_left_the_page():
    with walk() as w:
        w.model.only_on = "@@ -28,"  # only the a30 hunk's note names Alpha
        d, _, _ = w.build()
        assert [t["term"] for t in json.loads((d / "glossary.json").read_text())] == ["Alpha", "Bravo"]
        w.commit(a=A_HEAD.replace("a30 = 'THIRTY'", "a30 = 30"))
        _, _, calls = w.build()
        assert "submit_glossary" not in _tools(calls)
        assert [t["term"] for t in json.loads((d / "glossary.json").read_text())] == ["Bravo"]


@pytest.mark.parametrize("missing", ["overview", "concepts"])
def test_a_picture_the_last_build_lacks_is_authored_again(missing):
    with walk() as w:
        setattr(w.model, missing, False)
        d, _, _ = w.build()
        setattr(w.model, missing, True)
        w.rebase()
        _, _, calls = w.build()
        wanted = "Author only the overview" if missing == "overview" else "Author only `concepts`"
        assert any(wanted in text for _, text in calls) and not any("Author only group" in t for _, t in calls)
        assert json.loads((d / "visuals.json").read_text())[missing]


@pytest.mark.parametrize("change", ["added", "changed"])
def test_a_file_without_hunks_is_not_invisible(change):
    with walk() as w:
        blob = w.repo / "logo.bin"
        if change == "changed":
            blob.write_bytes(b"\0one")
            cw_testlib.commit_all(w.repo, "bin")
        w.build()
        blob.write_bytes(b"\0two")
        cw_testlib.commit_all(w.repo, "bin")
        _, meta, calls = w.build()
        assert meta["build"]["mode"] == "incremental"
        assert any("logo.bin: role" in text for tool, text in calls if tool == "submit_fragment")
        assert "submit_prose" in _tools(calls)


@pytest.mark.parametrize("changed_model", ["a", "p"])
def test_small_route_notes_survive_until_a_model_that_wrote_them_changes(changed_model):
    with walk("small") as w:
        w.build()
        w.rebase()
        _, _, calls = w.build()
        assert calls == []
        w.commit(b=(w.repo / "b.py").read_text().replace("'BEE'", "'WASP'"))
        _, _, calls = w.build()
        assert not any("THIRTY" in text for tool, text in calls if tool == "submit_fragment")
        w.config(**{changed_model: "other-m"})  # the page now has notes from both
        w.commit(b=(w.repo / "b.py").read_text().replace("'WASP'", "'DEUX'"))
        _, _, calls = w.build()
        assert any("THIRTY" in text for tool, text in calls if tool == "submit_fragment")


def test_a_broken_optional_profile_fails_only_its_step():
    with walk() as w:
        cw_testlib.write_config(
            w.home, {"a": w.stub.profile("analysis-m"), "p": w.stub.profile("prose-m"), "bad": {"kind": "nope"}},
            {**ROLES, "visuals": "bad", "glossary": "bad"}, small_diff_lines=0, batch_max_lines=1)
        d, meta, _ = w.build()
        assert not (d / "visuals.json").exists() and not (d / "glossary.json").exists()
        assert {meta["steps"][s]["status"] for s in ("visuals", "glossary")} == {"failed"}
        w.rebase()
        w.build()
