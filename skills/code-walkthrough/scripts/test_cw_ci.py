#!/usr/bin/env python3
"""CI endpoint building blocks: hosted config keys, secret pick, body check, rate limiter."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import cw_ci  # noqa: E402
import cw_store  # noqa: E402

BASE = {"public_url": "https://cw.test", "github_client_id": "cid",
        "github_client_secret_file": "/s", "pat_dir": "/p"}


def test_config_keeps_ci_secrets_with_lowercased_owners():
    out = cw_store._validate_hosted({**BASE, "ci_secret_file": "/g", "ci_owner_secret_files": {"Acme": "/a"}}, 1)
    assert (out["ci_secret_file"], out["ci_owner_secret_files"]) == ("/g", {"acme": "/a"})
    out = cw_store._validate_hosted(BASE, 1)
    assert (out["ci_secret_file"], out["ci_owner_secret_files"]) == (None, {})


@pytest.mark.parametrize("extra", [
    {"ci_secret_file": "rel/path"}, {"ci_secret_file": 5}, {"ci_secret_file": None},
    {"ci_owner_secret_files": ["/a"]}, {"ci_owner_secret_files": {"acme": "rel"}},
    {"ci_owner_secret_files": {"acme": 1}}, {"ci_owner_secret_files": {"Acme": "/a", "acme": "/b"}},
])
def test_config_rejects_bad_ci_secret_keys(extra):
    with pytest.raises(cw_store.CWError, match="ci_(owner_)?secret_file"):
        cw_store._validate_hosted({**BASE, **extra}, 1)


def _hosted(tmp_path, glob=None, owners=None):
    files = {}
    for name, text in {"g": glob, **(owners or {})}.items():
        if text is not None:
            (tmp_path / name).write_text(text)
            files[name] = str(tmp_path / name)
    return {"ci_secret_file": files.get("g"), "ci_owner_secret_files": {o: files[o] for o in (owners or {})}}


def test_secret_pick_global_override_missing_and_empty(tmp_path):
    cfg = _hosted(tmp_path, "global\n", {"acme": "own\n", "blank": "\n"})
    cfg["ci_owner_secret_files"]["gone"] = str(tmp_path / "missing")
    assert cw_ci.secret_for(cfg, "other") == "global"
    assert cw_ci.secret_for(cfg, "ACME") == "own"  # an override replaces the global secret
    assert cw_ci.secret_for(cfg, "blank") is None and cw_ci.secret_for(cfg, "gone") is None  # and never falls back
    assert cw_ci.secret_for(_hosted(tmp_path), "acme") is None
    assert cw_ci.secret_for(_hosted(tmp_path, "  \n"), "acme") is None


def test_authorized_needs_a_matching_bearer(tmp_path):
    cfg = _hosted(tmp_path, "tok\n")
    assert cw_ci.authorized("Bearer tok", cfg, "o") and cw_ci.authorized("bearer  tok", cfg, "o")
    for header in (None, "", "tok", "Bearer", "Bearer nope", "Basic tok", "Bearer tok2"):
        assert not cw_ci.authorized(header, cfg, "o"), header
    assert not cw_ci.authorized("Bearer ", _hosted(tmp_path, ""), "o")


SHA = "a" * 40


@pytest.mark.parametrize("body", [
    None, b"", b"[]", b"{", {}, {"repo": "o", "pr": 1, "head_sha": SHA}, {"repo": "o/r", "pr": 0, "head_sha": SHA},
    {"repo": "o/r", "pr": True, "head_sha": SHA}, {"repo": "o/r", "pr": "1", "head_sha": SHA},
    {"repo": "o/r", "pr": 1, "head_sha": "A" * 40}, {"repo": "o/r", "pr": 1, "head_sha": SHA[:39]},
    {"repo": "../r", "pr": 1, "head_sha": SHA},
])
def test_parse_body_rejects(body):
    raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    with pytest.raises(ValueError):
        cw_ci.parse_body(raw)


def test_parse_body_ignores_unknown_fields():
    raw = json.dumps({"repo": "o/r", "pr": 3, "head_sha": SHA, "extra": 1}).encode()
    assert cw_ci.parse_body(raw) == ("o/r", 3, SHA)


def test_rate_limit_is_per_repo_and_rolling():
    now = [0.0]
    lim = cw_ci.RateLimiter(limit=2, window=100, clock=lambda: now[0])
    assert (lim.take("o/r"), lim.take("O/R")) == (0, 0)
    assert lim.take("o/r") > 0 and lim.take("o/other") == 0
    now[0] = 99
    assert lim.take("o/r") > 0
    now[0] = 100
    assert lim.take("o/r") == 0
