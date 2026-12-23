"""Querying memories by keys in the extra dict, without loading
everything into Python."""

from __future__ import annotations


def test_extra_filter_matches(profile):
    profile.remember("imported from the wiki", extra={"source": "wiki"})
    profile.remember("typed in by hand", extra={"source": "manual"})
    rows = profile.list(extra_filter={"source": "wiki"})
    assert [m.content for m in rows] == ["imported from the wiki"]


def test_extra_filter_multiple_keys_and(profile):
    profile.remember("a", extra={"source": "wiki", "lang": "en"})
    profile.remember("b", extra={"source": "wiki", "lang": "de"})
    rows = profile.list(extra_filter={"source": "wiki", "lang": "de"})
    assert [m.content for m in rows] == ["b"]


def test_extra_filter_no_match(profile):
    profile.remember("typed in by hand", extra={"source": "manual"})
    assert profile.list(extra_filter={"source": "wiki"}) == []


def test_extra_filter_numeric_value(profile):
    profile.remember("high priority note", extra={"priority": 3})
    profile.remember("low priority note", extra={"priority": 1})
    rows = profile.list(extra_filter={"priority": 3})
    assert [m.content for m in rows] == ["high priority note"]


def test_extra_filter_combines_with_type(profile):
    profile.remember("an instruction", type="instruction", extra={"source": "wiki"})
    profile.remember("a fact", type="fact", extra={"source": "wiki"})
    rows = profile.list(type="fact", extra_filter={"source": "wiki"})
    assert [m.content for m in rows] == ["a fact"]


def test_extra_filter_special_key_characters(profile):
    profile.remember("from header", extra={"content-type": "text/plain", "a.b": "yes"})
    rows = profile.list(extra_filter={"content-type": "text/plain", "a.b": "yes"})
    assert [m.content for m in rows] == ["from header"]


def test_api_list_extra_filter(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from a5c_engram.server import app as srv_module

    monkeypatch.setenv("A5C_ENGRAM_DB", str(tmp_path / "engram.db"))
    srv_module._profiles.clear()
    client = TestClient(srv_module.app)

    client.post(
        "/api/profiles/t/remember",
        json={"content": "imported from the wiki", "extra": {"source": "wiki"}},
    )
    client.post(
        "/api/profiles/t/remember",
        json={"content": "typed in by hand", "extra": {"source": "manual"}},
    )

    r = client.get("/api/profiles/t/memories", params={"extra": '{"source": "wiki"}'})
    assert r.status_code == 200
    assert [m["content"] for m in r.json()] == ["imported from the wiki"]

    r = client.get("/api/profiles/t/memories", params={"extra": "not json"})
    assert r.status_code == 400
