"""expires_at must actually expire things: hidden from recall and list,
removed by prune()."""

from __future__ import annotations

import time

from a5c_engram.schema import MemoryType


def _past() -> float:
    return time.time() - 60


def _future() -> float:
    return time.time() + 3600


def test_expired_memory_hidden_from_list(profile):
    profile.remember("temporary access token rotates", expires_at=_past())
    profile.remember("permanent architecture note", expires_at=None)
    rows = profile.list()
    assert [m.content for m in rows] == ["permanent architecture note"]


def test_expired_memory_visible_with_include_expired(profile):
    profile.remember("temporary access token rotates", expires_at=_past())
    rows = profile.list(include_expired=True)
    assert len(rows) == 1


def test_unexpired_memory_still_listed(profile):
    profile.remember("valid until next hour", expires_at=_future())
    assert len(profile.list()) == 1


def test_expired_memory_hidden_from_fts(profile):
    profile.remember("the staging cluster uses kubernetes", expires_at=_past())
    hits = profile.storage.search_fts("test", "kubernetes")
    assert hits == []


def test_expired_memory_hidden_from_vector(profile):
    m = profile.remember("the staging cluster uses kubernetes", expires_at=_past())
    qvec = profile.embedder.embed("the staging cluster uses kubernetes")
    hits = profile.storage.search_vector("test", qvec)
    assert all(h.id != m.id for h in hits)


def test_expired_memory_hidden_from_temporal(profile):
    profile.remember("ran the migration script", type=MemoryType.EVENT, expires_at=_past())
    now = time.time()
    hits = profile.storage.search_temporal("test", now - 3600, now + 1)
    assert hits == []


def test_expired_factkey_returns_none(profile):
    profile.remember("editor is vim", topic="editor", expires_at=_past())
    assert profile.storage.latest_for_factkey("test", "editor") is None


def test_recall_excludes_expired(profile):
    profile.remember("the staging cluster uses kubernetes", expires_at=_past())
    profile.remember("the production cluster uses kubernetes")
    result = profile.recall("kubernetes cluster", use_hyde=False)
    contents = [h.memory.content for h in result.hits]
    assert contents == ["the production cluster uses kubernetes"]


def test_prune_removes_expired_and_returns_count(profile):
    profile.remember("temp one", expires_at=_past())
    profile.remember("temp two", expires_at=_past())
    profile.remember("keeper note", expires_at=None)
    removed = profile.prune()
    assert removed == 2
    rows = profile.list(include_expired=True)
    assert [m.content for m in rows] == ["keeper note"]


def test_prune_noop_when_nothing_expired(profile):
    profile.remember("keeper note")
    assert profile.prune() == 0
