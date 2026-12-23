"""Recency/importance-weighted recall rescoring."""

from __future__ import annotations

import time

from a5c_engram.schema import RecallWeights

DAY = 86_400


def _backdate(profile, mem_id: str, days: float) -> None:
    conn = profile.storage._connect()
    conn.execute(
        "UPDATE memories SET created_at = ? WHERE id = ?",
        (time.time() - days * DAY, mem_id),
    )
    conn.commit()


def _setup(profile):
    """One old high-importance memory, one fresh low-importance one, both
    matching the same query."""
    old = profile.remember(
        "the backup job runs on the primary database host",
        extra={"importance": 1.0},
    )
    new = profile.remember(
        "the backup job was moved to the replica database host",
        extra={"importance": 0.0},
    )
    _backdate(profile, old.id, days=90)
    return old, new


def test_default_recall_unchanged_without_weights(profile):
    _setup(profile)
    plain = profile.recall("backup job database host")
    weighted = profile.recall("backup job database host", weights=RecallWeights())
    assert [h.memory.id for h in plain.hits] == [h.memory.id for h in weighted.hits]


def test_importance_weight_lifts_old_important_memory(profile):
    old, _new = _setup(profile)
    result = profile.recall(
        "backup job database host",
        weights=RecallWeights(similarity=0.1, importance=1.0),
    )
    assert result.hits[0].memory.id == old.id


def test_recency_weight_lifts_fresh_memory(profile):
    _old, new = _setup(profile)
    result = profile.recall(
        "backup job database host",
        weights=RecallWeights(similarity=0.1, recency=1.0, half_life_days=7),
    )
    assert result.hits[0].memory.id == new.id


def test_missing_importance_defaults_to_zero(profile):
    plain = profile.remember("rotate the tls certificates quarterly")
    boosted = profile.remember("rotate the ssh host keys quarterly", extra={"importance": 0.9})
    result = profile.recall(
        "what rotates quarterly?",
        weights=RecallWeights(similarity=0.0, importance=1.0),
    )
    ids = [h.memory.id for h in result.hits]
    assert ids.index(boosted.id) < ids.index(plain.id)


def test_weighted_scores_are_descending(profile):
    _setup(profile)
    result = profile.recall(
        "backup job database host",
        weights=RecallWeights(importance=0.5, recency=0.5),
    )
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))


def test_invalid_half_life_rejected():
    import pytest

    with pytest.raises(ValueError, match="half_life_days"):
        RecallWeights(half_life_days=0)
    with pytest.raises(ValueError, match="half_life_days"):
        RecallWeights(half_life_days=-5)


def test_non_numeric_importance_falls_back_to_zero(profile):
    profile.remember("deploy runs on tuesdays", extra={"importance": "high"})
    profile.remember("deploy runs on wednesdays", extra={"importance": None})
    result = profile.recall("deploy runs", weights=RecallWeights(similarity=0.5, importance=0.5))
    assert len(result.hits) == 2
