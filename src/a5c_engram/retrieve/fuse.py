from __future__ import annotations

import math
import time

from a5c_engram.schema import Memory, RecallHit, RecallWeights

# Channel weight defaults — fact_key matches dominate because they are exact
# topic hits, not heuristics. Tuneable.
CHANNEL_WEIGHTS: dict[str, float] = {
    "factkey": 2.0,
    "temporal": 1.5,  # natural-language time queries are precise when they hit
    "fts": 1.0,
    "vector": 1.0,
    "hyde": 0.9,
    "raw": 0.6,
}

RRF_K = 60  # standard RRF constant


def rrf_fuse(
    by_channel: dict[str, list[Memory]],
    *,
    weights: dict[str, float] | None = None,
    k: int = RRF_K,
    top_n: int = 10,
) -> tuple[list[RecallHit], dict[str, list[RecallHit]]]:
    """Reciprocal Rank Fusion: score(d) = sum_c weight(c) / (k + rank_c(d)).

    Returns (fused top_n, per-channel hits with rank+score)."""
    weights = weights or CHANNEL_WEIGHTS

    scores: dict[str, float] = {}
    best_memory: dict[str, Memory] = {}
    channel_count: dict[str, int] = {}
    per_channel: dict[str, list[RecallHit]] = {}

    for channel, mems in by_channel.items():
        w = weights.get(channel, 1.0)
        ch_hits: list[RecallHit] = []
        seen_in_channel: set[str] = set()
        for rank, mem in enumerate(mems, start=1):
            rrf = w / (k + rank)
            scores[mem.id] = scores.get(mem.id, 0.0) + rrf
            best_memory[mem.id] = mem
            # A channel that returns the same id twice (shouldn't happen
            # but storage adapters might glitch) only counts once toward
            # cross-channel agreement.
            if mem.id not in seen_in_channel:
                channel_count[mem.id] = channel_count.get(mem.id, 0) + 1
                seen_in_channel.add(mem.id)
            ch_hits.append(RecallHit(memory=mem, channel=channel, rank=rank, score=rrf))
        per_channel[channel] = ch_hits

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    fused = [
        RecallHit(
            memory=best_memory[mid],
            channel="fused",
            rank=i + 1,
            score=s,
            channel_count=channel_count.get(mid, 1),
        )
        for i, (mid, s) in enumerate(ranked)
    ]
    return fused, per_channel


def rescore_hits(
    hits: list[RecallHit],
    weights: RecallWeights,
    *,
    now: float | None = None,
) -> list[RecallHit]:
    """Re-rank fused hits by a weighted blend of similarity, importance and
    recency. Similarity is the RRF score normalised to [0, 1] within the
    candidate set (RRF scores are rank-based, so only relative order is
    meaningful). Ties keep the original RRF order — with similarity-only
    weights the ordering is unchanged."""
    if not hits:
        return hits
    now = now if now is not None else time.time()
    max_score = max(h.score for h in hits) or 1.0
    scored: list[tuple[float, RecallHit]] = []
    for h in hits:
        sim = h.score / max_score
        raw_imp = h.memory.extra.get("importance", 0.0)
        try:
            imp = float(raw_imp) if raw_imp is not None else 0.0
        except (TypeError, ValueError):
            imp = 0.0
        age_days = max(0.0, (now - h.memory.created_at) / 86400.0)
        decay = math.exp(-age_days / weights.half_life_days)
        final = weights.similarity * sim + weights.importance * imp + weights.recency * decay
        scored.append((final, h))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [
        RecallHit(
            memory=h.memory,
            channel=h.channel,
            rank=i + 1,
            score=final,
            channel_count=h.channel_count,
        )
        for i, (final, h) in enumerate(scored)
    ]
