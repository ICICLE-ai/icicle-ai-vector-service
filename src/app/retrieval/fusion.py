"""Reciprocal Rank Fusion, for stores without server-side fusion."""

from __future__ import annotations

from typing import Sequence

from ..domain.models import StoredPoint

RRF_K = 60


def rrf(rankings: Sequence[Sequence[StoredPoint]], limit: int, k: int = RRF_K) -> list[StoredPoint]:
    """Score each point by ``sum(1 / (k + rank))`` across rankings (rank from 1)."""
    scores: dict[str, float] = {}
    points: dict[str, StoredPoint] = {}
    for ranking in rankings:
        for rank, point in enumerate(ranking, start=1):
            scores[point.id] = scores.get(point.id, 0.0) + 1.0 / (k + rank)
            points.setdefault(point.id, point)
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
    return [
        StoredPoint(id=i, payload=points[i].payload, score=scores[i], dense=points[i].dense)
        for i in ordered
    ]
