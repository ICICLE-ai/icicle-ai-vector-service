"""Vector-space reranking (MMR, exact cosine) with NumPy. No model, no query text."""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np


def cosine_sim(vec_a: list[float], vec_b: list[float]) -> float:
    """Cosine similarity of two vectors."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=False):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (sqrt(norm_a) * sqrt(norm_b))


def _embedding_matrix(candidates: list[dict[str, Any]]) -> np.ndarray | None:
    """Stack embeddings into (n, dim) float32; None if missing or ragged."""
    vectors = [candidate.get("embedding") or [] for candidate in candidates]
    widths = {len(v) for v in vectors}
    if len(widths) != 1 or widths == {0}:
        return None
    return np.asarray(vectors, dtype=np.float32)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Row-normalise so a dot product is the cosine."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # A zero vector has no direction; leave it at zero rather than dividing by 0,
    # which matches cosine_sim() returning 0.0 for that case.
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)


def _finalise(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip vectors before results leave the service."""
    for item in items:
        item.pop("embedding", None)
    return items


def mmr_rerank(
    candidates: list[dict[str, Any]],
    query_embedding: list[float],
    top_k: int,
    lambda_: float,
) -> list[dict[str, Any]]:
    """Maximal Marginal Relevance: lambda=1 is pure relevance, lambda=0 pure diversity."""
    if not candidates:
        return []

    matrix = _embedding_matrix(candidates)
    if matrix is None:
        return _mmr_fallback(candidates, top_k, lambda_)

    unit = _unit_rows(matrix)
    relevance = np.asarray(
        [c.get("score", 0.0) for c in candidates], dtype=np.float32
    )

    count = len(candidates)
    wanted = min(top_k, count)
    available = np.ones(count, dtype=bool)
    # Highest similarity from each candidate to anything already selected.
    best_sim = np.full(count, -np.inf, dtype=np.float32)

    selected: list[dict[str, Any]] = []
    for step in range(wanted):
        if step == 0:
            # Nothing selected yet, so there is no diversity term to subtract.
            objective = relevance.copy()
        else:
            objective = lambda_ * relevance - (1.0 - lambda_) * best_sim
        objective[~available] = -np.inf

        pick = int(np.argmax(objective))
        chosen = candidates[pick]
        # The MMR objective value, not the raw similarity — this is what the
        # ordering is actually based on.
        chosen["rerank_score"] = float(objective[pick])
        selected.append(chosen)

        available[pick] = False
        # One matvec updates every remaining candidate's diversity penalty.
        best_sim = np.maximum(best_sim, unit @ unit[pick])

    return _finalise(selected)


def _mmr_fallback(
    candidates: list[dict[str, Any]], top_k: int, lambda_: float
) -> list[dict[str, Any]]:
    """Without vectors, keep the store's relevance order."""
    ordered = sorted(candidates, key=lambda item: item.get("score", 0.0), reverse=True)
    for item in ordered[:top_k]:
        item["rerank_score"] = item.get("score", 0.0)
    return _finalise(ordered[:top_k])


def cosine_rescore(
    candidates: list[dict[str, Any]],
    query_embedding: list[float],
    top_k: int,
) -> list[dict[str, Any]]:
    """Exact cosine against the query, re-sorted. Fixes near-ties from approximate (HNSW) search."""
    if not candidates:
        return []

    matrix = _embedding_matrix(candidates)
    if matrix is None:
        # No usable vectors: keep each candidate's stored score.
        for candidate in candidates:
            candidate["rerank_score"] = candidate.get("score", 0.0)
        candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        return _finalise(candidates[:top_k])

    query = np.asarray(query_embedding, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0 or query.shape[0] != matrix.shape[1]:
        for candidate in candidates:
            candidate["rerank_score"] = candidate.get("score", 0.0)
        candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        return _finalise(candidates[:top_k])

    scores = _unit_rows(matrix) @ (query / query_norm)
    for candidate, score in zip(candidates, scores, strict=True):
        candidate["rerank_score"] = float(score)

    candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
    return _finalise(candidates[:top_k])
