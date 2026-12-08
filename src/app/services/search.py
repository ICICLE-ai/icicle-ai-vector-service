"""The search pipeline: mode -> candidates -> (MMR) -> (rerank) -> top_k.

    similarity  dense ANN
    mmr         dense ANN over fetch_k, then Maximal Marginal Relevance
    hybrid      dense + BM25, each prefetching prefetch_k, fused with RRF
    keyword     BM25 only (ranked full-text)

An optional rerank stage (cross_encoder or cosine_rescore) reorders the result.
Every CPU-bound step runs in the CPU pool.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..core import context
from ..core.errors import CapabilityNotSupported, CollectionNotFound, SparseIndexMissing
from ..domain import filters
from ..domain.models import Criteria, Owner, SearchQuery, StoredPoint, Target
from ..rerankers.vector import cosine_rescore, mmr_rerank
from ..retrieval.fusion import rrf
from ..stores.base import CollectionMissing
from .container import Services
from .targets import check_dimension, check_model, existing, resolve_target

Mode = Literal["similarity", "mmr", "hybrid", "keyword"]
RerankMethod = Literal["cross_encoder", "cosine_rescore"]


@dataclass(frozen=True)
class RerankSpec:
    method: RerankMethod
    model: str | None = None
    fetch_k: int | None = None


@dataclass(frozen=True)
class SearchSpec:
    collection: str
    mode: Mode
    top_k: int
    query_embedding: list[float] | None = None
    query_text: str | None = None
    fetch_k: int = 50
    prefetch_k: int = 50
    lambda_: float = 0.7
    criteria: Criteria | None = None
    rerank: RerankSpec | None = None
    embedding_model: str | None = None


@dataclass
class SearchOutcome:
    target: Target
    mode: Mode
    rerank_method: RerankMethod | None
    rerank_model: str | None
    candidates: int
    results: list[dict[str, Any]]


def _hit(point: StoredPoint, collection: str) -> dict[str, Any]:
    payload = point.payload
    hit = {
        "id": point.id,
        "score": float(point.score or 0.0),
        "collection": collection,
        "topic": payload.get(filters.TOPIC_FIELD),
        "text": payload.get("text"),
        "chunks": payload.get("chunks", []),
        "metadata": payload.get("metadata", {}),
        "embedding_model": payload.get("embedding_model"),
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
    }
    if point.dense is not None:
        hit["embedding"] = point.dense
    return hit


def _check_capabilities(svc: Services, spec: SearchSpec) -> None:
    caps = svc.store.capabilities
    if spec.mode in ("hybrid", "keyword") and not caps.sparse:
        raise CapabilityNotSupported(
            f"Search mode '{spec.mode}' needs sparse vectors, which the "
            f"'{caps.backend}' store does not support."
        )
    criteria = spec.criteria
    if criteria and criteria.text_contains and not caps.full_text:
        raise CapabilityNotSupported(f"The '{caps.backend}' store has no full-text filter.")
    if criteria and (criteria.created_after or criteria.created_before) and not caps.datetime_filter:
        raise CapabilityNotSupported(f"The '{caps.backend}' store has no datetime filter.")


async def search(svc: Services, owner: Owner, spec: SearchSpec) -> SearchOutcome:
    target = resolve_target(svc, owner, spec.collection)
    # Validate cheap inputs first, so a bad request never costs a store round trip.
    rerank_model = None
    if spec.rerank and spec.rerank.method == "cross_encoder":
        rerank_model = svc.reranker.resolve_model(spec.rerank.model)
    info = await existing(svc, target)
    check_model(target, spec.embedding_model)
    _check_capabilities(svc, spec)
    if spec.query_embedding is not None:
        await check_dimension(svc, target, info, len(spec.query_embedding), "query embedding")
    if spec.mode in ("hybrid", "keyword") and not info.has_sparse:
        raise SparseIndexMissing(
            f"Collection '{target.collection}' predates keyword/hybrid search and has no "
            "BM25 index. Use mode 'similarity' or 'mmr', or re-upload the data into a new "
            "collection to enable it.",
            collection=target.collection,
            mode=spec.mode,
        )

    widened = spec.mode == "mmr" or spec.rerank is not None
    limit = spec.top_k
    if spec.mode == "mmr":
        limit = max(spec.fetch_k, spec.top_k)
    elif spec.rerank is not None:
        limit = max(spec.rerank.fetch_k or spec.fetch_k, spec.top_k)
    need_vectors = spec.mode == "mmr" or (
        spec.rerank is not None and spec.rerank.method == "cosine_rescore"
    )

    flt = filters.for_target(target, owner, spec.criteria)
    try:
        points = await _candidates(svc, target, spec, flt, limit, need_vectors)
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(target.collection) from None

    results = [_hit(p, target.collection) for p in points]
    candidates = len(results)

    if spec.mode == "mmr" and spec.query_embedding is not None:
        with context.stage("mmr"):
            results = await svc.cpu.run(mmr_rerank, results, spec.query_embedding, spec.top_k, spec.lambda_)

    if spec.rerank is not None:
        if spec.rerank.method == "cross_encoder":
            with context.stage("rerank"):
                results = await svc.reranker.rerank(
                    spec.query_text or "", results, spec.top_k, rerank_model or ""
                )
        else:
            with context.stage("rescore"):
                results = await svc.cpu.run(
                    cosine_rescore, results, spec.query_embedding or [], spec.top_k
                )

    for item in results:
        item.pop("embedding", None)
    return SearchOutcome(
        target=target,
        mode=spec.mode,
        rerank_method=spec.rerank.method if spec.rerank else None,
        rerank_model=rerank_model,
        candidates=candidates,
        results=results[: spec.top_k] if widened else results,
    )


async def _candidates(
    svc: Services, target: Target, spec: SearchSpec, flt: Any, limit: int, with_vectors: bool
) -> list[StoredPoint]:
    sparse = None
    if spec.mode in ("hybrid", "keyword"):
        with context.stage("bm25"):
            sparse = await svc.sparse.embed_query(spec.query_text or "")

    with context.stage("store"):
        if spec.mode == "keyword":
            return await svc.store.search(
                target.physical,
                SearchQuery(limit=limit, filter=flt, sparse=sparse, with_vectors=with_vectors),
            )
        if spec.mode == "hybrid":
            prefetch = max(spec.prefetch_k, limit)
            if svc.store.capabilities.native_fusion:
                return await svc.store.search(
                    target.physical,
                    SearchQuery(
                        limit=limit,
                        filter=flt,
                        dense=spec.query_embedding,
                        sparse=sparse,
                        prefetch_limit=prefetch,
                        with_vectors=with_vectors,
                    ),
                )
            dense_hits = await svc.store.search(
                target.physical,
                SearchQuery(prefetch, flt, dense=spec.query_embedding, with_vectors=with_vectors),
            )
            sparse_hits = await svc.store.search(
                target.physical, SearchQuery(prefetch, flt, sparse=sparse, with_vectors=with_vectors)
            )
            return rrf([dense_hits, sparse_hits], limit)
        return await svc.store.search(
            target.physical,
            SearchQuery(limit=limit, filter=flt, dense=spec.query_embedding, with_vectors=with_vectors),
        )
