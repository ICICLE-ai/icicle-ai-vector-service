"""``POST /v2/search``."""

from fastapi import APIRouter, Body, Depends

from ...domain.models import Criteria, Owner
from ...schemas.v2.common import SearchFilter
from ...schemas.v2.search import (
    HybridQuery,
    MmrQuery,
    RerankInfo,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from ...services import search as svc_search
from ...services.container import Services
from ..deps import get_owner, get_services
from .common import problems

router = APIRouter(tags=["search"])

_EXAMPLES = {
    "similarity": {
        "summary": "Dense similarity",
        "value": {"collection": "biology", "mode": "similarity", "query_embedding": [0.12, -0.03, 0.88], "top_k": 5},
    },
    "mmr": {
        "summary": "Diverse results (MMR)",
        "value": {
            "collection": "biology",
            "mode": "mmr",
            "query_embedding": [0.12, -0.03, 0.88],
            "top_k": 5,
            "fetch_k": 50,
            "lambda": 0.7,
        },
    },
    "hybrid": {
        "summary": "Hybrid (dense + BM25) with cross-encoder rerank",
        "value": {
            "collection": "shared_icicle",
            "mode": "hybrid",
            "query_embedding": [0.12, -0.03, 0.88],
            "query_text": "CRISPR off-target effects",
            "top_k": 5,
            "rerank": {"method": "cross_encoder", "fetch_k": 50},
        },
    },
    "keyword": {
        "summary": "Keyword (BM25) with filters",
        "value": {
            "collection": "biology",
            "mode": "keyword",
            "query_text": "gene therapy",
            "top_k": 10,
            "filter": {"topic": "human", "created_after": "2026-01-01T00:00:00Z"},
        },
    },
}


def criteria(flt: SearchFilter | None) -> Criteria | None:
    if flt is None:
        return None
    return Criteria(
        topic=flt.topic,
        metadata=flt.metadata,
        text_contains=flt.text_contains,
        created_after=flt.created_after,
        created_before=flt.created_before,
    )


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Search a collection (similarity, mmr, hybrid or keyword)",
    responses=problems(400, 403, 404, 409, 501, 503),
)
async def search(
    payload: SearchRequest = Body(openapi_examples=_EXAMPLES),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> SearchResponse:
    """Stage one finds candidates by `mode`; `mmr` then diversifies; an optional
    `rerank` stage reorders. Text features (keyword, hybrid, cross-encoder) are
    tuned for English."""
    rerank = None
    if payload.rerank is not None:
        rerank = svc_search.RerankSpec(
            method=payload.rerank.method,
            model=getattr(payload.rerank, "model", None),
            fetch_k=payload.rerank.fetch_k,
        )
    spec = svc_search.SearchSpec(
        collection=payload.collection,
        mode=payload.mode,
        top_k=payload.top_k,
        query_embedding=payload.query_embedding,
        query_text=payload.query_text,
        fetch_k=payload.fetch_k if isinstance(payload, MmrQuery) else 50,
        prefetch_k=payload.prefetch_k if isinstance(payload, HybridQuery) else 50,
        lambda_=payload.lambda_ if isinstance(payload, MmrQuery) else 0.7,
        criteria=criteria(payload.filter),
        rerank=rerank,
        embedding_model=payload.embedding_model,
    )
    outcome = await svc_search.search(svc, owner, spec)
    reranked = outcome.mode == "mmr" or outcome.rerank_method is not None
    return SearchResponse(
        collection=outcome.target.collection,
        scope=outcome.target.scope,
        mode=outcome.mode,
        rerank=RerankInfo(method=outcome.rerank_method, model=outcome.rerank_model)
        if outcome.rerank_method
        else None,
        top_k=payload.top_k,
        candidates=outcome.candidates,
        results=[
            SearchHit(**{**r, "rerank_score": r.get("rerank_score") if reranked else None})
            for r in outcome.results
        ],
    )

