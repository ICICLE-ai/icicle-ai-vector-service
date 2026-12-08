"""``/v1/retrieve`` and ``/v1/rerank`` (deprecated; see ``POST /v2/search``)."""

from fastapi import APIRouter, Depends

from ...core.settings import settings
from ...domain.models import Criteria, Owner
from ...rerankers import is_available
from ...schemas.v1 import (
    RerankedItem,
    RerankMethodInfo,
    RerankMethodList,
    RerankRequest,
    RerankResponse,
    ResultItem,
    RetrieveRequest,
    RetrieveResponse,
)
from ...services import search as svc_search
from ...services.container import Services
from ..deps import get_owner, get_services

router = APIRouter(tags=["v1: search"])


def _criteria(payload: RetrieveRequest | RerankRequest) -> Criteria:
    return Criteria(topic=payload.topic, metadata=payload.filter.conditions if payload.filter else {})


@router.post("/retrieve", response_model=RetrieveResponse, summary="Vector similarity search")
async def retrieve(
    payload: RetrieveRequest,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> RetrieveResponse:
    outcome = await svc_search.search(
        svc,
        owner,
        svc_search.SearchSpec(
            collection=payload.collection,
            mode="similarity",
            top_k=payload.top_k,
            query_embedding=payload.query_embedding,
            criteria=_criteria(payload),
        ),
    )
    return RetrieveResponse(
        user_id=owner.username,
        top_k=payload.top_k,
        results=[ResultItem(**r) for r in outcome.results],
    )


@router.get("/rerank/methods", response_model=RerankMethodList, summary="List available rerank methods")
async def rerank_methods() -> RerankMethodList:
    return RerankMethodList(
        methods=[
            RerankMethodInfo(
                name="mmr",
                kind="vector",
                available=True,
                requires_query_text=False,
                description="Maximal Marginal Relevance: trades some relevance for diversity. "
                "'lambda' sets the balance (1.0 = pure relevance).",
            ),
            RerankMethodInfo(
                name="cosine_rescore",
                kind="vector",
                available=True,
                requires_query_text=False,
                description="Exact cosine over the fetched vectors; fixes approximate-search near-ties.",
            ),
            RerankMethodInfo(
                name="cross_encoder",
                kind="cross-encoder",
                available=is_available(),
                requires_query_text=True,
                description="Scores query text against each passage with an ONNX cross-encoder. "
                "Judges relevance rather than geometry; the slowest method.",
            ),
        ],
        default_model=settings.rerank_model,
        allowed_models=settings.rerank_allowed_models,
    )


@router.post("/rerank", response_model=RerankResponse, summary="Rerank search results")
async def rerank(
    payload: RerankRequest,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> RerankResponse:
    if payload.method == "mmr":
        spec = svc_search.SearchSpec(
            collection=payload.collection,
            mode="mmr",
            top_k=payload.top_k,
            query_embedding=payload.query_embedding,
            fetch_k=payload.fetch_k,
            lambda_=payload.lambda_,
            criteria=_criteria(payload),
        )
    else:
        spec = svc_search.SearchSpec(
            collection=payload.collection,
            mode="similarity",
            top_k=payload.top_k,
            query_embedding=payload.query_embedding,
            query_text=payload.query_text,
            criteria=_criteria(payload),
            rerank=svc_search.RerankSpec(
                method=payload.method, model=payload.rerank_model, fetch_k=payload.fetch_k
            ),
        )
    outcome = await svc_search.search(svc, owner, spec)
    return RerankResponse(
        user_id=owner.username,
        method=payload.method,
        model=outcome.rerank_model,
        top_k=payload.top_k,
        fetch_k=payload.fetch_k,
        results=[RerankedItem(**r) for r in outcome.results],
    )
