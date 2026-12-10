"""``GET /v2/capabilities`` — what this deployment can do. No token needed."""

from fastapi import APIRouter, Depends

from ... import __version__
from ...schemas.v2.collections import (
    AuthInfo,
    Capabilities,
    Limits,
    RerankMethodInfo,
    SearchModeInfo,
    StoreInfo,
)
from ...services.container import Services
from ..deps import get_services

router = APIRouter(tags=["capabilities"])


@router.get("/capabilities", response_model=Capabilities, summary="Search modes, rerankers, store features, limits")
async def capabilities(svc: Services = Depends(get_services)) -> Capabilities:
    caps = svc.store.capabilities
    auth = svc.settings.auth_config()
    text_ok = caps.sparse
    return Capabilities(
        api_version="v2",
        service_version=__version__,
        search_modes=[
            SearchModeInfo(name="similarity", requires=["query_embedding"], description="Dense cosine similarity."),
            SearchModeInfo(
                name="mmr", requires=["query_embedding"], description="Dense search, then diversity (MMR)."
            ),
            *(
                [
                    SearchModeInfo(
                        name="hybrid",
                        requires=["query_embedding", "query_text"],
                        description="Dense + BM25, fused with RRF. Collections created by v2 only.",
                    ),
                    SearchModeInfo(
                        name="keyword",
                        requires=["query_text"],
                        description="BM25 ranked full-text. Collections created by v2 only.",
                    ),
                ]
                if text_ok
                else []
            ),
        ],
        rerank_methods=[
            RerankMethodInfo(
                name="cross_encoder",
                available=svc.reranker.available,
                requires_query_text=True,
                requires_query_embedding=False,
                description="Cross-encoder over (query, passage) pairs (ONNX in-process or a remote service). Most accurate, slowest.",
            ),
            RerankMethodInfo(
                name="cosine_rescore",
                available=True,
                requires_query_text=False,
                requires_query_embedding=True,
                description="Exact cosine re-sort of the candidates.",
            ),
        ],
        rerank_default_model=svc.reranker.default_model,
        rerank_allowed_models=svc.reranker.allowed_models,
        store=StoreInfo(**{k: getattr(caps, k) for k in StoreInfo.model_fields}),
        limits=Limits(max_vector_dim=svc.settings.max_vector_dim, max_batch=svc.settings.max_batch),
        auth=AuthInfo(preset=auth.preset, headers=list(auth.headers)),
    )
