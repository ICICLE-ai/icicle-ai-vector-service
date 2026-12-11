"""Application factory and wiring. No endpoint logic lives here."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .api import problems
from .api.deps import get_services
from .api.middleware import RequestContextMiddleware
from .api.v1 import router as v1_router
from .api.v2 import router as v2_router
from .core.logging import configure_logging
from .core.security import Authenticator, AuthStartupError
from .core.settings import Settings, settings
from .schemas.common import HealthResponse
from .services.collections import backfill_indexes, provision_shared
from .services.container import Services, build_services, describe

logger = logging.getLogger(__name__)

DESCRIPTION = """\
Vector storage and retrieval. Clients send pre-computed embeddings;
the service stores them and searches by **similarity**, **MMR**, **hybrid**
(dense + BM25) or **keyword** (BM25), with optional **cross-encoder** (ONNX) or
**cosine** reranking. Text features are tuned for English.

**Auth.** Set by the deployment (`AUTH_PRESET`). When on, every endpoint except
`/healthz`, `/readyz` and `/v2/capabilities` needs a JWT in the header listed under
`auth.headers` in `/v2/capabilities`. The username comes from the token only.

**Isolation.** Each user's collections are physically separate. Shared collections,
declared by the operator, are readable by every user of the tenant and writable by
their editors.

**Versions.** `/v2` is current. `/v1` is deprecated and kept for compatibility.
Errors on `/v2` are RFC 9457 `application/problem+json` with a stable `code`.
"""

TAGS = [
    {"name": "search", "description": "One endpoint, four retrieval modes, optional rerank."},
    {"name": "collections", "description": "Personal and shared collections, and their embeddings."},
    {"name": "capabilities", "description": "What this deployment supports."},
    {"name": "health", "description": "Liveness and readiness probes."},
    {"name": "v1: embeddings", "description": "Deprecated."},
    {"name": "v1: collections", "description": "Deprecated."},
    {"name": "v1: search", "description": "Deprecated."},
]


async def startup(services: Services) -> None:
    store = services.store
    if not await store.health():
        raise SystemExit(
            f"The {store.capabilities.backend} vector store is not reachable. "
            "Check QDRANT_URL and QDRANT_API_KEY."
        )
    try:
        logger.info("Payload indexes verified on %d collection(s)", await backfill_indexes(services))
    except Exception as exc:
        logger.warning("Could not verify payload indexes (continuing): %s", type(exc).__name__)
    await provision_shared(services)
    if services.settings.rerank_preload and services.reranker.available:
        try:
            await services.reranker.preload()
        except OSError as exc:
            raise SystemExit(
                f"Could not load reranker model {services.reranker.default_model!r}: "
                f"{exc.strerror or type(exc).__name__} ({exc.filename or 'model cache'}). "
                "Unset FASTEMBED_CACHE_PATH to use the image default (/opt/models), or point it "
                "at a writable volume, and check the value has no extra spaces."
            ) from exc
    logger.info("Ready: %s", describe(services))


async def start_auth(app: FastAPI, config: Settings) -> None:
    auth = config.auth_config()
    if not auth.enabled:
        logger.warning(
            "AUTHENTICATION IS DISABLED (AUTH_PRESET=none): every request acts as user %r. "
            "Never expose this deployment beyond a trusted network.",
            auth.anonymous_user,
        )
        return
    authenticator = Authenticator(auth)
    try:
        await authenticator.start()
    except AuthStartupError as exc:
        raise SystemExit(str(exc)) from exc
    app.state.authenticator = authenticator


def create_app(config: Settings = settings) -> FastAPI:
    configure_logging(config.log_level, config.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await start_auth(app, config)
        services = build_services(config)
        app.state.services = services
        try:
            await startup(services)
            yield
        finally:
            await services.close()

    app = FastAPI(
        title="ICICLE AI Vector Service",
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[*config.auth_config().headers, "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Server-Timing", "Deprecation", "Sunset", "Link"],
    )
    app.add_middleware(RequestContextMiddleware)
    problems.install(app)

    @app.get("/healthz", response_model=HealthResponse, tags=["health"], summary="Liveness")
    async def healthz(svc: Services = Depends(get_services)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            qdrant="ok" if await svc.store.health() else "unreachable",
            cross_encoder=svc.reranker.available,
        )

    @app.get("/readyz", tags=["health"], summary="Readiness: 200 only when the store answers")
    async def readyz(svc: Services = Depends(get_services)) -> JSONResponse:
        ok = await svc.store.health()
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    app.include_router(v2_router)
    app.include_router(v1_router)
    return app


app = create_app()
