"""/v1: deprecated adapters over the v2 services. Adds Deprecation, Link and (if V1_SUNSET) Sunset headers."""

from fastapi import APIRouter, Depends, Response

from ...core.settings import settings
from . import collections, embeddings, search


def _deprecation(response: Response) -> None:
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</v2/search>; rel="successor-version"'
    if settings.v1_sunset:
        response.headers["Sunset"] = settings.v1_sunset


router = APIRouter(prefix="/v1", dependencies=[Depends(_deprecation)])
router.include_router(embeddings.router)
router.include_router(collections.router)
router.include_router(search.router)

__all__ = ["router"]
