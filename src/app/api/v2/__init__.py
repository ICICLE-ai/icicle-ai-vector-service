"""/v2 — the current API."""

from fastapi import APIRouter

from . import capabilities, collections, search

router = APIRouter(prefix="/v2")
router.include_router(search.router)
router.include_router(collections.router)
router.include_router(capabilities.router)

__all__ = ["router"]
