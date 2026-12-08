"""``/v1/collections`` (deprecated; see ``/v2/collections``). Lists personal collections only."""

from fastapi import APIRouter, Depends, Query

from ...domain.models import Criteria, Owner
from ...schemas.v1 import (
    BulkDeleteResponse,
    CollectionDetail,
    CollectionInfo,
    CollectionList,
    EmbeddingListResponse,
    EmbeddingRecord,
    PurgeResponse,
)
from ...services import collections as svc_collections
from ...services.container import Services
from ..deps import get_owner, get_services

router = APIRouter(prefix="/collections", tags=["v1: collections"])


@router.get("", response_model=CollectionList, summary="List your collections")
async def list_collections(
    detail: CollectionDetail = Query(
        "basic",
        description="'basic': names, point counts, dimensions. 'full': also topics and "
        "embedding models (two extra store calls per collection).",
    ),
    limit: int = Query(25, ge=1, le=100, description="Page size"),
    offset: int = Query(0, ge=0, description="Collections to skip"),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> CollectionList:
    items, total = await svc_collections.list_collections(
        svc, owner, detail=detail, limit=limit, offset=offset, scope="personal"
    )
    return CollectionList(
        user_id=owner.username,
        count=len(items),
        total=total,
        detail=detail,
        next_offset=offset + limit if offset + limit < total else None,
        collections=[CollectionInfo(**item) for item in items],
    )


@router.delete("", response_model=PurgeResponse, summary="Delete ALL your embeddings across every collection")
async def purge_all(
    confirm: bool = Query(False, description="Must be true. Guards against an accidental DELETE."),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> PurgeResponse:
    deleted, affected, dropped = await svc_collections.purge(svc, owner, confirm)
    return PurgeResponse(
        user_id=owner.username, deleted=deleted, collections_affected=affected, collections_dropped=dropped
    )


@router.get("/{collection}", response_model=CollectionInfo, summary="Get one collection's stats")
async def read_collection(
    collection: str,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> CollectionInfo:
    return CollectionInfo(**await svc_collections.get_collection(svc, owner, collection))


@router.get(
    "/{collection}/embeddings",
    response_model=EmbeddingListResponse,
    summary="List your embeddings in a collection",
)
async def list_embeddings(
    collection: str,
    limit: int = Query(50, ge=1, le=500, description="Page size"),
    offset: str | None = Query(None, description="Cursor from a previous page's next_offset"),
    topic: str | None = Query(None, description="Only embeddings with this topic"),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingListResponse:
    _, records, next_offset = await svc_collections.list_embeddings(
        svc, owner, collection, limit=limit, offset=offset, criteria=Criteria(topic=topic)
    )
    return EmbeddingListResponse(
        user_id=owner.username,
        collection=collection,
        count=len(records),
        next_offset=next_offset,
        embeddings=[EmbeddingRecord(**r) for r in records],
    )


@router.delete(
    "/{collection}", response_model=BulkDeleteResponse, summary="Delete your embeddings in one collection"
)
async def delete_collection(
    collection: str,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> BulkDeleteResponse:
    _, deleted, dropped = await svc_collections.delete_collection(svc, owner, collection)
    return BulkDeleteResponse(
        user_id=owner.username, collection=collection, deleted=deleted, collection_dropped=dropped
    )
