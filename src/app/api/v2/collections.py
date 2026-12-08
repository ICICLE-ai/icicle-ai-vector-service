"""``/v2/collections`` and nested ``embeddings`` resources."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, Path, Query, Response, status

from ...core import authz
from ...domain.models import Criteria, Owner, Target
from ...schemas.v2.collections import CollectionPage, CollectionSummary, PurgeResult
from ...schemas.v2.embeddings import (
    DeleteResult,
    DeleteSelector,
    EmbeddingBatch,
    EmbeddingBatchResult,
    EmbeddingPage,
    EmbeddingPatch,
    EmbeddingRecord,
)
from ...services import collections as svc_collections
from ...services import embeddings as svc_embeddings
from ...services.container import Services
from ..deps import get_owner, get_services
from .common import problems
from .search import criteria

router = APIRouter(prefix="/collections", tags=["collections"])

CollectionPath = Path(..., description="Your collection name, or a shared collection's name.")
_CLEARABLE = {"topic", "text"}


def _record(raw: dict[str, Any], owner: Owner, target: Target) -> EmbeddingRecord:
    """Creator usernames are shown on personal data and to shared-collection editors only."""
    visible = not target.shared or authz.can_write(owner, target)
    fields = {**raw, "created_by": raw.get("user_id")}
    if not visible:
        fields.update(created_by=None, updated_by=None)
    return EmbeddingRecord(**fields)


@router.get("", response_model=CollectionPage, summary="List collections you can read", responses=problems())
async def list_collections(
    scope: Literal["all", "personal", "shared"] = Query("all"),
    detail: Literal["basic", "full"] = Query("basic", description="'full' adds topics and embedding models."),
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> CollectionPage:
    items, total = await svc_collections.list_collections(
        svc, owner, detail=detail, limit=limit, offset=offset, scope=scope
    )
    return CollectionPage(
        count=len(items),
        total=total,
        next_offset=offset + limit if offset + limit < total else None,
        collections=[CollectionSummary(**i) for i in items],
    )


@router.delete(
    "",
    response_model=PurgeResult,
    summary="Delete everything you own in your personal collections",
    responses=problems(400),
)
async def purge(
    confirm: bool = Query(False, description="Must be true. Shared collections are never touched."),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> PurgeResult:
    deleted, affected, dropped = await svc_collections.purge(svc, owner, confirm)
    return PurgeResult(deleted=deleted, collections_affected=affected, collections_dropped=dropped)


@router.get(
    "/{collection}", response_model=CollectionSummary, summary="Get one collection", responses=problems(404)
)
async def get_collection(
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> CollectionSummary:
    return CollectionSummary(**await svc_collections.get_collection(svc, owner, collection))


@router.delete(
    "/{collection}",
    response_model=DeleteResult,
    summary="Delete a collection (shared: admins only; emptied, never dropped)",
    responses=problems(403, 404),
)
async def delete_collection(
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> DeleteResult:
    target, deleted, dropped = await svc_collections.delete_collection(svc, owner, collection)
    return DeleteResult(collection=target.collection, scope=target.scope, deleted=deleted, collection_dropped=dropped)


@router.post(
    "/{collection}/embeddings",
    response_model=EmbeddingBatchResult,
    status_code=status.HTTP_201_CREATED,
    summary="Add embeddings (batch). Creates a personal collection on first use.",
    responses=problems(403, 404, 409),
)
async def add_embeddings(
    batch: EmbeddingBatch,
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingBatchResult:
    items = [svc_embeddings.NewEmbedding(**i.model_dump()) for i in batch.items]
    target, records = await svc_embeddings.create_many(svc, owner, collection, items)
    return EmbeddingBatchResult(
        collection=target.collection,
        scope=target.scope,
        count=len(records),
        items=[_record(r, owner, target) for r in records],
    )


@router.get(
    "/{collection}/embeddings",
    response_model=EmbeddingPage,
    summary="Page through embeddings (no vectors)",
    responses=problems(404),
)
async def list_embeddings(
    collection: str = CollectionPath,
    limit: int = Query(50, ge=1, le=500),
    cursor: str | None = Query(None, description="next_cursor from the previous page"),
    topic: str | None = Query(None),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingPage:
    target, records, next_cursor = await svc_collections.list_embeddings(
        svc, owner, collection, limit=limit, offset=cursor, criteria=Criteria(topic=topic)
    )
    return EmbeddingPage(
        collection=target.collection,
        scope=target.scope,
        count=len(records),
        next_cursor=next_cursor,
        items=[_record(r, owner, target) for r in records],
    )


@router.post(
    "/{collection}/embeddings:delete",
    response_model=DeleteResult,
    summary="Delete embeddings by ids, by filter, or all",
    responses=problems(403, 404),
)
async def delete_embeddings(
    selector: DeleteSelector,
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> DeleteResult:
    target, deleted, dropped = await svc_embeddings.bulk_delete(
        svc, owner, collection, ids=selector.ids, criteria=criteria(selector.filter), delete_all=selector.all
    )
    return DeleteResult(collection=target.collection, scope=target.scope, deleted=deleted, collection_dropped=dropped)


@router.get(
    "/{collection}/embeddings/{embedding_id}",
    response_model=EmbeddingRecord,
    summary="Get one embedding",
    responses=problems(404),
)
async def get_embedding(
    embedding_id: str,
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingRecord:
    target, raw = await svc_embeddings.get(svc, owner, collection, embedding_id)
    return _record(raw, owner, target)


@router.patch(
    "/{collection}/embeddings/{embedding_id}",
    response_model=EmbeddingRecord,
    summary="Update an embedding (partial)",
    responses=problems(403, 404, 409),
)
async def patch_embedding(
    embedding_id: str,
    patch: EmbeddingPatch,
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingRecord:
    changes = {
        k: v for k, v in patch.model_dump(exclude_unset=True).items() if v is not None or k in _CLEARABLE
    }
    target, raw = await svc_embeddings.update(svc, owner, collection, embedding_id, changes)
    return _record(raw, owner, target)


@router.delete(
    "/{collection}/embeddings/{embedding_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an embedding",
    responses=problems(403, 404),
)
async def delete_embedding(
    embedding_id: str,
    collection: str = CollectionPath,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> Response:
    await svc_embeddings.delete(svc, owner, collection, embedding_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
