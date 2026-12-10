"""``/v1/embeddings`` (deprecated; see ``/v2/collections/{collection}/embeddings``)."""

from fastapi import APIRouter, Depends, Query, status

from ...domain.models import Criteria, Owner
from ...schemas.v1 import (
    BulkDeleteRequest,
    BulkDeleteResponse,
    DeleteResponse,
    EmbeddingCreate,
    EmbeddingRecord,
    EmbeddingUpdate,
)
from ...services import embeddings as svc_embeddings
from ...services.container import Services
from ..deps import get_owner, get_services

router = APIRouter(prefix="/embeddings", tags=["v1: embeddings"])


@router.post(
    "", response_model=EmbeddingRecord, status_code=status.HTTP_201_CREATED, summary="Store an embedding"
)
async def store_embedding(
    payload: EmbeddingCreate,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingRecord:
    item = svc_embeddings.NewEmbedding(
        embedding=payload.embedding,
        chunks=payload.chunks,
        embedding_model=payload.embedding_model,
        topic=payload.topic,
        token_ids=payload.token_ids,
        metadata=payload.metadata,
    )
    _, records = await svc_embeddings.create_many(svc, owner, payload.collection, [item])
    return EmbeddingRecord(**records[0])


@router.post(
    "/bulk-delete", response_model=BulkDeleteResponse, summary="Delete many embeddings in one collection"
)
async def bulk_delete(
    payload: BulkDeleteRequest,
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> BulkDeleteResponse:
    """By explicit ids, by topic/metadata predicate, or ``all``. Only the caller's points."""
    criteria = Criteria(
        topic=payload.topic, metadata=payload.filter.conditions if payload.filter else {}
    )
    _, deleted, dropped = await svc_embeddings.bulk_delete(
        svc, owner, payload.collection, ids=payload.ids, criteria=criteria, delete_all=payload.all
    )
    return BulkDeleteResponse(
        user_id=owner.username, collection=payload.collection, deleted=deleted, collection_dropped=dropped
    )


@router.get("/{embedding_id}", response_model=EmbeddingRecord, summary="Get one embedding")
async def read_embedding(
    embedding_id: str,
    collection: str = Query(..., description="Collection the embedding belongs to"),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingRecord:
    _, record = await svc_embeddings.get(svc, owner, collection, embedding_id)
    return EmbeddingRecord(**record)


@router.put("/{embedding_id}", response_model=EmbeddingRecord, summary="Update an embedding")
async def update_user_embedding(
    embedding_id: str,
    payload: EmbeddingUpdate,
    collection: str = Query(..., description="Collection the embedding belongs to"),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> EmbeddingRecord:
    changes = payload.model_dump(exclude_none=True)
    _, record = await svc_embeddings.update(svc, owner, collection, embedding_id, changes)
    return EmbeddingRecord(**record)


@router.delete("/{embedding_id}", response_model=DeleteResponse, summary="Delete an embedding")
async def delete_user_embedding(
    embedding_id: str,
    collection: str = Query(..., description="Collection the embedding belongs to"),
    svc: Services = Depends(get_services),
    owner: Owner = Depends(get_owner),
) -> DeleteResponse:
    await svc_embeddings.delete(svc, owner, collection, embedding_id)
    return DeleteResponse(id=embedding_id, user_id=owner.username, deleted=True)
