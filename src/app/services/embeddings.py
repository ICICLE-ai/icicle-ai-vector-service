"""Create, read, update and delete embeddings."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..core import authz, context
from ..core.clock import now_iso
from ..core.errors import CollectionNotFound, EmbeddingNotFound
from ..domain import filters
from ..domain.models import CollectionInfo, Criteria, Owner, PointRecord, StoredPoint, Target
from ..stores.base import CollectionMissing
from .container import Services
from .targets import check_dimension, check_model, existing, resolve_target, writable


@dataclass
class NewEmbedding:
    embedding: list[float]
    chunks: list[str]
    embedding_model: str
    topic: str | None = None
    text: str | None = None
    token_ids: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def document_text(payload: dict[str, Any]) -> str:
    return payload.get("text") or " ".join(payload.get("chunks") or [])


def record(point_id: str, payload: dict[str, Any], target: Target) -> dict[str, Any]:
    return {
        "id": point_id,
        "user_id": payload.get(filters.USER_ID_FIELD, ""),
        "collection": target.collection,
        "scope": target.scope,
        "topic": payload.get(filters.TOPIC_FIELD),
        "text": payload.get("text"),
        "chunks": payload.get("chunks", []),
        "metadata": payload.get("metadata", {}),
        "token_ids": payload.get("token_ids", []),
        "vector_dim": payload.get("vector_dim", 0),
        "embedding_model": payload.get("embedding_model", ""),
        "created_at": payload.get("created_at", ""),
        "updated_at": payload.get("updated_at", ""),
        "updated_by": payload.get("updated_by"),
    }


async def _sparse_for(
    svc: Services, info: CollectionInfo, payloads: Sequence[dict[str, Any]]
) -> list[Any]:
    if not info.has_sparse:
        return [None] * len(payloads)
    with context.stage("bm25"):
        return await svc.sparse.embed_documents([document_text(p) for p in payloads])


async def create_many(
    svc: Services, owner: Owner, collection: str, items: Sequence[NewEmbedding]
) -> tuple[Target, list[dict[str, Any]]]:
    dimension = len(items[0].embedding)
    target, info = await writable(svc, owner, collection, dimension)
    for item in items:
        info = await check_dimension(svc, target, info, len(item.embedding))
        check_model(target, item.embedding_model)

    now = now_iso()
    payloads = [
        {
            filters.USER_ID_FIELD: owner.username,
            "collection": target.collection,
            filters.TOPIC_FIELD: item.topic,
            "token_ids": item.token_ids,
            "text": item.text,
            "chunks": item.chunks,
            "metadata": item.metadata,
            "embedding_model": item.embedding_model,
            "vector_dim": len(item.embedding),
            "created_at": now,
            "updated_at": now,
        }
        for item in items
    ]
    sparse = await _sparse_for(svc, info, payloads)
    points = [
        PointRecord(id=str(uuid.uuid4()), dense=item.embedding, payload=payload, sparse=sv)
        for item, payload, sv in zip(items, payloads, sparse, strict=True)
    ]
    try:
        with context.stage("store"):
            await svc.store.upsert(target.physical, points)
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(target.collection) from None
    return target, [record(p.id, p.payload, target) for p in points]


async def _visible_point(
    svc: Services, owner: Owner, target: Target, embedding_id: str, with_vectors: bool = False
) -> StoredPoint | None:
    """The point if the caller may see it. Foreign ids look identical to missing ones."""
    if await svc.collections.get(target.physical) is None:
        return None
    try:
        found = await svc.store.get(target.physical, [embedding_id], with_vectors=with_vectors)
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        return None
    if not found:
        return None
    point = found[0]
    if not target.shared and point.payload.get(filters.USER_ID_FIELD) != owner.username:
        return None
    return point


async def get(svc: Services, owner: Owner, collection: str, embedding_id: str) -> tuple[Target, dict]:
    target = resolve_target(svc, owner, collection)
    point = await _visible_point(svc, owner, target, embedding_id)
    if point is None:
        raise EmbeddingNotFound(embedding_id, collection)
    return target, record(point.id, point.payload, target)


async def update(
    svc: Services, owner: Owner, collection: str, embedding_id: str, changes: dict[str, Any]
) -> tuple[Target, dict]:
    """Partial update. Personal points always keep the caller as owner; shared
    points keep their creator and record ``updated_by``."""
    target = resolve_target(svc, owner, collection)
    authz.require_write(owner, target)
    current = await _visible_point(svc, owner, target, embedding_id, with_vectors=True)
    if current is None:
        raise EmbeddingNotFound(embedding_id, collection)
    info = await existing(svc, target)

    vector = changes.get("embedding") or current.dense or []
    if changes.get("embedding"):
        info = await check_dimension(svc, target, info, len(vector))
    if "embedding_model" in changes:
        check_model(target, changes["embedding_model"])

    old = current.payload
    payload = {
        filters.USER_ID_FIELD: old.get(filters.USER_ID_FIELD) if target.shared else owner.username,
        "collection": target.collection,
        filters.TOPIC_FIELD: changes.get("topic", old.get(filters.TOPIC_FIELD)),
        "token_ids": changes.get("token_ids", old.get("token_ids", [])),
        "text": changes.get("text", old.get("text")),
        "chunks": changes.get("chunks", old.get("chunks", [])),
        "metadata": changes.get("metadata", old.get("metadata", {})),
        "embedding_model": changes.get("embedding_model") or old.get("embedding_model", ""),
        "vector_dim": len(vector) or old.get("vector_dim", 0),
        "created_at": old.get("created_at") or now_iso(),
        "updated_at": now_iso(),
    }
    if target.shared:
        payload["updated_by"] = owner.username
    # Rewriting a point replaces all its vectors, so the sparse one is always recomputed.
    (sparse,) = await _sparse_for(svc, info, [payload])
    try:
        await svc.store.upsert(
            target.physical, [PointRecord(embedding_id, list(vector), payload, sparse)]
        )
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise EmbeddingNotFound(embedding_id, collection) from None
    return target, record(embedding_id, payload, target)


async def delete(svc: Services, owner: Owner, collection: str, embedding_id: str) -> Target:
    target = resolve_target(svc, owner, collection)
    authz.require_write(owner, target)
    if await _visible_point(svc, owner, target, embedding_id) is None:
        raise EmbeddingNotFound(embedding_id, collection)
    # Delete through the scoped filter so the visibility check and the delete agree.
    await svc.store.delete(target.physical, filters.for_target(target, owner, ids=[embedding_id]))
    return target


async def bulk_delete(
    svc: Services,
    owner: Owner,
    collection: str,
    *,
    ids: list[str] | None = None,
    criteria: Criteria | None = None,
    delete_all: bool = False,
) -> tuple[Target, int, bool]:
    """Returns ``(target, deleted, collection_dropped)``."""
    from .collections import maybe_drop_empty

    target = resolve_target(svc, owner, collection)
    (authz.require_admin if delete_all else authz.require_write)(owner, target)
    await existing(svc, target)

    if delete_all:
        selector = filters.for_target(target, owner)
    elif ids:
        selector = filters.for_target(target, owner, ids=ids)
    else:
        selector = filters.for_target(target, owner, criteria)
    try:
        matched = await svc.store.count(target.physical, selector)
        if matched == 0:
            return target, 0, False
        await svc.store.delete(target.physical, selector)
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(collection) from None
    return target, matched, await maybe_drop_empty(svc, owner, target)
