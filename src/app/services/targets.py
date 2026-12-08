"""Resolve a requested collection to a target, and validate against it."""

from __future__ import annotations

from ..core import authz, context
from ..core.errors import (
    CollectionNotFound,
    DimensionMismatch,
    EmbeddingModelMismatch,
    InvalidCollectionName,
)
from ..domain.models import CollectionInfo, Owner, Target
from ..domain.naming import resolve
from .container import Services


def resolve_target(svc: Services, owner: Owner, collection: str) -> Target:
    target = resolve(owner, collection, svc.catalog)
    if target is None:
        raise InvalidCollectionName(
            f"Collection name '{collection}' is not valid: it must contain at least "
            "one letter or digit.",
            collection=collection,
        )
    context.set_scope(target.scope)
    return target


async def existing(svc: Services, target: Target) -> CollectionInfo:
    info = await svc.collections.get(target.physical)
    if info is None:
        raise CollectionNotFound(target.collection)
    return info


async def writable(
    svc: Services, owner: Owner, collection: str, dimension: int
) -> tuple[Target, CollectionInfo]:
    """The target for a write, creating a personal collection on first use."""
    target = resolve_target(svc, owner, collection)
    authz.require_write(owner, target)
    info = await svc.collections.get(target.physical)
    if info is None:
        if target.shared:
            # Shared collections are provisioned at startup, never by a write.
            raise CollectionNotFound(target.collection)
        await svc.store.create_collection(
            target.physical, dimension, sparse=svc.store.capabilities.sparse
        )
        info = await svc.collections.get(target.physical, refresh=True)
        if info is None:  # pragma: no cover - dropped between create and read
            raise CollectionNotFound(target.collection)
    return target, info


async def check_dimension(
    svc: Services, target: Target, info: CollectionInfo, got: int, what: str = "embedding"
) -> CollectionInfo:
    """Refuse a vector of the wrong width, re-reading once in case the cache is stale."""
    if info.dimension is None or info.dimension == got:
        return info
    fresh = await svc.collections.get(target.physical, refresh=True)
    if fresh is None:
        raise CollectionNotFound(target.collection)
    if fresh.dimension is not None and fresh.dimension != got:
        raise DimensionMismatch(
            f"Vector dimension mismatch: collection '{target.collection}' stores "
            f"{fresh.dimension}-dimensional vectors, but the supplied {what} has {got}. "
            "A collection's dimension is fixed by its first embedding and cannot be changed.",
            collection=target.collection,
            expected=fresh.dimension,
            got=got,
        )
    return fresh


def check_model(target: Target, model: str | None) -> None:
    """Shared collections declare one embedding model; anything else would not compare."""
    if model is None or target.spec is None:
        return
    if model.strip() != target.spec.embedding_model:
        raise EmbeddingModelMismatch(
            f"Shared collection '{target.collection}' uses embedding model "
            f"'{target.spec.embedding_model}', but '{model}' was supplied. Embed with "
            "the collection's model so vectors are comparable.",
            collection=target.collection,
            expected=target.spec.embedding_model,
            got=model,
        )
