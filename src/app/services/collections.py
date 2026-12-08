"""List, inspect and delete collections; provision shared ones at startup."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from ..core import authz
from ..core.errors import CollectionNotFound, ConfirmationRequired
from ..domain import filters
from ..domain.models import Criteria, Owner, Target
from ..domain.naming import SHARED_PREFIX, display_name, owns, shared_physical_name
from ..stores.base import CollectionMissing
from .container import Services
from .embeddings import record
from .targets import existing, resolve_target

logger = logging.getLogger(__name__)

Detail = Literal["basic", "full"]
ScopeFilter = Literal["all", "personal", "shared"]

_LIST_CONCURRENCY = 16
FACET_LIMIT = 100


async def _stats(svc: Services, owner: Owner, target: Target, detail: Detail) -> dict[str, Any]:
    info = await svc.collections.get(target.physical)
    if info is None:
        raise CollectionNotFound(target.collection)
    scope = filters.for_target(target, owner)
    stats: dict[str, Any] = {
        "collection": target.collection,
        "scope": target.scope,
        "points": await svc.store.count(target.physical, scope),
        "vector_dim": info.dimension,
        "hybrid_enabled": info.has_sparse,
        "can_write": authz.can_write(owner, target),
        "embedding_model": target.spec.embedding_model if target.spec else None,
        "topics": None,
        "embedding_models": None,
        "truncated": False,
    }
    if detail == "full":
        topics, t1 = await svc.store.distinct(target.physical, filters.TOPIC_FIELD, scope, FACET_LIMIT)
        models, t2 = await svc.store.distinct(target.physical, "embedding_model", scope, FACET_LIMIT)
        stats.update(topics=topics, embedding_models=models, truncated=t1 or t2)
    return stats


async def _personal_targets(svc: Services, owner: Owner) -> list[Target]:
    physicals = await svc.store.list_collections(owner.prefix)
    return [Target(display_name(owner, p) or p, p, "personal") for p in physicals]


async def _shared_targets(svc: Services) -> list[Target]:
    targets = []
    for _slug, name, spec in svc.catalog.items():
        physical = shared_physical_name(name)
        if await svc.collections.get(physical) is not None:
            targets.append(Target(name, physical, "shared", spec))
    return targets


async def list_collections(
    svc: Services,
    owner: Owner,
    *,
    detail: Detail = "basic",
    limit: int | None = None,
    offset: int = 0,
    scope: ScopeFilter = "personal",
) -> tuple[list[dict[str, Any]], int]:
    """Returns ``(page, total)``. Personal listing is a prefix scan, so other
    users' collections are never inspected."""
    targets: list[Target] = []
    if scope in ("all", "personal"):
        targets += sorted(await _personal_targets(svc, owner), key=lambda t: t.collection)
    if scope in ("all", "shared"):
        targets += await _shared_targets(svc)
    total = len(targets)
    page = targets[offset : offset + limit] if limit is not None else targets[offset:]
    limiter = asyncio.Semaphore(_LIST_CONCURRENCY)

    async def one(target: Target) -> dict[str, Any] | None:
        async with limiter:
            try:
                return await _stats(svc, owner, target, detail)
            except (CollectionNotFound, CollectionMissing):
                return None  # dropped while listing

    results = await asyncio.gather(*(one(t) for t in page))
    return [r for r in results if r is not None], total


async def get_collection(svc: Services, owner: Owner, collection: str) -> dict[str, Any]:
    target = resolve_target(svc, owner, collection)
    try:
        return await _stats(svc, owner, target, "full")
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(collection) from None


async def list_embeddings(
    svc: Services,
    owner: Owner,
    collection: str,
    *,
    limit: int,
    offset: str | None = None,
    criteria: Criteria | None = None,
) -> tuple[Target, list[dict[str, Any]], str | None]:
    target = resolve_target(svc, owner, collection)
    await existing(svc, target)
    try:
        points, next_offset = await svc.store.scroll(
            target.physical, filters.for_target(target, owner, criteria), limit, offset
        )
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(collection) from None
    return target, [record(p.id, p.payload, target) for p in points], next_offset


async def maybe_drop_empty(svc: Services, owner: Owner, target: Target) -> bool:
    """Drop a personal collection its owner has emptied. Shared ones are never dropped."""
    if target.shared or not svc.settings.drop_empty_collections:
        return False
    if not owns(owner, target.physical):  # pragma: no cover - defensive
        return False
    if await svc.store.count(target.physical):
        return False
    await svc.store.drop_collection(target.physical)
    svc.collections.invalidate(target.physical)
    return True


async def delete_collection(svc: Services, owner: Owner, collection: str) -> tuple[Target, int, bool]:
    """Returns ``(target, deleted, dropped)``. Shared: admins only, emptied not dropped."""
    target = resolve_target(svc, owner, collection)
    authz.require_admin(owner, target)
    await existing(svc, target)
    scope = filters.for_target(target, owner)
    try:
        deleted = await svc.store.count(target.physical, scope)
        if not target.shared and svc.settings.drop_empty_collections:
            await svc.store.drop_collection(target.physical)
            svc.collections.invalidate(target.physical)
            return target, deleted, True
        await svc.store.delete(target.physical, scope)
    except CollectionMissing:
        svc.collections.invalidate(target.physical)
        raise CollectionNotFound(collection) from None
    return target, deleted, False


async def purge(svc: Services, owner: Owner, confirm: bool) -> tuple[int, list[str], list[str]]:
    """Delete everything the caller owns in their own collections. Shared data is untouched."""
    if not confirm:
        raise ConfirmationRequired(
            "This operation deletes every embedding in every collection you own and "
            "cannot be undone. Set the 'confirm' query parameter to true to proceed."
        )
    targets = await _personal_targets(svc, owner)
    scope = filters.owned_by(owner.username)
    limiter = asyncio.Semaphore(_LIST_CONCURRENCY)

    async def one(target: Target) -> tuple[str, int, bool]:
        async with limiter:
            matched = await svc.store.count(target.physical, scope)
            svc.collections.invalidate(target.physical)
            if svc.settings.drop_empty_collections:
                await svc.store.drop_collection(target.physical)
                return target.collection, matched, True
            await svc.store.delete(target.physical, scope)
            return target.collection, matched, False

    outcomes = await asyncio.gather(*(one(t) for t in targets))
    return (
        sum(m for _, m, _ in outcomes),
        sorted(n for n, _, _ in outcomes),
        sorted(n for n, _, d in outcomes if d),
    )


async def provision_shared(svc: Services) -> None:
    """Create missing shared collections; refuse to start on a dimension change.

    Idempotent and safe when several workers start at once.
    """
    for _slug, name, spec in svc.catalog.items():
        physical = shared_physical_name(name)
        info = await svc.store.collection_info(physical)
        if info is None:
            created = await svc.store.create_collection(
                physical, spec.dimension, sparse=svc.store.capabilities.sparse
            )
            logger.info("Shared collection %r %s", name, "created" if created else "already present")
            continue
        if info.dimension != spec.dimension:
            raise SystemExit(
                f"Shared collection '{name}' stores {info.dimension}-dimensional vectors "
                f"but SHARED_COLLECTIONS declares {spec.dimension}. Existing vectors cannot "
                "be resized: restore the original dimension or use a new collection name."
            )
        await svc.store.ensure_indexes(physical)

    if len(svc.catalog):
        slugs = {slug for slug, _, _ in svc.catalog.items()}
        shadowed = sum(
            1
            for physical in await svc.store.list_collections()
            if not physical.startswith(SHARED_PREFIX)
            and physical.rsplit("__", 1)[-1] in slugs
        )
        if shadowed:
            logger.warning(
                "%d personal collection(s) share a name with a shared collection and are "
                "no longer reachable by that name",
                shadowed,
            )


async def backfill_indexes(svc: Services) -> int:
    """Converge payload indexes on every collection (cheap no-op when present)."""
    names = await svc.store.list_collections()
    for name in names:
        await svc.store.ensure_indexes(name)
    return len(names)
