"""Qdrant implementation of :class:`app.stores.base.VectorStore`.

Layout: an unnamed dense vector (cosine) plus, on collections created since v2,
a sparse ``bm25`` vector with the IDF modifier. Hybrid search is fused
server-side with Reciprocal Rank Fusion.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Sequence

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from ...domain import filters as f
from ...domain.models import (
    CollectionInfo,
    PointRecord,
    SearchQuery,
    StoreCapabilities,
    StoredPoint,
)
from ..base import CollectionMissing
from .translate import to_filter, to_sparse

logger = logging.getLogger(__name__)

DENSE = ""
SPARSE = "bm25"
_FACET_SCROLL_CAP = 10_000
_SCROLL_PAGE = 512

_KEYWORD_FIELDS = (f.USER_ID_FIELD, f.TOPIC_FIELD, "embedding_model")


def _is_missing(exc: Exception) -> bool:
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code == 404
    return isinstance(exc, ValueError) and "not found" in str(exc).lower()


@asynccontextmanager
async def _guard() -> AsyncIterator[None]:
    try:
        yield
    except (UnexpectedResponse, ValueError) as exc:
        if _is_missing(exc):
            raise CollectionMissing() from exc
        raise


def _dense_of(vector: Any) -> list[float] | None:
    if isinstance(vector, dict):
        vector = vector.get(DENSE)
    return list(vector) if vector is not None else None


def _point(item: Any, with_vectors: bool) -> StoredPoint:
    return StoredPoint(
        id=str(item.id),
        payload=item.payload or {},
        score=getattr(item, "score", None),
        dense=_dense_of(item.vector) if with_vectors else None,
    )


class QdrantStore:
    capabilities = StoreCapabilities(
        backend="qdrant", sparse=True, native_fusion=True, full_text=True, datetime_filter=True
    )

    def __init__(self, client: AsyncQdrantClient) -> None:
        self.client = client

    @classmethod
    def from_settings(cls, settings: Any) -> "QdrantStore":
        return cls(
            AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                prefer_grpc=settings.qdrant_prefer_grpc,
                timeout=settings.qdrant_timeout,
                check_compatibility=False,
            )
        )

    async def health(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self.client.close()

    async def list_collections(self, prefix: str = "") -> list[str]:
        response = await self.client.get_collections()
        return sorted(c.name for c in response.collections or [] if c.name.startswith(prefix))

    async def collection_info(self, name: str) -> CollectionInfo | None:
        if not await self.client.collection_exists(name):
            return None
        try:
            info = await self.client.get_collection(name)
        except (UnexpectedResponse, ValueError) as exc:
            if _is_missing(exc):
                return None
            raise
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            vectors = vectors.get(DENSE)
        sparse = info.config.params.sparse_vectors or {}
        return CollectionInfo(
            name=name, dimension=getattr(vectors, "size", None), has_sparse=SPARSE in sparse
        )

    async def create_collection(self, name: str, dimension: int, *, sparse: bool) -> bool:
        try:
            await self.client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=dimension, distance=qm.Distance.COSINE),
                sparse_vectors_config=(
                    {SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)} if sparse else None
                ),
            )
        except (UnexpectedResponse, ValueError) as exc:
            if "already exists" in str(exc).lower() or getattr(exc, "status_code", None) == 409:
                return False
            raise
        await self.ensure_indexes(name, full_text=True)
        return True

    async def drop_collection(self, name: str) -> None:
        await self.client.delete_collection(collection_name=name)

    async def ensure_indexes(self, name: str, full_text: bool = False) -> None:
        """Best-effort; an existing index is a no-op. Full-text only on creation."""
        specs: list[tuple[str, Any]] = [(k, qm.PayloadSchemaType.KEYWORD) for k in _KEYWORD_FIELDS]
        specs.append((f.CREATED_FIELD, qm.PayloadSchemaType.DATETIME))
        if full_text:
            specs.append(
                (
                    f.TEXT_FIELD,
                    qm.TextIndexParams(
                        type=qm.TextIndexType.TEXT,
                        tokenizer=qm.TokenizerType.WORD,
                        lowercase=True,
                    ),
                )
            )
        for field, schema in specs:
            try:
                await self.client.create_payload_index(
                    collection_name=name, field_name=field, field_schema=schema, wait=True
                )
            except Exception as exc:  # pragma: no cover - depends on server state
                logger.debug("Payload index %s not created: %s", field, type(exc).__name__)

    async def upsert(self, name: str, points: Sequence[PointRecord]) -> None:
        structs = [
            qm.PointStruct(
                id=p.id,
                vector={DENSE: p.dense, SPARSE: to_sparse(p.sparse)} if p.sparse else p.dense,
                payload=p.payload,
            )
            for p in points
        ]
        async with _guard():
            await self.client.upsert(collection_name=name, points=structs, wait=True)

    async def get(
        self, name: str, ids: Sequence[str], *, with_vectors: bool = False
    ) -> list[StoredPoint]:
        async with _guard():
            found = await self.client.retrieve(
                collection_name=name, ids=list(ids), with_vectors=with_vectors
            )
        return [_point(p, with_vectors) for p in found]

    async def delete(self, name: str, flt: f.Filter) -> None:
        async with _guard():
            await self.client.delete(
                collection_name=name,
                points_selector=qm.FilterSelector(filter=to_filter(flt) or qm.Filter()),
                wait=True,
            )

    async def count(self, name: str, flt: f.Filter | None = None) -> int:
        async with _guard():
            result = await self.client.count(
                collection_name=name, count_filter=to_filter(flt), exact=True
            )
        return result.count

    async def scroll(
        self,
        name: str,
        flt: f.Filter | None,
        limit: int,
        offset: str | None = None,
        fields: Sequence[str] | None = None,
    ) -> tuple[list[StoredPoint], str | None]:
        async with _guard():
            records, next_offset = await self.client.scroll(
                collection_name=name,
                scroll_filter=to_filter(flt),
                limit=limit,
                offset=offset,
                with_payload=list(fields) if fields else True,
                with_vectors=False,
            )
        return (
            [_point(r, False) for r in records],
            str(next_offset) if next_offset is not None else None,
        )

    async def distinct(
        self, name: str, key: str, flt: f.Filter | None, limit: int
    ) -> tuple[list[str], bool]:
        try:
            response = await self.client.facet(
                collection_name=name, key=key, facet_filter=to_filter(flt), limit=limit
            )
            values = sorted(str(h.value) for h in response.hits if h.value is not None)
            return values, len(values) >= limit
        except Exception:
            logger.debug("facet unavailable, falling back to scroll")

        values: set[str] = set()
        offset: str | None = None
        seen = 0
        while seen < _FACET_SCROLL_CAP:
            records, offset = await self.scroll(name, flt, _SCROLL_PAGE, offset, fields=[key])
            if not records:
                break
            seen += len(records)
            values.update(str(r.payload[key]) for r in records if r.payload.get(key) is not None)
            if offset is None:
                break
        ordered = sorted(values)
        return ordered[:limit], seen >= _FACET_SCROLL_CAP or len(ordered) > limit

    async def search(self, name: str, query: SearchQuery) -> list[StoredPoint]:
        qfilter = to_filter(query.filter)
        kwargs: dict[str, Any] = {
            "collection_name": name,
            "limit": query.limit,
            "with_payload": True,
            "with_vectors": query.with_vectors,
        }
        if query.dense is not None and query.sparse is not None:
            prefetch_limit = query.prefetch_limit or query.limit
            kwargs.update(
                prefetch=[
                    qm.Prefetch(query=query.dense, filter=qfilter, limit=prefetch_limit),
                    qm.Prefetch(
                        query=to_sparse(query.sparse),
                        using=SPARSE,
                        filter=qfilter,
                        limit=prefetch_limit,
                    ),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                query_filter=qfilter,
            )
        elif query.sparse is not None:
            kwargs.update(query=to_sparse(query.sparse), using=SPARSE, query_filter=qfilter)
        elif query.dense is not None:
            kwargs.update(query=query.dense, query_filter=qfilter)
        else:
            raise ValueError("A search needs a dense or sparse query vector.")
        async with _guard():
            response = await self.client.query_points(**kwargs)
        return [_point(p, query.with_vectors) for p in response.points]
