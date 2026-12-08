"""The storage contract. Services depend on this, never on a concrete database.

To add a backend: implement :class:`VectorStore`, translate
:mod:`app.domain.filters` into its native filter language, and register a
factory in :mod:`app.stores.registry`. ``tests/contract`` runs the same suite
against every registered implementation.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from ..domain.filters import Filter
from ..domain.models import (
    CollectionInfo,
    PointRecord,
    SearchQuery,
    StoreCapabilities,
    StoredPoint,
)


class CollectionMissing(Exception):
    """The collection vanished (e.g. dropped by another worker) mid-operation."""


@runtime_checkable
class VectorStore(Protocol):
    capabilities: StoreCapabilities

    async def health(self) -> bool: ...

    async def close(self) -> None: ...

    async def list_collections(self, prefix: str = "") -> list[str]: ...

    async def collection_info(self, name: str) -> CollectionInfo | None: ...

    async def create_collection(self, name: str, dimension: int, *, sparse: bool) -> bool:
        """Create if absent. Returns False (not an error) when it already exists."""
        ...

    async def drop_collection(self, name: str) -> None: ...

    async def ensure_indexes(self, name: str) -> None: ...

    async def upsert(self, name: str, points: Sequence[PointRecord]) -> None: ...

    async def get(
        self, name: str, ids: Sequence[str], *, with_vectors: bool = False
    ) -> list[StoredPoint]: ...

    async def delete(self, name: str, flt: Filter) -> None: ...

    async def count(self, name: str, flt: Filter | None = None) -> int: ...

    async def scroll(
        self,
        name: str,
        flt: Filter | None,
        limit: int,
        offset: str | None = None,
        fields: Sequence[str] | None = None,
    ) -> tuple[list[StoredPoint], str | None]: ...

    async def distinct(
        self, name: str, key: str, flt: Filter | None, limit: int
    ) -> tuple[list[str], bool]:
        """Distinct values of a payload key; the bool is True when truncated."""
        ...

    async def search(self, name: str, query: SearchQuery) -> list[StoredPoint]: ...
