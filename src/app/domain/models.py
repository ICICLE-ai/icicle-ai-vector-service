"""Value types shared by services and stores. No framework or database imports."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from .shared import SharedCollectionSpec, slugify

Scope = Literal["personal", "shared"]

SEPARATOR = "__"
SHARED_NAMESPACE = "_shared"
_HASH_LENGTH = 12
_MAX_READABLE = 40


@dataclass(frozen=True)
class Owner:
    """Who is asking. Built from the verified token only."""

    username: str
    tenant_id: str

    def __post_init__(self) -> None:
        if not self.username:
            raise ValueError("username must not be empty.")
        if not self.tenant_id:
            raise ValueError("tenant_id must not be empty.")

    @classmethod
    def from_context(cls, context: Any) -> "Owner":
        """Namespaces are per (tenant, username); without a tenant claim the issuer is the tenant."""
        return cls(username=context.username, tenant_id=context.tenant or context.issuer)

    @property
    def namespace(self) -> str:
        """``<readable>_<hash>``; the hash makes it unique per (tenant, username)."""
        digest = hashlib.sha256(
            f"{self.tenant_id}\0{self.username}".encode("utf-8")
        ).hexdigest()[:_HASH_LENGTH]
        return f"{slugify(self.username)[:_MAX_READABLE] or 'user'}_{digest}"

    @property
    def prefix(self) -> str:
        return f"{self.namespace}{SEPARATOR}"


@dataclass(frozen=True)
class Target:
    """A resolved collection: what the caller named, where it lives, and who owns it."""

    collection: str
    physical: str
    scope: Scope
    spec: SharedCollectionSpec | None = None

    @property
    def shared(self) -> bool:
        return self.scope == "shared"


@dataclass(frozen=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    dimension: int | None
    has_sparse: bool


@dataclass(frozen=True)
class StoreCapabilities:
    backend: str
    sparse: bool
    native_fusion: bool
    full_text: bool
    datetime_filter: bool


@dataclass
class PointRecord:
    """A point to write."""

    id: str
    dense: list[float]
    payload: dict[str, Any]
    sparse: SparseVector | None = None


@dataclass
class StoredPoint:
    """A point read back. ``score`` is set for search hits, ``dense`` when requested."""

    id: str
    payload: dict[str, Any]
    score: float | None = None
    dense: list[float] | None = None


@dataclass(frozen=True)
class SearchQuery:
    """One store-level search: dense, sparse, or both (hybrid, fused by the store)."""

    limit: int
    filter: Any = None
    dense: list[float] | None = None
    sparse: SparseVector | None = None
    prefetch_limit: int | None = None
    with_vectors: bool = False


@dataclass(frozen=True)
class Criteria:
    """Caller-supplied narrowing. Always ANDed under the tenancy condition."""

    topic: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    text_contains: str | None = None
    created_after: Any = None
    created_before: Any = None
