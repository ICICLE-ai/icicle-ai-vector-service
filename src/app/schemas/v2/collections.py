"""Collections and capabilities."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .common import Scope


class CollectionSummary(BaseModel):
    collection: str
    scope: Scope
    points: int = Field(description="Your points (personal) or all points (shared).")
    vector_dim: int | None = None
    hybrid_enabled: bool = Field(description="True when keyword/hybrid search is available.")
    can_write: bool
    embedding_model: str | None = Field(None, description="Declared model (shared collections).")
    topics: list[str] | None = Field(None, description="Only with detail=full; capped at 100.")
    embedding_models: list[str] | None = Field(None, description="Only with detail=full; capped at 100.")
    truncated: bool = False


class CollectionPage(BaseModel):
    count: int
    total: int
    next_offset: int | None = None
    collections: list[CollectionSummary]


class PurgeResult(BaseModel):
    deleted: int
    collections_affected: list[str]
    collections_dropped: list[str]


class RerankMethodInfo(BaseModel):
    name: Literal["cross_encoder", "cosine_rescore"]
    available: bool
    requires_query_text: bool
    requires_query_embedding: bool
    description: str


class SearchModeInfo(BaseModel):
    name: Literal["similarity", "mmr", "hybrid", "keyword"]
    requires: list[str]
    description: str


class StoreInfo(BaseModel):
    backend: str
    sparse: bool
    native_fusion: bool
    full_text: bool
    datetime_filter: bool


class Limits(BaseModel):
    max_vector_dim: int
    max_batch: int
    max_top_k: int = 100
    max_fetch_k: int = 500


class AuthInfo(BaseModel):
    preset: Literal["none", "oidc", "tapis"]
    headers: list[str] = Field(description="Send the token in the first of these; Authorization takes 'Bearer <jwt>'.")


class Capabilities(BaseModel):
    api_version: str
    service_version: str
    language: str = "en"
    search_modes: list[SearchModeInfo]
    rerank_methods: list[RerankMethodInfo]
    rerank_default_model: str
    rerank_allowed_models: list[str]
    store: StoreInfo
    limits: Limits
    auth: AuthInfo
