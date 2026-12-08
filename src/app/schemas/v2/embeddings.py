"""Embedding resources under ``/v2/collections/{collection}/embeddings``."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field, model_validator

from ...core.settings import settings
from ..common import Vector
from .common import Scope, SearchFilter, Strict, Text

ChunkText = Annotated[str, Field(min_length=1, max_length=settings.max_text_chars)]
Chunks = Annotated[list[ChunkText], Field(min_length=1, max_length=settings.max_chunks)]


def _non_blank(chunks: list[str] | None) -> None:
    if chunks is not None and any(not c.strip() for c in chunks):
        raise ValueError("chunks must not contain blank strings.")


class EmbeddingIn(Strict):
    embedding: Vector
    chunks: Chunks = Field(description="Passage text. Indexed for keyword search and reranking.")
    embedding_model: Text = Field(description="Model that produced `embedding`.")
    text: Annotated[str, Field(max_length=settings.max_text_chars)] | None = Field(
        None, description="Optional full text; overrides the joined chunks for BM25 and reranking."
    )
    topic: Text | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_ids: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "EmbeddingIn":
        _non_blank(self.chunks)
        return self


class EmbeddingBatch(Strict):
    items: Annotated[list[EmbeddingIn], Field(min_length=1, max_length=settings.max_batch)]

    @model_validator(mode="after")
    def _one_dimension(self) -> "EmbeddingBatch":
        widths = {len(i.embedding) for i in self.items}
        if len(widths) > 1:
            raise ValueError(f"All embeddings in a batch must share one dimension; got {sorted(widths)}.")
        return self


class EmbeddingPatch(Strict):
    embedding: Vector | None = None
    chunks: Chunks | None = None
    text: Annotated[str, Field(max_length=settings.max_text_chars)] | None = None
    embedding_model: Text | None = None
    topic: Text | None = None
    metadata: dict[str, Any] | None = None
    token_ids: list[int] | None = None

    @model_validator(mode="after")
    def _check(self) -> "EmbeddingPatch":
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update.")
        _non_blank(self.chunks)
        return self


class EmbeddingRecord(BaseModel):
    id: str
    collection: str
    scope: Scope
    topic: str | None = None
    text: str | None = None
    chunks: list[str]
    metadata: dict
    token_ids: list[int]
    embedding_model: str
    vector_dim: int
    created_by: str | None = Field(
        None, description="Creator's username; shown on your own data and to shared-collection editors."
    )
    updated_by: str | None = None
    created_at: str
    updated_at: str


class EmbeddingBatchResult(BaseModel):
    collection: str
    scope: Scope
    count: int
    items: list[EmbeddingRecord]


class EmbeddingPage(BaseModel):
    collection: str
    scope: Scope
    count: int
    next_cursor: str | None = Field(None, description="Pass as ?cursor= for the next page.")
    items: list[EmbeddingRecord]


class DeleteSelector(Strict):
    """Exactly one of: ``ids``, ``filter``, or ``all=true``."""

    ids: Annotated[list[Text], Field(min_length=1, max_length=1000)] | None = None
    filter: SearchFilter | None = None
    all: bool = False

    @model_validator(mode="after")
    def _one(self) -> "DeleteSelector":
        chosen = sum([self.ids is not None, self.filter is not None, self.all])
        if chosen != 1:
            raise ValueError("Provide exactly one of ids, filter, or all=true.")
        return self


class DeleteResult(BaseModel):
    collection: str
    scope: Scope
    deleted: int
    collection_dropped: bool = False
