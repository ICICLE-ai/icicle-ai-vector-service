"""``POST /v2/search``: one endpoint, four modes, optional rerank stage."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, model_validator

from ..common import Vector
from .common import CollectionName, Scope, SearchFilter, Strict, Text

TOP_K = Field(10, ge=1, le=100, description="Results to return.")
FETCH_K = Field(50, ge=1, le=500, description="Candidates fetched before diversification/reranking.")


class CrossEncoderRerank(Strict):
    method: Literal["cross_encoder"]
    model: str | None = Field(None, description="One of GET /v2/capabilities rerank.allowed_models.")
    fetch_k: int | None = Field(None, ge=1, le=500, description="Candidates to rerank (default 50).")


class CosineRescore(Strict):
    method: Literal["cosine_rescore"]
    fetch_k: int | None = Field(None, ge=1, le=500, description="Candidates to rescore (default 50).")


Rerank = Annotated[Union[CrossEncoderRerank, CosineRescore], Field(discriminator="method")]


class _Query(Strict):
    collection: CollectionName
    top_k: int = TOP_K
    filter: SearchFilter | None = None
    rerank: Rerank | None = None
    embedding_model: str | None = Field(
        None,
        description="Model that produced query_embedding. Checked against shared collections.",
    )

    @model_validator(mode="after")
    def _rerank_inputs(self):
        if self.rerank is None:
            return self
        if self.rerank.method == "cross_encoder" and not getattr(self, "query_text", None):
            raise ValueError("rerank.method 'cross_encoder' requires query_text.")
        if self.rerank.method == "cosine_rescore" and getattr(self, "query_embedding", None) is None:
            raise ValueError("rerank.method 'cosine_rescore' requires query_embedding.")
        if self.rerank.fetch_k is not None and self.rerank.fetch_k < self.top_k:
            raise ValueError("rerank.fetch_k must be at least top_k.")
        return self


class SimilarityQuery(_Query):
    """Dense nearest neighbours by cosine similarity."""

    mode: Literal["similarity"]
    query_embedding: Vector
    query_text: Text | None = Field(None, description="Only needed for cross_encoder rerank.")


class MmrQuery(_Query):
    """Dense search over fetch_k candidates, then Maximal Marginal Relevance."""

    mode: Literal["mmr"]
    query_embedding: Vector
    query_text: Text | None = Field(None, description="Only needed for cross_encoder rerank.")
    fetch_k: int = FETCH_K
    lambda_: float = Field(
        0.7, ge=0.0, le=1.0, alias="lambda", description="1.0 = pure relevance, 0.0 = pure diversity."
    )

    @model_validator(mode="after")
    def _k(self) -> "MmrQuery":
        if self.fetch_k < self.top_k:
            raise ValueError("fetch_k must be at least top_k.")
        return self


class HybridQuery(_Query):
    """Dense + BM25 keyword search, fused with Reciprocal Rank Fusion."""

    mode: Literal["hybrid"]
    query_embedding: Vector
    query_text: Text
    prefetch_k: int = Field(50, ge=1, le=500, description="Candidates taken from each side before fusion.")

    @model_validator(mode="after")
    def _k(self) -> "HybridQuery":
        if self.prefetch_k < self.top_k:
            raise ValueError("prefetch_k must be at least top_k.")
        return self


class KeywordQuery(_Query):
    """BM25 ranked full-text search (English)."""

    mode: Literal["keyword"]
    query_text: Text
    query_embedding: Vector | None = Field(None, description="Only needed for cosine_rescore.")


SearchRequest = Annotated[
    Union[SimilarityQuery, MmrQuery, HybridQuery, KeywordQuery], Field(discriminator="mode")
]


class SearchHit(BaseModel):
    id: str
    score: float = Field(description="Stage-one score: cosine (dense), BM25 (keyword) or RRF (hybrid).")
    rerank_score: float | None = Field(None, description="Set when MMR or a rerank stage ordered the result.")
    topic: str | None = None
    text: str | None = None
    chunks: list[str]
    metadata: dict
    embedding_model: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class RerankInfo(BaseModel):
    method: Literal["cross_encoder", "cosine_rescore"]
    model: str | None = None


class SearchResponse(BaseModel):
    collection: str
    scope: Scope
    mode: Literal["similarity", "mmr", "hybrid", "keyword"]
    rerank: RerankInfo | None = None
    top_k: int
    candidates: int = Field(description="Points retrieved before diversification/reranking.")
    results: list[SearchHit]
