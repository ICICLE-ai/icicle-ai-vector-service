"""Types shared by v1 and v2 request/response models."""

from typing import Annotated, Any

from pydantic import BaseModel, Field, FiniteFloat

from ..core.settings import settings

# Finite numbers only (no NaN/Infinity), bounded length. Shared by both API versions.
Vector = Annotated[list[FiniteFloat], Field(min_length=1, max_length=settings.max_vector_dim)]
Scalar = str | int | float | bool


class MetadataFilter(BaseModel):
    """Match against the nested ``metadata`` payload. Conditions are ANDed; a list
    value means "any of". Keys are namespaced under ``metadata.``, so this cannot
    address top-level fields such as ``user_id``."""

    conditions: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value pairs to match against the metadata payload field",
    )


class HealthResponse(BaseModel):
    status: str
    version: str
    qdrant: str = Field(description="'ok' when the vector store answered, 'unreachable' otherwise.")
    cross_encoder: bool = Field(description="Whether cross-encoder reranking is installed.")
