"""Building blocks for v2 models."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..common import Scalar

Scope = Literal["personal", "shared"]

CollectionName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"[A-Za-z0-9]"),
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Strict(BaseModel):
    """Request bodies reject unknown fields, so a typo is an error, not a no-op."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class SearchFilter(Strict):
    topic: Text | None = None
    metadata: dict[str, Scalar | list[Scalar]] = Field(
        default_factory=dict,
        description="Exact match per key (ANDed); a list means any-of. Keys address "
        "fields inside `metadata` only.",
    )
    text_contains: Text | None = Field(
        None,
        description="Full-text must-match over the chunks (word match, case-insensitive "
        "on a Qdrant server).",
    )
    created_after: AwareDatetime | None = Field(None, description="Inclusive, RFC 3339 with offset.")
    created_before: AwareDatetime | None = Field(None, description="Inclusive, RFC 3339 with offset.")

    @model_validator(mode="after")
    def _window(self) -> "SearchFilter":
        if self.created_after and self.created_before and self.created_after > self.created_before:
            raise ValueError("created_after must not be later than created_before.")
        return self
