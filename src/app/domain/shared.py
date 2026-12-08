"""Shared-collection catalog: declared in config, readable by every tenant user."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Lowercase, collapse non-alphanumeric runs to '_', strip the edges."""
    return _SLUG_RE.sub("_", value.lower()).strip("_")


class SharedCollectionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension: int = Field(ge=1, le=65536)
    distance: Literal["cosine"] = "cosine"
    embedding_model: str = Field(min_length=1)
    read: Literal["tenant"] = "tenant"
    editors: tuple[str, ...] = Field(min_length=1)
    admins: tuple[str, ...] | None = None

    @field_validator("embedding_model")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("embedding_model must not be blank.")
        return value

    @field_validator("editors", "admins")
    @classmethod
    def _clean_users(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        cleaned = tuple(dict.fromkeys(u.strip() for u in value if u.strip()))
        if not cleaned:
            raise ValueError("must list at least one username.")
        return cleaned

    @model_validator(mode="after")
    def _admins_are_editors(self) -> "SharedCollectionSpec":
        if self.admins is None:
            object.__setattr__(self, "admins", self.editors)
        elif not set(self.admins) <= set(self.editors):
            missing = sorted(set(self.admins) - set(self.editors))
            raise ValueError(f"admins must also be editors; not editors: {missing}.")
        return self


def validate_catalog(catalog: dict[str, SharedCollectionSpec], max_dim: int) -> None:
    """Fail fast on names that collide or are unusable, and on oversize vectors."""
    seen: dict[str, str] = {}
    for name, spec in catalog.items():
        slug = slugify(name)
        if not slug:
            raise ValueError(f"Shared collection name {name!r} has no letters or digits.")
        if slug in seen:
            raise ValueError(
                f"Shared collections {seen[slug]!r} and {name!r} map to the same name {slug!r}."
            )
        if spec.dimension > max_dim:
            raise ValueError(
                f"Shared collection {name!r}: dimension {spec.dimension} exceeds "
                f"MAX_VECTOR_DIM={max_dim}."
            )
        seen[slug] = name


class SharedCatalog:
    """Lookup by user-facing name (slug-insensitive)."""

    def __init__(self, specs: dict[str, SharedCollectionSpec]) -> None:
        self._by_slug = {slugify(name): (name, spec) for name, spec in specs.items()}

    def get(self, collection: str) -> tuple[str, SharedCollectionSpec] | None:
        return self._by_slug.get(slugify(collection))

    def items(self) -> list[tuple[str, str, SharedCollectionSpec]]:
        """``(slug, display_name, spec)`` for every entry, sorted by slug."""
        return [(slug, name, spec) for slug, (name, spec) in sorted(self._by_slug.items())]

    def __len__(self) -> int:
        return len(self._by_slug)
