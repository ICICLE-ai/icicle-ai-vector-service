"""Environment-backed configuration. Every knob of the image is set here."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..domain.shared import SharedCollectionSpec, validate_catalog

# Accepted for backward compatibility; each maps to the fastembed ONNX model id.
RERANK_MODEL_ALIASES = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/ms-marco-MiniLM-L-12-v2": "Xenova/ms-marco-MiniLM-L-12-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}


def canonical_rerank_model(name: str) -> str:
    name = name.strip()
    return RERANK_MODEL_ALIASES.get(name, name)


@dataclass(frozen=True)
class AuthConfig:
    """Resolved token-validation rules (preset defaults + explicit overrides)."""

    issuer: str
    jwks_url: str
    audience: str | None
    headers: tuple[str, ...]
    algorithms: tuple[str, ...]
    username_claims: tuple[str, ...]
    tenant_claim: str | None
    allowed_tenants: frozenset[str]
    required_claims: dict[str, str]
    leeway_seconds: int
    jwks_cache_seconds: int


_PRESETS: dict[str, dict] = {
    "tapis": {
        "headers": ("X-Tapis-Token", "Authorization"),
        "username_claims": ("tapis/username", "sub"),
        "tenant_claim": "tapis/tenant_id",
        "required_claims": {"tapis/token_type": "access"},
    },
    "oidc": {
        "headers": ("Authorization",),
        "username_claims": ("sub",),
        "tenant_claim": None,
        "required_claims": {},
    },
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="", extra="ignore", populate_by_name=True
    )

    # --- Vector store ---
    vector_store: Literal["qdrant"] = "qdrant"
    qdrant_url: str
    qdrant_api_key: str | None = None
    qdrant_prefer_grpc: bool = False
    qdrant_timeout: int = Field(30, ge=1)

    # --- App ---
    app_env: str = "dev"
    allowed_origins: list[str] = ["*"]
    v1_sunset: str | None = Field(
        None, description="HTTP-date sent as the Sunset header on /v1 responses."
    )

    # --- Auth ---
    auth_preset: Literal["tapis", "oidc"] = "tapis"
    auth_issuer: str = Field(validation_alias=AliasChoices("AUTH_ISSUER", "TAPIS_ISSUER"))
    auth_jwks_url: str = Field(
        validation_alias=AliasChoices("AUTH_JWKS_URL", "TAPIS_JWKS_URL")
    )
    auth_audience: str | None = None
    auth_headers: list[str] | None = None
    auth_algorithms: list[str] = ["RS256"]
    auth_username_claim: str | None = None
    auth_tenant_claim: str | None = None
    auth_allowed_tenants: list[str] | None = None
    auth_required_claims: dict[str, str] | None = None
    auth_leeway_seconds: int = Field(30, ge=0)
    auth_jwks_cache_seconds: int = Field(300, ge=0)
    # Legacy single-tenant setting; folded into auth_allowed_tenants.
    tapis_tenant_id: str | None = None

    # --- Server / performance (0 = size automatically from the CPU limit) ---
    web_concurrency: int = Field(2, ge=1)
    cpu_pool_size: int = Field(0, ge=0)
    onnx_threads: int = Field(0, ge=0)
    rerank_concurrency: int = Field(0, ge=0)
    collection_cache_seconds: float = Field(30.0, ge=0)

    # --- Search / rerank (English text) ---
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_allowed_models: list[str] = [
        "Xenova/ms-marco-MiniLM-L-6-v2",
        "BAAI/bge-reranker-base",
    ]
    rerank_preload: bool = False
    rerank_max_candidates: int = Field(128, ge=1)

    # --- Storage ---
    drop_empty_collections: bool = True

    # --- Shared collections ---
    shared_collections: dict[str, SharedCollectionSpec] = {}
    shared_collections_file: Path | None = None

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"

    # --- Request limits ---
    max_vector_dim: int = Field(8192, ge=1, le=65536)
    max_batch: int = Field(256, ge=1, le=10_000)
    max_chunks: int = Field(1024, ge=1)
    max_text_chars: int = Field(100_000, ge=1)

    @field_validator(
        "qdrant_api_key", "auth_audience", "auth_username_claim", "auth_tenant_claim",
        "tapis_tenant_id", "v1_sunset", "shared_collections_file", mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("qdrant_url", "auth_issuer", "auth_jwks_url")
    @classmethod
    def _required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be set.")
        return value.strip()

    @field_validator("rerank_model")
    @classmethod
    def _canonical_model(cls, value: str) -> str:
        return canonical_rerank_model(value)

    @field_validator("rerank_allowed_models")
    @classmethod
    def _canonical_allowed(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(canonical_rerank_model(v) for v in value))

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.rerank_model not in self.rerank_allowed_models:
            self.rerank_allowed_models = [self.rerank_model, *self.rerank_allowed_models]
        if self.shared_collections_file is not None:
            if self.shared_collections:
                raise ValueError(
                    "Set SHARED_COLLECTIONS or SHARED_COLLECTIONS_FILE, not both."
                )
            raw = json.loads(self.shared_collections_file.read_text(encoding="utf-8"))
            self.shared_collections = {
                name: SharedCollectionSpec.model_validate(spec) for name, spec in raw.items()
            }
        validate_catalog(self.shared_collections, self.max_vector_dim)
        if self.auth_preset == "tapis" and not self.auth_config().allowed_tenants:
            raise ValueError(
                "The tapis auth preset needs AUTH_ALLOWED_TENANTS (or TAPIS_TENANT_ID); "
                "otherwise tokens from any tenant would be accepted."
            )
        return self

    def auth_config(self) -> AuthConfig:
        preset = _PRESETS[self.auth_preset]
        tenants = self.auth_allowed_tenants
        if tenants is None:
            tenants = [self.tapis_tenant_id] if self.tapis_tenant_id else []
        username_claims = (
            (self.auth_username_claim,) if self.auth_username_claim else preset["username_claims"]
        )
        return AuthConfig(
            issuer=self.auth_issuer,
            jwks_url=self.auth_jwks_url,
            audience=self.auth_audience,
            headers=tuple(self.auth_headers or preset["headers"]),
            algorithms=tuple(self.auth_algorithms),
            username_claims=username_claims,
            tenant_claim=self.auth_tenant_claim or preset["tenant_claim"],
            allowed_tenants=frozenset(tenants),
            required_claims=dict(
                preset["required_claims"]
                if self.auth_required_claims is None
                else self.auth_required_claims
            ),
            leeway_seconds=self.auth_leeway_seconds,
            jwks_cache_seconds=self.auth_jwks_cache_seconds,
        )


settings = Settings()  # type: ignore[call-arg]
