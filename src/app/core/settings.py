"""Environment-backed configuration. Every knob of the image is set here."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from ..domain.shared import SharedCollectionSpec, validate_catalog
from .auth_config import AuthConfig, IssuerSpec, Preset, resolve_auth, split_list

# Variables from older releases. Starting with one set is an error (rather than
# silently ignoring it), so an un-migrated deployment cannot boot without auth.
RETIRED_ENV = {
    "TAPIS_ISSUER": "AUTH_ISSUER",
    "TAPIS_JWKS_URL": "AUTH_JWKS_URL",
    "TAPIS_TENANT_ID": "AUTH_TENANTS",
}

# Accepted for backward compatibility; each maps to the fastembed ONNX model id.
RERANK_MODEL_ALIASES = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/ms-marco-MiniLM-L-12-v2": "Xenova/ms-marco-MiniLM-L-12-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}


def canonical_rerank_model(name: str) -> str:
    name = name.strip()
    return RERANK_MODEL_ALIASES.get(name, name)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="", extra="ignore", populate_by_name=True,
        str_strip_whitespace=True,  # a stray space in a pod env value must not break startup
    )
    _auth: AuthConfig = PrivateAttr()

    # --- Vector store ---
    vector_store: Literal["qdrant"] = "qdrant"
    qdrant_url: str
    qdrant_api_key: str | None = None
    qdrant_prefer_grpc: bool = False
    qdrant_timeout: int = Field(30, ge=1)

    # --- App ---
    allowed_origins: Annotated[list[str], NoDecode] = ["*"]  # "*", comma list or JSON
    v1_sunset: str | None = None  # HTTP-date for the /v1 Sunset header

    # --- Auth (resolved in core/auth_config.py) ---
    auth_preset: Preset = "none"
    auth_issuer: str | None = None
    auth_jwks_url: str | None = None
    auth_issuers: list[IssuerSpec] = []
    auth_audience: str | None = None
    auth_headers: str | None = None  # comma list
    auth_algorithms: str = "RS256"  # comma list
    auth_username_claim: str | None = None  # comma list
    auth_tenant_claim: str | None = None
    auth_required_claims: dict[str, str | list[str]] | None = None
    auth_leeway_seconds: int = Field(30, ge=0)
    auth_jwks_cache_seconds: int = Field(300, ge=1)
    auth_jwks_min_refresh_seconds: int = Field(30, ge=0)
    auth_http_timeout_seconds: float = Field(5.0, gt=0)
    auth_anonymous_user: str = Field("anonymous", min_length=1)
    auth_tenants: str | None = None  # comma list

    # --- Performance (0 = sized from the CPU limit) ---
    web_concurrency: int = Field(2, ge=1)
    cpu_pool_size: int = Field(0, ge=0)
    onnx_threads: int = Field(0, ge=0)
    rerank_concurrency: int = Field(0, ge=0)
    collection_cache_seconds: float = Field(30.0, ge=0)

    # --- Search / rerank (English text) ---
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_allowed_models: Annotated[list[str], NoDecode] = [  # comma list or JSON
        "Xenova/ms-marco-MiniLM-L-6-v2",
        "BAAI/bge-reranker-base",
    ]
    rerank_preload: bool = False
    rerank_max_candidates: int = Field(128, ge=1)
    rerank_backend: Literal["onnx", "tei", "cohere"] = "onnx"  # tei/cohere = remote service
    rerank_url: str | None = None  # full endpoint, e.g. http://reranker:8080/rerank
    rerank_api_key: str | None = None
    rerank_timeout_seconds: float = Field(10.0, gt=0)
    fastembed_cache_path: str | None = None  # model download cache; the image sets /opt/models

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
        "qdrant_api_key", "auth_issuer", "auth_jwks_url", "auth_audience", "auth_headers",
        "auth_username_claim", "auth_tenant_claim", "auth_tenants", "v1_sunset", "shared_collections_file", "rerank_url", "rerank_api_key", "fastembed_cache_path",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="before")
    @classmethod
    def _strip_values(cls, data: object) -> object:
        if isinstance(data, dict):
            return {k: v.strip() if isinstance(v, str) else v for k, v in data.items()}
        return data

    @field_validator("allowed_origins", "rerank_allowed_models", mode="before")
    @classmethod
    def _list(cls, value: object) -> object:
        return split_list(value) if isinstance(value, str) else value

    @field_validator("qdrant_url")
    @classmethod
    def _required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be set.")
        return value.strip()

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.rerank_backend == "onnx":
            if self.rerank_url:
                raise ValueError("RERANK_URL is set but RERANK_BACKEND is onnx; set RERANK_BACKEND=tei or cohere.")
            # Legacy names map to ONNX ids; remote servers keep the name as given.
            self.rerank_model = canonical_rerank_model(self.rerank_model)
            self.rerank_allowed_models = [canonical_rerank_model(v) for v in self.rerank_allowed_models]
        elif not self.rerank_url:
            raise ValueError(f"RERANK_BACKEND={self.rerank_backend} needs RERANK_URL.")
        self.rerank_allowed_models = list(dict.fromkeys(self.rerank_allowed_models))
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
        retired = [f"{old} -> {new}" for old, new in RETIRED_ENV.items() if os.environ.get(old)]
        if retired:
            raise ValueError(
                f"Rename retired variables: {', '.join(retired)} (and set AUTH_PRESET). "
                "See docs/configuration.md#auth."
            )
        self._auth = resolve_auth(self)
        return self

    def auth_config(self) -> AuthConfig:
        return self._auth


settings = Settings()  # type: ignore[call-arg]
