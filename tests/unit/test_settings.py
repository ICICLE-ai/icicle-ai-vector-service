"""Configuration: shared-collection catalog validation, model aliases, defaults."""

import json

import pytest
from pydantic import ValidationError

from src.app.core.settings import Settings
from src.app.domain.shared import SharedCatalog, SharedCollectionSpec

SPEC = {"dimension": 768, "embedding_model": "BAAI/bge-base-en-v1.5", "editors": ["amit", "carol"]}


def build(**env) -> Settings:
    return Settings(**env)


class TestSharedCatalog:
    def test_absent_means_empty(self):
        assert build().shared_collections == {}

    def test_from_env_json(self, monkeypatch):
        monkeypatch.setenv("SHARED_COLLECTIONS", json.dumps({"shared_docs": SPEC}))
        spec = Settings().shared_collections["shared_docs"]
        assert spec.dimension == 768
        assert spec.admins == ("amit", "carol")  # defaults to editors

    def test_from_file(self, tmp_path):
        path = tmp_path / "shared.json"
        path.write_text(json.dumps({"shared_docs": SPEC}))
        assert "shared_docs" in build(shared_collections_file=path).shared_collections

    def test_env_and_file_together_is_an_error(self, tmp_path):
        path = tmp_path / "shared.json"
        path.write_text("{}")
        with pytest.raises(ValidationError, match="not both"):
            build(shared_collections_file=path, shared_collections={"a": SPEC})

    @pytest.mark.parametrize(
        "spec,message",
        [
            ({**SPEC, "editors": []}, "at least 1"),
            ({**SPEC, "editors": ["  "]}, "at least one username"),
            ({**SPEC, "admins": ["mallory"]}, "admins must also be editors"),
            ({**SPEC, "dimension": 0}, "greater than or equal to 1"),
            ({**SPEC, "embedding_model": " "}, "blank"),
            ({**SPEC, "distance": "dot"}, "cosine"),
            ({**SPEC, "unknown": 1}, "Extra inputs"),
        ],
    )
    def test_invalid_specs_fail_fast(self, spec, message):
        with pytest.raises(ValidationError, match=message):
            build(shared_collections={"shared_docs": spec})

    def test_names_that_collide_after_slugging(self):
        with pytest.raises(ValidationError, match="same name"):
            build(shared_collections={"shared-docs": SPEC, "Shared Docs": SPEC})

    def test_name_without_letters(self):
        with pytest.raises(ValidationError, match="no letters or digits"):
            build(shared_collections={"!!!": SPEC})

    def test_dimension_above_limit(self):
        with pytest.raises(ValidationError, match="MAX_VECTOR_DIM"):
            build(shared_collections={"s": {**SPEC, "dimension": 9000}})

    def test_catalog_lookup(self):
        catalog = SharedCatalog({"Shared Docs": SharedCollectionSpec(**SPEC)})
        assert catalog.get("shared-docs")[0] == "Shared Docs"
        assert catalog.get("other") is None
        assert len(catalog) == 1


class TestRerankModels:
    def test_legacy_names_are_aliased(self):
        s = build(rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2", rerank_allowed_models=["bge-reranker-base"])
        assert s.rerank_model == "Xenova/ms-marco-MiniLM-L-6-v2"
        assert "BAAI/bge-reranker-base" in s.rerank_allowed_models

    def test_default_model_is_always_allowed(self):
        s = build(rerank_model="BAAI/bge-reranker-base", rerank_allowed_models=["Xenova/ms-marco-MiniLM-L-6-v2"])
        assert s.rerank_allowed_models[0] == "BAAI/bge-reranker-base"


def test_log_level_is_case_insensitive():
    assert build(log_level="debug").log_level == "DEBUG"


def test_unknown_env_is_ignored(monkeypatch):
    monkeypatch.setenv("RERANK_MAX_LENGTH", "512")  # removed in v2; must not crash old pods
    Settings()


class TestRequiredAndBlankValues:
    def test_blank_optional_values_mean_unset(self):
        s = build(qdrant_api_key="", auth_audience="  ", v1_sunset="")
        assert s.qdrant_api_key is None and s.auth_audience is None and s.v1_sunset is None

    def test_blank_qdrant_url_fails(self):
        with pytest.raises(ValidationError, match="must be set"):
            build(qdrant_url=" ")


@pytest.mark.parametrize(
    "raw,expected",
    [("*", ["*"]), ('["*"]', ["*"]), ("https://a.org, https://b.org", ["https://a.org", "https://b.org"])],
)
def test_list_settings_accept_star_comma_or_json(monkeypatch, raw, expected):
    monkeypatch.setenv("ALLOWED_ORIGINS", raw)
    monkeypatch.setenv("RERANK_ALLOWED_MODELS", "BAAI/bge-reranker-base, Xenova/ms-marco-MiniLM-L-6-v2")
    s = Settings(_env_file=None, qdrant_url="http://q")
    assert s.allowed_origins == expected
    assert "BAAI/bge-reranker-base" in s.rerank_allowed_models


def test_surrounding_spaces_in_env_values_are_ignored(monkeypatch):
    """Pod UIs easily keep a trailing space; it must not change a URL, path or issuer."""
    monkeypatch.delenv("AUTH_TENANTS", raising=False)
    monkeypatch.setenv("QDRANT_URL", " http://q:6333 ")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/opt/models ")
    monkeypatch.setenv("AUTH_PRESET", "oidc ")
    monkeypatch.setenv("AUTH_ISSUER", "https://iss.example.org ")
    monkeypatch.setenv("AUTH_JWKS_URL", " https://iss.example.org/jwks")
    s = Settings(_env_file=None)
    assert s.qdrant_url == "http://q:6333" and s.fastembed_cache_path == "/opt/models"
    assert s.auth_config().issuers[0].issuer == "https://iss.example.org"
    assert s.auth_config().issuers[0].jwks_url == "https://iss.example.org/jwks"
