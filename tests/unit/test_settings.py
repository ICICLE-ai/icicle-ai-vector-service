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
        monkeypatch.setenv("SHARED_COLLECTIONS", json.dumps({"shared_icicle": SPEC}))
        spec = Settings().shared_collections["shared_icicle"]
        assert spec.dimension == 768
        assert spec.admins == ("amit", "carol")  # defaults to editors

    def test_from_file(self, tmp_path):
        path = tmp_path / "shared.json"
        path.write_text(json.dumps({"shared_icicle": SPEC}))
        assert "shared_icicle" in build(shared_collections_file=path).shared_collections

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
            build(shared_collections={"shared_icicle": spec})

    def test_names_that_collide_after_slugging(self):
        with pytest.raises(ValidationError, match="same name"):
            build(shared_collections={"shared-icicle": SPEC, "Shared Icicle": SPEC})

    def test_name_without_letters(self):
        with pytest.raises(ValidationError, match="no letters or digits"):
            build(shared_collections={"!!!": SPEC})

    def test_dimension_above_limit(self):
        with pytest.raises(ValidationError, match="MAX_VECTOR_DIM"):
            build(shared_collections={"s": {**SPEC, "dimension": 9000}})

    def test_catalog_lookup(self):
        catalog = SharedCatalog({"Shared Icicle": SharedCollectionSpec(**SPEC)})
        assert catalog.get("shared-icicle")[0] == "Shared Icicle"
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

    @pytest.mark.parametrize("field", ["qdrant_url", "auth_issuer", "auth_jwks_url"])
    def test_blank_required_values_fail(self, field):
        with pytest.raises(ValidationError, match="must be set"):
            build(**{field: " "})

    def test_tapis_preset_requires_a_tenant(self, monkeypatch):
        monkeypatch.delenv("TAPIS_TENANT_ID", raising=False)
        with pytest.raises(ValidationError, match="AUTH_ALLOWED_TENANTS"):
            Settings(_env_file=None)

    def test_oidc_preset_needs_no_tenant(self, monkeypatch):
        monkeypatch.delenv("TAPIS_TENANT_ID", raising=False)
        assert Settings(_env_file=None, auth_preset="oidc").auth_config().allowed_tenants == frozenset()
