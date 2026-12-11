"""Startup: store reachability, index backfill, shared provisioning, preload."""

import pytest

from src.app import main
from src.app.domain.shared import SharedCatalog, SharedCollectionSpec
from src.app.services import collections as svc_collections

SPEC = SharedCollectionSpec(dimension=4, embedding_model="m", editors=("amit",))


async def test_starts_cleanly_without_shared_collections(services):
    await main.startup(services)


async def test_aborts_when_the_store_is_unreachable(services, monkeypatch):
    async def down():
        return False

    monkeypatch.setattr(services.store, "health", down)
    with pytest.raises(SystemExit, match="not reachable"):
        await main.startup(services)


async def test_index_backfill_failure_does_not_block(services, monkeypatch):
    async def boom(_svc):
        raise RuntimeError("x")

    monkeypatch.setattr(main, "backfill_indexes", boom)
    await main.startup(services)


async def test_provisions_shared_collections_idempotently(services):
    services.catalog = SharedCatalog({"shared_docs": SPEC})
    await main.startup(services)
    await main.startup(services)  # second worker / restart
    info = await services.store.collection_info("_shared__shared_docs")
    assert info.dimension == 4 and info.has_sparse


async def test_refuses_a_dimension_change(services):
    services.catalog = SharedCatalog({"shared_docs": SPEC})
    await svc_collections.provision_shared(services)
    services.catalog = SharedCatalog(
        {"shared_docs": SharedCollectionSpec(dimension=8, embedding_model="m", editors=("amit",))}
    )
    with pytest.raises(SystemExit, match="cannot be resized"):
        await svc_collections.provision_shared(services)


async def test_warns_about_shadowed_personal_collections(services, caplog):
    await services.store.create_collection("alice_9f2a1c4e7b30__shared_docs", 4, sparse=False)
    services.catalog = SharedCatalog({"shared_docs": SPEC})
    await svc_collections.provision_shared(services)
    assert "no longer reachable" in caplog.text
    assert "alice" not in caplog.text


async def test_preload_when_enabled(services, monkeypatch):
    loaded = []

    async def fake_preload():
        loaded.append(True)

    monkeypatch.setattr(services.settings, "rerank_preload", True)
    monkeypatch.setattr(services.reranker, "preload", fake_preload)
    await main.startup(services)
    assert loaded == [True]


async def test_lifespan_builds_and_closes_services(monkeypatch, qdrant):
    from src.app.services.container import build_services
    from src.app.stores.qdrant import QdrantStore

    closed = []
    store = QdrantStore(qdrant)

    async def close():
        closed.append(True)

    monkeypatch.setattr(store, "close", close)
    monkeypatch.setattr(main, "build_services", lambda cfg: build_services(cfg, store=store))
    app = main.create_app()
    async with app.router.lifespan_context(app):
        assert app.state.services.store is store
    assert closed == [True]


async def test_none_mode_logs_a_loud_warning(caplog, monkeypatch):
    from fastapi import FastAPI

    from src.app.core.settings import Settings

    for name in ("AUTH_PRESET", "AUTH_ISSUER", "AUTH_JWKS_URL", "AUTH_TENANTS"):
        monkeypatch.delenv(name, raising=False)
    await main.start_auth(FastAPI(), Settings(_env_file=None))
    assert "AUTHENTICATION IS DISABLED" in caplog.text


async def test_failed_discovery_stops_startup(monkeypatch):
    from fastapi import FastAPI

    from src.app.core import security
    from src.app.core.settings import Settings

    def unreachable(url, timeout):
        raise ConnectionError(url)

    monkeypatch.setattr(security, "fetch_json", unreachable)
    for name in ("AUTH_ISSUER", "AUTH_JWKS_URL", "AUTH_TENANTS"):
        monkeypatch.delenv(name, raising=False)
    cfg = Settings(_env_file=None, auth_preset="oidc", auth_issuer="https://idp.example.org")
    with pytest.raises(SystemExit, match="discovery failed"):
        await main.start_auth(FastAPI(), cfg)


async def test_unwritable_model_cache_stops_startup_with_a_clear_message(services, monkeypatch):
    async def denied():
        raise PermissionError(13, "Permission denied", "/opt/models ")

    monkeypatch.setattr(services.settings, "rerank_preload", True)
    monkeypatch.setattr(services.reranker, "preload", denied)
    with pytest.raises(SystemExit, match="Unset FASTEMBED_CACHE_PATH"):
        await main.startup(services)


def test_model_cache_path_reaches_both_models(monkeypatch):
    from src.app.core.settings import Settings
    from src.app.services.container import build_services

    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/data/models ")
    svc = build_services(Settings(_env_file=None, qdrant_url="http://q"), store=object())
    assert svc.sparse._cache_dir == "/data/models"
    assert svc.reranker._cache_dir == "/data/models"
