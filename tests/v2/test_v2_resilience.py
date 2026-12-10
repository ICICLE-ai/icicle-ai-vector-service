"""Edge paths: capability gaps, collections vanishing mid-request, store fallbacks."""

from dataclasses import replace

import pytest
from qdrant_client.http.exceptions import UnexpectedResponse

from src.app.api.deps import get_services
from src.app.core.settings import settings
from src.app.main import app
from src.app.services.container import build_services
from src.app.stores import CollectionMissing, build_store
from src.app.stores.qdrant import QdrantStore
from src.app.stores.qdrant.store import _is_missing
from tests.conftest import add, vector
from tests.fakes import InMemoryStore



class TestCapabilityGaps:
    @pytest.fixture
    async def limited(self, client):
        store = InMemoryStore()
        store.capabilities = replace(store.capabilities, sparse=False, full_text=False, datetime_filter=False)
        svc = build_services(settings, store=store)
        app.dependency_overrides[get_services] = lambda: svc
        await add(client, "c", [{"embedding": vector()}])
        yield client
        svc.cpu.shutdown()

    @pytest.mark.parametrize(
        "body",
        [
            {"mode": "keyword", "query_text": "x"},
            {"mode": "similarity", "query_embedding": vector(), "filter": {"text_contains": "x"}},
            {"mode": "similarity", "query_embedding": vector(), "filter": {"created_after": "2026-01-01T00:00:00Z"}},
        ],
    )
    async def test_unsupported_features_are_501(self, limited, body):
        response = await limited.post("/v2/search", json={"collection": "c", **body})
        assert response.status_code == 501 and response.json()["code"] == "capability_not_supported"

    async def test_capabilities_hide_text_modes(self, limited):
        modes = {m["name"] for m in (await limited.get("/v2/capabilities")).json()["search_modes"]}
        assert modes == {"similarity", "mmr"}


class TestVanishingCollections:
    """Another worker may drop a collection between the cache check and the call."""

    @pytest.fixture
    async def flaky(self, client, services, monkeypatch):
        (pid,) = await add(client, "c", [{"embedding": vector()}])

        async def gone(*args, **kwargs):
            raise CollectionMissing()

        for method in ("search", "upsert", "get", "count", "scroll"):
            monkeypatch.setattr(services.store, method, gone)
        return client, pid

    async def test_each_operation_answers_404(self, flaky):
        client, pid = flaky
        base = "/v2/collections/c"
        calls = [
            client.post("/v2/search", json={"collection": "c", "mode": "similarity", "query_embedding": vector()}),
            client.post(f"{base}/embeddings", json={"items": [{"embedding": vector(), "chunks": ["x"], "embedding_model": "m"}]}),
            client.get(f"{base}/embeddings/{pid}"),
            client.get(f"{base}/embeddings"),
            client.get(base),
            client.post(f"{base}/embeddings:delete", json={"ids": [pid]}),
            client.delete(base),
        ]
        for call in calls:
            response = await call
            assert response.status_code == 404, response.text

    async def test_patch_after_vanishing(self, client, services, monkeypatch):
        (pid,) = await add(client, "c", [{"embedding": vector()}])

        async def gone(*args, **kwargs):
            raise CollectionMissing()

        monkeypatch.setattr(services.store, "upsert", gone)
        assert (await client.patch(f"/v2/collections/c/embeddings/{pid}", json={"topic": "t"})).status_code == 404


class TestQdrantAdapter:
    def test_registry_builds_qdrant_without_connecting(self):
        assert isinstance(build_store(settings), QdrantStore)

    def test_missing_detection(self):
        assert _is_missing(UnexpectedResponse(404, "Not Found", b"", None))
        assert not _is_missing(UnexpectedResponse(500, "Boom", b"", None))
        assert _is_missing(ValueError("Collection x not found"))

    async def test_health_false_when_unreachable(self, qdrant, monkeypatch):
        store = QdrantStore(qdrant)

        async def boom():
            raise ConnectionError()

        monkeypatch.setattr(qdrant, "get_collections", boom)
        assert await store.health() is False

    async def test_distinct_falls_back_to_scroll(self, qdrant, monkeypatch):
        store = QdrantStore(qdrant)
        await store.create_collection("c", 2, sparse=False)
        from src.app.domain.models import PointRecord

        await store.upsert(
            "c",
            [PointRecord(f"00000000-0000-0000-0000-00000000000{i}", [1.0, i], {"topic": f"t{i % 3}"}) for i in range(6)],
        )

        async def no_facet(**kwargs):
            raise RuntimeError("facet unsupported")

        monkeypatch.setattr(qdrant, "facet", no_facet)
        values, truncated = await store.distinct("c", "topic", None, 2)
        assert values == ["t0", "t1"] and truncated is True

    async def test_search_requires_a_vector(self, qdrant):
        from src.app.domain.models import SearchQuery

        with pytest.raises(ValueError):
            await QdrantStore(qdrant).search("c", SearchQuery(limit=1))

    async def test_info_of_a_collection_dropped_mid_read(self, qdrant, monkeypatch):
        store = QdrantStore(qdrant)
        await store.create_collection("c", 2, sparse=False)

        async def gone(name):
            raise UnexpectedResponse(404, "Not Found", b"", None)

        monkeypatch.setattr(qdrant, "get_collection", gone)
        assert await store.collection_info("c") is None
