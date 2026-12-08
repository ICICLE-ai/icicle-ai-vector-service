"""Operational guarantees: non-blocking CPU work, no user info in logs, backend independence."""

import asyncio
import logging
import time

import pytest

from src.app.api.deps import get_services
from src.app.main import app
from src.app.services.container import build_services
from tests.conftest import add, vector
from tests.fakes import InMemoryStore

pytestmark = pytest.mark.asyncio


class _SlowModel:
    def rerank(self, query, passages):
        time.sleep(0.5)  # blocking, like real ONNX inference
        return [1.0] * len(passages)


async def test_cpu_work_does_not_block_the_event_loop(client, services):
    """A 0.5 s blocking rerank must not stall the loop: a 10 ms ticker keeps ticking."""
    await add(client, "c", [{"embedding": vector(), "chunks": ["x"]}])
    services.reranker._models[services.reranker.default_model] = _SlowModel()
    done = asyncio.Event()

    async def ticker() -> float:
        worst = 0.0
        while not done.is_set():
            began = time.perf_counter()
            await asyncio.sleep(0.01)
            worst = max(worst, time.perf_counter() - began - 0.01)
        return worst

    lag = asyncio.create_task(ticker())
    response = await client.post(
        "/v2/search",
        json={"collection": "c", "mode": "similarity", "query_embedding": vector(), "query_text": "q",
              "rerank": {"method": "cross_encoder"}},
    )
    done.set()
    assert response.status_code == 200
    assert await lag < 0.1


async def test_logs_never_contain_user_information(client, declare_shared, caplog):
    secret_user, secret_collection, secret_query = "zelda-private", "tax-returns-2026", "my salary details"
    caplog.set_level(logging.DEBUG)
    actor = client.as_user(secret_user)
    await add(actor, secret_collection, [{"embedding": vector(), "chunks": ["confidential"]}])
    await actor.post(
        "/v2/search",
        json={"collection": secret_collection, "mode": "hybrid", "query_embedding": vector(), "query_text": secret_query},
    )
    await actor.get(f"/v2/collections/{secret_collection}")
    await actor.get("/v2/collections/missing-thing")
    await actor.post("/v1/retrieve", json={"collection": secret_collection, "query_embedding": vector()})
    await actor.delete("/v2/collections?confirm=true")

    text = caplog.text
    for secret in (secret_user, "zelda", secret_collection, "tax_returns", secret_query, "confidential", "missing-thing"):
        assert secret not in text, secret
    assert "POST /v2/search 200" in text and "/v2/collections/{collection}" in text


class TestOtherBackend:
    """The same HTTP flows on the pure-Python store (no native fusion)."""

    @pytest.fixture
    async def memory_client(self, client):
        from src.app.core.settings import settings

        svc = build_services(settings, store=InMemoryStore())
        app.dependency_overrides[get_services] = lambda: svc
        yield client
        svc.cpu.shutdown()

    async def test_full_flow(self, memory_client):
        c = memory_client
        await add(
            c,
            "docs",
            [
                {"embedding": [1.0, 0, 0, 0], "chunks": ["Paris is the capital of France"], "topic": "geo"},
                {"embedding": [0, 1.0, 0, 0], "chunks": ["CRISPR gene editing"], "topic": "bio"},
            ],
        )
        for body in (
            {"mode": "similarity", "query_embedding": [1.0, 0, 0, 0]},
            {"mode": "mmr", "query_embedding": [1.0, 0, 0, 0]},
            {"mode": "keyword", "query_text": "capital France"},
            {"mode": "hybrid", "query_embedding": [1.0, 0, 0, 0], "query_text": "capital France"},
        ):
            response = await c.post("/v2/search", json={"collection": "docs", **body, "filter": {"topic": "geo"}})
            assert response.status_code == 200, response.text
            assert [r["chunks"][0][:5] for r in response.json()["results"]] == ["Paris"]
        caps = (await c.get("/v2/capabilities")).json()["store"]
        assert caps == {"backend": "memory", "sparse": True, "native_fusion": False, "full_text": True, "datetime_filter": True}
        assert (await c.delete("/v2/collections/docs")).json()["deleted"] == 2
