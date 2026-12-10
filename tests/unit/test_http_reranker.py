"""Remote cross-encoder (tei / cohere formats) against a mocked HTTP server."""

import json

import httpx
import pytest
from pydantic import ValidationError

from src.app.core.errors import RerankModelNotAllowed, Unavailable
from src.app.core.executor import CpuExecutor
from src.app.core.settings import Settings
from src.app.rerankers.http import HttpCrossEncoder
from src.app.services.container import build_reranker

CANDIDATES = [{"id": "a", "text": "cats"}, {"id": "b", "text": "dogs"}, {"id": "c", "chunks": ["fish", "food"]}]


def server(handler, seen):
    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.MockTransport(wrapped)


def reranker(api_format, handler, seen, **kw):
    return HttpCrossEncoder(
        url="http://reranker/rerank",
        api_format=api_format,
        default_model="BAAI/bge-reranker-base",
        allowed_models=["BAAI/bge-reranker-base", "other/model"],
        concurrency=2,
        max_candidates=10,
        timeout=1,
        transport=server(handler, seen),
        **kw,
    )


def candidates():
    return [dict(c) for c in CANDIDATES]


async def test_tei_format():
    seen = []
    tei = reranker("tei", lambda r: httpx.Response(200, json=[
        {"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}, {"index": 2, "score": 0.5}]), seen)
    out = await tei.rerank("pets", candidates(), top_k=2, model="BAAI/bge-reranker-base")
    assert [c["id"] for c in out] == ["b", "c"] and out[0]["rerank_score"] == 0.9
    assert json.loads(seen[0].content) == {"query": "pets", "texts": ["cats", "dogs", "fish food"], "truncate": True}


async def test_cohere_format_sends_model_and_key():
    seen = []
    body = {"results": [{"index": 2, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.7},
                        {"index": 1, "relevance_score": 0.2}]}
    co = reranker("cohere", lambda r: httpx.Response(200, json=body), seen, api_key="secret")
    out = await co.rerank("pets", candidates(), top_k=3, model="other/model")
    assert [c["id"] for c in out] == ["c", "a", "b"]
    sent = json.loads(seen[0].content)
    assert sent["model"] == "other/model" and sent["documents"][2] == "fish food" and sent["top_n"] == 3
    assert seen[0].headers["authorization"] == "Bearer secret"


def test_tei_serves_only_its_own_model():
    tei = reranker("tei", lambda r: httpx.Response(200), [])
    assert tei.allowed_models == ["BAAI/bge-reranker-base"]
    with pytest.raises(RerankModelNotAllowed):
        tei.resolve_model("other/model")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503),
        httpx.Response(200, json=[{"index": 0, "score": 1.0}]),  # not every passage scored
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, content=b"not json"),
    ],
)
async def test_bad_responses_are_503(response, caplog):
    tei = reranker("tei", lambda r: response, [])
    with pytest.raises(Unavailable, match="reranking service is unavailable"):
        await tei.rerank("secret query", candidates(), top_k=2, model="BAAI/bge-reranker-base")
    assert "secret query" not in caplog.text and "cats" not in caplog.text


async def test_network_error_is_503():
    def boom(request):
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(Unavailable):
        await reranker("tei", boom, []).rerank("q", candidates(), top_k=1, model="BAAI/bge-reranker-base")


async def test_close_releases_the_client():
    tei = reranker("tei", lambda r: httpx.Response(200, json=[{"index": 0, "score": 1}]), [])
    await tei.rerank("q", candidates()[:1], top_k=1, model="BAAI/bge-reranker-base")
    await tei.close()
    assert tei._client.is_closed


class TestSettings:
    def build(self, **kw):
        return Settings(_env_file=None, qdrant_url="http://q", **kw)

    def test_onnx_is_the_default(self):
        s = self.build()
        assert s.rerank_backend == "onnx"
        assert build_reranker(s, CpuExecutor(1), 1).backend == "onnx"

    def test_remote_backend(self):
        s = self.build(rerank_backend="cohere", rerank_url="http://r/v1/rerank",
                       rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        r = build_reranker(s, CpuExecutor(1), 1)
        assert r.backend == "cohere"
        assert r.default_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"  # remote names are not rewritten

    def test_remote_backend_needs_a_url(self):
        with pytest.raises(ValidationError, match="needs RERANK_URL"):
            self.build(rerank_backend="tei")

    def test_url_without_remote_backend_fails(self):
        with pytest.raises(ValidationError, match="RERANK_BACKEND is onnx"):
            self.build(rerank_url="http://r/rerank")


async def test_search_uses_the_remote_reranker(client, services, monkeypatch):
    from tests.conftest import add, vector

    remote = reranker("tei", lambda r: httpx.Response(200, json=[
        {"index": i, "score": float(i)} for i in range(len(json.loads(r.content)["texts"]))]), [])
    monkeypatch.setattr(services, "reranker", remote)
    await add(client, "docs", [{"embedding": vector(0), "text": "first"}, {"embedding": vector(1), "text": "second"}])
    response = await client.post("/v2/search", json={
        "collection": "docs", "mode": "similarity", "query_embedding": vector(0), "query_text": "q",
        "top_k": 2, "rerank": {"method": "cross_encoder"}})
    assert response.status_code == 200, response.text
    assert [r["rerank_score"] for r in response.json()["results"]] == [1.0, 0.0]
