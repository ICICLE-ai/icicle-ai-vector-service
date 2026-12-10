"""POST /v2/search: modes, rerank, filters, and the errors each can raise."""

import json

import pytest

from tests.conftest import ALICE, BOB, add

pytestmark = pytest.mark.asyncio

DOCS = [
    ("The Eiffel Tower in Paris is 330 metres tall and was completed in 1889.", [0.99, 0.1, 0, 0], "travel"),
    ("Paris is the capital and most populous city of France.", [0.95, 0.1, 0, 0], "geo"),
    ("Berlin is the capital of Germany and its largest city.", [0.90, 0.1, 0, 0], "geo"),
    ("CRISPR gene editing enables precise genome changes.", [0.1, 0.9, 0, 0], "bio"),
]
Q = [1.0, 0.0, 0.0, 0.0]


async def seed(client, collection="facts"):
    return await add(
        client,
        collection,
        [{"embedding": v, "chunks": [t], "topic": topic, "metadata": {"lang": "en"}} for t, v, topic in DOCS],
    )


async def search(client, expect=200, **body):
    response = await client.post("/v2/search", json={"collection": "facts", **body})
    assert response.status_code == expect, response.text
    return response.json()


class TestModes:
    async def test_similarity(self, client):
        await seed(client)
        body = await search(client, mode="similarity", query_embedding=Q, top_k=2)
        assert body["mode"] == "similarity" and body["scope"] == "personal"
        assert body["results"][0]["chunks"][0].startswith("The Eiffel Tower")
        assert body["results"][0]["rerank_score"] is None
        assert body["results"][0]["created_at"].endswith("Z")

    async def test_mmr_diversifies(self, client):
        await seed(client)
        body = await search(client, mode="mmr", query_embedding=Q, top_k=2, fetch_k=4, **{"lambda": 0.0})
        assert body["candidates"] == 4 and len(body["results"]) == 2
        assert all(r["rerank_score"] is not None for r in body["results"])

    async def test_keyword_ranks_by_bm25(self, client):
        await seed(client)
        body = await search(client, mode="keyword", query_text="genome editing CRISPR", top_k=2)
        assert body["results"][0]["chunks"][0].startswith("CRISPR")

    async def test_hybrid_fuses_both_signals(self, client):
        await seed(client)
        body = await search(client, mode="hybrid", query_embedding=Q, query_text="capital of France", top_k=3)
        assert body["mode"] == "hybrid"
        top_two = [r["chunks"][0][:5] for r in body["results"][:2]]
        assert "Paris" in top_two  # both dense and BM25 like it

    async def test_cross_encoder_rerank_promotes_the_answer(self, client):
        await seed(client)
        body = await search(
            client,
            mode="similarity",
            query_embedding=Q,
            query_text="What is the capital of France?",
            top_k=2,
            rerank={"method": "cross_encoder", "fetch_k": 4},
        )
        assert body["results"][0]["chunks"][0].startswith("Paris is the capital")
        assert body["rerank"] == {"method": "cross_encoder", "model": "Xenova/ms-marco-MiniLM-L-6-v2"}

    async def test_cosine_rescore_on_keyword_results(self, client):
        await seed(client)
        body = await search(
            client, mode="keyword", query_text="capital", query_embedding=Q, top_k=2, rerank={"method": "cosine_rescore"}
        )
        scores = [r["rerank_score"] for r in body["results"]]
        assert scores == sorted(scores, reverse=True)


class TestFilters:
    async def test_topic_metadata_and_text(self, client):
        await seed(client)
        body = await search(
            client,
            mode="similarity",
            query_embedding=Q,
            filter={"topic": "geo", "metadata": {"lang": ["en", "fr"]}, "text_contains": "Germany"},
        )
        assert [r["chunks"][0][:6] for r in body["results"]] == ["Berlin"]

    async def test_created_window(self, client):
        await seed(client)
        future = await search(client, mode="similarity", query_embedding=Q, filter={"created_after": "2999-01-01T00:00:00Z"})
        past = await search(client, mode="similarity", query_embedding=Q, filter={"created_after": "2000-01-01T00:00:00Z"})
        assert future["results"] == [] and len(past["results"]) == 4

    async def test_other_users_data_is_never_returned(self, client):
        await seed(client.as_user(BOB))
        await add(client.as_user(ALICE), "facts", [{"embedding": Q, "chunks": ["alice only"]}])
        body = await search(client.as_user(ALICE), mode="keyword", query_text="Paris capital")
        assert all("Paris" not in r["chunks"][0] for r in body["results"])


class TestErrors:
    async def test_missing_collection_is_a_problem_document(self, client):
        response = await client.post("/v2/search", json={"collection": "ghost", "mode": "similarity", "query_embedding": Q})
        assert response.status_code == 404
        assert response.headers["content-type"].startswith("application/problem+json")
        body = response.json()
        assert body["code"] == "collection_not_found" and body["status"] == 404
        assert body["request_id"] == response.headers["x-request-id"]

    async def test_wrong_query_dimension(self, client):
        await seed(client)
        body = await search(client, expect=409, mode="similarity", query_embedding=[1.0, 0.0])
        assert body["code"] == "vector_dimension_mismatch"
        assert body["context"] == {"collection": "facts", "expected": 4, "got": 2}

    @pytest.mark.parametrize(
        "body,fragment",
        [
            ({"mode": "hybrid", "query_embedding": Q}, "query_text"),
            ({"mode": "keyword"}, "query_text"),
            ({"mode": "similarity"}, "query_embedding"),
            ({"mode": "warp", "query_embedding": Q}, "mode"),
            ({"mode": "similarity", "query_embedding": Q, "rerank": {"method": "cross_encoder"}}, "requires query_text"),
            ({"mode": "keyword", "query_text": "x", "rerank": {"method": "cosine_rescore"}}, "requires query_embedding"),
            ({"mode": "mmr", "query_embedding": Q, "top_k": 20, "fetch_k": 5}, "fetch_k must be at least top_k"),
            ({"mode": "similarity", "query_embedding": [float("nan")] * 4}, "finite"),
            ({"mode": "similarity", "query_embedding": Q, "surprise": 1}, "Extra inputs"),
            ({"mode": "similarity", "query_embedding": Q, "filter": {"created_after": "2026-01-01"}}, "timezone"),
        ],
    )
    async def test_validation_messages(self, client, body, fragment):
        response = await client.post(
            "/v2/search",
            content=json.dumps({"collection": "facts", **body}),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422, response.text
        problem = response.json()
        assert problem["code"] == "validation_error"
        assert fragment.lower() in (problem["detail"] + str(problem["errors"])).lower()

    async def test_disallowed_rerank_model_fails_before_any_lookup(self, client):
        body = await search(
            client,
            expect=400,
            collection="never-created",
            mode="similarity",
            query_embedding=Q,
            query_text="q",
            rerank={"method": "cross_encoder", "model": "attacker/model"},
        )
        assert body["code"] == "rerank_model_not_allowed"

    async def test_legacy_collection_without_bm25(self, client, services):
        """A v1-era collection (dense only) keeps similarity/mmr and explains keyword/hybrid."""
        from src.app.domain.models import Owner, PointRecord
        from src.app.domain.naming import physical_name

        physical = physical_name(Owner(ALICE, "icicleai"), "legacy")
        await services.store.create_collection(physical, 4, sparse=False)
        await services.store.upsert(
            physical,
            [PointRecord("00000000-0000-0000-0000-000000000001", Q, {"user_id": ALICE, "chunks": ["old"]})],
        )
        assert (await search(client, collection="legacy", mode="similarity", query_embedding=Q))["results"]
        problem = await search(client, expect=409, collection="legacy", mode="keyword", query_text="old")
        assert problem["code"] == "sparse_index_missing"
        listed = (await client.get("/v2/collections/legacy")).json()
        assert listed["hybrid_enabled"] is False


async def test_server_timing_and_request_id_headers(client):
    await seed(client)
    response = await client.post(
        "/v2/search",
        json={"collection": "facts", "mode": "hybrid", "query_embedding": Q, "query_text": "Paris"},
        headers={"X-Request-ID": "trace-123"},
    )
    assert response.headers["x-request-id"] == "trace-123"
    timing = response.headers["server-timing"]
    assert "bm25;dur=" in timing and "store;dur=" in timing and "total;dur=" in timing
