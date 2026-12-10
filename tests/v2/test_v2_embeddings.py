"""/v2/collections/{collection}/embeddings."""

import pytest

from tests.conftest import ALICE, BOB, add, vector

pytestmark = pytest.mark.asyncio
BASE = "/v2/collections/notes/embeddings"


class TestCreate:
    async def test_batch_returns_records_with_timestamps(self, client):
        body = (
            await client.post(
                BASE,
                json={"items": [{"embedding": vector(1), "chunks": ["a"], "embedding_model": "m"},
                                {"embedding": vector(2), "chunks": ["b"], "embedding_model": "m", "topic": "t"}]},
            )
        ).json()
        assert body["count"] == 2 and body["scope"] == "personal"
        record = body["items"][1]
        assert record["topic"] == "t" and record["vector_dim"] == 4
        assert record["created_by"] == ALICE
        assert record["created_at"].endswith("Z") and record["created_at"] == record["updated_at"]

    async def test_mixed_dimensions_in_one_batch(self, client):
        response = await client.post(
            BASE,
            json={"items": [{"embedding": [1.0, 2.0], "chunks": ["a"], "embedding_model": "m"},
                            {"embedding": [1.0, 2.0, 3.0], "chunks": ["b"], "embedding_model": "m"}]},
        )
        assert response.status_code == 422
        assert "one dimension" in response.json()["detail"]

    async def test_dimension_fixed_by_first_write(self, client):
        await add(client, "notes", [{"embedding": vector()}])
        response = await client.post(BASE, json={"items": [{"embedding": [1.0, 2.0], "chunks": ["x"], "embedding_model": "m"}]})
        assert response.status_code == 409
        assert response.json()["code"] == "vector_dimension_mismatch"

    @pytest.mark.parametrize(
        "item",
        [
            {"embedding": [], "chunks": ["a"], "embedding_model": "m"},
            {"embedding": [1.0], "chunks": [], "embedding_model": "m"},
            {"embedding": [1.0], "chunks": ["  "], "embedding_model": "m"},
            {"embedding": [1.0], "chunks": ["a"], "embedding_model": " "},
            {"embedding": [1.0], "chunks": ["a"]},
            {"embedding": [1.0], "chunks": ["a"], "embedding_model": "m", "user_id": "bob"},
        ],
    )
    async def test_invalid_items(self, client, item):
        response = await client.post(BASE, json={"items": [item]})
        assert response.status_code == 422
        assert response.json()["errors"]

    async def test_empty_batch(self, client):
        assert (await client.post(BASE, json={"items": []})).status_code == 422

    async def test_unusable_collection_name(self, client):
        response = await client.post(
            "/v2/collections/!!!/embeddings", json={"items": [{"embedding": [1.0], "chunks": ["a"], "embedding_model": "m"}]}
        )
        assert response.status_code == 422 and response.json()["code"] == "invalid_collection_name"


class TestReadUpdateDelete:
    async def test_get_patch_delete(self, client):
        (pid,) = await add(client, "notes", [{"embedding": vector(), "chunks": ["first"]}])
        got = (await client.get(f"{BASE}/{pid}")).json()
        assert got["chunks"] == ["first"]

        patched = (await client.patch(f"{BASE}/{pid}", json={"chunks": ["second"], "topic": "t"})).json()
        assert patched["chunks"] == ["second"] and patched["topic"] == "t"
        assert patched["created_at"] == got["created_at"] and patched["updated_at"] >= got["updated_at"]

        # The keyword index follows the new text.
        hits = (await client.post("/v2/search", json={"collection": "notes", "mode": "keyword", "query_text": "second"})).json()
        assert [h["id"] for h in hits["results"]] == [pid]

        assert (await client.delete(f"{BASE}/{pid}")).status_code == 204
        assert (await client.get(f"{BASE}/{pid}")).status_code == 404

    async def test_patch_can_clear_topic(self, client):
        (pid,) = await add(client, "notes", [{"embedding": vector(), "topic": "t"}])
        assert (await client.patch(f"{BASE}/{pid}", json={"topic": None})).json()["topic"] is None

    async def test_empty_patch(self, client):
        (pid,) = await add(client, "notes", [{"embedding": vector()}])
        response = await client.patch(f"{BASE}/{pid}", json={})
        assert response.status_code == 422 and "at least one field" in response.json()["detail"]

    async def test_other_users_points_are_404(self, client):
        (pid,) = await add(client.as_user(BOB), "notes", [{"embedding": vector()}])
        alice = client.as_user(ALICE)
        assert (await alice.get(f"{BASE}/{pid}")).status_code == 404
        assert (await alice.patch(f"{BASE}/{pid}", json={"topic": "x"})).status_code == 404
        assert (await alice.delete(f"{BASE}/{pid}")).status_code == 404

    async def test_listing_pages(self, client):
        await add(client, "notes", [{"embedding": vector(float(i))} for i in range(1, 6)])
        first = (await client.get(f"{BASE}?limit=3")).json()
        assert first["count"] == 3 and first["next_cursor"]
        rest = (await client.get(f"{BASE}?limit=3&cursor={first['next_cursor']}")).json()
        assert rest["count"] == 2 and rest["next_cursor"] is None


class TestBulkDelete:
    async def test_by_ids_filter_and_all(self, client):
        ids = await add(
            client, "notes", [{"embedding": vector(1), "topic": "a"}, {"embedding": vector(2), "topic": "b"},
                              {"embedding": vector(3), "topic": "b"}]
        )
        url = f"{BASE}:delete"
        assert (await client.post(url, json={"ids": [ids[0]]})).json()["deleted"] == 1
        assert (await client.post(url, json={"filter": {"topic": "b"}})).json()["deleted"] == 2

    async def test_all_drops_the_emptied_collection(self, client):
        await add(client, "notes", [{"embedding": vector()}])
        body = (await client.post(f"{BASE}:delete", json={"all": True})).json()
        assert body == {"collection": "notes", "scope": "personal", "deleted": 1, "collection_dropped": True}

    @pytest.mark.parametrize("selector", [{}, {"ids": ["a"], "all": True}, {"ids": []}])
    async def test_exactly_one_selector(self, client, selector):
        assert (await client.post(f"{BASE}:delete", json=selector)).status_code == 422
