"""/v2/collections listing, deletion, purge; /v2/capabilities; health probes."""

import pytest

from tests.conftest import BOB, add, vector

pytestmark = pytest.mark.asyncio


async def test_list_personal_with_details(client):
    await add(client, "biology", [{"embedding": vector(), "topic": "plant"}])
    page = (await client.get("/v2/collections?detail=full")).json()
    (item,) = page["collections"]
    assert item["collection"] == "biology" and item["scope"] == "personal"
    assert item["can_write"] and item["hybrid_enabled"] and item["topics"] == ["plant"]
    assert page["total"] == 1 and page["next_offset"] is None


async def test_list_never_shows_other_users(client):
    await add(client.as_user(BOB), "secret", [{"embedding": vector()}])
    assert (await client.as_user("alice").get("/v2/collections")).json()["total"] == 0


async def test_get_and_delete(client):
    await add(client, "biology", [{"embedding": vector()}])
    assert (await client.get("/v2/collections/biology")).json()["points"] == 1
    body = (await client.delete("/v2/collections/biology")).json()
    assert body["deleted"] == 1 and body["collection_dropped"] is True
    assert (await client.get("/v2/collections/biology")).status_code == 404


async def test_purge_needs_confirmation(client):
    await add(client, "a", [{"embedding": vector()}])
    response = await client.delete("/v2/collections")
    assert response.status_code == 400 and response.json()["code"] == "confirmation_required"
    body = (await client.delete("/v2/collections?confirm=true")).json()
    assert body["deleted"] == 1 and body["collections_affected"] == ["a"]


async def test_capabilities(client):
    caps = (await client.get("/v2/capabilities")).json()
    assert {m["name"] for m in caps["search_modes"]} == {"similarity", "mmr", "hybrid", "keyword"}
    assert caps["store"]["backend"] == "qdrant" and caps["language"] == "en"
    assert caps["rerank_default_model"] in caps["rerank_allowed_models"]


async def test_readiness(client):
    assert (await client.get("/readyz")).json() == {"ready": True}


async def test_v1_responses_are_marked_deprecated(client):
    response = await client.get("/v1/collections")
    assert response.headers["deprecation"] == "true"
    assert "successor-version" in response.headers["link"]
    assert "deprecation" not in (await client.get("/v2/collections")).headers


async def test_unknown_v2_route_is_a_problem(client):
    response = await client.get("/v2/nope")
    assert response.status_code == 404 and response.json()["code"] == "not_found"
