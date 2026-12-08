"""Shared collections: tenant-wide reads, editor writes, admin deletes."""

import pytest

from tests.conftest import ALICE, BOB, CAROL, add, store, vector

pytestmark = pytest.mark.asyncio

AMIT = "amit"  # admin + editor
SPEC = {"dimension": 4, "embedding_model": "test-model", "editors": [AMIT, CAROL], "admins": [AMIT]}
URL = "/v2/collections/shared_icicle/embeddings"


@pytest.fixture
async def shared(client, declare_shared):
    await declare_shared(shared_icicle=SPEC)
    ids = await add(client.as_user(AMIT), "shared_icicle", [{"embedding": vector(), "chunks": ["shared knowledge base"]}])
    return ids[0]


async def test_everyone_can_search(client, shared):
    for user in (ALICE, BOB, AMIT):
        for body in (
            {"mode": "similarity", "query_embedding": vector()},
            {"mode": "keyword", "query_text": "knowledge"},
            {"mode": "mmr", "query_embedding": vector()},
            {"mode": "similarity", "query_embedding": vector(), "query_text": "kb", "rerank": {"method": "cross_encoder"}},
        ):
            response = await client.as_user(user).post("/v2/search", json={"collection": "shared_icicle", **body})
            assert response.status_code == 200, (user, body, response.text)
            assert response.json()["scope"] == "shared"
            assert [r["id"] for r in response.json()["results"]] == [shared]


async def test_v1_retrieve_reaches_shared_too(client, shared):
    response = await client.as_user(BOB).post(
        "/v1/retrieve", json={"collection": "shared_icicle", "query_embedding": vector()}
    )
    assert [r["id"] for r in response.json()["results"]] == [shared]


@pytest.mark.parametrize(
    "user,write,admin",
    [(AMIT, 201, 200), (CAROL, 201, 403), (BOB, 403, 403)],
)
async def test_access_matrix(client, shared, services, user, write, admin):
    actor = client.as_user(user)
    new = await actor.post(URL, json={"items": [{"embedding": vector(2), "chunks": ["x"], "embedding_model": "test-model"}]})
    assert new.status_code == write
    patch = await actor.patch(f"{URL}/{shared}", json={"topic": "t"})
    assert patch.status_code == (200 if write == 201 else 403)
    if write == 403:
        assert new.json()["code"] == "shared_read_only"
        assert (await actor.delete(f"{URL}/{shared}")).status_code == 403
        assert (await actor.post(f"{URL}:delete", json={"ids": [shared]})).status_code == 403
    wipe = await actor.delete("/v2/collections/shared_icicle")
    assert wipe.status_code == admin
    if admin == 403:
        assert wipe.json()["code"] in ("shared_admin_only", "shared_read_only")
        assert await services.store.count("_shared__shared_icicle") >= 1


async def test_admin_delete_empties_but_never_drops(client, shared, services):
    body = (await client.as_user(AMIT).delete("/v2/collections/shared_icicle")).json()
    assert body["deleted"] == 1 and body["collection_dropped"] is False
    assert await services.store.collection_info("_shared__shared_icicle") is not None


async def test_editor_bulk_all_is_admin_only(client, shared):
    assert (await client.as_user(CAROL).post(f"{URL}:delete", json={"all": True})).status_code == 403


async def test_model_and_dimension_are_enforced(client, shared):
    wrong_model = await client.as_user(AMIT).post(
        URL, json={"items": [{"embedding": vector(), "chunks": ["x"], "embedding_model": "other"}]}
    )
    assert wrong_model.status_code == 409 and wrong_model.json()["code"] == "embedding_model_mismatch"
    wrong_dim = await client.as_user(AMIT).post(
        URL, json={"items": [{"embedding": [1.0, 2.0], "chunks": ["x"], "embedding_model": "test-model"}]}
    )
    assert wrong_dim.json()["code"] == "vector_dimension_mismatch"
    query = await client.as_user(BOB).post(
        "/v2/search",
        json={"collection": "shared_icicle", "mode": "similarity", "query_embedding": vector(), "embedding_model": "other"},
    )
    assert query.status_code == 409


async def test_listing_shows_shared_with_permissions(client, shared):
    reader = (await client.as_user(BOB).get("/v2/collections")).json()["collections"]
    assert reader == [
        {**reader[0], "collection": "shared_icicle", "scope": "shared", "can_write": False,
         "embedding_model": "test-model", "points": 1}
    ]
    assert (await client.as_user(AMIT).get("/v2/collections?scope=shared")).json()["collections"][0]["can_write"]
    assert (await client.as_user(BOB).get("/v2/collections?scope=personal")).json()["total"] == 0
    assert (await client.as_user(BOB).get("/v1/collections")).json()["total"] == 0  # v1 lists personal only


async def test_creator_hidden_from_readers(client, shared):
    reader = (await client.as_user(BOB).get(f"{URL}/{shared}")).json()
    editor = (await client.as_user(CAROL).get(f"{URL}/{shared}")).json()
    assert reader["created_by"] is None and editor["created_by"] == AMIT


async def test_editor_update_keeps_creator_and_records_editor(client, shared):
    body = (await client.as_user(CAROL).patch(f"{URL}/{shared}", json={"topic": "x"})).json()
    assert body["created_by"] == AMIT and body["updated_by"] == CAROL


async def test_purge_never_touches_shared(client, shared, services):
    await store(client.as_user(AMIT), collection="mine")
    body = (await client.as_user(AMIT).delete("/v2/collections?confirm=true")).json()
    assert body["collections_affected"] == ["mine"]
    assert await services.store.count("_shared__shared_icicle") == 1


async def test_without_shared_config_the_name_is_just_personal(client):
    await add(client, "shared_icicle", [{"embedding": vector()}])
    assert (await client.get("/v2/collections/shared_icicle")).json()["scope"] == "personal"
