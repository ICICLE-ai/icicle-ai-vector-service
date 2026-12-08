"""One behavioural contract, run against every ``VectorStore`` implementation.

A new backend passes this suite before it is registered in ``stores/registry.py``.
"""

from datetime import datetime, timezone

import pytest
from qdrant_client import AsyncQdrantClient

from src.app.domain import filters as f
from src.app.domain.models import PointRecord, SearchQuery, SparseVector
from src.app.stores.base import CollectionMissing, VectorStore
from src.app.stores.qdrant import QdrantStore
from tests.fakes import InMemoryStore

NAME = "alice_000000000000__docs"
SV = SparseVector((1, 2), (1.0, 0.5))


@pytest.fixture(params=["qdrant", "memory"])
async def store(request) -> VectorStore:
    if request.param == "memory":
        yield InMemoryStore()
        return
    client = AsyncQdrantClient(location=":memory:")
    yield QdrantStore(client)
    await client.close()


def rec(pid: str, dense, user="alice", topic=None, sparse=None, chunks=("text",), created="2026-01-01T00:00:00.000Z"):
    return PointRecord(
        id=pid,
        dense=list(dense),
        sparse=sparse,
        payload={"user_id": user, "topic": topic, "chunks": list(chunks), "metadata": {"k": topic}, "created_at": created},
    )


IDS = [f"00000000-0000-0000-0000-00000000000{i}" for i in range(6)]


async def seeded(store: VectorStore) -> VectorStore:
    await store.create_collection(NAME, 3, sparse=True)
    await store.upsert(
        NAME,
        [
            rec(IDS[0], [1, 0, 0], topic="a", sparse=SV, chunks=("Gene editing",)),
            rec(IDS[1], [0, 1, 0], topic="b", chunks=("protein folding",), created="2026-06-01T00:00:00.000Z"),
            rec(IDS[2], [1, 1, 0], user="bob", topic="a"),
        ],
    )
    return store


async def test_satisfies_the_protocol(store):
    assert isinstance(store, VectorStore)
    assert await store.health()


async def test_create_is_idempotent_and_reports_layout(store):
    assert await store.create_collection(NAME, 3, sparse=True) is True
    assert await store.create_collection(NAME, 3, sparse=True) is False
    info = await store.collection_info(NAME)
    assert (info.dimension, info.has_sparse) == (3, True)
    assert await store.collection_info("missing") is None


async def test_list_by_prefix_and_drop(store):
    await store.create_collection(NAME, 3, sparse=False)
    await store.create_collection("bob_000000000000__x", 3, sparse=False)
    assert await store.list_collections("alice_") == [NAME]
    await store.drop_collection(NAME)
    assert await store.list_collections("alice_") == []


async def test_get_count_and_filters(store):
    await seeded(store)
    alice = f.Filter((f.owner_condition("alice"),))
    assert await store.count(NAME) == 3
    assert await store.count(NAME, alice) == 2
    assert await store.count(NAME, f.Filter((f.owner_condition("alice"), f.Eq("topic", "a")))) == 1
    assert await store.count(NAME, f.Filter((f.AnyOf("metadata.k", ("a", "b")),))) == 3
    assert await store.count(NAME, f.Filter((f.HasIds((IDS[0], IDS[2])),))) == 2
    assert await store.count(NAME, f.Filter((f.TextMatch("chunks", "Gene"),))) == 1
    after = datetime(2026, 3, 1, tzinfo=timezone.utc)
    assert await store.count(NAME, f.Filter((f.TimeRange("created_at", gte=after),))) == 1
    (got,) = await store.get(NAME, [IDS[0]], with_vectors=True)
    assert got.payload["topic"] == "a" and got.dense == pytest.approx([1, 0, 0])


async def test_dense_search_respects_the_filter(store):
    await seeded(store)
    hits = await store.search(NAME, SearchQuery(limit=5, dense=[1, 0.1, 0], filter=f.Filter((f.owner_condition("alice"),))))
    assert [h.id for h in hits] == [IDS[0], IDS[1]]
    assert hits[0].score > hits[1].score


async def test_sparse_search_only_returns_points_with_terms(store):
    await seeded(store)
    hits = await store.search(NAME, SearchQuery(limit=5, sparse=SparseVector((1,), (1.0,))))
    assert [h.id for h in hits] == [IDS[0]]


async def test_scroll_pages_and_distinct(store):
    await seeded(store)
    first, cursor = await store.scroll(NAME, None, 2)
    assert len(first) == 2 and cursor is not None
    rest, end = await store.scroll(NAME, None, 2, cursor)
    assert len(rest) == 1 and end is None
    values, truncated = await store.distinct(NAME, "topic", None, 10)
    assert values == ["a", "b"] and truncated is False


async def test_delete_by_filter(store):
    await seeded(store)
    await store.delete(NAME, f.Filter((f.owner_condition("bob"),)))
    assert await store.count(NAME) == 2
    await store.delete(NAME, f.Filter())
    assert await store.count(NAME) == 0


async def test_missing_collection_raises_collection_missing(store):
    with pytest.raises(CollectionMissing):
        await store.count("nope")
