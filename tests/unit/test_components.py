"""Small components: RRF fusion, the collection cache, the CPU executor, the reranker."""

import asyncio
import threading
import time

import pytest

from src.app.core.errors import RerankModelNotAllowed
from src.app.core.executor import CpuExecutor, available_cpus, default_pool_size
from src.app.domain.models import CollectionInfo, StoredPoint
from src.app.rerankers.onnx import OnnxCrossEncoder, candidate_text
from src.app.retrieval.fusion import rrf
from src.app.services.container import CollectionCache


def point(pid: str) -> StoredPoint:
    return StoredPoint(id=pid, payload={"n": pid})


class TestRrf:
    def test_points_in_both_lists_rise(self):
        fused = rrf([[point("a"), point("b")], [point("b"), point("c")]], limit=3)
        assert [p.id for p in fused] == ["b", "a", "c"]

    def test_scores_follow_the_formula(self):
        (top,) = rrf([[point("a")], [point("a")]], limit=1, k=60)
        assert top.score == pytest.approx(2 / 61)

    def test_limit(self):
        assert len(rrf([[point(str(i)) for i in range(10)]], limit=3)) == 3


class _Store:
    def __init__(self):
        self.calls = 0
        self.info: CollectionInfo | None = CollectionInfo("c", 4, True)

    async def collection_info(self, name):
        self.calls += 1
        return self.info


class TestCollectionCache:
    async def test_positive_hits_are_cached(self):
        store = _Store()
        cache = CollectionCache(store, ttl_seconds=60)
        await cache.get("c")
        await cache.get("c")
        assert store.calls == 1

    async def test_misses_are_never_cached(self):
        store = _Store()
        store.info = None
        cache = CollectionCache(store, ttl_seconds=60)
        await cache.get("c")
        store.info = CollectionInfo("c", 4, True)
        assert await cache.get("c") is not None

    async def test_refresh_and_invalidate(self):
        store = _Store()
        cache = CollectionCache(store, ttl_seconds=60)
        await cache.get("c")
        await cache.get("c", refresh=True)
        cache.invalidate("c")
        await cache.get("c")
        assert store.calls == 3

    async def test_zero_ttl_disables_caching(self):
        store = _Store()
        cache = CollectionCache(store, ttl_seconds=0)
        await cache.get("c")
        await cache.get("c")
        assert store.calls == 2


class TestExecutor:
    async def test_runs_off_the_event_loop_thread(self):
        cpu = CpuExecutor(2)
        loop_thread = threading.get_ident()
        assert await cpu.run(threading.get_ident) != loop_thread
        cpu.shutdown()

    def test_sizing(self):
        assert available_cpus() >= 1
        assert default_pool_size(workers=10_000) == 1


class _Model:
    def __init__(self, delay=0.0, log=None):
        self.delay, self.log = delay, log

    def rerank(self, query, passages):
        if self.log is not None:
            self.log.append(time.perf_counter())
        time.sleep(self.delay)
        return [float(len(p)) for p in passages]


def reranker(cpu, concurrency=4, **kw) -> OnnxCrossEncoder:
    return OnnxCrossEncoder(
        cpu,
        default_model="Xenova/ms-marco-MiniLM-L-6-v2",
        allowed_models=["Xenova/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"],
        threads=1,
        concurrency=concurrency,
        max_candidates=kw.get("max_candidates", 128),
    )


class TestCrossEncoder:
    def test_resolves_default_and_aliases(self):
        r = reranker(CpuExecutor(1))
        assert r.resolve_model(None) == "Xenova/ms-marco-MiniLM-L-6-v2"
        assert r.resolve_model("bge-reranker-base") == "BAAI/bge-reranker-base"

    def test_rejects_models_off_the_allowlist(self):
        with pytest.raises(RerankModelNotAllowed, match="not allowed"):
            reranker(CpuExecutor(1)).resolve_model("attacker/model")

    def test_candidate_text_prefers_text_then_chunks(self):
        assert candidate_text({"text": "t", "chunks": ["a"]}) == "t"
        assert candidate_text({"chunks": ["a", "b"]}) == "a b"

    async def test_orders_by_score_and_truncates(self):
        r = OnnxCrossEncoder(
            CpuExecutor(1), default_model="m", allowed_models=["m"], threads=1, concurrency=1, max_candidates=2
        )
        r._models["m"] = _Model()
        out = await r.rerank("q", [{"chunks": ["a"]}, {"chunks": ["ccc"]}, {"chunks": ["bbbbbb"]}], 5, "m")
        assert [c["chunks"][0] for c in out] == ["ccc", "a"]  # third dropped by max_candidates

    async def test_concurrency_is_capped(self):
        starts: list[float] = []
        r = OnnxCrossEncoder(
            CpuExecutor(4), default_model="m", allowed_models=["m"], threads=1, concurrency=1, max_candidates=10
        )
        r._models["m"] = _Model(delay=0.05, log=starts)
        await asyncio.gather(*(r.rerank("q", [{"chunks": ["x"]}], 1, "m") for _ in range(3)))
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        assert all(g >= 0.045 for g in gaps)  # serialised by the semaphore


class _LogitModel:
    def rerank(self, query, passages):
        return [-9.2, 0.0, 7.5, -800.0, 800.0][: len(passages)]


async def test_onnx_scores_are_sigmoid_and_keep_order():
    from src.app.rerankers.onnx import sigmoid

    r = reranker(CpuExecutor(1))
    r._models[r.default_model] = _LogitModel()
    cands = [{"id": str(i), "text": "t"} for i in range(5)]
    out = await r.rerank("q", cands, top_k=5, model=r.default_model)
    assert [c["id"] for c in out] == ["4", "2", "1", "0", "3"]  # same order as the logits
    assert all(0.0 <= c["rerank_score"] <= 1.0 for c in out)
    assert sigmoid(0.0) == 0.5 and sigmoid(7.5) == pytest.approx(0.99945, abs=1e-5)
