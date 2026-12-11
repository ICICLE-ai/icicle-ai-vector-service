"""The dependency container: one per process, built at startup, held on app.state."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..core.executor import CpuExecutor, default_pool_size
from ..core.settings import Settings
from ..domain.models import CollectionInfo
from ..domain.shared import SharedCatalog
from ..encoders.sparse import Bm25Encoder, SparseEncoder
from ..rerankers.base import CrossEncoder
from ..rerankers.http import HttpCrossEncoder
from ..rerankers.onnx import OnnxCrossEncoder
from ..stores.base import VectorStore
from ..stores.registry import build_store


class CollectionCache:
    """Short-lived cache of collection metadata. Positive entries only, so a
    collection created by another worker is never hidden behind a stale miss."""

    def __init__(self, store: VectorStore, ttl_seconds: float) -> None:
        self._store = store
        self._ttl = ttl_seconds
        self._entries: dict[str, tuple[float, CollectionInfo]] = {}

    async def get(self, name: str, *, refresh: bool = False) -> CollectionInfo | None:
        now = time.monotonic()
        if not refresh and self._ttl > 0:
            entry = self._entries.get(name)
            if entry and entry[0] > now:
                return entry[1]
        info = await self._store.collection_info(name)
        if info is None:
            self._entries.pop(name, None)
        elif self._ttl > 0:
            self._entries[name] = (now + self._ttl, info)
        return info

    def invalidate(self, name: str) -> None:
        self._entries.pop(name, None)


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    catalog: SharedCatalog
    cpu: CpuExecutor
    sparse: SparseEncoder
    reranker: CrossEncoder
    collections: CollectionCache

    async def close(self) -> None:
        await self.reranker.close()
        await self.store.close()
        self.cpu.shutdown()


def build_reranker(settings: Settings, cpu: CpuExecutor, pool: int) -> CrossEncoder:
    common = dict(
        default_model=settings.rerank_model,
        allowed_models=settings.rerank_allowed_models,
        concurrency=settings.rerank_concurrency or pool,
        max_candidates=settings.rerank_max_candidates,
    )
    if settings.rerank_backend == "onnx":
        return OnnxCrossEncoder(
            cpu, threads=settings.onnx_threads or 1, cache_dir=settings.fastembed_cache_path, **common
        )
    return HttpCrossEncoder(
        url=settings.rerank_url or "",
        api_format=settings.rerank_backend,
        timeout=settings.rerank_timeout_seconds,
        api_key=settings.rerank_api_key,
        **common,
    )


def quiet_onnxruntime() -> None:
    """Hide ONNX Runtime's startup warnings (telemetry id, PCI bus probing); errors still show."""
    try:
        import onnxruntime

        onnxruntime.set_default_logger_severity(3)
    except Exception:  # pragma: no cover - optional dependency
        pass


def build_services(settings: Settings, store: VectorStore | None = None) -> Services:
    quiet_onnxruntime()
    pool = settings.cpu_pool_size or default_pool_size(settings.web_concurrency)
    cpu = CpuExecutor(pool)
    store = store or build_store(settings)
    return Services(
        settings=settings,
        store=store,
        catalog=SharedCatalog(settings.shared_collections),
        cpu=cpu,
        sparse=Bm25Encoder(cpu, settings.sparse_model, settings.fastembed_cache_path),
        reranker=build_reranker(settings, cpu, pool),
        collections=CollectionCache(store, settings.collection_cache_seconds),
    )


def describe(services: Services) -> dict[str, Any]:
    """Non-sensitive startup summary for the log."""
    return {
        "store": services.store.capabilities.backend,
        "cpu_pool": services.cpu.max_workers,
        "shared_collections": len(services.catalog),
        "rerank_backend": services.reranker.backend,
        "rerank_model": services.reranker.default_model,
    }
