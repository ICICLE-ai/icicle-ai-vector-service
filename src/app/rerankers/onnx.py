"""Cross-encoder reranking on ONNX Runtime (via fastembed), CPU only.

A cross-encoder reads (query, passage) together, so it judges relevance rather
than vector geometry — one forward pass per candidate, which is why it only
runs over a shortlist. Inference runs in the CPU pool; a semaphore caps how
many batches run at once so reranking cannot starve plain searches.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import threading
from typing import Any

from ..core.errors import RerankModelNotAllowed, Unavailable
from ..core.executor import CpuExecutor
from ..core.settings import canonical_rerank_model

logger = logging.getLogger(__name__)


def is_available() -> bool:
    return importlib.util.find_spec("fastembed") is not None


def candidate_text(candidate: dict[str, Any]) -> str:
    text = candidate.get("text")
    if text:
        return str(text)
    return " ".join(str(chunk) for chunk in candidate.get("chunks") or [])


class OnnxCrossEncoder:
    def __init__(
        self,
        cpu: CpuExecutor,
        *,
        default_model: str,
        allowed_models: list[str],
        threads: int,
        concurrency: int,
        max_candidates: int,
    ) -> None:
        self.default_model = default_model
        self.allowed_models = allowed_models
        self.max_candidates = max_candidates
        self._cpu = cpu
        self._threads = threads
        self._concurrency = max(concurrency, 1)
        self._semaphore: asyncio.Semaphore | None = None
        self._models: dict[str, Any] = {}
        self._lock = threading.Lock()

    def resolve_model(self, requested: str | None) -> str:
        if requested is None:
            return self.default_model
        name = canonical_rerank_model(requested)
        if name not in self.allowed_models:
            raise RerankModelNotAllowed(
                f"Reranker model '{requested}' is not allowed. Permitted models: "
                f"{', '.join(self.allowed_models)}.",
                allowed=self.allowed_models,
            )
        return name

    def _load(self, name: str) -> Any:
        model = self._models.get(name)
        if model is not None:
            return model
        with self._lock:
            model = self._models.get(name)
            if model is None:
                if not is_available():
                    raise Unavailable(
                        "Cross-encoder reranking is not available in this deployment. "
                        "Use rerank method 'cosine_rescore' or mode 'mmr' instead."
                    )
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                logger.info("Loading cross-encoder %s (ONNX, CPU)", name)
                model = TextCrossEncoder(name, threads=self._threads or None)
                self._models[name] = model
        return model

    def _score(self, name: str, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._load(name).rerank(query, passages)]

    async def rerank(
        self, query: str, candidates: list[dict[str, Any]], top_k: int, model: str
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        candidates = candidates[: self.max_candidates]
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._concurrency)
        async with self._semaphore:
            scores = await self._cpu.run(
                self._score, model, query, [candidate_text(c) for c in candidates]
            )
        for candidate, score in zip(candidates, scores, strict=True):
            candidate["rerank_score"] = score
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[:top_k]

    async def preload(self) -> None:
        await self._cpu.run(self._load, self.default_model)
