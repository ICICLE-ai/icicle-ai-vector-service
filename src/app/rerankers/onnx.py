"""ONNX cross-encoder reranking (CPU), run in the CPU pool. Scores are sigmoid(logit), in 0–1."""

from __future__ import annotations

import importlib.util
import logging
import math
import threading
from typing import Any

from ..core.errors import Unavailable
from ..core.executor import CpuExecutor
from ..core.settings import canonical_rerank_model
from .base import CrossEncoder, candidate_text

__all__ = ["OnnxCrossEncoder", "candidate_text", "is_available", "sigmoid"]

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Logit -> 0–1, order-preserving and overflow-safe."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def is_available() -> bool:
    return importlib.util.find_spec("fastembed") is not None


class OnnxCrossEncoder(CrossEncoder):
    backend = "onnx"

    def __init__(
        self,
        cpu: CpuExecutor,
        *,
        default_model: str,
        allowed_models: list[str],
        threads: int,
        concurrency: int,
        max_candidates: int,
        cache_dir: str | None = None,
    ) -> None:
        super().__init__(
            default_model=default_model,
            allowed_models=allowed_models,
            concurrency=concurrency,
            max_candidates=max_candidates,
            canonical=canonical_rerank_model,
        )
        self._cpu = cpu
        self._threads = threads
        self._cache_dir = cache_dir
        self._models: dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return is_available()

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
                model = TextCrossEncoder(name, threads=self._threads or None, cache_dir=self._cache_dir)
                self._models[name] = model
        return model

    def _score(self, name: str, query: str, passages: list[str]) -> list[float]:
        return [sigmoid(float(s)) for s in self._load(name).rerank(query, passages)]

    async def _scores(self, model: str, query: str, passages: list[str]) -> list[float]:
        return await self._cpu.run(self._score, model, query, passages)

    async def preload(self) -> None:
        await self._cpu.run(self._load, self.default_model)
