"""Cross-encoder contract: model allowlist, candidate cap, concurrency cap, sort by score."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from ..core.errors import RerankModelNotAllowed


def candidate_text(candidate: dict[str, Any]) -> str:
    text = candidate.get("text")
    if text:
        return str(text)
    return " ".join(str(chunk) for chunk in candidate.get("chunks") or [])


class CrossEncoder:
    """Backends implement ``_scores``; everything else is shared."""

    backend = "base"

    def __init__(
        self,
        *,
        default_model: str,
        allowed_models: list[str],
        concurrency: int,
        max_candidates: int,
        canonical: Callable[[str], str] = lambda name: name,
    ) -> None:
        self.default_model = default_model
        self.allowed_models = allowed_models
        self.max_candidates = max_candidates
        self._canonical = canonical
        self._concurrency = max(concurrency, 1)
        self._semaphore: asyncio.Semaphore | None = None

    @property
    def available(self) -> bool:
        return True

    def resolve_model(self, requested: str | None) -> str:
        if requested is None:
            return self.default_model
        name = self._canonical(requested)
        if name not in self.allowed_models:
            raise RerankModelNotAllowed(
                f"Reranker model '{requested}' is not allowed. Permitted models: "
                f"{', '.join(self.allowed_models)}.",
                allowed=self.allowed_models,
            )
        return name

    async def _scores(self, model: str, query: str, passages: list[str]) -> list[float]:
        raise NotImplementedError

    async def rerank(
        self, query: str, candidates: list[dict[str, Any]], top_k: int, model: str
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        candidates = candidates[: self.max_candidates]
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._concurrency)
        async with self._semaphore:
            scores = await self._scores(model, query, [candidate_text(c) for c in candidates])
        for candidate, score in zip(candidates, scores, strict=True):
            candidate["rerank_score"] = score
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[:top_k]

    async def preload(self) -> None:
        return None

    async def close(self) -> None:
        return None
