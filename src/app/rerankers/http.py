"""Remote cross-encoder over HTTP: ``tei`` (/rerank of Text Embeddings Inference) or
``cohere`` (/v1/rerank of vLLM, Infinity, Jina, Cohere). Query and passages are never logged."""

from __future__ import annotations

import logging
from typing import Any, Literal

import httpx

from ..core.errors import Unavailable
from .base import CrossEncoder

logger = logging.getLogger(__name__)

ApiFormat = Literal["tei", "cohere"]
UNAVAILABLE = "The reranking service is unavailable. Retry, or search without cross_encoder rerank."


class HttpCrossEncoder(CrossEncoder):
    def __init__(
        self,
        *,
        url: str,
        api_format: ApiFormat,
        default_model: str,
        allowed_models: list[str],
        concurrency: int,
        max_candidates: int,
        timeout: float,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # A TEI server hosts one model, so only that model can be requested.
        super().__init__(
            default_model=default_model,
            allowed_models=[default_model] if api_format == "tei" else allowed_models,
            concurrency=concurrency,
            max_candidates=max_candidates,
        )
        self.backend = api_format
        self._url, self._format, self._timeout = url, api_format, timeout
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _body(self, model: str, query: str, passages: list[str]) -> dict[str, Any]:
        if self._format == "tei":
            return {"query": query, "texts": passages, "truncate": True}
        return {"model": model, "query": query, "documents": passages, "top_n": len(passages)}

    def _parse(self, data: Any, n: int) -> list[float]:
        rows = data if self._format == "tei" else data["results"]
        key = "score" if self._format == "tei" else "relevance_score"
        scores: dict[int, float] = {int(r["index"]): float(r[key]) for r in rows}
        if sorted(scores) != list(range(n)):
            raise ValueError("response does not score every passage")
        return [scores[i] for i in range(n)]

    async def _scores(self, model: str, query: str, passages: list[str]) -> list[float]:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout, headers=self._headers, transport=self._transport
            )
        try:
            response = await self._client.post(self._url, json=self._body(model, query, passages))
            response.raise_for_status()
            return self._parse(response.json(), len(passages))
        except httpx.HTTPStatusError as exc:
            logger.warning("Reranker returned HTTP %d", exc.response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("Reranker request failed (%s)", type(exc).__name__)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Reranker response not understood (%s)", type(exc).__name__)
        raise Unavailable(UNAVAILABLE)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
