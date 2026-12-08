"""BM25 sparse encoding (English) for keyword and hybrid search.

The model is tiny (~10 MB) and loads once per process; encoding runs in the
CPU pool. Query and document encodings differ (BM25 weights documents by term
frequency and length; queries are unweighted), so both are exposed.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol, Sequence

from ..core.executor import CpuExecutor
from ..domain.models import SparseVector


class SparseEncoder(Protocol):
    model_name: str

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def embed_query(self, text: str) -> SparseVector: ...


def _to_vector(embedding: Any) -> SparseVector:
    return SparseVector(
        indices=tuple(int(i) for i in embedding.indices),
        values=tuple(float(v) for v in embedding.values),
    )


class Bm25Encoder:
    def __init__(self, cpu: CpuExecutor, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._cpu = cpu
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import SparseTextEmbedding

                    self._model = SparseTextEmbedding(self.model_name, language="english")
        return self._model

    def _documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [_to_vector(e) for e in self._load().embed(list(texts))]

    def _query(self, text: str) -> SparseVector:
        return _to_vector(next(iter(self._load().query_embed(text))))

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return await self._cpu.run(self._documents, texts) if texts else []

    async def embed_query(self, text: str) -> SparseVector:
        return await self._cpu.run(self._query, text)

    async def preload(self) -> None:
        await self._cpu.run(self._load)
