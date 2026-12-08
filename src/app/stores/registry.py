"""``VECTOR_STORE`` -> store factory. Register new backends here."""

from __future__ import annotations

from typing import Any, Callable

from .base import VectorStore


def _qdrant(settings: Any) -> VectorStore:
    from .qdrant.store import QdrantStore

    return QdrantStore.from_settings(settings)


FACTORIES: dict[str, Callable[[Any], VectorStore]] = {"qdrant": _qdrant}


def build_store(settings: Any) -> VectorStore:
    try:
        factory = FACTORIES[settings.vector_store]
    except KeyError:  # pragma: no cover - Settings restricts the value
        raise ValueError(
            f"Unknown VECTOR_STORE '{settings.vector_store}'. Known: {sorted(FACTORIES)}."
        ) from None
    return factory(settings)
