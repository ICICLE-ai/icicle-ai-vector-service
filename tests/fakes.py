"""A pure-Python ``VectorStore``: the reference second backend.

It has no server-side fusion, so services exercise the RRF fallback against it.
Running the contract suite and the HTTP tests on it shows the service layer
depends only on the store interface.
"""

from __future__ import annotations

import copy
import math
from datetime import datetime
from typing import Any, Sequence

from src.app.domain import filters as f
from src.app.domain.models import (
    CollectionInfo,
    PointRecord,
    SearchQuery,
    StoreCapabilities,
    StoredPoint,
)
from src.app.stores.base import CollectionMissing


def _get(payload: dict[str, Any], dotted: str) -> Any:
    value: Any = payload
    for part in dotted.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _when(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return None


def _match(point_id: str, payload: dict[str, Any], flt: f.Filter | None) -> bool:
    for c in flt.must if flt else ():
        if isinstance(c, f.Eq):
            value = _get(payload, c.key)
            if not (value == c.value or (isinstance(value, list) and c.value in value)):
                return False
        elif isinstance(c, f.AnyOf):
            if _get(payload, c.key) not in c.values:
                return False
        elif isinstance(c, f.HasIds):
            if point_id not in c.ids:
                return False
        elif isinstance(c, f.TextMatch):
            value = _get(payload, c.key)
            text = " ".join(value) if isinstance(value, list) else str(value or "")
            if c.text.lower() not in text.lower():
                return False
        elif isinstance(c, f.TimeRange):
            when = _when(_get(payload, c.key))
            if when is None or (c.gte and when < c.gte) or (c.lte and when > c.lte):
                return False
    return True


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryStore:
    capabilities = StoreCapabilities(
        backend="memory", sparse=True, native_fusion=False, full_text=True, datetime_filter=True
    )

    def __init__(self) -> None:
        self._collections: dict[str, dict[str, Any]] = {}

    def _col(self, name: str) -> dict[str, Any]:
        if name not in self._collections:
            raise CollectionMissing()
        return self._collections[name]

    async def health(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def list_collections(self, prefix: str = "") -> list[str]:
        return sorted(n for n in self._collections if n.startswith(prefix))

    async def collection_info(self, name: str) -> CollectionInfo | None:
        col = self._collections.get(name)
        return None if col is None else CollectionInfo(name, col["dim"], col["sparse"])

    async def create_collection(self, name: str, dimension: int, *, sparse: bool) -> bool:
        if name in self._collections:
            return False
        self._collections[name] = {"dim": dimension, "sparse": sparse, "points": {}}
        return True

    async def drop_collection(self, name: str) -> None:
        self._collections.pop(name, None)

    async def ensure_indexes(self, name: str) -> None:
        return None

    async def upsert(self, name: str, points: Sequence[PointRecord]) -> None:
        col = self._col(name)
        for p in points:
            if len(p.dense) != col["dim"]:
                raise ValueError("wrong dimension")
            col["points"][p.id] = (list(p.dense), p.sparse if col["sparse"] else None, copy.deepcopy(p.payload))

    async def get(self, name: str, ids: Sequence[str], *, with_vectors: bool = False) -> list[StoredPoint]:
        col = self._col(name)
        return [
            StoredPoint(i, copy.deepcopy(col["points"][i][2]), dense=col["points"][i][0] if with_vectors else None)
            for i in ids
            if i in col["points"]
        ]

    def _matching(self, name: str, flt: f.Filter | None):
        return [(i, v) for i, v in sorted(self._col(name)["points"].items()) if _match(i, v[2], flt)]

    async def delete(self, name: str, flt: f.Filter) -> None:
        col = self._col(name)
        for i, _ in self._matching(name, flt):
            del col["points"][i]

    async def count(self, name: str, flt: f.Filter | None = None) -> int:
        return len(self._matching(name, flt))

    async def scroll(self, name, flt, limit, offset=None, fields=None):
        rows = self._matching(name, flt)
        start = int(offset or 0)
        page = rows[start : start + limit]
        nxt = str(start + limit) if start + limit < len(rows) else None
        return [StoredPoint(i, copy.deepcopy(v[2])) for i, v in page], nxt

    async def distinct(self, name, key, flt, limit):
        values = sorted({str(v[2][key]) for _, v in self._matching(name, flt) if v[2].get(key) is not None})
        return values[:limit], len(values) >= limit

    async def search(self, name: str, query: SearchQuery) -> list[StoredPoint]:
        if query.dense is not None and query.sparse is not None:
            raise AssertionError("no native fusion: services must fuse")
        scored = []
        for i, (dense, sparse, payload) in self._matching(name, query.filter):
            if query.dense is not None:
                score = _cosine(query.dense, dense)
            else:
                if sparse is None:
                    continue
                weights = dict(zip(sparse.indices, sparse.values))
                score = sum(weights.get(t, 0.0) * w for t, w in zip(query.sparse.indices, query.sparse.values))
                if score <= 0:
                    continue
            scored.append(StoredPoint(i, copy.deepcopy(payload), score, dense if query.with_vectors else None))
        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[: query.limit]
