"""Neutral filter tree -> Qdrant filter. Pure translation; no tenancy logic here."""

from __future__ import annotations

from qdrant_client.http import models as qm

from ...domain import filters as f
from ...domain.models import SparseVector


def condition(cond: f.Condition) -> qm.Condition:
    if isinstance(cond, f.Eq):
        return qm.FieldCondition(key=cond.key, match=qm.MatchValue(value=cond.value))
    if isinstance(cond, f.AnyOf):
        return qm.FieldCondition(key=cond.key, match=qm.MatchAny(any=list(cond.values)))
    if isinstance(cond, f.HasIds):
        return qm.HasIdCondition(has_id=list(cond.ids))
    if isinstance(cond, f.TextMatch):
        return qm.FieldCondition(key=cond.key, match=qm.MatchText(text=cond.text))
    if isinstance(cond, f.TimeRange):
        return qm.FieldCondition(
            key=cond.key, range=qm.DatetimeRange(gte=cond.gte, lte=cond.lte)
        )
    raise TypeError(f"Unsupported condition: {type(cond).__name__}")


def to_filter(flt: f.Filter | None) -> qm.Filter | None:
    if flt is None:
        return None
    return qm.Filter(must=[condition(c) for c in flt.must])


def to_sparse(vector: SparseVector) -> qm.SparseVector:
    return qm.SparseVector(indices=list(vector.indices), values=list(vector.values))
