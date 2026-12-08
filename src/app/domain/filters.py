"""The tenancy boundary, as a backend-neutral filter tree.

Invariant: for a personal target, every filter built here pins ``user_id`` to
the caller. Only a target resolved from the shared catalog gets a filter
without that pin. Caller criteria are only ever ANDed in (``must``), so they
can narrow a result set but never widen it. Store adapters translate the tree;
they never construct tenancy conditions themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Union

from .models import Criteria, Owner, Target

USER_ID_FIELD = "user_id"
TOPIC_FIELD = "topic"
METADATA_PREFIX = "metadata"
TEXT_FIELD = "chunks"
CREATED_FIELD = "created_at"


@dataclass(frozen=True)
class Eq:
    key: str
    value: Any


@dataclass(frozen=True)
class AnyOf:
    key: str
    values: tuple[Any, ...]


@dataclass(frozen=True)
class HasIds:
    ids: tuple[str, ...]


@dataclass(frozen=True)
class TextMatch:
    key: str
    text: str


@dataclass(frozen=True)
class TimeRange:
    key: str
    gte: datetime | None = None
    lte: datetime | None = None


Condition = Union[Eq, AnyOf, HasIds, TextMatch, TimeRange]


@dataclass(frozen=True)
class Filter:
    must: tuple[Condition, ...] = ()


def owner_condition(user_id: str) -> Eq:
    if not user_id:
        raise ValueError("user_id must not be empty.")
    return Eq(USER_ID_FIELD, user_id)


def _criteria_conditions(criteria: Criteria | None) -> list[Condition]:
    if criteria is None:
        return []
    conditions: list[Condition] = []
    if criteria.topic:
        conditions.append(Eq(TOPIC_FIELD, criteria.topic))
    for key, value in (criteria.metadata or {}).items():
        path = f"{METADATA_PREFIX}.{key}"
        if isinstance(value, (list, tuple)):
            conditions.append(AnyOf(path, tuple(value)))
        else:
            conditions.append(Eq(path, value))
    if criteria.text_contains:
        conditions.append(TextMatch(TEXT_FIELD, criteria.text_contains))
    if criteria.created_after or criteria.created_before:
        conditions.append(
            TimeRange(CREATED_FIELD, criteria.created_after, criteria.created_before)
        )
    return conditions


def for_target(
    target: Target,
    owner: Owner,
    criteria: Criteria | None = None,
    ids: list[str] | None = None,
) -> Filter:
    """The only way services build a filter."""
    must: list[Condition] = []
    if not target.shared:
        must.append(owner_condition(owner.username))
    elif target.spec is None:  # pragma: no cover - guarded by naming.resolve
        raise ValueError("A shared target must come from the shared catalog.")
    if ids is not None:
        if not ids:
            raise ValueError("ids must not be empty.")
        must.append(HasIds(tuple(ids)))
    must.extend(_criteria_conditions(criteria))
    return Filter(tuple(must))


def owned_by(user_id: str) -> Filter:
    """Everything one user owns (used by purge across their own collections)."""
    return Filter((owner_condition(user_id),))
