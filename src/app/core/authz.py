"""Who may do what. Personal collections: the owner may do everything.
Shared collections: any authenticated tenant user reads, editors write,
admins delete the whole collection."""

from __future__ import annotations

from ..domain.models import Owner, Target
from .errors import SharedAdminOnly, SharedReadOnly


def can_write(owner: Owner, target: Target) -> bool:
    return not target.shared or (target.spec is not None and owner.username in target.spec.editors)


def can_admin(owner: Owner, target: Target) -> bool:
    return not target.shared or (
        target.spec is not None and owner.username in (target.spec.admins or ())
    )


def require_write(owner: Owner, target: Target) -> None:
    if not can_write(owner, target):
        raise SharedReadOnly(
            f"'{target.collection}' is a shared collection; you have read access only.",
            collection=target.collection,
        )


def require_admin(owner: Owner, target: Target) -> None:
    if not can_admin(owner, target):
        raise SharedAdminOnly(
            f"Only admins of shared collection '{target.collection}' may do this.",
            collection=target.collection,
        )
