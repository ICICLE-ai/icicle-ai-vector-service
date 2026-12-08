"""Physical collection names.

    personal:  alice + "biology"         ->  alice_9f2a1c4e7b30__biology
    shared:    "shared_icicle" (catalog) ->  _shared__shared_icicle

Personal names live in the caller's namespace, so data is physically separate
per user. Shared names start with ``_``, which ``slugify`` strips from any
username, so the two can never collide.
"""

from __future__ import annotations

from .models import SEPARATOR, SHARED_NAMESPACE, Owner, Target
from .shared import SharedCatalog, slugify

SHARED_PREFIX = f"{SHARED_NAMESPACE}{SEPARATOR}"


def physical_name(owner: Owner, collection: str) -> str | None:
    slug = slugify(collection)
    return f"{owner.prefix}{slug}" if slug else None


def shared_physical_name(collection: str) -> str:
    return f"{SHARED_PREFIX}{slugify(collection)}"


def owns(owner: Owner, physical: str) -> bool:
    return physical.startswith(owner.prefix)


def display_name(owner: Owner, physical: str) -> str | None:
    """The user-facing name of one of ``owner``'s collections, else None."""
    if not owns(owner, physical):
        return None
    return physical[len(owner.prefix) :] or None


def resolve(owner: Owner, collection: str, catalog: SharedCatalog) -> Target | None:
    """Map a requested name to a target; None when it has no usable characters."""
    entry = catalog.get(collection)
    if entry is not None:
        name, spec = entry
        return Target(name, shared_physical_name(name), "shared", spec)
    physical = physical_name(owner, collection)
    if physical is None:
        return None
    return Target(collection, physical, "personal")
