"""Per-request stage timings and scope, shared with the middleware through one mutable holder."""

from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class RequestState:
    timings: list[tuple[str, float]] = field(default_factory=list)
    scope: str | None = None


_state: contextvars.ContextVar[RequestState | None] = contextvars.ContextVar(
    "request_state", default=None
)


def start_request() -> RequestState:
    state = RequestState()
    _state.set(state)
    return state


@contextmanager
def stage(name: str) -> Iterator[None]:
    began = time.perf_counter()
    try:
        yield
    finally:
        state = _state.get()
        if state is not None:
            state.timings.append((name, (time.perf_counter() - began) * 1000))


def set_scope(scope: str) -> None:
    state = _state.get()
    if state is not None:
        state.scope = scope
