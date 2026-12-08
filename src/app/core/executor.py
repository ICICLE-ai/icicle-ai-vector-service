"""A bounded thread pool for CPU-bound work, so the event loop never blocks.

Everything heavier than a few microseconds — BM25 encoding, MMR, cosine
rescoring, cross-encoder inference — goes through :meth:`CpuExecutor.run`.
NumPy and ONNX Runtime release the GIL, so threads give real parallelism.
"""

from __future__ import annotations

import asyncio
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def available_cpus() -> float:
    """CPUs this container may use: the cgroup v2 quota if set, else the host count."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(float(quota) / float(period), 1.0)
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


def default_pool_size(workers: int) -> int:
    return max(1, math.floor(available_cpus() / max(workers, 1)))


class CpuExecutor:
    def __init__(self, max_workers: int) -> None:
        self.max_workers = max_workers
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="cpu")

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, partial(fn, *args, **kwargs))

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
