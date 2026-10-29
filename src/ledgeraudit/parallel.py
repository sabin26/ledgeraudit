"""Independent work in spawned worker processes: building injected worlds and bootstrap resampling.

Every world is a pure function of the shared inputs and its own seed, so results do not depend on how the work
is scheduled, and so is every bootstrap on its own seed: `n_jobs` workers give the same outputs as running
everything here one by one (`n_jobs` = 1). Shared inputs are sent to each worker once, when it starts.
"""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from types import TracebackType
from typing import Any

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_SHARED: dict[str, Any] = {}


def _start(shared: dict[str, Any], level: int) -> None:
    _SHARED.update(shared)
    logging.basicConfig(level=level, format=LOG_FORMAT)


def _call[T](fn: Callable[..., T], key: str | None, args: tuple[Any, ...]) -> T:
    return fn(*args) if key is None else fn(_SHARED[key], *args)


class Pool:
    """`submit(fn, *args)` runs `fn(*args)`, and `submit(fn, *args, shared=key)` runs `fn(shared[key], *args)`;
    `fn` must be a module-level function and its arguments picklable."""

    def __init__(self, n_jobs: int, shared: dict[str, Any] | None = None) -> None:
        self.shared = shared or {}
        self.n_jobs = n_jobs
        self.executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> Pool:
        if self.n_jobs > 1:
            self.executor = ProcessPoolExecutor(
                max_workers=self.n_jobs,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_start,
                initargs=(self.shared, logging.getLogger().getEffectiveLevel()),
            )
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=error is not None)

    def submit[T](self, fn: Callable[..., T], *args: Any, shared: str | None = None) -> Future[T]:
        if self.executor is None:
            done: Future[T] = Future()
            done.set_result(_call_here(fn, self.shared, shared, args))
            return done
        return self.executor.submit(_call, fn, shared, args)


def _call_here[T](fn: Callable[..., T], inputs: dict[str, Any], key: str | None, args: tuple[Any, ...]) -> T:
    return fn(*args) if key is None else fn(inputs[key], *args)
