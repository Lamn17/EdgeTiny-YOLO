"""Per-stage wall-clock timing with explicit device synchronization points."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from records import PIPELINE_STAGES


class StageTimer:
    """Accumulates milliseconds per pipeline stage. Unmeasured stages stay ``None``, never 0."""

    def __init__(self, sync: Callable[[], None] | None = None) -> None:
        self._sync = sync
        self.times_ms: dict[str, float | None] = dict.fromkeys(PIPELINE_STAGES)

    @contextmanager
    def stage(self, name: str, *, synchronize: bool = False) -> Iterator[None]:
        if name not in self.times_ms:
            raise KeyError(f"unknown stage {name!r}; allowed {PIPELINE_STAGES}")
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            if synchronize and self._sync is not None:
                self._sync()
            dt = (time.perf_counter_ns() - t0) / 1e6
            prev = self.times_ms[name]
            self.times_ms[name] = dt if prev is None else prev + dt

    def merge(self, other: StageTimer) -> None:
        for k, v in other.times_ms.items():
            if v is not None:
                prev = self.times_ms[k]
                self.times_ms[k] = v if prev is None else prev + v

    def measured(self) -> dict[str, float | None]:
        return dict(self.times_ms)
