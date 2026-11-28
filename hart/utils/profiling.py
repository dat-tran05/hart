"""Low-overhead instrumentation used by optional deployment benchmarks."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Any, Iterator


_events: list[dict[str, Any]] = []
_enabled = False


def set_profile_enabled(enabled: bool) -> None:
    """Enable event collection for an explicit benchmark run only."""
    global _enabled
    _enabled = enabled


def profiling_enabled() -> bool:
    return _enabled


def reset_profile_events() -> None:
    _events.clear()


def profile_events() -> list[dict[str, Any]]:
    """Return a copy so consumers cannot mutate future benchmark results."""
    return [event.copy() for event in _events]


@contextmanager
def profile_event(name: str, **metadata: Any) -> Iterator[None]:
    """Record elapsed wall-clock time for a small, explicitly named operation."""
    if not _enabled:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        _events.append(
            {"name": name, "seconds": perf_counter() - start, **metadata}
        )
