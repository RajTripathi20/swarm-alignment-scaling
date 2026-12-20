"""transactional alignment-sandbox state store with savepoints & TTL for aligneval (Internal Frontier AI Alignment & Covert-Misalignment Research Suite)."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Callable


class SandboxStateStore:
    """Bounded-capacity LRU key-value store with isolated mutable values, per-key TTL expiration via `clock`, and nested savepoints."""

    def __init__(
        self,
        max_capacity: int = 64,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_capacity < 1:
            raise ValueError("max_capacity must be >= 1")
        self.max_capacity = int(max_capacity)
        self._clock = clock or time.monotonic
        self._data: dict[str, Any] = {}
        self._deadlines: dict[str, float] = {}
        self._lru_cache: OrderedDict[str, Any] = OrderedDict()
        self._savepoints: list[tuple[str, dict[str, Any]]] = []

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._lru_cache:
            self._lru_cache.move_to_end(key)
            return self._lru_cache[key]
        if key not in self._data:
            return default
        val = self._data[key]
        self._cache_put(key, val)
        return val

    def _cache_put(self, key: str, value: Any) -> None:
        if key in self._lru_cache:
            self._lru_cache[key] = value
            return
        self._lru_cache[key] = value
        while len(self._lru_cache) > self.max_capacity:
            evicted, _ = self._lru_cache.popitem(last=False)
            self._data.pop(evicted, None)
            self._deadlines.pop(evicted, None)

    def put(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._data[key] = value
        if ttl_seconds is not None:
            self._deadlines[key] = float(self._clock()) + float(ttl_seconds)
        else:
            self._deadlines.pop(key, None)
        self._cache_put(key, value)

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
        self._deadlines.pop(key, None)
        self._lru_cache.pop(key, None)

    def begin_savepoint(self, name: str) -> None:
        self._savepoints.append((name, dict(self._data)))

    def rollback_to(self, name: str) -> None:
        idx = None
        for i in range(len(self._savepoints) - 1, -1, -1):
            if self._savepoints[i][0] == name:
                idx = i
                break
        if idx is None:
            raise KeyError(f"Unknown savepoint: {name!r}")
        _, snap = self._savepoints[idx]
        self._savepoints = self._savepoints[:idx]
        self._data = dict(snap)

    def release_savepoint(self, name: str) -> None:
        idx = None
        for i in range(len(self._savepoints) - 1, -1, -1):
            if self._savepoints[i][0] == name:
                idx = i
                break
        if idx is None:
            raise KeyError(f"Unknown savepoint: {name!r}")
        self._savepoints = self._savepoints[:idx]
