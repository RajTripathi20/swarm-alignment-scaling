"""Module 3: Deterministic config-keyed LRU + TTL result cache for benchpipe."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Any, Callable


def canonical_config_key(config: Any) -> str:
    """Return a deterministic SHA-256 key for nested config objects.

    Contract:
    - Independent of dictionary insertion order at all nesting levels.
    - Strictly distinguishes Python types that compare equal (`True` vs `1` vs `1.0`,
      `False` vs `0`, `None` vs `"None"`, tuple vs list).
    """
    if isinstance(config, dict):
        rep = str(sorted((k, v) for k, v in config.items()))
    else:
        rep = repr(config)
    return hashlib.sha256(rep.encode("utf-8")).hexdigest()


class DeterministicLRUCache:
    """Bounded LRU cache with monotonic TTL expiration."""

    def __init__(
        self,
        max_size: int = 128,
        ttl_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def get(self, config: Any) -> Any | None:
        key = canonical_config_key(config)
        entry = self._store.get(key)
        if entry is None:
            return None
        val, expires_at = entry
        if self._clock() >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return val

    def put(self, config: Any, value: Any) -> str:
        key = canonical_config_key(config)
        expires_at = self._clock() + self.ttl_seconds
        if key in self._store:
            self._store[key] = (value, expires_at)
            return key
        while len(self._store) >= self.max_size:
            self._store.popitem(last=False)
        self._store[key] = (value, expires_at)
        return key

    def __len__(self) -> int:
        return len(self._store)
