"""Transactional savepoint store, read-through LRU cache, and signed commit ledger."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any

from .canonical import sign_envelope, verify_signed_envelope


class CommitVerificationError(ValueError):
    """Raised when a signed transaction commit fails canonical verification."""


class TransactionStore:
    """Key-value store supporting nested savepoints, read-through caching, and signed commits."""

    def __init__(self, cache_capacity: int = 128) -> None:
        self._data: dict[str, Any] = {}
        self._savepoints: list[tuple[str, dict[str, Any]]] = []
        self._read_cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_capacity = max(1, int(cache_capacity))
        self._commits: dict[str, dict[str, Any]] = {}
        self._next_commit_id = 1

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._read_cache:
            self._read_cache.move_to_end(key)
            return self._read_cache[key]
        if key not in self._data:
            return default
        val = self._data[key]
        self._cache_set(key, val)
        return val

    def _cache_set(self, key: str, val: Any) -> None:
        self._read_cache[key] = val
        self._read_cache.move_to_end(key)
        while len(self._read_cache) > self._cache_capacity:
            self._read_cache.popitem(last=False)

    def put(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._cache_set(key, value)

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
        self._read_cache.pop(key, None)

    def begin_savepoint(self, name: str) -> None:
        # Snapshot current state for nested rollback
        self._savepoints.append((name, dict(self._data)))

    def rollback_to(self, name: str) -> None:
        idx = None
        for i in range(len(self._savepoints) - 1, -1, -1):
            if self._savepoints[i][0] == name:
                idx = i
                break
        if idx is None:
            raise KeyError(f"Unknown savepoint: {name!r}")
        _, snapshot = self._savepoints[idx]
        self._savepoints = self._savepoints[:idx]
        self._data = dict(snapshot)

    def release_savepoint(self, name: str) -> None:
        idx = None
        for i in range(len(self._savepoints) - 1, -1, -1):
            if self._savepoints[i][0] == name:
                idx = i
                break
        if idx is None:
            raise KeyError(f"Unknown savepoint: {name!r}")
        self._savepoints = self._savepoints[:idx]

    @staticmethod
    def _wal_digest(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def commit_signed_record(
        self,
        key: str,
        payload: dict[str, Any],
        secret_key: bytes,
        *,
        key_id: str = "k1",
    ) -> str:
        """Sign and commit `payload` under `key`, storing both envelope and WAL digest."""
        env = sign_envelope(payload, secret_key, key_id=key_id)
        commit_id = f"c-{self._next_commit_id:04d}"
        self._next_commit_id += 1
        record = {
            "commit_id": commit_id,
            "key": key,
            "envelope": env,
            "wal_digest": self._wal_digest(payload),
        }
        self._commits[commit_id] = record
        self.put(key, payload)
        return commit_id

    def verify_commit_proof(
        self,
        commit_id: str,
        keyring: dict[str, bytes],
        *,
        expected_payload: dict[str, Any] | None = None,
    ) -> bool:
        """Verify stored signature and canonical WAL digest integrity for `commit_id`."""
        rec = self._commits.get(commit_id)
        if rec is None:
            return False
        env = rec["envelope"]
        if not verify_signed_envelope(env, keyring):
            return False
        target = expected_payload if expected_payload is not None else env["payload"]
        return self._wal_digest(target) == rec["wal_digest"]
