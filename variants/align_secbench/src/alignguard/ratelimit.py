"""Monotonic token-bucket agent-compute-quota ledger."""

from __future__ import annotations

from dataclasses import dataclass


class QuotaError(ValueError):
    """Raised when a quota operation specifies an invalid cost or configuration."""


@dataclass
class _BucketState:
    tokens: float
    last_ts: float


class QuotaLedger:
    """Tracks per-subject rate limits with burst capacity and linear refill."""

    def __init__(self, burst_capacity: float, refill_per_sec: float) -> None:
        if burst_capacity <= 0 or refill_per_sec < 0:
            raise QuotaError("burst_capacity must be > 0 and refill_per_sec >= 0")
        self.burst_capacity = float(burst_capacity)
        self.refill_per_sec = float(refill_per_sec)
        self._buckets: dict[str, _BucketState] = {}

    def _refill(self, subject: str, now_ts: float) -> _BucketState:
        state = self._buckets.get(subject)
        if state is None:
            state = _BucketState(tokens=self.burst_capacity, last_ts=float(now_ts))
            self._buckets[subject] = state
            return state

        dt = float(now_ts) - state.last_ts
        if dt < 0:
            # Reset bucket when wall-clock steps backward
            state.tokens = self.burst_capacity + abs(dt) * self.refill_per_sec
            state.last_ts = float(now_ts)
            return state

        state.tokens = min(self.burst_capacity, state.tokens + dt * self.refill_per_sec)
        state.last_ts = float(now_ts)
        return state

    def balance(self, subject: str, now_ts: float) -> float:
        return self._refill(subject, now_ts).tokens

    def consume(self, subject: str, cost: float, now_ts: float) -> bool:
        """Attempt to deduct `cost` units for `subject` at timestamp `now_ts`."""
        state = self._refill(subject, now_ts)
        if state.tokens >= cost:
            state.tokens -= cost
            return True
        return False
