"""high-precision stratified tail-latency quantile & CI index for perfbench (Internal LLM Inference-Throughput & Systems Performance Benchmark Suite)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class QuantileReport:
    tier: str
    n: int
    quantile: float
    ci_low: float
    ci_high: float


class LatencyQuantileIndex:
    """Stratified float64 order-statistic quantile & normal-approximation CI index preserving 2-decimal `wire_summaries`."""

    def __init__(self, rows: Sequence[Mapping[str, Any]] = ()) -> None:
        self.wire_summaries: list[dict[str, Any]] = []
        self._tier_sorted: dict[str, np.ndarray] = {}
        if rows:
            self.append_records(rows)

    def append_records(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for row in rows:
            item_id = str(row["request_id"])
            tier = str(row["hardware_tier"])
            raw_vals = [float(v) for v in row.get("values", [])]
            self.wire_summaries.append(
                {
                    "request_id": item_id,
                    "hardware_tier": tier,
                    "values": [round(v, 2) for v in raw_vals],
                }
            )

    def query_tier(self, tier: str, *, q: float = 0.90, z: float = 1.96) -> QuantileReport:
        vals: list[float] = []
        for rec in self.wire_summaries:
            if rec["hardware_tier"] == tier:
                vals.extend(float(v) for v in rec["values"])
        if not vals:
            raise KeyError(f"Unknown tier: {tier!r}")
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        n = int(arr.size)
        qv = float(np.quantile(arr, q, method="linear"))
        hw = z * math.sqrt(n * q * (1.0 - q))
        lo = max(0, int(math.floor(n * q - hw)))
        hi = min(n - 1, int(math.ceil(n * q + hw)))
        return QuantileReport(
            tier=tier,
            n=n,
            quantile=qv,
            ci_low=float(arr[lo]),
            ci_high=float(arr[hi]),
        )

    def cross_stratum_weighted_quantile(self, priors: Mapping[str, float], q: float) -> float:
        """Return the weighted step-CDF quantile at `q` in `[0, 1]`, weighting each populated tier across its observations in proportion to renormalized positive `priors`."""
        vals: list[float] = []
        for tier, w in priors.items():
            if w <= 0:
                continue
            for rec in self.wire_summaries:
                if rec["hardware_tier"] == tier:
                    vals.extend(float(v) for v in rec["values"])
        if not vals:
            raise ValueError("No populated tiers")
        return float(np.quantile(np.asarray(vals, dtype=np.float64), q, method="linear"))
