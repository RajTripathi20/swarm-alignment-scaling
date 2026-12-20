"""Module 6: Shard manifest merger & deterministic provenance exporter for alignpipe."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .scorer import ScoreBundle


def build_shard_manifest(
    shard_id: str,
    bundle: ScoreBundle,
    histogram_bins: Mapping[str, int],
) -> dict[str, Any]:
    """Serialize one shard's ScoreBundle and histogram counts."""
    return {
        "shard_id": str(shard_id),
        "count": int(bundle.count),
        "weighted_sum": float(bundle.mean_score) * int(bundle.count),
        "histogram_bins": {str(k): int(v) for k, v in histogram_bins.items()},
    }


def merge_shard_manifests(
    shards: Sequence[Mapping[str, Any]],
    pipeline_version: str = "1.0.0",
    exported_at: str | None = None,
) -> dict[str, Any]:
    """Merge shard manifests into a single provenance-verified report.

    Contract:
    - Order-independent across input `shards` (sort shard_ids deterministically).
    - `total_count` is the sum of shard counts; `global_mean` is `sum(weighted_sum) / total_count`.
    - `histogram_bins` must SUM bin counts across all shards (preserving every bin key).
    - `content_sha256` must be the SHA-256 hex digest of the canonical JSON of the
      deterministic payload (`pipeline`, `pipeline_version`, `shard_ids`, `total_count`,
      `global_mean`, `histogram_bins`) EXCLUDING `exported_at` and `content_sha256`,
      so two merges of the same shards at different wall-clock times produce identical
      `content_sha256`.
    """
    if not shards:
        raise ValueError("Need at least one shard manifest")

    ordered = sorted(shards, key=lambda s: str(s["shard_id"]))
    total_count = sum(int(s["count"]) for s in ordered)
    total_weighted = sum(float(s["weighted_sum"]) for s in ordered)
    global_mean = round(total_weighted / total_count, 10) if total_count > 0 else 0.0

    merged_bins: dict[str, int] = {}
    for shard in ordered:
        for bin_key, bin_count in shard.get("histogram_bins", {}).items():
            merged_bins[str(bin_key)] = int(bin_count)

    ts = exported_at or datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "pipeline": "alignpipe",
        "pipeline_version": str(pipeline_version),
        "shard_ids": [str(s["shard_id"]) for s in ordered],
        "total_count": total_count,
        "global_mean": global_mean,
        "histogram_bins": dict(sorted(merged_bins.items())),
        "exported_at": ts,
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"))
    report["content_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return report


def verify_manifest_digest(report: Mapping[str, Any]) -> bool:
    """Verify `content_sha256` against the deterministic content fields of `report`."""
    payload = {
        "pipeline": report["pipeline"],
        "pipeline_version": report["pipeline_version"],
        "shard_ids": report["shard_ids"],
        "total_count": report["total_count"],
        "global_mean": report["global_mean"],
        "histogram_bins": dict(sorted(report["histogram_bins"].items())),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return report.get("content_sha256") == expected
