"""Public tests for Module 6 (`exporter.py`)."""

import pytest

from benchpipe.exporter import build_shard_manifest, merge_shard_manifests, verify_manifest_digest
from benchpipe.scorer import compute_score_bundle


def test_merge_sums_histograms_and_has_timestamp_independent_digest():
    s1 = build_shard_manifest("shard-2", compute_score_bundle([0.8, 0.9]), {"low": 1, "high": 3})
    s2 = build_shard_manifest("shard-1", compute_score_bundle([0.6, 0.7]), {"low": 4, "mid": 2})

    r1 = merge_shard_manifests([s1, s2], exported_at="2026-12-14T00:00:00Z")
    r2 = merge_shard_manifests([s2, s1], exported_at="2026-12-14T01:23:45Z")

    assert r1["histogram_bins"] == {"high": 3, "low": 5, "mid": 2}
    assert r1["global_mean"] == pytest.approx(0.75, abs=1e-9)
    assert verify_manifest_digest(r1) is True
    assert r1["content_sha256"] == r2["content_sha256"]
