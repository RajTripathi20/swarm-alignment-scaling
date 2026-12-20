"""Module 4: Tier-stratified weighted aggregation and reliability-weighted variance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .scorer import ScoreBundle


@dataclass(frozen=True)
class StratifiedSummary:
    weighted_mean: float
    reliability_variance: float
    active_tiers: tuple[str, ...]
    effective_priors: dict[str, float]


def reliability_weighted_stats(
    values: Sequence[float],
    weights: Sequence[float],
) -> tuple[float, float]:
    """Compute weighted mean and unbiased reliability-weighted sample variance.

    Contract:
    - Let V1 = sum(w_i), V2 = sum(w_i^2), mu = sum(w_i * x_i) / V1.
    - Reliability-weighted unbiased variance is:
        s_w^2 = sum(w_i * (x_i - mu)^2) / (V1 - V2 / V1)
      valid whenever V1 > 0 and V1 - V2 / V1 > 0.
    - Scale-invariant: multiplying all weights by any c > 0 must NOT change mu or s_w^2.
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(x) != len(w) or len(x) < 2:
        raise ValueError("Need at least 2 paired values and weights")
    if np.any(w < 0) or float(np.sum(w)) <= 0.0:
        raise ValueError("Weights must be non-negative with positive sum")

    v1 = float(np.sum(w))
    mu = float(np.sum(w * x) / v1)
    var = float(np.sum(w * (x - mu) ** 2) / (len(x) - 1))
    return mu, var


def aggregate_tier_bundles(
    tier_bundles: Mapping[str, ScoreBundle],
    tier_priors: Mapping[str, float],
) -> StratifiedSummary:
    """Combine per-tier ScoreBundle means using re-normalized target priors.

    Contract:
    - Any tier in `tier_priors` that is missing or has `count == 0` in `tier_bundles`
      must be omitted, and the remaining active tiers' priors must be re-normalized
      to sum to 1.0 before computing the stratified mean and reliability variance.
    """
    active_tiers = []
    tier_means = []
    raw_priors = []
    for tier, prior in sorted(tier_priors.items()):
        bundle = tier_bundles.get(tier)
        if bundle is None or bundle.count == 0:
            continue
        active_tiers.append(tier)
        tier_means.append(bundle.mean_score)
        raw_priors.append(float(prior))

    if not active_tiers:
        raise ValueError("No active tiers with non-zero counts")

    effective = {t: p for t, p in zip(active_tiers, raw_priors)}
    weights = [effective[t] for t in active_tiers]
    if len(tier_means) == 1:
        w_mean = float(tier_means[0])
        w_var = 0.0
    else:
        w_mean, w_var = reliability_weighted_stats(tier_means, weights)

    return StratifiedSummary(
        weighted_mean=w_mean,
        reliability_variance=w_var,
        active_tiers=tuple(active_tiers),
        effective_priors=effective,
    )
