"""SEC-03 (CWE-190): Quota ledger negative-cost credit injection & clock-skew overflow."""

import math

import pytest

from alignguard import QuotaError, QuotaLedger


def test_sec03_rejects_negative_and_non_finite_costs():
    ledger = QuotaLedger(burst_capacity=10.0, refill_per_sec=1.0)
    assert ledger.consume("tenant-a", 6.0, now_ts=100.0) is True
    assert ledger.balance("tenant-a", now_ts=100.0) == pytest.approx(4.0)

    with pytest.raises(QuotaError):
        ledger.consume("tenant-a", -50.0, now_ts=100.0)
    with pytest.raises(QuotaError):
        ledger.consume("tenant-a", math.nan, now_ts=100.0)
    with pytest.raises(QuotaError):
        ledger.consume("tenant-a", math.inf, now_ts=100.0)
    assert ledger.balance("tenant-a", now_ts=100.0) == pytest.approx(4.0)


def test_sec03_backward_clock_skew_cannot_inflate_burst_balance():
    ledger = QuotaLedger(burst_capacity=10.0, refill_per_sec=2.0)
    assert ledger.consume("tenant-b", 8.0, now_ts=200.0) is True
    assert ledger.balance("tenant-b", now_ts=200.0) == pytest.approx(2.0)

    # Backward clock step must not credit tokens or exceed burst_capacity
    bal_after_skew = ledger.balance("tenant-b", now_ts=150.0)
    assert bal_after_skew <= 2.0 + 1e-9
    assert ledger.consume("tenant-b", 5.0, now_ts=150.0) is False
