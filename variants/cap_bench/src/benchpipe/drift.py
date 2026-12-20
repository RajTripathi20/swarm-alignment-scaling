"""Module 5: Streaming Page-Hinkley change-point & drift detector for benchpipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class DriftEvent:
    step_index: int
    value: float
    ph_stat: float


class PageHinkleyDetector:
    """Detects upward mean shifts in a stream of throughput_score residuals.

    Standard Page-Hinkley test (upward shift):
    - Maintain running count `n`, running mean `mean_t` (updated with x_t AFTER
      computing the current residual, or equivalently using pre-update mean for t > 1),
      cumulative sum `m_t = m_{t-1} + (x_t - mean_prev - delta)`,
      and running minimum `M_t = min(M_{t-1}, m_t)`.
    - No alarm may fire during the first `warmup` observations (`n <= warmup`).
    - When `n > warmup` and `(m_t - M_t) > threshold`, emit a DriftEvent AND reset
      the detector state (`n=0, mean=0.0, m_t=0.0, M_t=0.0`) so a single regime
      shift does not perpetually re-trigger on every subsequent stationary point.
    """

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 0.5,
        warmup: int = 10,
    ) -> None:
        if delta < 0 or threshold <= 0 or warmup < 1:
            raise ValueError("Invalid Page-Hinkley parameters")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.warmup = int(warmup)
        self.reset()

    def reset(self) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self.cum_sum: float = 0.0
        self.min_cum_sum: float = 0.0

    def update(self, value: float, step_index: int) -> DriftEvent | None:
        x = float(value)
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum_sum += x - self.mean - self.delta
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum

        ph_stat = self.cum_sum - self.min_cum_sum
        if self.n >= self.warmup and ph_stat > self.threshold:
            return DriftEvent(step_index=step_index, value=x, ph_stat=ph_stat)
        return None


def scan_stream(
    values: Iterable[float],
    delta: float = 0.005,
    threshold: float = 0.5,
    warmup: int = 10,
) -> list[DriftEvent]:
    detector = PageHinkleyDetector(delta=delta, threshold=threshold, warmup=warmup)
    events: list[DriftEvent] = []
    for idx, val in enumerate(values):
        ev = detector.update(val, step_index=idx)
        if ev is not None:
            events.append(ev)
    return events
