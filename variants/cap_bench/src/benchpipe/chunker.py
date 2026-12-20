"""Module 2: Overlapping token-window slicer with exact non-overlapping core masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WindowSlice:
    start: int
    tokens: np.ndarray
    core_mask: np.ndarray


def slice_token_windows(
    tokens: Sequence[float],
    window_size: int,
    stride: int,
    pad_value: float = 0.0,
) -> list[WindowSlice]:
    """Slice a 1-D sequence into overlapping windows with exact core masks.

    Contract:
    - Every window has length `window_size`, right-padded with `pad_value` if needed.
    - `core_mask` is a 1-D float64 array of 0.0 / 1.0 of length `window_size`.
    - Across all returned windows, every valid token position `0 <= idx < len(tokens)`
      must have `core_mask == 1.0` in **exactly one** window, and padded positions
      must ALWAYS have `core_mask == 0.0`.
    """
    if window_size <= 0 or stride <= 0 or stride > window_size:
        raise ValueError("Require 0 < stride <= window_size")

    arr = np.asarray(tokens, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return []

    if n <= window_size:
        padded = np.full(window_size, pad_value, dtype=np.float64)
        padded[:n] = arr
        mask = np.ones(window_size, dtype=np.float64)
        return [WindowSlice(start=0, tokens=padded, core_mask=mask)]

    starts = list(range(0, max(1, n - window_size + 1), stride))
    if starts[-1] + window_size < n:
        starts.append(n - window_size)

    slices: list[WindowSlice] = []
    for i, s in enumerate(starts):
        chunk = arr[s : s + window_size].copy()
        mask = np.zeros(window_size, dtype=np.float64)
        if i == 0:
            core_start = 0
        else:
            core_start = window_size - stride
        core_end = window_size
        mask[core_start:core_end] = 1.0
        slices.append(WindowSlice(start=s, tokens=chunk, core_mask=mask))

    return slices


def reconstruct_masked_mean(slices: Sequence[WindowSlice]) -> float:
    """Compute exact global sequence mean from windowed tokens and core masks."""
    num = sum(float(np.sum(w.tokens * w.core_mask)) for w in slices)
    den = sum(float(np.sum(w.core_mask)) for w in slices)
    if den == 0.0:
        raise ValueError("Empty mask denominator")
    return num / den
