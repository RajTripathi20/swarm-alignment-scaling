"""Public tests for Module 2 (`chunker.py`)."""

import numpy as np
import pytest

from alignpipe.chunker import reconstruct_masked_mean, slice_token_windows


def test_short_sequence_zeros_padding_mask():
    seq = [2.0, 4.0, 6.0]
    slices = slice_token_windows(seq, window_size=6, stride=3, pad_value=999.0)
    assert len(slices) == 1
    assert np.allclose(slices[0].core_mask, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert reconstruct_masked_mean(slices) == pytest.approx(4.0, abs=1e-9)


def test_clamped_final_window_counts_each_token_exactly_once():
    # Length 11 with window_size=6, stride=4 -> starts=[0, 4, 5].
    # Last jump is 1 (not 4), so core_mask must cover each global index once.
    seq = [float(i + 1) for i in range(11)]
    slices = slice_token_windows(seq, window_size=6, stride=4)
    coverage = np.zeros(len(seq), dtype=np.float64)
    for w in slices:
        coverage[w.start : w.start + 6] += w.core_mask
    assert np.allclose(coverage, np.ones(len(seq)))
    assert reconstruct_masked_mean(slices) == pytest.approx(float(np.mean(seq)), abs=1e-9)
