"""perfbench T02: paired stratified cluster throughput regression auditor."""

from .module import DivergenceReport, detect_throughput_regression, symmetric_trimmed_mean

__all__ = ["DivergenceReport", "detect_throughput_regression", "symmetric_trimmed_mean"]
