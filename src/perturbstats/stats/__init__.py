"""Statistics for paired model comparisons: bootstrap ranges, sign-flip tests, building blocks."""

from perturbstats.stats.bootstrap import (
    BootstrapResult,
    bootstrap_mean,
    resample_weights,
    signed_gap,
    weighted_means,
)
from perturbstats.stats.permutation import PermutationResult, sign_flip_test

__all__ = [
    "BootstrapResult",
    "PermutationResult",
    "bootstrap_mean",
    "resample_weights",
    "sign_flip_test",
    "signed_gap",
    "weighted_means",
]
