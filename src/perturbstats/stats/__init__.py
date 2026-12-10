"""Statistics for paired model comparisons: bootstrap ranges, sign-flip tests, adjusted verdicts."""

from perturbstats.stats.bootstrap import (
    BootstrapResult,
    bootstrap_mean,
    resample_weights,
    signed_gap,
    weighted_means,
)
from perturbstats.stats.multitest import (
    A_BETTER,
    B_BETTER,
    NO_CLEAR_DIFFERENCE,
    VERDICTS,
    Verdict,
    adjust_pvalues,
    verdicts,
)
from perturbstats.stats.permutation import PermutationResult, sign_flip_test

__all__ = [
    "A_BETTER",
    "B_BETTER",
    "NO_CLEAR_DIFFERENCE",
    "VERDICTS",
    "BootstrapResult",
    "PermutationResult",
    "Verdict",
    "adjust_pvalues",
    "bootstrap_mean",
    "resample_weights",
    "sign_flip_test",
    "signed_gap",
    "verdicts",
    "weighted_means",
]
