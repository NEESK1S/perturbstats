"""Statistics for paired model comparisons.

Bootstrap ranges, sign-flip tests, adjusted verdicts and the comparison with the real data's noise.
"""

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
from perturbstats.stats.noise import (
    BEYOND_NOISE,
    FULL_DEPTH,
    HALF_DEPTH,
    NOISE_LABELS,
    NOISE_NOT_AVAILABLE,
    WITHIN_NOISE,
    NoiseLabel,
    NoiseResult,
    noise_comparison,
)
from perturbstats.stats.permutation import PermutationResult, sign_flip_test

__all__ = [
    "A_BETTER",
    "BEYOND_NOISE",
    "B_BETTER",
    "FULL_DEPTH",
    "HALF_DEPTH",
    "NOISE_LABELS",
    "NOISE_NOT_AVAILABLE",
    "NO_CLEAR_DIFFERENCE",
    "VERDICTS",
    "WITHIN_NOISE",
    "BootstrapResult",
    "NoiseLabel",
    "NoiseResult",
    "PermutationResult",
    "Verdict",
    "adjust_pvalues",
    "bootstrap_mean",
    "noise_comparison",
    "resample_weights",
    "sign_flip_test",
    "signed_gap",
    "verdicts",
    "weighted_means",
]
