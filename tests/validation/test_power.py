"""Power check: planted gaps of known size are detected at the expected rate (item VAL-02).

Each scenario simulates 500 datasets with ``perturbstats.simulate_scores`` (fixed seeds, so the
rates are deterministic) and runs the full comparison chain on each (``_pipeline.verdicts_for``:
read_pair -> signed gap -> sign-flip test with n_perm = 1000 -> adjustment -> verdict). A dataset
counts as a detection when the verdict names the model that is truly better: "A better" for a
positive planted gap, "B better" for a negative one. The measured figures are listed in
docs/validation.md, section 2.

Dataset ``k`` of every scenario uses simulation seed ``k`` and test seed ``k``. Scenarios that
differ only in the gap therefore share their random draws (common random numbers), which makes
the comparison across gap sizes in ``test_rate_increases_with_gap`` less noisy.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Mapping

import numpy as np
import pytest
from _pipeline import verdicts_for
from scipy import stats as sps

from perturbstats import simulate_scores
from perturbstats.stats import A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE
from perturbstats.stats.multitest import Method

N_DATASETS = 500
N_PERM = 1000
ALPHA = 0.05


def paired_t_power(n: int, gap: float, gap_sd: float, alpha: float = ALPHA) -> float:
    """Power of the two-sided level-``alpha`` paired t-test of a zero mean gap.

    With ``n`` perturbations whose gaps are Normal(gap, gap_sd), the t statistic
    ``mean / (sd / sqrt(n))`` follows a noncentral t distribution with ``df = n - 1`` and
    noncentrality ``delta = gap * sqrt(n) / gap_sd``, so with ``t_c`` the upper
    ``1 - alpha / 2`` quantile of the central t with ``df`` degrees of freedom:

        power = P(T > t_c) + P(T < -t_c),   T ~ noncentral t(df = n - 1, delta)

    The sign-flip test is not exactly the t-test, but for normal gaps its power is very close.
    """
    df = n - 1
    delta = gap * math.sqrt(n) / gap_sd
    t_crit = float(sps.t.ppf(1.0 - alpha / 2.0, df))
    return float(sps.nct.sf(t_crit, df, delta) + sps.nct.cdf(-t_crit, df, delta))


@functools.cache
def verdict_counts(
    metric: str,
    n: int,
    gap: float,
    gap_sd: float = 0.1,
    n_groups: int | None = None,
    group_sd: float = 0.0,
    missing_rate: float = 0.0,
) -> Mapping[str, float]:
    """Share of the 500 simulated one-metric datasets that get each verdict."""
    counts = dict.fromkeys((A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE), 0)
    for k in range(N_DATASETS):
        sim = simulate_scores(
            n,
            [metric],
            gap=gap,
            gap_sd=gap_sd,
            n_groups=n_groups,
            group_sd=group_sd,
            missing_rate=missing_rate,
            seed=k,
        )
        (verdict,) = verdicts_for(sim, alpha=ALPHA, n_perm=N_PERM, seed=k)
        counts[verdict] += 1
    return {label: count / N_DATASETS for label, count in counts.items()}


# ---------------------------------------------------------------------------
# 1. The item's verify step: a large gap is detected at least 90% of the time
# ---------------------------------------------------------------------------

LARGE_N, LARGE_GAP, LARGE_SD = 50, 0.06, 0.1  # noncentrality 0.06 * sqrt(50) / 0.1 = 4.24


def test_large_gap_detected_at_least_90_percent() -> None:
    rates = verdict_counts("pearson_delta", LARGE_N, LARGE_GAP, LARGE_SD)
    expected = paired_t_power(LARGE_N, LARGE_GAP, LARGE_SD)
    print(
        f"\nlarge gap (n={LARGE_N}, gap={LARGE_GAP}, sd={LARGE_SD}): detection rate "
        f"{rates[A_BETTER]:.3f}, paired-t power {expected:.3f}"
    )
    assert rates[A_BETTER] >= 0.9
    assert rates[B_BETTER] == 0.0  # never the wrong winner


# ---------------------------------------------------------------------------
# 2. Medium gaps: the detection rate matches the paired-t power
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "gap", "gap_sd"), [(50, 0.04, 0.1), (100, 0.025, 0.1), (30, 0.05, 0.1)]
)
def test_detection_rate_matches_paired_t_power(n: int, gap: float, gap_sd: float) -> None:
    rates = verdict_counts("pearson_delta", n, gap, gap_sd)
    expected = paired_t_power(n, gap, gap_sd)
    print(
        f"\nn={n}, gap={gap}, sd={gap_sd}: detection rate {rates[A_BETTER]:.3f}, "
        f"paired-t power {expected:.3f}"
    )
    # Monte Carlo standard error with 500 datasets is about sqrt(0.75 * 0.25 / 500) = 0.02;
    # the sign-flip test is not exactly the t-test, hence a margin of 0.06.
    assert abs(rates[A_BETTER] - expected) <= 0.06
    assert rates[B_BETTER] == 0.0


# ---------------------------------------------------------------------------
# 3. The rate grows with the gap
# ---------------------------------------------------------------------------


def test_rate_increases_with_gap() -> None:
    gaps = [0.01, 0.02, 0.04, 0.08]
    rates = [verdict_counts("pearson_delta", 50, g)[A_BETTER] for g in gaps]
    expected = [paired_t_power(50, g, 0.1) for g in gaps]
    print(
        "\nn=50, sd=0.1: "
        + ", ".join(f"gap {g}: {r:.3f}" for g, r in zip(gaps, rates, strict=True))
    )
    print("paired-t power: " + ", ".join(f"{e:.3f}" for e in expected))
    assert all(lo <= hi for lo, hi in itertools.pairwise(rates))
    assert rates[0] < 0.3
    assert rates[-1] > 0.95


# ---------------------------------------------------------------------------
# 4. Direction: the verdict names the truly better model, for either sign and metric direction
# ---------------------------------------------------------------------------


def test_negative_gap_detected_as_b_better() -> None:
    rates = verdict_counts("pearson_delta", LARGE_N, -LARGE_GAP, LARGE_SD)
    print(
        f"\nnegative gap {-LARGE_GAP}: B better {rates[B_BETTER]:.3f}, A better {rates[A_BETTER]}"
    )
    assert rates[B_BETTER] >= 0.9
    assert rates[A_BETTER] == 0.0


def test_lower_is_better_metric_positive_gap_detected_as_a_better() -> None:
    # For mae (lower is better) a positive planted gap means A's error is lower.
    rates = verdict_counts("mae", LARGE_N, LARGE_GAP, LARGE_SD)
    print(f"\nmae, gap {LARGE_GAP}: A better {rates[A_BETTER]:.3f}, B better {rates[B_BETTER]}")
    assert rates[A_BETTER] >= 0.9
    assert rates[B_BETTER] == 0.0


# ---------------------------------------------------------------------------
# 5. Several metrics, adjusted for multiple testing
# ---------------------------------------------------------------------------

FAMILY = [
    "pearson_delta",  # higher is better, gap
    "roc_auc",  # higher is better, gap
    "pr_auc",  # higher is better, no gap
    "discrimination_score_l1",  # higher is better, no gap
    "mae",  # lower is better, gap
    "mse",  # lower is better, no gap
]
FAMILY_GAPS = {"pearson_delta": 0.06, "roc_auc": 0.06, "mae": 0.06}


def test_several_metrics_detected_after_adjustment() -> None:
    methods: tuple[Method, ...] = ("bh", "holm")
    found = {method: np.zeros((N_DATASETS, len(FAMILY)), dtype=object) for method in methods}
    for k in range(N_DATASETS):
        sim = simulate_scores(60, FAMILY, gap=FAMILY_GAPS, gap_sd=0.1, seed=k)
        for method in methods:
            found[method][k] = verdicts_for(sim, alpha=ALPHA, method=method, n_perm=N_PERM, seed=k)
    for method in methods:
        win_rate = (found[method] != NO_CLEAR_DIFFERENCE).mean(axis=0)
        right_rate = (found[method] == A_BETTER).mean(axis=0)
        print(
            f"\n{method}: "
            + ", ".join(f"{m} {r:.3f}" for m, r in zip(FAMILY, win_rate, strict=True))
        )
        for j, metric in enumerate(FAMILY):
            if metric in FAMILY_GAPS:
                assert right_rate[j] >= 0.9, (method, metric)
            else:
                assert win_rate[j] < 0.08, (method, metric)


# ---------------------------------------------------------------------------
# 6. Groups: the grouped test still detects a gap that is large next to the group spread
# ---------------------------------------------------------------------------


def test_grouped_gap_detected() -> None:
    # With groups the unit is the group: 12 units here. If all 2^12 = 4096 sign patterns were
    # enumerated, the smallest possible p would be 2 / 2^12 = 0.00049; with n_perm = 1000 < 4096
    # the test samples 1000 patterns instead and the smallest p is 1 / 1001. The group mean of
    # the gap varies with sd sqrt(0.03^2 + 0.1^2 / 10) = 0.044, so a gap of 0.12 is large.
    rates = verdict_counts("pearson_delta", 120, 0.12, 0.1, n_groups=12, group_sd=0.03)
    print(f"\n12 groups x 10, gap 0.12: detection rate {rates[A_BETTER]:.3f}")
    assert rates[A_BETTER] >= 0.9
    assert rates[B_BETTER] == 0.0


# ---------------------------------------------------------------------------
# 7. Missing values
# ---------------------------------------------------------------------------


def test_large_gap_detected_with_missing_values() -> None:
    # Each score is missing with probability 0.2, so a perturbation keeps its gap with
    # probability 0.8^2 = 0.64: about 32 of 50, paired-t power about 0.91.
    rates = verdict_counts("pearson_delta", LARGE_N, LARGE_GAP, LARGE_SD, missing_rate=0.2)
    expected = paired_t_power(32, LARGE_GAP, LARGE_SD)
    print(
        f"\nmissing rate 0.2: detection rate {rates[A_BETTER]:.3f}, "
        f"paired-t power at n=32 {expected:.3f}"
    )
    assert rates[A_BETTER] >= 0.85
    assert rates[B_BETTER] == 0.0
