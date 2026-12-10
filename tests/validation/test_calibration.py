"""Calibration check: with no true gap, false wins happen at the nominal rate (item VAL-03).

Interpretation. The verdict comes from a two-sided test at level 0.05: "A better" when the
adjusted p-value is below 0.05 and the mean signed gap is positive, "B better" when it is below
0.05 and the gap is negative. With no true gap, the nominal rate of ANY false win ("A better" or
"B better") is therefore 0.05, and that is the false-positive rate the item bounds by
[0.03, 0.07]. A false "A better" alone has nominal rate 0.025 (half of it) and is checked
separately with its own band, [0.012, 0.040]; so is "B better".

Each scenario simulates many datasets with ``perturbstats.simulate_scores`` and planted gap 0,
and runs the full comparison chain on each (``_pipeline.verdicts_for``: read_pair -> signed gap
-> sign-flip test with n_perm = 1000 -> adjustment -> verdict). Seeds are fixed, so the shares
are deterministic: dataset ``k`` of a scenario uses simulation seed ``offset + k`` and test seed
``offset + k``, with a different ``offset`` per scenario so scenarios do not share datasets.
Monte Carlo standard error of a 0.05 rate: 0.007 with 1,000 datasets, 0.005 with 2,000.
The measured figures are listed in docs/validation.md, section 2.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping

import numpy as np
from _pipeline import verdicts_for

from perturbstats import simulate_scores
from perturbstats.stats import A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE
from perturbstats.stats.multitest import Method

N_PERM = 1000
ALPHA = 0.05
GAP_SD = 0.1

# Seed offsets, one per scenario (no scenario has more than 100,000 datasets).
SEED_MAIN = 0
SEED_MAE = 100_000
SEED_SMALL = 200_000
SEED_GROUPS = 300_000
SEED_FAMILY = 400_000
SEED_MISSING = 500_000


@functools.cache
def verdict_shares(
    metric: str,
    n: int,
    n_datasets: int,
    seed_offset: int,
    missing_rate: float = 0.0,
) -> Mapping[str, float]:
    """Share of the simulated one-metric null datasets that get each verdict."""
    counts = dict.fromkeys((A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE), 0)
    for k in range(n_datasets):
        seed = seed_offset + k
        sim = simulate_scores(
            n, [metric], gap=0.0, gap_sd=GAP_SD, missing_rate=missing_rate, seed=seed
        )
        (verdict,) = verdicts_for(sim, alpha=ALPHA, n_perm=N_PERM, seed=seed)
        counts[verdict] += 1
    return {label: count / n_datasets for label, count in counts.items()}


def any_win(shares: Mapping[str, float]) -> float:
    return shares[A_BETTER] + shares[B_BETTER]


# ---------------------------------------------------------------------------
# 1. The item's verify step: the false-positive rate is between 0.03 and 0.07
# ---------------------------------------------------------------------------


def test_false_positive_rate_within_tolerance() -> None:
    shares = verdict_shares("pearson_delta", 50, 2000, SEED_MAIN)
    print(
        f"\npearson_delta, n=50, gap 0, 2000 datasets: any win {any_win(shares):.4f}, "
        f"A better {shares[A_BETTER]:.4f}, B better {shares[B_BETTER]:.4f}"
    )
    assert 0.03 <= any_win(shares) <= 0.07
    assert 0.012 <= shares[A_BETTER] <= 0.040
    assert 0.012 <= shares[B_BETTER] <= 0.040


# ---------------------------------------------------------------------------
# 2. A lower-is-better metric
# ---------------------------------------------------------------------------


def test_false_positive_rate_lower_is_better_metric() -> None:
    shares = verdict_shares("mae", 50, 1000, SEED_MAE)
    print(
        f"\nmae, n=50, gap 0: any win {any_win(shares):.4f}, "
        f"A better {shares[A_BETTER]:.4f}, B better {shares[B_BETTER]:.4f}"
    )
    assert 0.03 <= any_win(shares) <= 0.07


# ---------------------------------------------------------------------------
# 3. Small sample
# ---------------------------------------------------------------------------


def test_false_positive_rate_small_sample() -> None:
    # 12 perturbations: 2^12 = 4096 sign patterns > n_perm = 1000, so the test samples 1000
    # patterns rather than enumerating them all.
    shares = verdict_shares("pearson_delta", 12, 1000, SEED_SMALL)
    print(
        f"\npearson_delta, n=12, gap 0: any win {any_win(shares):.4f}, "
        f"A better {shares[A_BETTER]:.4f}, B better {shares[B_BETTER]:.4f}"
    )
    assert 0.03 <= any_win(shares) <= 0.07


# ---------------------------------------------------------------------------
# 4. Groups: the grouped test is calibrated; ignoring the groups is not
# ---------------------------------------------------------------------------


def test_grouped_false_positive_rate_and_ungrouped_contrast() -> None:
    n_datasets = 1000
    grouped_wins = 0
    ungrouped_wins = 0
    for k in range(n_datasets):
        seed = SEED_GROUPS + k
        sim = simulate_scores(
            96,
            ["pearson_delta"],
            gap=0.0,
            gap_sd=GAP_SD,
            n_groups=12,
            group_sd=0.05,
            seed=seed,
        )
        (grouped,) = verdicts_for(sim, alpha=ALPHA, n_perm=N_PERM, seed=seed)
        (ungrouped,) = verdicts_for(sim, alpha=ALPHA, n_perm=N_PERM, seed=seed, use_groups=False)
        grouped_wins += grouped != NO_CLEAR_DIFFERENCE
        ungrouped_wins += ungrouped != NO_CLEAR_DIFFERENCE
    grouped_rate = grouped_wins / n_datasets
    ungrouped_rate = ungrouped_wins / n_datasets
    print(
        f"\n12 groups x 8, group sd 0.05, gap 0: any win grouped {grouped_rate:.4f}, "
        f"ignoring groups {ungrouped_rate:.4f}"
    )
    # The grouped test has only 12 units (the groups), so its p-values are coarser and the
    # rate sits further from 0.05 by chance; the band is 0.005 wider on each side than the
    # verify step's [0.03, 0.07] to allow for that extra discreteness and Monte Carlo slack.
    assert 0.025 <= grouped_rate <= 0.075
    # Ignoring the donor structure treats 96 correlated perturbations as independent: the
    # group effects (sd 0.05) look like a real gap and produce false wins.
    assert ungrouped_rate > 0.15


# ---------------------------------------------------------------------------
# 5. Several metrics, none with a gap, adjusted for multiple testing
# ---------------------------------------------------------------------------

FAMILY = [
    "pearson_delta",
    "roc_auc",
    "pr_auc",
    "discrimination_score_l1",
    "mae",
    "mse",
]


def test_several_metrics_family_wise_false_wins() -> None:
    # The metrics are simulated independently, so with nothing real both BH and Holm keep the
    # chance of at least one false win across the family at or below 0.05.
    n_datasets = 1000
    methods: tuple[Method, ...] = ("bh", "holm")
    found = {method: np.empty((n_datasets, len(FAMILY)), dtype=object) for method in methods}
    for k in range(n_datasets):
        seed = SEED_FAMILY + k
        sim = simulate_scores(60, FAMILY, gap=0.0, gap_sd=GAP_SD, seed=seed)
        for method in methods:
            found[method][k] = verdicts_for(
                sim, alpha=ALPHA, method=method, n_perm=N_PERM, seed=seed
            )
    for method in methods:
        wins = found[method] != NO_CLEAR_DIFFERENCE
        family_rate = float(wins.any(axis=1).mean())
        per_metric = wins.mean(axis=0)
        print(
            f"\n{method}: any win on any metric {family_rate:.4f}; per metric "
            + ", ".join(f"{m} {r:.4f}" for m, r in zip(FAMILY, per_metric, strict=True))
        )
        assert family_rate <= 0.07, method
        for metric, rate in zip(FAMILY, per_metric, strict=True):
            assert rate < 0.03, (method, metric)


# ---------------------------------------------------------------------------
# 6. Missing values
# ---------------------------------------------------------------------------


def test_false_positive_rate_with_missing_values() -> None:
    # Each score is missing with probability 0.2: about 32 of 50 perturbations usable.
    shares = verdict_shares("pearson_delta", 50, 1000, SEED_MISSING, missing_rate=0.2)
    print(
        f"\nmissing rate 0.2, gap 0: any win {any_win(shares):.4f}, "
        f"A better {shares[A_BETTER]:.4f}, B better {shares[B_BETTER]:.4f}"
    )
    assert 0.03 <= any_win(shares) <= 0.07
