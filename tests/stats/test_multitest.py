"""Tests for the multiple-testing adjustment and verdicts (checklist item STAT-04)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from perturbstats.stats import (
    A_BETTER,
    B_BETTER,
    NO_CLEAR_DIFFERENCE,
    VERDICTS,
    adjust_pvalues,
    verdicts,
)

METHODS = ("bh", "holm")
STATSMODELS_NAME = {"bh": "fdr_bh", "holm": "holm"}
ALPHAS = (0.01, 0.05, 0.1)


# ---------------------------------------------------------------------------
# VERIFY 1: matches statsmodels' multipletests on random inputs
# ---------------------------------------------------------------------------


def _random_p_values(rng: np.random.Generator, kind: int) -> np.ndarray:
    size = int(rng.integers(1, 201))
    if kind == 0:
        # Plain uniform p-values.
        return rng.uniform(0.0, 1.0, size=size)
    if kind == 1:
        # Many exact ties: values drawn from a short list.
        pool = rng.uniform(0.0, 1.0, size=int(rng.integers(1, 6)))
        return rng.choice(pool, size=size)
    if kind == 2:
        # Exact 0s and 1s mixed into uniform values.
        p = rng.uniform(0.0, 1.0, size=size)
        p[rng.uniform(size=size) < 0.15] = 0.0
        p[rng.uniform(size=size) < 0.15] = 1.0
        return p
    if kind == 3:
        # Very small values spanning many orders of magnitude, down to 1e-300.
        return 10.0 ** rng.uniform(-300.0, 0.0, size=size)
    # A mixture of all of the above, with a few real effects near zero.
    p = rng.uniform(0.0, 1.0, size=size)
    p[rng.uniform(size=size) < 0.2] = 1e-300
    p[rng.uniform(size=size) < 0.1] = 0.0
    p[rng.uniform(size=size) < 0.1] = 1.0
    p[rng.uniform(size=size) < 0.2] = 0.5
    return p


def _random_inputs() -> list[np.ndarray]:
    rng = np.random.default_rng(20261210)
    return [_random_p_values(rng, k % 5) for k in range(300)]


@pytest.mark.parametrize("method", METHODS)
def test_matches_statsmodels_on_random_inputs(method: str) -> None:
    # statsmodels' Holm costs about 20 ms per call whatever the input size, so every input is
    # compared once (adjusted p-values, and the reject decisions at alpha 0.05), and the
    # reject decisions at the other levels are compared on every tenth input.
    for k, p in enumerate(_random_inputs()):
        ours = adjust_pvalues(p, method)
        reject_sm, adjusted_sm, _, _ = multipletests(p, alpha=0.05, method=STATSMODELS_NAME[method])
        assert ours.shape == p.shape
        assert ours.dtype == np.float64
        assert np.allclose(ours, adjusted_sm, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(ours <= 0.05, reject_sm)
        if k % 10 == 0:
            for alpha in ALPHAS:
                reject_sm, _, _, _ = multipletests(p, alpha=alpha, method=STATSMODELS_NAME[method])
                np.testing.assert_array_equal(ours <= alpha, reject_sm)


@pytest.mark.parametrize("method", METHODS)
def test_nan_entries_are_left_out_of_the_family(method: str) -> None:
    rng = np.random.default_rng(7)
    for _ in range(100):
        size = int(rng.integers(1, 60))
        p = rng.uniform(0.0, 0.2, size=size)
        missing = rng.uniform(size=size) < 0.3
        p[missing] = np.nan
        ours = adjust_pvalues(p, method)
        assert np.isnan(ours[missing]).all()
        assert not np.isnan(ours[~missing]).any()
        if (~missing).any():
            subset = adjust_pvalues(p[~missing], method)
            np.testing.assert_array_equal(ours[~missing], subset)
            _, adjusted_sm, _, _ = multipletests(p[~missing], method=STATSMODELS_NAME[method])
            assert np.allclose(ours[~missing], adjusted_sm, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# Hand-computed examples
# ---------------------------------------------------------------------------

HAND_P = [0.01, 0.04, 0.03, 0.005, 0.5]


def test_bh_hand_computed() -> None:
    # m = 5. Sorted p with rank j and (m / j) * p:
    #   j=1 0.005 -> 5/1 * 0.005 = 0.025
    #   j=2 0.01  -> 5/2 * 0.01  = 0.025
    #   j=3 0.03  -> 5/3 * 0.03  = 0.05
    #   j=4 0.04  -> 5/4 * 0.04  = 0.05
    #   j=5 0.5   -> 5/5 * 0.5   = 0.5
    # Running minimum from the largest rank down: 0.5, 0.05, 0.05, 0.025, 0.025.
    # Back in input order (0.01, 0.04, 0.03, 0.005, 0.5):
    expected = [0.025, 0.05, 0.05, 0.025, 0.5]
    np.testing.assert_allclose(adjust_pvalues(HAND_P), expected, rtol=1e-14)
    np.testing.assert_allclose(adjust_pvalues(HAND_P, "bh"), expected, rtol=1e-14)


def test_holm_hand_computed() -> None:
    # m = 5. Sorted p with rank j and (m - j + 1) * p:
    #   j=1 0.005 -> 5 * 0.005 = 0.025
    #   j=2 0.01  -> 4 * 0.01  = 0.04
    #   j=3 0.03  -> 3 * 0.03  = 0.09
    #   j=4 0.04  -> 2 * 0.04  = 0.08 -> running maximum keeps 0.09
    #   j=5 0.5   -> 1 * 0.5   = 0.5
    # Back in input order (0.01, 0.04, 0.03, 0.005, 0.5):
    expected = [0.04, 0.09, 0.09, 0.025, 0.5]
    np.testing.assert_allclose(adjust_pvalues(HAND_P, "holm"), expected, rtol=1e-14)


def test_holm_hand_computed_with_cap() -> None:
    # m = 2. Sorted: 0.6 -> 2 * 0.6 = 1.2, capped at 1; 0.7 -> 1 * 0.7 = 0.7, running max 1.
    np.testing.assert_array_equal(adjust_pvalues([0.7, 0.6], "holm"), [1.0, 1.0])
    # BH on the same: 0.6 -> 2/1 * 0.6 = 1.2; 0.7 -> 2/2 * 0.7 = 0.7; running min 0.7, 0.7.
    np.testing.assert_allclose(adjust_pvalues([0.7, 0.6], "bh"), [0.7, 0.7], rtol=1e-14)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_properties(method: str) -> None:
    rng = np.random.default_rng(11)
    for p in _random_inputs()[:150]:
        adjusted = adjust_pvalues(p, method)
        assert (adjusted >= p).all()
        assert (adjusted <= 1.0).all()
        order = np.argsort(p, kind="stable")
        assert (np.diff(adjusted[order]) >= 0).all()
        perm = rng.permutation(p.size)
        np.testing.assert_array_equal(adjust_pvalues(p[perm], method), adjusted[perm])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", [0.0, 1e-300, 0.03, 0.5, 1.0])
def test_single_p_value_unchanged(method: str, value: float) -> None:
    np.testing.assert_array_equal(adjust_pvalues([value], method), [value])


def test_holm_at_least_bh() -> None:
    for p in _random_inputs():
        # At the smallest p-value both are m * p in exact arithmetic; BH computes it as
        # p / (1 / m) (statsmodels' form), which can land one rounding step above m * p.
        holm = adjust_pvalues(p, "holm")
        bh = adjust_pvalues(p, "bh")
        assert (holm >= bh * (1.0 - 1e-12)).all()


def test_input_not_modified_and_list_accepted() -> None:
    p = np.array([0.04, 0.01, 0.03])
    before = p.copy()
    adjust_pvalues(p)
    np.testing.assert_array_equal(p, before)
    np.testing.assert_array_equal(adjust_pvalues([0.04, 0.01, 0.03]), adjust_pvalues(p))


@pytest.mark.parametrize("method", METHODS)
def test_empty_and_all_nan(method: str) -> None:
    empty = adjust_pvalues([], method)
    assert empty.shape == (0,)
    assert empty.dtype == np.float64
    all_nan = adjust_pvalues([np.nan, np.nan, np.nan], method)
    assert all_nan.shape == (3,)
    assert np.isnan(all_nan).all()


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.inf, -np.inf])
def test_p_value_outside_unit_interval(bad: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        adjust_pvalues([0.2, bad, 0.3])


def test_non_1d_input() -> None:
    with pytest.raises(ValueError, match="1-D"):
        adjust_pvalues([[0.1, 0.2], [0.3, 0.4]])
    with pytest.raises(ValueError, match="1-D"):
        adjust_pvalues(0.1)


def test_unknown_method_lists_allowed() -> None:
    with pytest.raises(ValueError, match=r"'bh'.*'holm'"):
        adjust_pvalues([0.1, 0.2], "bonferroni")


# ---------------------------------------------------------------------------
# VERIFY 2: verdict labels
# ---------------------------------------------------------------------------


def test_verdict_constants() -> None:
    assert A_BETTER == "A better"
    assert B_BETTER == "B better"
    assert NO_CLEAR_DIFFERENCE == "no clear difference"
    assert VERDICTS == ("A better", "B better", "no clear difference")


def test_verdicts_all_cases() -> None:
    gap = [0.3, -0.2, 0.3, -0.2, 0.0, 0.5, np.nan, 0.1, -0.1]
    p = [0.01, 0.01, 0.2, 0.2, 0.001, np.nan, 0.001, 0.05, 0.05]
    assert verdicts(gap, p) == [
        A_BETTER,  # clear win for A
        B_BETTER,  # clear win for B
        NO_CLEAR_DIFFERENCE,  # p above alpha
        NO_CLEAR_DIFFERENCE,  # p above alpha, negative gap
        NO_CLEAR_DIFFERENCE,  # gap exactly 0
        NO_CLEAR_DIFFERENCE,  # p is NaN (metric could not be tested)
        NO_CLEAR_DIFFERENCE,  # gap is NaN
        A_BETTER,  # p == alpha counts as a win
        B_BETTER,  # p == alpha counts as a win
    ]


def test_verdicts_alpha_option() -> None:
    assert verdicts([0.3], [0.08]) == [NO_CLEAR_DIFFERENCE]
    assert verdicts([0.3], [0.08], alpha=0.1) == [A_BETTER]
    assert verdicts([0.3], [0.1], alpha=0.1) == [A_BETTER]
    assert verdicts([-0.3], [0.02], alpha=0.01) == [NO_CLEAR_DIFFERENCE]


def test_verdicts_only_known_labels_and_mirror_on_swap() -> None:
    rng = np.random.default_rng(3)
    mirror = {A_BETTER: B_BETTER, B_BETTER: A_BETTER, NO_CLEAR_DIFFERENCE: NO_CLEAR_DIFFERENCE}
    for _ in range(200):
        size = int(rng.integers(1, 40))
        gap = rng.normal(0.0, 1.0, size=size)
        gap[rng.uniform(size=size) < 0.1] = 0.0
        gap[rng.uniform(size=size) < 0.05] = np.nan
        p = rng.uniform(0.0, 0.2, size=size)
        p[rng.uniform(size=size) < 0.1] = np.nan
        labels = verdicts(gap, p)
        assert len(labels) == size
        assert all(label in VERDICTS for label in labels)
        swapped = verdicts(-gap, p)
        assert swapped == [mirror[label] for label in labels]


def test_verdicts_empty() -> None:
    assert verdicts([], []) == []


def test_verdicts_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        verdicts([0.1, 0.2], [0.01])
    with pytest.raises(ValueError, match="1-D"):
        verdicts([[0.1]], [[0.01]])
    for alpha in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            verdicts([0.1], [0.01], alpha=alpha)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        verdicts([0.1], [1.5])


# ---------------------------------------------------------------------------
# False discovery rate / family-wise error simulation (SPEC section 5)
# ---------------------------------------------------------------------------

N_FAMILIES = 2_000
N_NULL = 14
N_REAL = 6
SHIFT = 3.0


def _simulated_families() -> np.ndarray:
    rng = np.random.default_rng(424242)
    null_p = rng.uniform(0.0, 1.0, size=(N_FAMILIES, N_NULL))
    z = rng.normal(SHIFT, 1.0, size=(N_FAMILIES, N_REAL))
    real_p = 2.0 * sps.norm.sf(np.abs(z))
    return np.concatenate([null_p, real_p], axis=1)


def _false_discovery_proportions(reject: np.ndarray) -> np.ndarray:
    false = reject[:, :N_NULL].sum(axis=1)
    total = reject.sum(axis=1)
    return false / np.maximum(total, 1)


def test_bh_controls_false_discovery_rate_and_holm_family_wise_error() -> None:
    alpha = 0.05
    families = _simulated_families()
    bh_reject = np.array([adjust_pvalues(row, "bh") <= alpha for row in families])
    holm_reject = np.array([adjust_pvalues(row, "holm") <= alpha for row in families])
    raw_reject = families <= alpha

    fdr_bh = float(_false_discovery_proportions(bh_reject).mean())
    fdr_raw = float(_false_discovery_proportions(raw_reject).mean())
    fwer_holm = float(holm_reject[:, :N_NULL].any(axis=1).mean())
    fwer_bh = float(bh_reject[:, :N_NULL].any(axis=1).mean())
    power_bh = float(bh_reject[:, N_NULL:].mean())
    power_holm = float(holm_reject[:, N_NULL:].mean())
    print(
        f"\nBH: mean false discovery proportion = {fdr_bh:.4f} (bound 0.035), "
        f"share of real effects found = {power_bh:.4f}, any false win = {fwer_bh:.4f}"
        f"\nunadjusted: mean false discovery proportion = {fdr_raw:.4f}"
        f"\nHolm: share of families with any false win = {fwer_holm:.4f}, "
        f"share of real effects found = {power_holm:.4f}"
    )

    assert fdr_bh <= 0.045
    assert fdr_raw >= 0.08
    assert fdr_raw >= 2 * fdr_bh
    assert fwer_holm <= 0.05 + 0.012
    # Sanity: the adjustments still find most of the real effects.
    assert power_bh > power_holm > 0.5
