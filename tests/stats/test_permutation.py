"""Tests for the paired sign-flip permutation test (checklist item STAT-03)."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from scipy import stats as sps

from perturbstats.stats import PermutationResult, sign_flip_test

# ---------------------------------------------------------------------------
# Calibration under the null (the item's verify step)
# ---------------------------------------------------------------------------

N_SIM = 2_000


def _null_p_values(draw: str) -> np.ndarray:
    p_values = np.empty(N_SIM)
    for k in range(N_SIM):
        data_rng = np.random.default_rng(10_000 + k)
        if draw == "normal":
            gaps = data_rng.normal(0.0, 1.0, size=50)
        else:
            # Skewed magnitudes, symmetric sign: the test only assumes symmetry around zero.
            signs = data_rng.choice([-1.0, 1.0], size=50)
            gaps = signs * data_rng.lognormal(0.0, 1.0, size=50)
        p_values[k] = sign_flip_test(gaps, n_perm=1_000, seed=50_000 + k).p_value[0]
    return p_values


@pytest.mark.parametrize("draw", ["normal", "sign_times_lognormal"])
def test_p_value_uniform_under_null(draw: str) -> None:
    p_values = _null_p_values(draw)
    ks = sps.kstest(p_values, "uniform")
    rejection_rate = float(np.mean(p_values <= 0.05))
    print(f"\n{draw}: KS p = {ks.pvalue:.4f}, rejection rate at 0.05 = {rejection_rate:.4f}")
    assert ks.pvalue > 0.01
    # Binomial sd of the rate over 2,000 datasets is about 0.005; the band is +-3 sd.
    assert 0.035 <= rejection_rate <= 0.065


# ---------------------------------------------------------------------------
# Hand-computable exact cases
# ---------------------------------------------------------------------------


def test_exact_one_two_three() -> None:
    # T = 2 (sum 6). Of the 8 sign patterns only +++ (sum 6) and --- (sum -6) reach |sum| >= 6;
    # the others give |sum| in {0, 2, 4}. So p = 2 / 8.
    res = sign_flip_test([1.0, 2.0, 3.0])
    assert isinstance(res, PermutationResult)
    assert res.exact
    assert res.n_perm == 8
    assert res.statistic[0] == 2.0
    assert res.p_value[0] == 2 / 8
    assert res.n.tolist() == [3]
    assert res.n_units.tolist() == [3]


def test_exact_six_ones() -> None:
    # Only all-plus and all-minus reach |sum| = 6: p = 2 / 64, the smallest p for 6 units.
    res = sign_flip_test(np.ones(6))
    assert res.p_value[0] == 2 / 64
    assert res.p_value[0] < 0.05


def test_exact_three_minus_one() -> None:
    # T = 1 (sum 2). Patterns: (+,+) -> 2, (+,-) -> 4, (-,+) -> -4, (-,-) -> -2.
    # Every |sum| is >= 2, so p = 4 / 4 = 1. (With 2 units the smallest possible p is 2/4.)
    res = sign_flip_test([3.0, -1.0])
    assert res.statistic[0] == 1.0
    assert res.p_value[0] == 1.0
    assert res.n_perm == 4


def test_single_value_gives_p_one() -> None:
    for exact in (None, True, False):
        res = sign_flip_test([4.2], exact=exact)
        assert res.statistic[0] == 4.2
        assert res.p_value[0] == 1.0


def test_all_zeros_give_p_one() -> None:
    for exact in (None, False):
        res = sign_flip_test(np.zeros((30, 2)), exact=exact)
        assert res.statistic.tolist() == [0.0, 0.0]
        assert res.p_value.tolist() == [1.0, 1.0]


def test_zeros_among_non_zeros_are_kept() -> None:
    # The zero counts in n and in the mean; flipping it changes nothing, so every pattern of
    # [1, 2, 3] appears twice among the 16 patterns: p = 4 / 16 = 2 / 8 as without the zero.
    res = sign_flip_test([0.0, 1.0, 2.0, 3.0])
    assert res.n.tolist() == [4]
    assert res.statistic[0] == 1.5
    assert res.p_value[0] == 4 / 16
    assert res.n_perm == 16


def test_all_nan_column_gives_nan() -> None:
    data = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
    res = sign_flip_test(data)
    assert np.isnan(res.statistic[1])
    assert np.isnan(res.p_value[1])
    assert res.n.tolist() == [3, 0]
    assert res.n_units.tolist() == [3, 0]
    assert res.p_value[0] == 2 / 8


def test_one_unit_with_data_gives_p_one() -> None:
    data = np.full((40, 1), np.nan)
    data[7, 0] = -3.0
    for exact in (None, False):
        res = sign_flip_test(data, exact=exact)
        assert res.statistic[0] == -3.0
        assert res.p_value[0] == 1.0
        assert res.n_units.tolist() == [1]
    # One group holding all the data is also a single unit.
    res = sign_flip_test(np.arange(1.0, 6.0), groups=["a"] * 5)
    assert res.p_value[0] == 1.0
    assert res.n_units.tolist() == [1]


def test_exact_matches_brute_force_enumeration() -> None:
    rng = np.random.default_rng(3)
    d = rng.normal(0.3, 1.0, size=7)
    total = d.sum()
    hits = sum(
        abs(np.dot(signs, d)) >= abs(total) - 1e-12
        for signs in itertools.product([-1.0, 1.0], repeat=7)
    )
    assert sign_flip_test(d).p_value[0] == pytest.approx(hits / 128, abs=0, rel=1e-15)


# ---------------------------------------------------------------------------
# Agreement with scipy and between exact and Monte Carlo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [8, 9, 10, 11, 12])
def test_exact_agrees_with_scipy(length: int) -> None:
    rng = np.random.default_rng(length)
    d = rng.normal(0.4, 1.0, size=length)
    ref = sps.permutation_test(
        (d,),
        lambda x, axis: np.mean(x, axis=axis),
        permutation_type="samples",
        n_resamples=np.inf,
        alternative="two-sided",
        vectorized=True,
    )
    res = sign_flip_test(d, exact=True)
    assert res.exact
    assert res.n_perm == 2**length
    assert res.p_value[0] == pytest.approx(ref.pvalue, rel=1e-12)
    assert res.statistic[0] == pytest.approx(ref.statistic, rel=1e-12)


def test_monte_carlo_agrees_with_exact() -> None:
    rng = np.random.default_rng(11)
    d = rng.normal(0.5, 1.0, size=12)
    exact = sign_flip_test(d, exact=True)
    mc = sign_flip_test(d, exact=False, n_perm=100_000, seed=1)
    assert not mc.exact
    assert mc.n_perm == 100_000
    assert 0.01 < exact.p_value[0] < 0.9  # an informative case, not a boundary one
    assert abs(mc.p_value[0] - exact.p_value[0]) < 0.01


def test_power_and_smallest_monte_carlo_p() -> None:
    d = np.random.default_rng(4).normal(0.8, 1.0, size=50)
    res = sign_flip_test(d, n_perm=10_000)
    assert not res.exact
    assert res.p_value[0] < 0.001
    # The add-one estimator never gives 0; its smallest value is 1 / (n_perm + 1).
    assert res.p_value[0] >= 1 / 10_001
    assert res.p_value[0] == pytest.approx(1 / 10_001)


def test_automatic_exact_switch() -> None:
    d = np.random.default_rng(5).normal(size=13)
    # 2^13 = 8192 <= 10_000: exact.
    assert sign_flip_test(d, n_perm=10_000).exact
    # 2^13 > 8_191: Monte Carlo.
    res = sign_flip_test(d, n_perm=8_191)
    assert not res.exact
    assert res.n_perm == 8_191
    assert sign_flip_test(d, n_perm=8_192).exact


# ---------------------------------------------------------------------------
# Symmetry, seeding, several columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_rows", [10, 60])
def test_negating_input_keeps_p_and_negates_statistic(n_rows: int) -> None:
    rng = np.random.default_rng(6)
    data = rng.normal(0.2, 1.0, size=(n_rows, 3))
    data[2, 1] = np.nan
    pos = sign_flip_test(data, n_perm=2_000, seed=9)
    neg = sign_flip_test(-data, n_perm=2_000, seed=9)
    np.testing.assert_array_equal(neg.p_value, pos.p_value)
    np.testing.assert_array_equal(neg.statistic, -pos.statistic)


def test_seeding() -> None:
    data = np.random.default_rng(7).normal(0.25, 1.0, size=(40, 2))
    a = sign_flip_test(data, n_perm=2_000, seed=1)
    b = sign_flip_test(data, n_perm=2_000, seed=1)
    c = sign_flip_test(data, n_perm=2_000, seed=2)
    g = sign_flip_test(data, n_perm=2_000, seed=np.random.default_rng(1))
    np.testing.assert_array_equal(a.p_value, b.p_value)
    np.testing.assert_array_equal(a.p_value, g.p_value)
    assert not np.array_equal(a.p_value, c.p_value)
    np.testing.assert_allclose(a.p_value, c.p_value, atol=0.03)
    # Exact results do not depend on the seed.
    small = data[:10]
    e1 = sign_flip_test(small, seed=1)
    e2 = sign_flip_test(small, seed=123)
    e3 = sign_flip_test(small, seed=None)
    assert e1.exact
    np.testing.assert_array_equal(e1.p_value, e2.p_value)
    np.testing.assert_array_equal(e1.p_value, e3.p_value)


@pytest.mark.parametrize("n_rows", [10, 80])
def test_columns_jointly_equal_columns_alone(n_rows: int) -> None:
    rng = np.random.default_rng(8)
    data = rng.normal(0.2, 1.0, size=(n_rows, 4))
    data[rng.random(n_rows) < 0.3, 1] = np.nan  # missing values in one column
    data[:, 2] = np.nan  # an all-NaN column
    joint = sign_flip_test(data, n_perm=3_000, seed=4)
    assert joint.statistic.shape == joint.p_value.shape == (4,)
    for j in range(4):
        alone = sign_flip_test(data[:, j], n_perm=3_000, seed=4)
        if j == 2:
            assert np.isnan(joint.p_value[j]) and np.isnan(alone.p_value[0])
            continue
        assert joint.p_value[j] == alone.p_value[0]
        assert joint.statistic[j] == pytest.approx(alone.statistic[0], rel=1e-15)
        assert joint.n[j] == alone.n[0]
    assert joint.n[1] < n_rows
    assert joint.n_units.tolist() == joint.n.tolist()


def test_missing_values_do_not_affect_other_columns() -> None:
    rng = np.random.default_rng(12)
    data = rng.normal(0.3, 1.0, size=(30, 2))
    holed = data.copy()
    holed[:10, 1] = np.nan
    a = sign_flip_test(data, n_perm=2_000, seed=3)
    b = sign_flip_test(holed, n_perm=2_000, seed=3)
    assert a.p_value[0] == b.p_value[0]
    assert a.statistic[0] == b.statistic[0]
    assert b.statistic[1] == pytest.approx(np.mean(data[10:, 1]))


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def test_grouped_null_calibrated_where_ungrouped_is_not() -> None:
    n_sim, n_groups, per_group = 500, 20, 10
    labels = np.repeat(np.arange(n_groups), per_group)
    p_rows = np.empty(n_sim)
    p_groups = np.empty(n_sim)
    for k in range(n_sim):
        rng = np.random.default_rng(70_000 + k)
        effect = rng.normal(0.0, 1.0, size=n_groups)
        d = effect[labels] + rng.normal(0.0, 0.3, size=labels.size)
        p_rows[k] = sign_flip_test(d, n_perm=1_000, seed=k).p_value[0]
        p_groups[k] = sign_flip_test(d, n_perm=1_000, seed=k, groups=labels).p_value[0]
    rate_rows = float(np.mean(p_rows <= 0.05))
    rate_groups = float(np.mean(p_groups <= 0.05))
    print(f"\nrejection at 0.05: ungrouped {rate_rows:.3f}, grouped {rate_groups:.3f}")
    assert rate_rows > 0.30
    assert 0.02 <= rate_groups <= 0.09


def test_four_groups_exact() -> None:
    labels = np.repeat(["d1", "d2", "d3", "d4"], 5)
    d = np.random.default_rng(13).normal(2.0, 0.1, size=20)  # every group clearly positive
    res = sign_flip_test(d, groups=labels)
    assert res.exact
    assert res.n_perm == 16
    assert res.n_units.tolist() == [4]
    assert res.n.tolist() == [20]
    assert res.p_value[0] == 2 / 16 == 0.125


def test_grouped_units_with_missing_values() -> None:
    labels = np.repeat([0, 1, 2], 2)
    data = np.array(
        [[1.0, 1.0], [2.0, np.nan], [3.0, np.nan], [4.0, np.nan], [5.0, 2.0], [6.0, 3.0]]
    )
    res = sign_flip_test(data, groups=labels)
    assert res.n.tolist() == [6, 3]
    assert res.n_units.tolist() == [3, 2]
    # Column 1: group sums 1 and 5 (group 1 has no data), so 2 active units.
    # |+-1 +-5| >= 6 only for ++ and --: p = 2/4, counted over all 8 patterns as 4/8.
    assert res.p_value[1] == 0.5
    assert res.statistic[1] == 2.0


@pytest.mark.parametrize("n_rows", [9, 70])
def test_every_row_its_own_group_equals_ungrouped(n_rows: int) -> None:
    data = np.random.default_rng(14).normal(0.2, 1.0, size=(n_rows, 2))
    data[3, 0] = np.nan
    plain = sign_flip_test(data, n_perm=2_000, seed=5)
    grouped = sign_flip_test(data, n_perm=2_000, seed=5, groups=np.arange(n_rows))
    np.testing.assert_array_equal(grouped.p_value, plain.p_value)
    np.testing.assert_array_equal(grouped.statistic, plain.statistic)
    np.testing.assert_array_equal(grouped.n_units, plain.n_units)
    assert grouped.exact == plain.exact
    assert grouped.n_perm == plain.n_perm


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_exact_true_with_too_many_units_raises() -> None:
    with pytest.raises(ValueError, match="22"):
        sign_flip_test(np.ones(23), exact=True)
    # Grouping brings the unit count down, so exact enumeration is allowed again.
    res = sign_flip_test(np.ones(23), exact=True, groups=np.arange(23) % 5)
    assert res.exact
    assert res.n_perm == 32


@pytest.mark.parametrize("n_perm", [0, -5])
def test_rejects_bad_n_perm(n_perm: int) -> None:
    with pytest.raises(ValueError, match="n_perm"):
        sign_flip_test(np.ones(5), n_perm=n_perm)


@pytest.mark.parametrize(
    "groups",
    [[1, 2, 3], [1, 2, 3, 4, 5, 6], [1, 2, None, 4, 5], np.zeros((5, 1))],
)
def test_rejects_bad_groups(groups: object) -> None:
    with pytest.raises(ValueError, match="groups"):
        sign_flip_test(np.ones(5), groups=groups)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "values",
    [np.array([]), np.zeros((2, 2, 2)), np.array([1.0, np.inf])],
)
def test_rejects_bad_values(values: np.ndarray) -> None:
    with pytest.raises(ValueError):
        sign_flip_test(values)


def test_result_shapes_and_dtypes() -> None:
    res = sign_flip_test(np.random.default_rng(15).normal(size=(30, 3)), n_perm=500)
    assert res.statistic.dtype == res.p_value.dtype == np.float64
    assert res.n.dtype == res.n_units.dtype == np.int64
    assert res.statistic.shape == res.p_value.shape == res.n.shape == (3,)
    assert isinstance(res.n_perm, int) and res.n_perm == 500
    assert isinstance(res.exact, bool)
    assert np.all((res.p_value > 0) & (res.p_value <= 1))
    with pytest.raises(AttributeError):
        res.n_perm = 3  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def test_timing_large_input() -> None:
    data = np.random.default_rng(16).normal(0.0, 1.0, size=(2_000, 20))
    start = time.perf_counter()
    res = sign_flip_test(data, n_perm=10_000)
    elapsed = time.perf_counter() - start
    print(f"\n2,000 x 20, n_perm=10,000: {elapsed:.2f} s")
    assert res.p_value.shape == (20,)
    assert elapsed < 30.0
