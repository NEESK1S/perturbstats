"""Tests for the paired bootstrap building blocks (checklist item STAT-01)."""

from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pytest

from perturbstats.stats import (
    BootstrapResult,
    bootstrap_mean,
    resample_weights,
    signed_gap,
    weighted_means,
)

# ---------------------------------------------------------------------------
# signed_gap
# ---------------------------------------------------------------------------


def test_signed_gap_by_hand() -> None:
    # Column 0 is higher-is-better (+1), column 1 is lower-is-better (-1).
    a = np.array([[0.9, 0.2], [0.5, 0.4]])
    b = np.array([[0.7, 0.5], [0.6, 0.1]])
    gap = signed_gap(a, b, np.array([1, -1]))
    # Row 0: +1 * (0.9 - 0.7) = 0.2   ; -1 * (0.2 - 0.5) = 0.3  (A has the lower error: better)
    # Row 1: +1 * (0.5 - 0.6) = -0.1  ; -1 * (0.4 - 0.1) = -0.3 (A has the higher error: worse)
    np.testing.assert_allclose(gap, [[0.2, 0.3], [-0.1, -0.3]])
    assert gap.dtype == np.float64
    assert gap.shape == (2, 2)


def test_signed_gap_nan_where_either_is_nan() -> None:
    a = np.array([[np.nan, 1.0], [1.0, 2.0]])
    b = np.array([[1.0, 1.0], [1.0, np.nan]])
    gap = signed_gap(a, b, [1, 1])
    assert np.isnan(gap[0, 0])
    assert np.isnan(gap[1, 1])
    assert gap[0, 1] == 0.0
    assert gap[1, 0] == 0.0


@pytest.mark.parametrize(
    ("a_shape", "b_shape", "signs"),
    [
        ((3, 2), (3, 3), [1, 1]),  # a and b differ
        ((3,), (3,), [1]),  # not 2-D
        ((3, 2), (3, 2), [1, 1, 1]),  # wrong number of signs
        ((3, 2), (3, 2), [[1, 1]]),  # signs not 1-D
    ],
)
def test_signed_gap_rejects_bad_shapes(
    a_shape: tuple[int, ...], b_shape: tuple[int, ...], signs: list[int]
) -> None:
    with pytest.raises(ValueError):
        signed_gap(np.zeros(a_shape), np.zeros(b_shape), signs)


@pytest.mark.parametrize("signs", [[1, 0], [1, 2], [1, -0.5], [1, np.nan]])
def test_signed_gap_rejects_bad_signs(signs: list[float]) -> None:
    with pytest.raises(ValueError, match="sign"):
        signed_gap(np.zeros((2, 2)), np.zeros((2, 2)), signs)


# ---------------------------------------------------------------------------
# resample_weights
# ---------------------------------------------------------------------------


def test_resample_weights_rows_are_bootstrap_counts() -> None:
    chunks = list(resample_weights(13, 1_001, np.random.default_rng(3), chunk_size=100))
    assert [c.shape for c in chunks] == [(100, 13)] * 10 + [(1, 13)]
    weights = np.vstack(chunks)
    assert weights.dtype == np.float64
    assert np.all(weights >= 0)
    assert np.all(weights == np.round(weights))
    np.testing.assert_array_equal(weights.sum(axis=1), 13.0)
    # Each row is drawn about once per resample on average.
    np.testing.assert_allclose(weights.mean(axis=0), 1.0, atol=0.15)


def test_resample_weights_do_not_depend_on_chunk_size() -> None:
    small = np.vstack(list(resample_weights(37, 503, np.random.default_rng(11), chunk_size=7)))
    default = np.vstack(list(resample_weights(37, 503, np.random.default_rng(11))))
    one = np.vstack(list(resample_weights(37, 503, np.random.default_rng(11), chunk_size=1)))
    assert np.array_equal(small, default)
    assert np.array_equal(one, default)


def test_resample_weights_default_chunk_bounds_memory() -> None:
    shapes = [c.shape for c in resample_weights(2_000, 10_000, np.random.default_rng(0))]
    assert max(shapes) == (500, 2_000)
    assert sum(s[0] for s in shapes) == 10_000


@pytest.mark.parametrize(
    ("n_rows", "n_boot", "chunk_size"), [(0, 10, 5), (5, 0, 5), (5, 10, 0), (-1, 10, 5)]
)
def test_resample_weights_rejects_bad_sizes(n_rows: int, n_boot: int, chunk_size: int) -> None:
    with pytest.raises(ValueError):
        next(resample_weights(n_rows, n_boot, np.random.default_rng(0), chunk_size=chunk_size))


# ---------------------------------------------------------------------------
# weighted_means
# ---------------------------------------------------------------------------


def test_weighted_means_by_hand() -> None:
    # Three rows (perturbations), two columns (metrics); row 1 of column 1 is missing.
    values = np.array(
        [
            [1.0, 10.0],
            [2.0, np.nan],
            [4.0, 40.0],
        ]
    )
    # Resample 0 draws row 0 twice and row 1 once.
    # Resample 1 draws row 1 twice and row 2 once.
    weights = np.array(
        [
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 1.0],
        ]
    )
    # Resample 0, column 0: (2*1 + 1*2) / 3 = 4/3
    # Resample 0, column 1: (2*10) / 2 = 10   (the missing row is dropped, not counted)
    # Resample 1, column 0: (2*2 + 1*4) / 3 = 8/3
    # Resample 1, column 1: (1*40) / 1 = 40
    expected = np.array([[4 / 3, 10.0], [8 / 3, 40.0]])
    np.testing.assert_allclose(weighted_means(weights, values), expected)


def test_weighted_means_matches_resample_then_nanmean() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=(25, 3))
    values[rng.random(values.shape) < 0.2] = np.nan
    idx = rng.integers(0, 25, size=(50, 25))
    weights = np.stack([np.bincount(row, minlength=25) for row in idx]).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        direct = np.stack([np.nanmean(values[row], axis=0) for row in idx])
    np.testing.assert_allclose(weighted_means(weights, values), direct, equal_nan=True)


def test_weighted_means_empty_resample_is_nan_without_warning() -> None:
    values = np.array([[1.0], [np.nan]])
    weights = np.array([[0.0, 2.0], [1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = weighted_means(weights, values)
    assert np.isnan(out[0, 0])
    assert out[1, 0] == 1.0


@pytest.mark.parametrize(("w_shape", "v_shape"), [((2, 3), (4, 2)), ((3,), (3, 2)), ((2, 3), (3,))])
def test_weighted_means_rejects_bad_shapes(
    w_shape: tuple[int, ...], v_shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError):
        weighted_means(np.ones(w_shape), np.ones(v_shape))


# ---------------------------------------------------------------------------
# bootstrap_mean: verify step 1 (same seed -> identical output)
# ---------------------------------------------------------------------------


def _data(seed: int = 1, n: int = 50, m: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, m))
    values[rng.random(values.shape) < 0.05] = np.nan
    return values


def _identical(x: BootstrapResult, y: BootstrapResult) -> bool:
    assert x.samples is not None
    assert y.samples is not None
    return all(
        np.array_equal(p, q, equal_nan=True)
        for p, q in [
            (x.estimate, y.estimate),
            (x.low, y.low),
            (x.high, y.high),
            (x.samples, y.samples),
        ]
    )


def test_same_seed_gives_identical_output() -> None:
    values = _data()
    first = bootstrap_mean(values, n_boot=2_000, seed=42, keep_samples=True)
    second = bootstrap_mean(values, n_boot=2_000, seed=42, keep_samples=True)
    assert _identical(first, second)
    np.testing.assert_array_equal(first.n, second.n)


def test_different_seeds_differ() -> None:
    values = _data()
    first = bootstrap_mean(values, n_boot=2_000, seed=1, keep_samples=True)
    second = bootstrap_mean(values, n_boot=2_000, seed=2, keep_samples=True)
    assert first.samples is not None
    assert second.samples is not None
    assert not np.array_equal(first.samples, second.samples, equal_nan=True)
    assert not np.array_equal(first.low, second.low)
    # The point estimate does not depend on the seed.
    np.testing.assert_array_equal(first.estimate, second.estimate)


def test_generator_seed_equals_int_seed() -> None:
    values = _data()
    from_int = bootstrap_mean(values, n_boot=1_000, seed=5, keep_samples=True)
    from_gen = bootstrap_mean(
        values, n_boot=1_000, seed=np.random.default_rng(5), keep_samples=True
    )
    assert _identical(from_int, from_gen)


def test_default_seed_is_reproducible_and_none_is_fresh() -> None:
    values = _data()
    assert _identical(
        bootstrap_mean(values, n_boot=500, keep_samples=True),
        bootstrap_mean(values, n_boot=500, keep_samples=True),
    )
    fresh1 = bootstrap_mean(values, n_boot=500, seed=None, keep_samples=True)
    fresh2 = bootstrap_mean(values, n_boot=500, seed=None, keep_samples=True)
    assert fresh1.samples is not None
    assert fresh2.samples is not None
    assert not np.array_equal(fresh1.samples, fresh2.samples, equal_nan=True)


# ---------------------------------------------------------------------------
# bootstrap_mean: verify step 2 (hand-computable toy cases)
# ---------------------------------------------------------------------------


def test_two_values_exact_distribution() -> None:
    # Resampling [0, 2] twice with replacement gives (0,0), (0,2), (2,0), (2,2) with equal
    # probability, so the bootstrap mean is 0, 1 or 2 with probabilities 1/4, 1/2, 1/4.
    res = bootstrap_mean(np.array([0.0, 2.0]), n_boot=20_000, seed=0, keep_samples=True)
    assert res.samples is not None
    means = res.samples[:, 0]
    assert set(np.unique(means)) == {0.0, 1.0, 2.0}
    for value, prob in [(0.0, 0.25), (1.0, 0.5), (2.0, 0.25)]:
        assert abs(np.mean(means == value) - prob) < 0.02
    # About a quarter of the resamples sit at each end, so the 2.5% and 97.5% quantiles are
    # exactly the extremes.
    assert res.estimate[0] == 1.0
    assert res.low[0] == 0.0
    assert res.high[0] == 2.0


def test_three_values_match_full_enumeration() -> None:
    values = np.array([0.0, 0.0, 3.0])
    # All 3**3 = 27 equally likely resamples of size 3.
    exact = np.array([values[list(idx)].mean() for idx in itertools.product(range(3), repeat=3)])
    # The number of 3s drawn is Binomial(3, 1/3): means 0, 1, 2, 3 with probabilities
    # 8/27, 12/27, 6/27, 1/27; so the 2.5% quantile is 0 and the 97.5% quantile is 3
    # (P(mean <= 2) = 26/27 < 0.975).
    exact_low = np.quantile(exact, 0.025, method="inverted_cdf")
    exact_high = np.quantile(exact, 0.975, method="inverted_cdf")
    assert (exact_low, exact_high) == (0.0, 3.0)
    res = bootstrap_mean(values, n_boot=50_000, seed=0)
    assert res.estimate[0] == 1.0
    assert abs(res.low[0] - exact_low) < 0.05
    assert abs(res.high[0] - exact_high) < 0.05


def test_gap_of_two_models_end_to_end() -> None:
    # Bootstrap of a signed gap: for a lower-is-better metric, a model with lower scores wins.
    a = np.array([[0.1], [0.2], [0.3], [0.4]])
    b = a + 0.5
    res = bootstrap_mean(signed_gap(a, b, [-1]), n_boot=200, seed=0)
    np.testing.assert_allclose(res.estimate, [0.5])
    np.testing.assert_allclose(res.low, [0.5])
    np.testing.assert_allclose(res.high, [0.5])


# ---------------------------------------------------------------------------
# bootstrap_mean: statistical sanity and coverage
# ---------------------------------------------------------------------------


def test_normal_sample_range_matches_theory() -> None:
    values = np.random.default_rng(2024).normal(0.3, 1.0, size=400)
    res = bootstrap_mean(values, n_boot=10_000, seed=0)
    assert res.low[0] < 0.3 < res.high[0]
    half_width = (res.high[0] - res.low[0]) / 2
    expected = 1.96 / np.sqrt(400)
    assert abs(half_width - expected) / expected < 0.15


def test_coverage_of_95_percent_range() -> None:
    data_rng = np.random.default_rng(12345)
    hits = 0
    n_sim = 300
    for i in range(n_sim):
        values = data_rng.normal(0.0, 1.0, size=60)
        res = bootstrap_mean(values, n_boot=1_000, seed=i)
        hits += bool(res.low[0] <= 0.0 <= res.high[0])
    coverage = hits / n_sim
    assert 0.90 <= coverage <= 0.985, coverage


# ---------------------------------------------------------------------------
# bootstrap_mean: verify step 3 (speed)
# ---------------------------------------------------------------------------


def test_speed_10k_resamples_2000_by_20() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2_000, 20))
    values[rng.random(values.shape) < 0.01] = np.nan
    start = time.perf_counter()
    res = bootstrap_mean(values, n_boot=10_000, seed=0)
    elapsed = time.perf_counter() - start
    print(f"bootstrap_mean 10,000 x (2,000 x 20): {elapsed:.2f} s")
    assert elapsed < 30.0
    assert res.low.shape == (20,)
    assert np.all(np.isfinite(res.low))
    assert np.all(res.low < res.estimate)
    assert np.all(res.estimate < res.high)


# ---------------------------------------------------------------------------
# bootstrap_mean: shapes, options and edge cases
# ---------------------------------------------------------------------------


def test_output_shapes_and_fields() -> None:
    values = _data(n=30, m=3)
    res = bootstrap_mean(values, n_boot=250, level=0.9, seed=0)
    assert isinstance(res, BootstrapResult)
    for arr in (res.estimate, res.low, res.high):
        assert arr.shape == (3,)
        assert arr.dtype == np.float64
    assert res.n.shape == (3,)
    assert res.n.dtype == np.int64
    np.testing.assert_array_equal(res.n, np.sum(~np.isnan(values), axis=0))
    assert res.level == 0.9
    assert res.n_boot == 250
    assert res.samples is None
    np.testing.assert_allclose(res.estimate, np.nanmean(values, axis=0))


def test_keep_samples_and_percentiles() -> None:
    values = _data(n=30, m=3)
    res = bootstrap_mean(values, n_boot=250, level=0.8, seed=0, keep_samples=True)
    assert res.samples is not None
    assert res.samples.shape == (250, 3)
    # Equal up to rounding (taking both quantiles in one call can differ in the last bit).
    np.testing.assert_allclose(res.low, np.nanquantile(res.samples, 0.1, axis=0), rtol=1e-12)
    np.testing.assert_allclose(res.high, np.nanquantile(res.samples, 0.9, axis=0), rtol=1e-12)


def test_one_dimensional_input_is_one_column() -> None:
    values = np.array([1.0, 2.0, 3.0, 5.0])
    one_d = bootstrap_mean(values, n_boot=300, seed=7, keep_samples=True)
    two_d = bootstrap_mean(values[:, None], n_boot=300, seed=7, keep_samples=True)
    assert one_d.estimate.shape == (1,)
    assert _identical(one_d, two_d)


def test_columns_are_independent_of_each_other_missing_values() -> None:
    rng = np.random.default_rng(9)
    clean = rng.normal(size=(40, 1))
    holey = rng.normal(size=(40, 1))
    holey[::3] = np.nan
    both = bootstrap_mean(np.hstack([clean, holey]), n_boot=500, seed=3)
    alone = bootstrap_mean(clean, n_boot=500, seed=3)
    # Same resamples of rows, so the clean column's results do not change.
    assert both.low[0] == alone.low[0]
    assert both.high[0] == alone.high[0]
    assert both.n.tolist() == [40, 26]
    assert both.estimate[1] == pytest.approx(np.nanmean(holey))
    assert both.low[1] < both.estimate[1] < both.high[1]


def test_fewer_than_two_values_give_no_range() -> None:
    values = np.array(
        [
            [1.0, np.nan, 0.5],
            [np.nan, np.nan, 0.7],
            [np.nan, np.nan, 0.9],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = bootstrap_mean(values, n_boot=200, seed=0, keep_samples=True)
    assert res.n.tolist() == [1, 0, 3]
    assert res.estimate[0] == 1.0
    assert np.isnan(res.estimate[1])
    assert np.isnan(res.low[:2]).all()
    assert np.isnan(res.high[:2]).all()
    assert np.isfinite(res.low[2])
    assert np.isfinite(res.high[2])


def test_single_row_gives_no_range() -> None:
    res = bootstrap_mean(np.array([[0.4, 0.6]]), n_boot=50, seed=0)
    np.testing.assert_array_equal(res.estimate, [0.4, 0.6])
    assert np.isnan(res.low).all()
    assert np.isnan(res.high).all()


@pytest.mark.parametrize("constant", [0.1, 1 / 3, -7.25, 0.0])
def test_constant_column_has_zero_width_range(constant: float) -> None:
    values = np.full((97, 2), constant)
    values[5, 1] = np.nan
    res = bootstrap_mean(values, n_boot=500, seed=0)
    for j in range(2):
        assert res.estimate[j] == constant
        assert res.low[j] == constant
        assert res.high[j] == constant


def test_all_missing_rows_with_enough_values_do_not_warn() -> None:
    # Two non-missing values among many rows: some resamples contain neither (NaN mean);
    # those are ignored by the quantiles and no warning leaks out.
    values = np.full((200, 1), np.nan)
    values[:2, 0] = [0.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = bootstrap_mean(values, n_boot=300, seed=0, keep_samples=True)
    assert res.samples is not None
    assert np.isnan(res.samples).any()
    assert 0.0 <= res.low[0] <= res.high[0] <= 1.0


def test_no_finite_bootstrap_mean_gives_nan_range_without_warning() -> None:
    # With one resample that misses both non-missing rows, no quantile can be taken.
    values = np.full((500, 1), np.nan)
    values[:2, 0] = [0.0, 1.0]
    for seed in range(50):
        weights = next(resample_weights(500, 1, np.random.default_rng(seed)))
        if weights[0, :2].sum() == 0:
            break
    else:  # pragma: no cover - the probability of 50 misses is negligible
        pytest.fail("no seed found")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = bootstrap_mean(values, n_boot=1, seed=seed)
    assert res.estimate[0] == 0.5
    assert np.isnan(res.low[0])
    assert np.isnan(res.high[0])


@pytest.mark.parametrize("n_boot", [0, -5])
def test_rejects_bad_n_boot(n_boot: int) -> None:
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_mean(np.ones(5), n_boot=n_boot)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_rejects_bad_level(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        bootstrap_mean(np.ones(5), level=level)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (4, 0)])
def test_rejects_empty_input(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="empty"):
        bootstrap_mean(np.ones(shape))


def test_rejects_three_dimensional_input() -> None:
    with pytest.raises(ValueError):
        bootstrap_mean(np.ones((2, 2, 2)))


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_rejects_infinite_values(bad: float) -> None:
    values = np.ones((4, 2))
    values[2, 1] = bad
    with pytest.raises(ValueError, match="infinite"):
        bootstrap_mean(values)


def test_does_not_modify_input() -> None:
    values = _data()
    before = values.copy()
    bootstrap_mean(values, n_boot=100, seed=0)
    np.testing.assert_array_equal(values, before)
