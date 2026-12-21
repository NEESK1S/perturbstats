"""Tests for the grouped bootstrap, which resamples whole groups (checklist item STAT-02)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from perturbstats.stats import bootstrap_mean, resample_weights


def _correlated_data(
    n_groups: int, rows_per_group: int, group_sd: float, row_sd: float, seed: int
) -> tuple[npt.NDArray[np.float64], list[str]]:
    """Rows = group effect N(0, group_sd) + row noise N(0, row_sd); labels "d00", "d01", ..."""
    rng = np.random.default_rng(seed)
    effects = rng.normal(0.0, group_sd, size=n_groups)
    values = np.repeat(effects, rows_per_group) + rng.normal(
        0.0, row_sd, size=n_groups * rows_per_group
    )
    labels = [f"d{g:02d}" for g in range(n_groups) for _ in range(rows_per_group)]
    return values, labels


def _width(low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]) -> float:
    return float(high[0] - low[0])


# ---------------------------------------------------------------------------
# Verify step: correlated rows within a group make the grouped range wider
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("data_seed", [0, 1, 2, 3, 4])
def test_grouped_range_wider_when_rows_within_group_correlated(data_seed: int) -> None:
    # 12 groups x 40 rows, group effect sd 1, row noise sd 0.5.
    # Theory: sd of the mean is about sqrt(1/12 + 0.25/480) = 0.29 when whole groups vary,
    # versus sqrt(1.25/480) = 0.051 when rows are treated as independent: a ratio of about 5.6.
    values, labels = _correlated_data(12, 40, 1.0, 0.5, data_seed)
    grouped = bootstrap_mean(values, n_boot=4000, seed=7, groups=labels)
    plain = bootstrap_mean(values, n_boot=4000, seed=7)
    ratio = _width(grouped.low, grouped.high) / _width(plain.low, plain.high)
    assert ratio >= 2.0, f"grouped/ungrouped width ratio {ratio:.2f} is below 2"
    assert grouped.estimate[0] == plain.estimate[0]


def test_no_group_effect_widths_agree() -> None:
    # Independent rows: grouping should change the width only by resampling noise.
    values, labels = _correlated_data(40, 10, 0.0, 1.0, 11)
    grouped = bootstrap_mean(values, n_boot=4000, seed=3, groups=labels)
    plain = bootstrap_mean(values, n_boot=4000, seed=3)
    ratio = _width(grouped.low, grouped.high) / _width(plain.low, plain.high)
    assert 1 / 1.3 <= ratio <= 1.3, f"width ratio {ratio:.2f} outside [0.77, 1.3]"


def test_grouped_range_is_calibrated_and_ungrouped_is_not() -> None:
    # 300 datasets: 20 groups x 15 rows, group sd 1, row sd 1, true mean 0.
    n_data = 300
    grouped_hits = 0
    plain_hits = 0
    for data_seed in range(n_data):
        values, labels = _correlated_data(20, 15, 1.0, 1.0, 1000 + data_seed)
        g = bootstrap_mean(values, n_boot=500, seed=data_seed, groups=labels)
        p = bootstrap_mean(values, n_boot=500, seed=data_seed)
        grouped_hits += bool(g.low[0] <= 0.0 <= g.high[0])
        plain_hits += bool(p.low[0] <= 0.0 <= p.high[0])
    grouped_cov = grouped_hits / n_data
    plain_cov = plain_hits / n_data
    assert 0.88 <= grouped_cov <= 0.99, f"grouped coverage {grouped_cov:.3f}"
    assert plain_cov < 0.75, f"ungrouped coverage {plain_cov:.3f}"


def test_grouped_coverage_falls_with_fewer_groups() -> None:
    # The grouped range is a percentile bootstrap over groups, so with few groups it sees
    # little of the between-group spread and comes out too narrow. 200 datasets per group
    # count: G groups x 10 rows, group sd 1, row sd 1, true mean 0. The figures are quoted in
    # docs/validation.md, because a showcase with 12 donors sits in the low part of this curve.
    n_data = 200
    coverage: dict[int, float] = {}
    for n_groups in (6, 12, 24, 48):
        hits = 0
        for data_seed in range(n_data):
            values, labels = _correlated_data(n_groups, 10, 1.0, 1.0, 2000 + data_seed)
            res = bootstrap_mean(values, n_boot=500, seed=data_seed, groups=labels)
            hits += bool(res.low[0] <= 0.0 <= res.high[0])
        coverage[n_groups] = hits / n_data
    assert 0.82 <= coverage[6] <= 0.93, f"6 groups: {coverage[6]:.3f}"
    assert 0.85 <= coverage[12] <= 0.95, f"12 groups: {coverage[12]:.3f}"
    assert 0.89 <= coverage[24] <= 0.98, f"24 groups: {coverage[24]:.3f}"
    assert 0.89 <= coverage[48] <= 0.98, f"48 groups: {coverage[48]:.3f}"
    assert coverage[6] < coverage[48], f"coverage did not rise with the groups: {coverage}"


# ---------------------------------------------------------------------------
# Hand-computable cases
# ---------------------------------------------------------------------------


def test_two_groups_equal_sizes_exact_distribution() -> None:
    # Draw 2 groups from {x, y}: xx -> 0, xy or yx -> 1.5, yy -> 3 (probabilities 1/4, 1/2, 1/4).
    values = [0.0, 0.0, 3.0, 3.0]
    res = bootstrap_mean(
        values, n_boot=20_000, seed=0, groups=["x", "x", "y", "y"], keep_samples=True
    )
    assert res.samples is not None
    samples = res.samples[:, 0]
    assert set(np.unique(samples).tolist()) <= {0.0, 1.5, 3.0}
    for value, prob in [(0.0, 0.25), (1.5, 0.5), (3.0, 0.25)]:
        assert abs(np.mean(samples == value) - prob) < 0.02
    assert res.estimate[0] == 1.5
    assert res.low[0] == 0.0
    assert res.high[0] == 3.0
    assert res.n_groups is not None
    assert res.n_groups.tolist() == [2]


def test_two_groups_unequal_sizes_exact_values() -> None:
    # x = [0], y = [3, 3]: xx -> 0, xy/yx -> (0 + 3 + 3) / 3 = 2, yy -> 3.
    values = [0.0, 3.0, 3.0]
    res = bootstrap_mean(values, n_boot=20_000, seed=1, groups=["x", "y", "y"], keep_samples=True)
    assert res.samples is not None
    samples = res.samples[:, 0]
    assert set(np.unique(samples).tolist()) == {0.0, 2.0, 3.0}
    for value, prob in [(0.0, 0.25), (2.0, 0.5), (3.0, 0.25)]:
        assert abs(np.mean(samples == value) - prob) < 0.02
    assert res.estimate[0] == 2.0


# ---------------------------------------------------------------------------
# Relation to the ungrouped bootstrap and to row order
# ---------------------------------------------------------------------------


def test_every_row_its_own_group_is_bit_identical_to_ungrouped() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=(200, 3))
    values[::9, 2] = np.nan
    labels = [f"g{i:03d}" for i in range(200)]
    grouped = bootstrap_mean(values, n_boot=3000, seed=12, groups=labels, keep_samples=True)
    plain = bootstrap_mean(values, n_boot=3000, seed=12, keep_samples=True)
    assert grouped.samples is not None and plain.samples is not None
    assert np.array_equal(grouped.samples, plain.samples, equal_nan=True)
    assert np.array_equal(grouped.low, plain.low)
    assert np.array_equal(grouped.high, plain.high)
    assert np.array_equal(grouped.estimate, plain.estimate)
    assert plain.n_groups is None
    assert grouped.n_groups is not None
    assert grouped.n_groups.tolist() == [200, 200, 200 - len(range(0, 200, 9))]

    w_grouped = np.concatenate(
        list(resample_weights(200, 700, np.random.default_rng(2), groups=labels))
    )
    w_plain = np.concatenate(list(resample_weights(200, 700, np.random.default_rng(2))))
    assert np.array_equal(w_grouped, w_plain)


def test_shuffled_singleton_labels_agree_statistically() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(size=300)
    labels = [f"g{i:03d}" for i in rng.permutation(300)]
    grouped = bootstrap_mean(values, n_boot=5000, seed=1, groups=labels)
    plain = bootstrap_mean(values, n_boot=5000, seed=1)
    assert grouped.estimate[0] == plain.estimate[0]
    ratio = _width(grouped.low, grouped.high) / _width(plain.low, plain.high)
    assert 0.9 < ratio < 1.1


def test_row_order_invariance() -> None:
    rng = np.random.default_rng(8)
    values, labels = _correlated_data(9, 7, 1.0, 0.5, 3)
    data = np.column_stack([values, rng.normal(size=values.size)])
    data[[2, 20, 40], 1] = np.nan
    perm = rng.permutation(values.size)
    a = bootstrap_mean(data, n_boot=2000, seed=6, groups=labels)
    b = bootstrap_mean(data[perm], n_boot=2000, seed=6, groups=[labels[i] for i in perm])
    np.testing.assert_allclose(b.estimate, a.estimate, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b.low, a.low, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b.high, a.high, rtol=1e-12, atol=1e-14)
    assert a.n_groups is not None and b.n_groups is not None
    assert np.array_equal(a.n_groups, b.n_groups)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_group_has_no_range() -> None:
    values = np.array([1.0, 2.0, 4.0, 5.0])
    res = bootstrap_mean(values, n_boot=500, groups=["a"] * 4)
    assert res.estimate[0] == 3.0
    assert np.isnan(res.low[0]) and np.isnan(res.high[0])
    assert res.n_groups is not None
    assert res.n_groups.tolist() == [1]
    assert res.n.tolist() == [4]


def test_column_within_one_group_has_no_range_others_do() -> None:
    values = np.array(
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, np.nan],
            [4.0, np.nan],
        ]
    )
    res = bootstrap_mean(values, n_boot=500, groups=["a", "a", "b", "b"])
    assert res.n_groups is not None
    assert res.n_groups.tolist() == [2, 1]
    assert np.isfinite(res.low[0]) and np.isfinite(res.high[0])
    assert np.isnan(res.low[1]) and np.isnan(res.high[1])
    assert res.estimate.tolist() == [2.5, 1.5]


def test_constant_column_with_groups() -> None:
    values = np.full((6, 1), 0.7)
    res = bootstrap_mean(values, n_boot=200, groups=[1, 1, 2, 2, 3, 3])
    assert res.low[0] == res.high[0] == res.estimate[0] == 0.7
    # A constant column inside a single group still has no range.
    res_one = bootstrap_mean(values, n_boot=200, groups=[1] * 6)
    assert res_one.estimate[0] == 0.7
    assert np.isnan(res_one.low[0]) and np.isnan(res_one.high[0])


def test_missing_values_with_groups_and_n_groups_per_column() -> None:
    values = np.array(
        [
            [1.0, np.nan, np.nan],
            [2.0, 5.0, np.nan],
            [3.0, np.nan, np.nan],
            [4.0, 6.0, 9.0],
            [5.0, 7.0, np.nan],
            [6.0, np.nan, np.nan],
        ]
    )
    groups = ["a", "a", "b", "b", "c", "c"]
    res = bootstrap_mean(values, n_boot=2000, seed=2, groups=groups, keep_samples=True)
    assert res.n.tolist() == [6, 3, 1]
    assert res.n_groups is not None
    assert res.n_groups.dtype == np.int64
    assert res.n_groups.tolist() == [3, 3, 1]
    np.testing.assert_allclose(res.estimate, [3.5, 6.0, 9.0])
    assert np.isfinite(res.low[1]) and np.isfinite(res.high[1])
    assert np.isnan(res.low[2]) and np.isnan(res.high[2])
    # Column 1 resample means only use the non-missing rows of the groups drawn.
    assert res.samples is not None
    col1 = res.samples[:, 1]
    assert np.nanmin(col1) >= 5.0 and np.nanmax(col1) <= 7.0


@pytest.mark.parametrize(
    "groups",
    [
        [10, 10, 20, 20, 30, 30],
        ["a", "a", "b", "b", "c", "c"],
        np.array([10, 10, 20, 20, 30, 30]),
        np.array(["a", "a", "b", "b", "c", "c"]),
        np.array(["a", "a", "b", "b", "c", "c"], dtype=object),
        [(1, "x"), (1, "x"), (2, "y"), (2, "y"), (3, "z"), (3, "z")],
    ],
)
def test_label_types(groups: Sequence[Hashable] | npt.NDArray[Any]) -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    res = bootstrap_mean(values, n_boot=1000, seed=3, groups=groups, keep_samples=True)
    ref = bootstrap_mean(
        values, n_boot=1000, seed=3, groups=["a", "a", "b", "b", "c", "c"], keep_samples=True
    )
    assert res.n_groups is not None
    assert res.n_groups.tolist() == [3]
    # Same partition with labels that sort the same way: identical resamples.
    assert res.samples is not None and ref.samples is not None
    assert np.array_equal(res.samples, ref.samples)


def test_same_seed_identical_and_different_seeds_differ() -> None:
    values, labels = _correlated_data(10, 5, 1.0, 1.0, 0)
    a = bootstrap_mean(values, n_boot=1000, seed=4, groups=labels, keep_samples=True)
    b = bootstrap_mean(values, n_boot=1000, seed=4, groups=labels, keep_samples=True)
    c = bootstrap_mean(values, n_boot=1000, seed=5, groups=labels, keep_samples=True)
    assert a.samples is not None and b.samples is not None and c.samples is not None
    assert np.array_equal(a.samples, b.samples)
    assert np.array_equal(a.low, b.low) and np.array_equal(a.high, b.high)
    assert not np.array_equal(a.samples, c.samples)


# ---------------------------------------------------------------------------
# resample_weights with groups
# ---------------------------------------------------------------------------


def test_resample_weights_groups_chunk_size_independent() -> None:
    labels = ["b", "a", "c", "a", "b", "d", "d", "d"]
    full = [
        np.concatenate(
            list(resample_weights(8, 1003, np.random.default_rng(9), groups=labels, chunk_size=cs))
        )
        for cs in (1, 7, 500, 5000)
    ]
    for other in full[1:]:
        assert np.array_equal(full[0], other)
    assert full[0].shape == (1003, 8)


def test_resample_weights_groups_structure() -> None:
    labels = np.array(["b", "a", "c", "a", "b", "d", "d", "d"])
    distinct = np.unique(labels)
    for chunk in resample_weights(8, 2000, np.random.default_rng(0), groups=labels, chunk_size=300):
        assert chunk.dtype == np.float64
        assert chunk.shape[1] == 8
        assert chunk.shape[0] <= 300
        group_counts = np.empty((chunk.shape[0], distinct.size))
        for j, g in enumerate(distinct):
            cols = chunk[:, labels == g]
            # Every row of a group gets the same weight within a resample.
            assert np.all(cols == cols[:, :1])
            group_counts[:, j] = cols[:, 0]
        # G groups drawn with replacement per resample.
        assert np.all(group_counts.sum(axis=1) == distinct.size)
        assert np.all(group_counts == np.round(group_counts))


def test_resample_weights_group_counts_are_multinomial() -> None:
    labels = ["x"] * 3 + ["y"] * 1 + ["z"] * 2
    weights = np.concatenate(
        list(resample_weights(6, 30_000, np.random.default_rng(1), groups=labels))
    )
    # Each group's count is Binomial(3, 1/3): mean 1, variance 2/3.
    for col in (0, 3, 4):
        assert abs(weights[:, col].mean() - 1.0) < 0.02
        assert abs(weights[:, col].var() - 2 / 3) < 0.03


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "groups",
    [
        ["a", "b"],  # too short
        ["a", "b", "c", "d", "e"],  # too long
        ["a", None, "b", "b"],
        ["a", float("nan"), "b", "b"],
        np.array([1.0, np.nan, 2.0, 2.0]),
        ["a", "", "b", "b"],
        np.array(["a", "", "b", "b"]),
        np.array(["a", None, "b", "b"], dtype=object),
        np.array([["a"], ["a"], ["b"], ["b"]]),  # not 1-D
    ],
)
def test_bad_groups_rejected(groups: Sequence[Hashable] | npt.NDArray[Any]) -> None:
    values = np.arange(4.0)
    with pytest.raises(ValueError):
        bootstrap_mean(values, n_boot=10, groups=groups)
    with pytest.raises(ValueError):
        next(resample_weights(4, 10, np.random.default_rng(0), groups=groups))


def test_mixed_type_labels_fall_back_to_text_order() -> None:
    # 2 and "a" cannot be sorted together, so labels are ordered by their text: "2" < "a".
    values = np.array([1.0, 2.0, 3.0, 4.0])
    res = bootstrap_mean(values, n_boot=500, seed=0, groups=[2, "a", 2, "a"], keep_samples=True)
    ref = bootstrap_mean(values, n_boot=500, seed=0, groups=["b", "c", "b", "c"], keep_samples=True)
    assert res.n_groups is not None
    assert res.n_groups.tolist() == [2]
    assert res.samples is not None and ref.samples is not None
    assert np.array_equal(res.samples, ref.samples)
