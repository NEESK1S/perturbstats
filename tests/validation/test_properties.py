"""Property-based checks of the comparison chain (item VAL-04, SPEC section 5).

Each property below is a rule that must hold for EVERY dataset, not just for the simulated ones of
the power and calibration checks: swapping A and B, ties, a single perturbation, missing values,
row order, units, metric direction, sanity ranges and groups. hypothesis generates the datasets
(score matrices of 1 to 30 perturbations x 1 to 4 metrics, scores rounded to 3 decimals so exact
ties really occur, with optional missing values, group labels and a ceiling) and shrinks any
failure to a minimal example. The documented behaviour being checked is ``docs/methods.md``,
sections 2 to 5, and the docstrings in ``src/perturbstats/stats/``.

Every property runs on at least 200 generated datasets (``max_examples=200``; the meta-test at the
end of the module enforces it) with ``derandomize=True`` so CI runs are reproducible. Resample
counts are small (300) to keep the module fast; the properties do not depend on them.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from hypothesis import event, given, is_hypothesis_test, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from numpy.testing import assert_allclose, assert_array_equal

from perturbstats import read_pair, resolve_directions
from perturbstats.metrics import direction_sign
from perturbstats.stats import (
    A_BETTER,
    B_BETTER,
    BEYOND_NOISE,
    FULL_DEPTH,
    HALF_DEPTH,
    NO_CLEAR_DIFFERENCE,
    NOISE_LABELS,
    NOISE_NOT_AVAILABLE,
    VERDICTS,
    WITHIN_NOISE,
    NoiseResult,
    Verdict,
    adjust_pvalues,
    bootstrap_mean,
    noise_comparison,
    sign_flip_test,
    signed_gap,
    verdicts,
)
from perturbstats.stats.multitest import Method

FloatArray = npt.NDArray[np.float64]

MIN_EXAMPLES = 200
N_BOOT = 300
N_PERM = 300

MIRROR: dict[Verdict, Verdict] = {
    A_BETTER: B_BETTER,
    B_BETTER: A_BETTER,
    NO_CLEAR_DIFFERENCE: NO_CLEAR_DIFFERENCE,
}

# "Not available" reasons, as stated in docs/methods.md section 5 step 6 (NoiseResult.reason).
FEW_CEILING_ROWS = "fewer than 2 perturbations with a ceiling value"
FEW_CEILING_GROUPS = "fewer than 2 groups with a ceiling value"
FEW_GAP_ROWS = "fewer than 2 perturbations with a gap"


# --------------------------------------------------------------------------------------------
# The chain
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ChainResult:
    """Everything the comparison chain reports for one dataset, one entry per metric."""

    gap: FloatArray
    low: FloatArray
    high: FloatArray
    n: npt.NDArray[np.int64]
    statistic: FloatArray
    p: FloatArray
    p_adjusted: FloatArray
    exact: bool
    verdicts: list[Verdict]
    noise: NoiseResult | None


def run_chain(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    signs: npt.ArrayLike,
    *,
    ceiling: npt.ArrayLike | None = None,
    best: npt.ArrayLike | None = None,
    spearman_brown: npt.ArrayLike | None = None,
    groups: tuple[str, ...] | None = None,
    seed: int = 0,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    exact: bool | None = None,
    method: Method = "bh",
    alpha: float = 0.05,
) -> ChainResult:
    """Compose the public functions on raw arrays, as a user's comparison runs them.

    ``signed_gap`` -> ``bootstrap_mean`` and ``sign_flip_test`` (same seed) -> ``adjust_pvalues``
    -> ``verdicts`` of the gap estimate, and ``noise_comparison`` (same seed) when a ceiling is
    given (``best`` defaults to 1 and ``spearman_brown`` to False for every metric).
    """
    gaps = signed_gap(a, b, signs)
    boot = bootstrap_mean(gaps, n_boot=n_boot, seed=seed, groups=groups)
    test = sign_flip_test(gaps, n_perm=n_perm, seed=seed, groups=groups, exact=exact)
    p_adjusted = adjust_pvalues(test.p_value, method=method)
    labels = verdicts(boot.estimate, p_adjusted, alpha=alpha)
    noise = None
    if ceiling is not None:
        n_cols = gaps.shape[1]
        noise = noise_comparison(
            gaps,
            ceiling,
            np.ones(n_cols) if best is None else best,
            np.zeros(n_cols, dtype=bool) if spearman_brown is None else spearman_brown,
            n_boot=n_boot,
            seed=seed,
            groups=groups,
        )
    return ChainResult(
        gap=boot.estimate,
        low=boot.low,
        high=boot.high,
        n=boot.n,
        statistic=test.statistic,
        p=test.p_value,
        p_adjusted=p_adjusted,
        exact=test.exact,
        verdicts=labels,
        noise=noise,
    )


@dataclass(frozen=True, eq=False)
class Dataset:
    """One generated comparison: scores, metric directions and the optional extras."""

    a: FloatArray
    b: FloatArray
    signs: FloatArray
    ceiling: FloatArray | None = None
    best: FloatArray | None = None
    spearman_brown: npt.NDArray[np.bool_] | None = None
    groups: tuple[str, ...] | None = None

    @property
    def n(self) -> int:
        return int(self.a.shape[0])

    @property
    def m(self) -> int:
        return int(self.a.shape[1])

    def swapped(self) -> Dataset:
        return replace(self, a=self.b, b=self.a)

    def rows(self, index: npt.ArrayLike) -> Dataset:
        """The dataset restricted to (or reordered by) ``index``, extras moved with the rows."""
        idx = np.asarray(index)
        return replace(
            self,
            a=self.a[idx],
            b=self.b[idx],
            ceiling=None if self.ceiling is None else self.ceiling[idx],
            groups=None if self.groups is None else tuple(self.groups[i] for i in idx.tolist()),
        )

    def run(self, **kwargs: Any) -> ChainResult:
        return run_chain(
            self.a,
            self.b,
            self.signs,
            ceiling=self.ceiling,
            best=self.best,
            spearman_brown=self.spearman_brown,
            groups=self.groups,
            **kwargs,
        )


# --------------------------------------------------------------------------------------------
# Data strategy
# --------------------------------------------------------------------------------------------

SCORES = st.floats(-5, 5, allow_nan=False, width=32).map(lambda x: round(x, 3))
JITTER = st.floats(-1, 1, allow_nan=False).map(lambda x: round(x, 3))
OFFSETS = st.floats(-6, 6, allow_nan=False).map(lambda x: round(x, 3))
CEILINGS = st.floats(0.05, 1.0, allow_nan=False).map(lambda x: round(x, 3))
# (best value, Spearman-Brown flag): the three kinds of compared metric in the registry.
KINDS = st.sampled_from([(1.0, True), (1.0, False), (0.0, False)])


def _maybe(draw: st.DrawFn, flag: bool | None) -> bool:
    """``flag`` if given, else let hypothesis choose."""
    return draw(st.booleans()) if flag is None else flag


@st.composite
def datasets(
    draw: st.DrawFn,
    *,
    min_n: int = 1,
    max_n: int = 30,
    min_m: int = 1,
    max_m: int = 4,
    missing: bool | None = None,
    groups: bool | None = None,
    ceiling: bool | None = None,
) -> Dataset:
    """Scores of A and B (n x m), with some cells tied on purpose.

    B is drawn independently of A, or as A plus a jitter of at most 1 (paired data). A may get
    a constant offset per metric (up to 6 either way) so that clear wins occur.

    ``missing``, ``groups`` and ``ceiling``: True always adds them, False never, None lets
    hypothesis choose. Missing values are NaN in A or in B; groups are 1 to 6 labels; the
    ceiling is in [0.05, 1] with a best value and Spearman-Brown flag per metric.
    """
    n = draw(st.integers(min_n, max_n))
    m = draw(st.integers(min_m, max_m))
    shape = (n, m)
    a = draw(hnp.arrays(np.float64, shape, elements=SCORES))
    if draw(st.booleans()):
        b = draw(hnp.arrays(np.float64, shape, elements=SCORES))
    else:
        # B close to A (both models find the same perturbations hard), as in real paired data.
        b = np.round(a + draw(hnp.arrays(np.float64, shape, elements=JITTER)), 3)
    if draw(st.booleans()):
        # A real difference in the metrics, so that wins occur.
        a = np.round(a + np.array(draw(st.lists(OFFSETS, min_size=m, max_size=m))), 3)
    tied = draw(hnp.arrays(np.bool_, shape))
    b = np.where(tied, a, b)
    signs = np.array(draw(st.lists(st.sampled_from([1.0, -1.0]), min_size=m, max_size=m)))
    if _maybe(draw, missing):
        holes = draw(hnp.arrays(np.bool_, shape))
        in_a = draw(hnp.arrays(np.bool_, shape))
        a = np.where(holes & in_a, np.nan, a)
        b = np.where(holes & ~in_a, np.nan, b)
    labels = None
    if _maybe(draw, groups):
        n_groups = draw(st.integers(1, 6))
        drawn = draw(st.lists(st.integers(1, n_groups), min_size=n, max_size=n))
        labels = tuple(f"g{k}" for k in drawn)
    c = best = sb = None
    if _maybe(draw, ceiling):
        c = draw(hnp.arrays(np.float64, shape, elements=CEILINGS))
        kinds = draw(st.lists(KINDS, min_size=m, max_size=m))
        best = np.array([kind[0] for kind in kinds])
        sb = np.array([kind[1] for kind in kinds], dtype=bool)
    return Dataset(a=a, b=b, signs=signs, ceiling=c, best=best, spearman_brown=sb, groups=labels)


def _ranged(ds: Dataset, j: int) -> bool:
    """Whether metric ``j`` should get a range: 2+ rows with a gap (and 2+ such groups)."""
    present = ~np.isnan(ds.a[:, j] - ds.b[:, j])
    if present.sum() < 2:
        return False
    if ds.groups is None:
        return True
    return len({g for g, p in zip(ds.groups, present.tolist(), strict=True) if p}) >= 2


def _assert_same_noise(x: NoiseResult | None, y: NoiseResult | None) -> None:
    assert (x is None) == (y is None)
    if x is None or y is None:
        return
    for field in ("gap", "noise", "excess", "excess_low", "n_gap", "n_ceiling"):
        assert_array_equal(getattr(x, field), getattr(y, field), err_msg=field)
    assert x.label == y.label
    assert x.basis == y.basis
    assert x.reason == y.reason


def _assert_same_result(x: ChainResult, y: ChainResult) -> None:
    for field in ("gap", "low", "high", "n", "statistic", "p", "p_adjusted"):
        assert_array_equal(getattr(x, field), getattr(y, field), err_msg=field)
    assert x.verdicts == y.verdicts
    _assert_same_noise(x.noise, y.noise)


# --------------------------------------------------------------------------------------------
# 1-3. Swapping A and B
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(datasets())
def test_swap_negates_gap_and_mirrors_range(ds: Dataset) -> None:
    """Swapping A and B negates the gap exactly and mirrors the range; n is unchanged."""
    r = ds.run()
    s = ds.swapped().run()
    assert_array_equal(s.gap, -r.gap)
    assert_allclose(s.low, -r.high, rtol=0, atol=1e-9, equal_nan=True)
    assert_allclose(s.high, -r.low, rtol=0, atol=1e-9, equal_nan=True)
    assert_array_equal(s.n, r.n)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(datasets(), st.sampled_from([0.05, 0.25]))
def test_swap_keeps_p_value_and_mirrors_verdict(ds: Dataset, alpha: float) -> None:
    """Swapping A and B negates the test statistic, keeps every p-value, mirrors the verdict."""
    r = ds.run(alpha=alpha)
    s = ds.swapped().run(alpha=alpha)
    assert_array_equal(s.statistic, -r.statistic)
    assert_allclose(s.p, r.p, rtol=0, atol=1e-12, equal_nan=True)
    assert_allclose(s.p_adjusted, r.p_adjusted, rtol=0, atol=1e-12, equal_nan=True)
    assert s.verdicts == [MIRROR[v] for v in r.verdicts]
    event("has a win" if set(r.verdicts) - {NO_CLEAR_DIFFERENCE} else "no win")


@settings(max_examples=200, deadline=None, derandomize=True)
@given(datasets(ceiling=True))
def test_swap_leaves_noise_comparison_unchanged(ds: Dataset) -> None:
    """Swapping A and B keeps noise, excess, its lower end and the label; the gap is negated."""
    r = ds.run().noise
    s = ds.swapped().run().noise
    assert r is not None and s is not None
    assert_array_equal(s.gap, -r.gap)
    for field in ("noise", "excess", "excess_low"):
        assert_allclose(getattr(s, field), getattr(r, field), rtol=0, atol=1e-12, err_msg=field)
    assert s.label == r.label
    assert s.basis == r.basis
    assert s.reason == r.reason


# --------------------------------------------------------------------------------------------
# 4-5. Ties
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_metric_with_all_ties_has_zero_gap_and_no_difference(data: st.DataObject) -> None:
    """A = B on every perturbation of a metric: gap 0, range [0, 0], p = 1, no difference."""
    ds = data.draw(datasets())
    j = data.draw(st.integers(0, ds.m - 1), label="tied metric")
    column = data.draw(hnp.arrays(np.float64, ds.n, elements=SCORES), label="tied scores")
    a, b = ds.a.copy(), ds.b.copy()
    a[:, j] = column
    b[:, j] = column
    ds = replace(ds, a=a, b=b)
    r = ds.run()
    assert r.gap[j] == 0.0
    if _ranged(ds, j):
        assert r.low[j] == 0.0
        assert r.high[j] == 0.0
    else:
        assert np.isnan(r.low[j]) and np.isnan(r.high[j])
    assert r.p[j] == 1.0
    assert r.verdicts[j] == NO_CLEAR_DIFFERENCE
    if r.noise is not None:
        assert r.noise.label[j] in (WITHIN_NOISE, NOISE_NOT_AVAILABLE)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_partial_ties_never_give_nan_or_errors(data: st.DataObject) -> None:
    """Rows with A = B (a gap of exactly 0) mixed with others: finite results, no warnings."""
    ds = data.draw(datasets(missing=False))
    tied_rows = data.draw(hnp.arrays(np.bool_, ds.n), label="tied rows")
    b = ds.b.copy()
    b[tied_rows] = ds.a[tied_rows]
    ds = replace(ds, b=b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ds.run()
    assert np.isfinite(r.gap).all()
    assert np.isfinite(r.p).all()
    assert ((r.p > 0) & (r.p <= 1)).all()
    for j in range(ds.m):
        assert np.isfinite(r.low[j]) == _ranged(ds, j)
        assert np.isfinite(r.high[j]) == _ranged(ds, j)
    if r.noise is not None:
        available = np.array([label != NOISE_NOT_AVAILABLE for label in r.noise.label])
        assert np.isfinite(r.noise.excess[available]).all()


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_extra_tied_rows_keep_exact_p_and_shrink_gap(data: st.DataObject) -> None:
    """k extra rows with A = B: exact p unchanged ("zeros are kept"), gap times n / (n + k)."""
    ds = data.draw(datasets(max_n=10, missing=False, groups=False, ceiling=False))
    k = data.draw(st.integers(1, 4), label="k")
    tied = data.draw(hnp.arrays(np.float64, (k, ds.m), elements=SCORES), label="tied scores")
    where = data.draw(st.lists(st.integers(0, ds.n), min_size=k, max_size=k), label="positions")
    bigger = replace(
        ds,
        a=np.insert(ds.a, where, tied, axis=0),
        b=np.insert(ds.b, where, tied, axis=0),
    )
    r = ds.run(exact=True)
    s = bigger.run(exact=True)
    assert r.exact and s.exact
    assert_array_equal(s.n, r.n + k)
    assert_allclose(s.p, r.p, rtol=0, atol=1e-12)
    assert_allclose(s.gap, r.gap * ds.n / (ds.n + k), rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------------------------
# 6. One perturbation
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_one_perturbation_gives_its_gap_and_no_verdict(data: st.DataObject) -> None:
    """n = 1, or one non-missing row in a metric: gap = that row's gap, no range, p = 1."""
    if data.draw(st.booleans(), label="n = 1"):
        ds = data.draw(datasets(min_n=1, max_n=1, missing=False, groups=False))
        cols = list(range(ds.m))
        row_of = dict.fromkeys(cols, 0)
        reason = FEW_CEILING_ROWS
    else:
        ds = data.draw(datasets(min_n=2, missing=False, groups=False))
        j = data.draw(st.integers(0, ds.m - 1), label="metric")
        row = data.draw(st.integers(0, ds.n - 1), label="row kept")
        missing_in_a = data.draw(st.booleans(), label="missing in A")
        hole = np.arange(ds.n) != row
        a, b = ds.a.copy(), ds.b.copy()
        (a if missing_in_a else b)[hole, j] = np.nan
        ds = replace(ds, a=a, b=b)
        cols = [j]
        row_of = {j: row}
        reason = FEW_GAP_ROWS
    r = ds.run()
    for j in cols:
        i = row_of[j]
        assert r.gap[j] == ds.signs[j] * (ds.a[i, j] - ds.b[i, j])
        assert r.n[j] == 1
        assert np.isnan(r.low[j]) and np.isnan(r.high[j])
        assert r.p[j] == 1.0
        assert r.verdicts[j] == NO_CLEAR_DIFFERENCE
        if r.noise is not None:
            assert r.noise.label[j] == NOISE_NOT_AVAILABLE
            assert r.noise.reason[j] == reason


# --------------------------------------------------------------------------------------------
# 7-8. Missing values
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_missing_values_in_one_metric_do_not_touch_the_others(data: st.DataObject) -> None:
    """NaN in some cells of metric j: the other metrics' gap, range, n and raw p are identical."""
    ds = data.draw(datasets(min_m=2))
    j = data.draw(st.integers(0, ds.m - 1), label="metric")
    holes = data.draw(hnp.arrays(np.bool_, ds.n), label="holes")
    holes[data.draw(st.integers(0, ds.n - 1), label="one hole")] = True
    a = ds.a.copy()
    a[holes, j] = np.nan
    r = ds.run()
    s = replace(ds, a=a).run()
    others = [col for col in range(ds.m) if col != j]
    for field in ("gap", "low", "high", "n", "statistic", "p"):
        assert_array_equal(getattr(s, field)[others], getattr(r, field)[others], err_msg=field)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_missing_rows_equal_deleted_rows(data: st.DataObject) -> None:
    """One metric: NaN rows give the same gap, n and exact p as deleting those rows."""
    ds = data.draw(datasets(max_n=14, max_m=1, missing=False, groups=False, ceiling=False))
    holes = data.draw(hnp.arrays(np.bool_, ds.n), label="holes")
    holes[data.draw(st.integers(0, ds.n - 1), label="row kept")] = False
    in_a = data.draw(hnp.arrays(np.bool_, ds.n), label="missing in A")
    a, b = ds.a.copy(), ds.b.copy()
    a[holes & in_a] = np.nan
    b[holes & ~in_a] = np.nan
    with_holes = replace(ds, a=a, b=b)
    deleted = ds.rows(np.flatnonzero(~holes))
    r = with_holes.run(exact=True)
    s = deleted.run(exact=True)
    assert_array_equal(r.n, s.n)
    assert_allclose(r.gap, s.gap, rtol=0, atol=1e-12)
    assert_allclose(r.p, s.p, rtol=0, atol=1e-12)
    assert r.verdicts == s.verdicts


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_metric_without_data_is_left_out_of_the_family(data: st.DataObject) -> None:
    """An all-NaN metric: gap, range and p NaN, no difference, and not counted in the family."""
    ds = data.draw(datasets(min_m=2))
    j = data.draw(st.integers(0, ds.m - 1), label="empty metric")
    method = data.draw(st.sampled_from(["bh", "holm"]), label="method")
    a = ds.a.copy()
    a[:, j] = np.nan
    empty = replace(ds, a=a)
    r = empty.run(method=method)
    assert np.isnan(r.gap[j]) and np.isnan(r.low[j]) and np.isnan(r.high[j])
    assert r.n[j] == 0
    assert np.isnan(r.p[j]) and np.isnan(r.p_adjusted[j])
    assert r.verdicts[j] == NO_CLEAR_DIFFERENCE
    if r.noise is not None:
        assert r.noise.label[j] == NOISE_NOT_AVAILABLE
    others = [col for col in range(ds.m) if col != j]
    without = replace(
        ds,
        a=ds.a[:, others],
        b=ds.b[:, others],
        signs=ds.signs[others],
        ceiling=None if ds.ceiling is None else ds.ceiling[:, others],
        best=None if ds.best is None else ds.best[others],
        spearman_brown=None if ds.spearman_brown is None else ds.spearman_brown[others],
    ).run(method=method)
    assert_array_equal(r.p_adjusted[others], adjust_pvalues(r.p[others], method=method))
    assert_allclose(r.p_adjusted[others], without.p_adjusted, rtol=0, atol=1e-12)
    assert [r.verdicts[col] for col in others] == without.verdicts


# --------------------------------------------------------------------------------------------
# 9. Row order
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_row_order_does_not_change_gap_exact_p_or_verdict(data: st.DataObject) -> None:
    """Permuting perturbations (with their ceiling and group): same gap, exact p and verdict."""
    ds = data.draw(datasets(max_n=10))
    order = data.draw(st.permutations(range(ds.n)), label="order")
    r = ds.run(exact=True)
    s = ds.rows(order).run(exact=True)
    assert_array_equal(s.n, r.n)
    assert_allclose(s.gap, r.gap, rtol=0, atol=1e-12)
    assert_allclose(s.p, r.p, rtol=0, atol=1e-12)
    assert s.verdicts == r.verdicts
    if r.noise is not None:
        assert s.noise is not None
        # Point quantities only: the resamples, hence excess_low and the label, follow rows.
        for field in ("gap", "noise", "excess"):
            assert_allclose(getattr(s.noise, field), getattr(r.noise, field), rtol=0, atol=1e-12)
        assert s.noise.reason == r.noise.reason


def test_reader_ignores_row_order_of_the_input_tables() -> None:
    """read_pair pairs by id and sorts, so shuffled input tables give identical results."""
    rng = np.random.default_rng(2026)
    n = 25
    ids = [f"p{i:02d}" for i in range(n)]
    metrics = ["pearson_delta", "mae", "pr_auc"]

    def table(shift: float) -> pd.DataFrame:
        scores = np.round(rng.normal(0.5 + shift, 0.1, size=(n, len(metrics))), 3)
        scores[rng.random(scores.shape) < 0.1] = np.nan
        frame = pd.DataFrame(scores, columns=metrics)
        frame.insert(0, "perturbation", ids)
        frame["donor"] = [f"d{i % 5}" for i in range(n)]
        return frame

    a, b = table(0.02), table(0.0)
    shuffled_a = a.sample(frac=1.0, random_state=1).reset_index(drop=True)
    shuffled_b = b.sample(frac=1.0, random_state=2).reset_index(drop=True)
    assert list(shuffled_a["perturbation"]) != ids

    pair = read_pair(a, b, group_col="donor")
    shuffled = read_pair(shuffled_a, shuffled_b, group_col="donor")
    assert shuffled.perturbations == pair.perturbations
    assert shuffled.groups == pair.groups
    assert_array_equal(shuffled.a, pair.a)
    assert_array_equal(shuffled.b, pair.b)

    directions = resolve_directions(pair.metrics)
    signs = np.array([direction_sign(directions[m]) for m in pair.metrics], dtype=np.float64)
    for grouped in (False, True):
        r = run_chain(pair.a, pair.b, signs, groups=pair.groups if grouped else None, seed=7)
        s = run_chain(
            shuffled.a, shuffled.b, signs, groups=shuffled.groups if grouped else None, seed=7
        )
        _assert_same_result(r, s)


# --------------------------------------------------------------------------------------------
# 10. Scale and shift
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_scaling_a_metric_scales_gap_and_range_and_keeps_p(data: st.DataObject) -> None:
    """All scores of a metric times k > 0: gap, low, high times k; p and verdict unchanged."""
    ds = data.draw(datasets(ceiling=False))
    j = data.draw(st.integers(0, ds.m - 1), label="metric")
    k = data.draw(st.floats(0.01, 100.0, allow_nan=False), label="k")
    a, b = ds.a.copy(), ds.b.copy()
    a[:, j] *= k
    b[:, j] *= k
    r = ds.run()
    s = replace(ds, a=a, b=b).run()
    # Relative tolerance 1e-9, plus an absolute floor at the rounding level of the scaled
    # scores (k * a - k * b is not bit-identical to k * (a - b); a gap that cancels to 0 in one
    # can be 1e-16 in the other).
    magnitude = float(np.nanmax(np.abs(np.r_[ds.a[:, j], ds.b[:, j], 1.0])))
    floor = 1e-12 * k * magnitude
    for field in ("gap", "low", "high"):
        assert_allclose(
            getattr(s, field)[j], k * getattr(r, field)[j], rtol=1e-9, atol=floor, err_msg=field
        )
    assert_allclose(s.p, r.p, rtol=0, atol=1e-12, equal_nan=True)
    assert s.verdicts == r.verdicts


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_shifting_a_metric_changes_nothing(data: st.DataObject) -> None:
    """The same constant added to A and B of a metric: gap, range, p and verdict unchanged."""
    ds = data.draw(datasets(ceiling=False))
    j = data.draw(st.integers(0, ds.m - 1), label="metric")
    c = data.draw(st.floats(-10.0, 10.0, allow_nan=False).map(lambda x: round(x, 3)), label="c")
    a, b = ds.a.copy(), ds.b.copy()
    a[:, j] += c
    b[:, j] += c
    r = ds.run()
    s = replace(ds, a=a, b=b).run()
    for field in ("gap", "low", "high", "p"):
        assert_allclose(getattr(s, field), getattr(r, field), rtol=0, atol=1e-9, err_msg=field)
    assert s.verdicts == r.verdicts


# --------------------------------------------------------------------------------------------
# 11. Direction
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_flipping_direction_is_swapping_a_and_b_for_that_metric(data: st.DataObject) -> None:
    """Higher-is-better <-> lower-is-better: gap negated, verdict mirrored, p unchanged."""
    ds = data.draw(datasets())
    j = data.draw(st.integers(0, ds.m - 1), label="metric")
    signs = ds.signs.copy()
    signs[j] = -signs[j]
    a, b = ds.a.copy(), ds.b.copy()
    a[:, j], b[:, j] = ds.b[:, j], ds.a[:, j]
    r = ds.run()
    flipped = replace(ds, signs=signs).run()
    swapped = replace(ds, a=a, b=b).run()
    _assert_same_result(flipped, swapped)
    assert flipped.gap[j] == -r.gap[j] or (np.isnan(flipped.gap[j]) and np.isnan(r.gap[j]))
    assert_allclose(flipped.p, r.p, rtol=0, atol=1e-12, equal_nan=True)
    assert flipped.verdicts[j] == MIRROR[r.verdicts[j]]


# --------------------------------------------------------------------------------------------
# 12. Sanity ranges
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.data())
def test_outputs_stay_in_their_ranges(data: st.DataObject) -> None:
    """low <= gap <= high, 0 < p <= 1, adjusted >= raw, wins need adjusted p <= alpha."""
    ds = data.draw(datasets())
    units = ds.n if ds.groups is None else len(set(ds.groups))
    exact = data.draw(st.booleans(), label="exact") if units <= 12 else False
    method = data.draw(st.sampled_from(["bh", "holm"]), label="method")
    alpha = data.draw(st.sampled_from([0.05, 0.1, 0.25]), label="alpha")
    r = ds.run(exact=exact, method=method, alpha=alpha)
    assert r.exact == exact
    event("has a win" if set(r.verdicts) - {NO_CLEAR_DIFFERENCE} else "no win")
    if r.noise is not None:
        event("noise: " + ", ".join(sorted(set(r.noise.label))))

    ranged = np.isfinite(r.low) & np.isfinite(r.high)
    assert (r.low[ranged] <= r.gap[ranged]).all()
    assert (r.gap[ranged] <= r.high[ranged]).all()

    tested = r.n > 0
    assert np.isnan(r.p[~tested]).all() and np.isnan(r.p_adjusted[~tested]).all()
    assert ((r.p[tested] > 0) & (r.p[tested] <= 1)).all()
    if exact:
        assert (r.p[tested] >= 2.0 / 2**units).all()
    else:
        assert (r.p[tested] >= 1.0 / (N_PERM + 1)).all()
    assert (r.p_adjusted[tested] >= r.p[tested]).all()
    assert (r.p_adjusted[tested] <= 1).all()

    for gap, p_adj, verdict in zip(r.gap, r.p_adjusted, r.verdicts, strict=True):
        assert verdict in VERDICTS
        if verdict == A_BETTER:
            assert p_adj <= alpha and gap > 0
        elif verdict == B_BETTER:
            assert p_adj <= alpha and gap < 0
        else:
            assert not (p_adj <= alpha and gap != 0)

    if r.noise is not None:
        noise = r.noise
        for j, (label, basis, reason) in enumerate(
            zip(noise.label, noise.basis, noise.reason, strict=True)
        ):
            assert label in NOISE_LABELS
            if label == NOISE_NOT_AVAILABLE:
                assert reason != "" and basis == ""
                assert np.isnan(noise.noise[j]) and np.isnan(noise.excess_low[j])
            else:
                assert reason == "" and basis in (FULL_DEPTH, HALF_DEPTH)
                assert (label == BEYOND_NOISE) == (noise.excess_low[j] > 0)
                assert noise.noise[j] >= 0
                assert noise.excess_low[j] <= noise.excess[j] + 1e-12 or not np.isfinite(
                    noise.excess_low[j]
                )


# --------------------------------------------------------------------------------------------
# 13. Groups
# --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None, derandomize=True)
@given(datasets(groups=False))
def test_every_row_its_own_group_equals_ungrouped(ds: Dataset) -> None:
    """One group per row (labels sorting in row order): identical to the ungrouped results."""
    labels = tuple(f"g{i:02d}" for i in range(ds.n))
    _assert_same_result(replace(ds, groups=labels).run(), ds.run())


@settings(max_examples=200, deadline=None, derandomize=True)
@given(datasets(groups=False))
def test_all_rows_in_one_group_give_no_range_and_no_verdict(ds: Dataset) -> None:
    """A single group: no range, p = 1, no clear difference, noise not available."""
    r = replace(ds, groups=("donor",) * ds.n).run()
    assert np.isnan(r.low).all() and np.isnan(r.high).all()
    tested = r.n > 0
    assert (r.p[tested] == 1.0).all()
    assert np.isnan(r.p[~tested]).all()
    assert all(v == NO_CLEAR_DIFFERENCE for v in r.verdicts)
    if r.noise is not None:
        assert set(r.noise.label) == {NOISE_NOT_AVAILABLE}
        expected = FEW_CEILING_ROWS if ds.n == 1 else FEW_CEILING_GROUPS
        assert set(r.noise.reason) == {expected}


# --------------------------------------------------------------------------------------------
# Meta-test: the verify step ("at least 200 hypothesis examples each") cannot silently regress.
# --------------------------------------------------------------------------------------------


def test_every_property_runs_at_least_200_examples() -> None:
    module = sys.modules[__name__]
    properties = {
        name: obj
        for name, obj in vars(module).items()
        if name.startswith("test_") and callable(obj) and is_hypothesis_test(obj)
    }
    assert len(properties) >= 13
    for name, prop in properties.items():
        used = prop._hypothesis_internal_use_settings
        assert used.max_examples >= MIN_EXAMPLES, name
        assert used.derandomize, name
        assert used.deadline is None, name
