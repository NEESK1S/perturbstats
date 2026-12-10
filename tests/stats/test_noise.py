"""Tests for the noise comparison (checklist item STAT-06; definition in docs/methods.md, sec. 5).

The noise comparison asks whether the gap between two models is larger than the disagreement
between two halves of the same real data (cell-eval's ceiling run). The worked examples of
docs/methods.md are the specification; they are rebuilt here from the document's own numbers.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from perturbstats import METRICS, read_ceiling, read_pair
from perturbstats.metrics import direction_sign
from perturbstats.stats import (
    BEYOND_NOISE,
    FULL_DEPTH,
    HALF_DEPTH,
    NOISE_LABELS,
    NOISE_NOT_AVAILABLE,
    WITHIN_NOISE,
    NoiseResult,
    bootstrap_mean,
    noise_comparison,
    signed_gap,
)
from perturbstats.stats.noise import _lower_quantile

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "methods.md"
FIXTURES = ROOT / "tests" / "fixtures" / "cell_eval"

FloatArray = npt.NDArray[np.float64]

# Worked example 1 (pearson_delta: higher is better, best 1, Spearman-Brown).
EX1_A = [0.80, 0.70, 0.90, 0.60]
EX1_B = [0.45, 0.38, 0.52, 0.25]
EX1_C = [0.80, 0.90, 0.70, 0.80]
# Worked example 2 (mae: lower is better, best 0, no Spearman-Brown).
EX2_A = [0.10, 0.12, 0.09, 0.11]
EX2_B = [0.12, 0.13, 0.11, 0.12]
EX2_C = [0.05, 0.04, 0.06, 0.05]


def _col(values: list[float]) -> FloatArray:
    return np.asarray(values, dtype=np.float64)[:, None]


def _example1() -> tuple[FloatArray, FloatArray]:
    return signed_gap(_col(EX1_A), _col(EX1_B), [1]), _col(EX1_C)


def _example2() -> tuple[FloatArray, FloatArray]:
    return signed_gap(_col(EX2_A), _col(EX2_B), [-1]), _col(EX2_C)


def _run1(seed: int = 0, **kwargs: object) -> NoiseResult:
    gap, ceiling = _example1()
    return noise_comparison(gap, ceiling, [1.0], [True], seed=seed, **kwargs)  # type: ignore[arg-type]


def _run2(seed: int = 0, **kwargs: object) -> NoiseResult:
    gap, ceiling = _example2()
    return noise_comparison(gap, ceiling, [0.0], [False], seed=seed, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# VERIFY 1: the worked examples of docs/methods.md
# --------------------------------------------------------------------------------------------


def test_constants() -> None:
    assert BEYOND_NOISE == "beyond data noise"
    assert WITHIN_NOISE == "within data noise"
    assert NOISE_NOT_AVAILABLE == "not available"
    assert NOISE_LABELS == (BEYOND_NOISE, WITHIN_NOISE, NOISE_NOT_AVAILABLE)
    assert FULL_DEPTH == "full depth (Spearman-Brown)"
    assert HALF_DEPTH == "half depth (uncorrected)"


def test_worked_example_1_point_values() -> None:
    res = _run1()
    assert res.gap[0] == pytest.approx(0.35, abs=1e-12)
    assert res.noise[0] == pytest.approx(0.2 / 1.8, abs=1e-12)
    assert res.excess[0] == pytest.approx(0.35 - 0.2 / 1.8, abs=1e-12)
    assert res.basis == (FULL_DEPTH,)
    assert res.reason == ("",)
    assert res.n_gap.tolist() == [4]
    assert res.n_ceiling.tolist() == [4]
    assert res.n_gap.dtype == np.int64
    assert res.n_ceiling.dtype == np.int64
    assert res.level == 0.95
    assert res.n_boot == 10_000
    assert res.samples is None


def test_worked_example_2_point_values() -> None:
    res = _run2()
    assert res.gap[0] == pytest.approx(0.015, abs=1e-12)
    assert res.noise[0] == pytest.approx(0.05, abs=1e-12)
    assert res.excess[0] == pytest.approx(-0.035, abs=1e-12)
    assert res.basis == (HALF_DEPTH,)
    assert res.reason == ("",)
    assert res.n_gap.tolist() == [4]
    assert res.n_ceiling.tolist() == [4]


@pytest.mark.parametrize("seed", range(20))
def test_worked_example_labels_for_any_seed(seed: int) -> None:
    res1 = _run1(seed=seed, n_boot=2_000)
    res2 = _run2(seed=seed, n_boot=2_000)
    assert res1.label == (BEYOND_NOISE,)
    assert res2.label == (WITHIN_NOISE,)
    assert res1.excess_low[0] > 0
    assert res2.excess_low[0] < 0


def test_worked_example_1_resamples() -> None:
    res = _run1(seed=3, n_boot=20_000, keep_samples=True)
    assert res.samples is not None
    assert res.samples.shape == (20_000, 1)
    e_r = res.samples[:, 0]
    assert np.all(np.isfinite(e_r))
    # The document's bound: every E_r >= 0.32 - 0.3 / 1.7 = 0.1435.
    assert e_r.min() >= 0.32 - 0.3 / 1.7
    assert e_r.min() >= 0.1435
    # The document's exact minimum over all 256 resamples is 0.2035 (only P3 drawn:
    # 0.38 - 0.3 / 1.7); that resample has chance 1/256, so 20,000 resamples reach it.
    assert e_r.min() >= 0.2035 - 1e-9
    assert e_r.min() == pytest.approx(0.38 - 0.3 / 1.7, abs=1e-12)
    assert res.excess_low[0] >= 0.2035 - 1e-9


def test_worked_example_2_resamples() -> None:
    res = _run2(seed=3, n_boot=20_000, keep_samples=True)
    assert res.samples is not None
    e_r = res.samples[:, 0]
    # d_i - c_i is -0.03 or -0.04 in every row, and E_r is the resampled mean of it.
    assert e_r.min() >= -0.04 - 1e-12
    assert e_r.max() <= -0.03 + 1e-12
    # The document's looser bound.
    assert e_r.max() <= -0.02
    assert res.excess_low[0] < 0


def test_worked_examples_as_two_columns_of_one_call() -> None:
    gap1, ceil1 = _example1()
    gap2, ceil2 = _example2()
    gap = np.hstack([gap1, gap2])
    ceiling = np.hstack([ceil1, ceil2])
    both = noise_comparison(gap, ceiling, [1.0, 0.0], [True, False], seed=11, n_boot=3_000)
    one = _run1(seed=11, n_boot=3_000)
    two = _run2(seed=11, n_boot=3_000)
    assert both.label == (BEYOND_NOISE, WITHIN_NOISE)
    assert both.basis == (FULL_DEPTH, HALF_DEPTH)
    for j, single in enumerate((one, two)):
        assert both.gap[j] == pytest.approx(single.gap[0], abs=1e-15)
        assert both.noise[j] == pytest.approx(single.noise[0], abs=1e-15)
        assert both.excess[j] == pytest.approx(single.excess[0], abs=1e-15)
        assert both.excess_low[j] == pytest.approx(single.excess_low[0], abs=1e-12)
        assert both.label[j] == single.label[0]


def _doc_example_values() -> list[dict[str, float]]:
    """D, N and E as written in the code blocks of the two worked examples."""
    text = DOC.read_text(encoding="utf-8")
    start = text.index("### Worked example 1")
    middle = text.index("### Worked example 2")
    end = text.index("## 6.")
    values = []
    for part in (text[start:middle], text[middle:end]):
        found: dict[str, float] = {}
        for match in re.finditer(r"^(D|N|E)   = (.+)$", part, flags=re.MULTILINE):
            rhs = re.sub(r"\s{2,}\(.*\)\s*$", "", match.group(2))
            found[match.group(1)] = float(rhs.split("=")[-1].strip())
        values.append(found)
    return values


def test_document_numbers_match_code() -> None:
    doc1, doc2 = _doc_example_values()
    assert set(doc1) == {"D", "N", "E"}
    assert set(doc2) == {"D", "N", "E"}
    for doc, res in ((doc1, _run1(n_boot=100)), (doc2, _run2(n_boot=100))):
        assert round(float(res.gap[0]), 4) == pytest.approx(doc["D"], abs=1e-12)
        assert round(float(res.noise[0]), 4) == pytest.approx(doc["N"], abs=1e-12)
        assert round(float(res.excess[0]), 4) == pytest.approx(doc["E"], abs=1e-12)


# --------------------------------------------------------------------------------------------
# Consistency with cell-eval on the fixtures
# --------------------------------------------------------------------------------------------


def test_fixture_noise_matches_cell_eval_aggregate_ceiling() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pair = read_pair(FIXTURES / "modelA" / "results.csv", FIXTURES / "modelB" / "results.csv")
        ceiling = read_ceiling(FIXTURES / "real" / "ceiling_results.csv", pair)
    agg = pd.read_csv(FIXTURES / "real" / "agg_ceiling_results.csv")
    compared = [
        j
        for j, name in enumerate(pair.metrics)
        if METRICS[name].direction != "none" and not METRICS[name].run_level
    ]
    names = [pair.metrics[j] for j in compared]
    assert len(names) == 23
    infos = [METRICS[name] for name in names]
    signs = [direction_sign(info.direction) for info in infos]
    gap = signed_gap(pair.a[:, compared], pair.b[:, compared], signs)
    best = [math.nan if info.best is None else info.best for info in infos]
    sb = [info.spearman_brown for info in infos]
    res = noise_comparison(gap, np.asarray(ceiling.values)[:, compared], best, sb, n_boot=200)
    checked = 0
    for j, info in enumerate(infos):
        assert res.label[j] in (BEYOND_NOISE, WITHIN_NOISE)
        if info.spearman_brown:
            assert res.basis[j] == FULL_DEPTH
            expected = float(agg[info.name].iloc[0])
            np.testing.assert_allclose(1.0 - res.noise[j], expected, rtol=1e-12)
            checked += 1
        else:
            assert res.basis[j] == HALF_DEPTH
    assert checked == 19


# --------------------------------------------------------------------------------------------
# VERIFY 2: simulations
# --------------------------------------------------------------------------------------------

N_SIM = 60
SB_NOISE = (1.0 - 0.8) / (1.0 + 0.8)  # planted noise of the Spearman-Brown simulation
ERR_NOISE = 0.05  # planted noise of the error-metric simulation


def _share_beyond(kind: str, true_gap: float, runs: int, seed: int) -> float:
    """Share of simulated datasets labelled 'beyond data noise'."""
    rng = np.random.default_rng(seed)
    beyond = 0
    for run in range(runs):
        if kind == "sb":
            ceiling = np.clip(0.8 + rng.normal(0.0, 0.08, N_SIM), 0.01, 1.0)
            gap = rng.normal(true_gap, 0.15, N_SIM)
            best, sb = 1.0, True
        else:
            ceiling = np.abs(rng.normal(0.05, 0.01, N_SIM))
            gap = rng.normal(true_gap, 0.03, N_SIM)
            best, sb = 0.0, False
        res = noise_comparison(gap[:, None], ceiling[:, None], [best], [sb], n_boot=1_000, seed=run)
        assert res.label[0] != NOISE_NOT_AVAILABLE
        beyond += res.label[0] == BEYOND_NOISE
    return beyond / runs


def test_simulation_spearman_brown_gap_below_noise_is_within() -> None:
    share_within = 1.0 - _share_beyond("sb", 0.9 * SB_NOISE, runs=1_000, seed=101)
    assert share_within >= 0.95


def test_simulation_error_metric_gap_below_noise_is_within() -> None:
    share_within = 1.0 - _share_beyond("err", 0.9 * ERR_NOISE, runs=1_000, seed=102)
    assert share_within >= 0.95


@pytest.mark.parametrize(
    ("kind", "noise", "seed"),
    [("sb", SB_NOISE, 103), ("err", ERR_NOISE, 104)],
    ids=["spearman_brown", "error_metric"],
)
def test_simulation_gap_equal_to_noise_is_rarely_beyond(kind: str, noise: float, seed: int) -> None:
    assert _share_beyond(kind, noise, runs=1_000, seed=seed) <= 0.06


@pytest.mark.parametrize(
    ("kind", "noise", "seed"),
    [("sb", SB_NOISE, 105), ("err", ERR_NOISE, 106)],
    ids=["spearman_brown", "error_metric"],
)
def test_simulation_power_gap_three_times_noise(kind: str, noise: float, seed: int) -> None:
    assert _share_beyond(kind, 3.0 * noise, runs=1_000, seed=seed) >= 0.90


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_negative_gap_is_symmetric(seed: int) -> None:
    rng = np.random.default_rng(200 + seed)
    gap = np.column_stack([rng.normal(0.2, 0.15, 40), rng.normal(0.04, 0.03, 40)])
    ceiling = np.column_stack(
        [np.clip(0.8 + rng.normal(0.0, 0.08, 40), 0.01, 1.0), np.abs(rng.normal(0.05, 0.01, 40))]
    )
    kwargs = {"n_boot": 1_000, "seed": seed, "keep_samples": True}
    pos = noise_comparison(gap, ceiling, [1.0, 0.0], [True, False], **kwargs)  # type: ignore[arg-type]
    neg = noise_comparison(-gap, ceiling, [1.0, 0.0], [True, False], **kwargs)  # type: ignore[arg-type]
    np.testing.assert_array_equal(neg.gap, -pos.gap)
    np.testing.assert_array_equal(neg.noise, pos.noise)
    np.testing.assert_array_equal(neg.excess, pos.excess)
    np.testing.assert_array_equal(neg.excess_low, pos.excess_low)
    assert pos.samples is not None
    assert neg.samples is not None
    np.testing.assert_array_equal(neg.samples, pos.samples)
    assert neg.label == pos.label


# --------------------------------------------------------------------------------------------
# Not available
# --------------------------------------------------------------------------------------------


def _good_columns(n: int = 6) -> tuple[FloatArray, FloatArray]:
    gap = np.linspace(0.3, 0.4, n)[:, None]
    ceiling = np.linspace(0.85, 0.95, n)[:, None]
    return gap, ceiling


def _check_not_available(res: NoiseResult, j: int, reason: str) -> None:
    assert res.label[j] == NOISE_NOT_AVAILABLE
    assert res.reason[j] == reason
    assert res.basis[j] == ""
    assert np.isnan(res.noise[j])
    assert np.isnan(res.excess[j])
    assert np.isnan(res.excess_low[j])


def _check_good_column(res: NoiseResult, j: int) -> None:
    assert res.label[j] == BEYOND_NOISE
    assert res.reason[j] == ""
    assert res.basis[j] == FULL_DEPTH
    c = float(np.linspace(0.85, 0.95, 6).mean())
    assert res.noise[j] == pytest.approx((1 - c) / (1 + c), abs=1e-12)


@pytest.mark.parametrize(
    ("bad_gap", "bad_ceiling", "best", "sb", "reason"),
    [
        (
            [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
            [math.nan] * 6,
            1.0,
            True,
            "no ceiling values for this metric",
        ),
        (
            [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
            [-0.2, 0.1, -0.1, 0.0, 0.05, 0.1],
            1.0,
            True,
            "mean ceiling score is not above 0, so cell-eval's correction is undefined",
        ),
        (
            [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
            [0.9, math.nan, math.nan, math.nan, math.nan, math.nan],
            1.0,
            True,
            "fewer than 2 perturbations with a ceiling value",
        ),
        (
            [0.1, math.nan, math.nan, math.nan, math.nan, math.nan],
            [0.05, 0.04, 0.06, 0.05, 0.04, 0.06],
            0.0,
            False,
            "fewer than 2 perturbations with a gap",
        ),
        (
            [math.nan] * 6,
            [0.05, 0.04, 0.06, 0.05, 0.04, 0.06],
            0.0,
            False,
            "fewer than 2 perturbations with a gap",
        ),
        (
            [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
            [0.05, 0.04, 0.06, 0.05, 0.04, 0.06],
            math.nan,
            False,
            "metric has no best value",
        ),
    ],
)
def test_not_available(
    bad_gap: list[float], bad_ceiling: list[float], best: float, sb: bool, reason: str
) -> None:
    good_gap, good_ceiling = _good_columns()
    gap = np.hstack([good_gap, _col(bad_gap), good_gap])
    ceiling = np.hstack([good_ceiling, _col(bad_ceiling), good_ceiling])
    res = noise_comparison(
        gap, ceiling, [1.0, best, 1.0], [True, sb, True], n_boot=500, keep_samples=True
    )
    _check_not_available(res, 1, reason)
    _check_good_column(res, 0)
    _check_good_column(res, 2)
    assert res.samples is not None
    assert np.all(np.isnan(res.samples[:, 1]))
    assert np.all(np.isfinite(res.samples[:, [0, 2]]))
    alone = noise_comparison(good_gap, good_ceiling, [1.0], [True], n_boot=500)
    assert res.excess_low[0] == alone.excess_low[0]
    assert res.excess_low[2] == alone.excess_low[0]


def test_not_available_counts_and_gap() -> None:
    gap = _col([0.1, 0.2, 0.3, 0.1])
    ceiling = _col([0.9, math.nan, math.nan, math.nan])
    res = noise_comparison(gap, ceiling, [1.0], [True], n_boot=100)
    assert res.n_gap.tolist() == [4]
    assert res.n_ceiling.tolist() == [1]
    assert res.gap[0] == pytest.approx(0.175, abs=1e-15)


def test_not_available_with_groups() -> None:
    good_gap, good_ceiling = _good_columns()
    bad_ceiling = _col([0.9, 0.8, math.nan, math.nan, math.nan, math.nan])
    bad_gap = _col([0.1, 0.2, math.nan, math.nan, math.nan, math.nan])
    gap = np.hstack([good_gap, good_gap, bad_gap])
    ceiling = np.hstack([good_ceiling, bad_ceiling, good_ceiling])
    groups = ["g1", "g1", "g2", "g2", "g3", "g3"]
    res = noise_comparison(gap, ceiling, [1.0] * 3, [True] * 3, groups=groups, n_boot=500)
    _check_not_available(res, 1, "fewer than 2 groups with a ceiling value")
    _check_not_available(res, 2, "fewer than 2 groups with a gap")
    assert res.label[0] in (BEYOND_NOISE, WITHIN_NOISE)
    assert res.n_ceiling.tolist() == [6, 2, 6]
    assert res.n_gap.tolist() == [6, 6, 2]
    # Without groups the same columns are available.
    ungrouped = noise_comparison(gap, ceiling, [1.0] * 3, [True] * 3, n_boot=500)
    assert NOISE_NOT_AVAILABLE not in ungrouped.label


# --------------------------------------------------------------------------------------------
# Partial ceiling, zero gap, minus infinity
# --------------------------------------------------------------------------------------------


def test_partial_ceiling_hand_computed() -> None:
    gap = np.array([[0.3, 0.03], [0.2, 0.02], [0.4, 0.04]])
    ceiling = np.array([[0.8, 0.05], [math.nan, math.nan], [0.6, 0.07]])
    res = noise_comparison(gap, ceiling, [1.0, 0.0], [True, False], n_boot=500)
    assert res.n_gap.tolist() == [3, 3]
    assert res.n_ceiling.tolist() == [2, 2]
    assert res.gap[0] == pytest.approx(0.3, abs=1e-15)
    assert res.noise[0] == pytest.approx(0.3 / 1.7, abs=1e-15)
    assert res.excess[0] == pytest.approx(0.3 - 0.3 / 1.7, abs=1e-15)
    assert res.gap[1] == pytest.approx(0.03, abs=1e-15)
    assert res.noise[1] == pytest.approx(0.06, abs=1e-15)
    assert res.excess[1] == pytest.approx(-0.03, abs=1e-15)


def test_spearman_brown_noise_equals_u_over_two_minus_u() -> None:
    rng = np.random.default_rng(5)
    ceiling = rng.uniform(0.2, 1.0, size=(30, 1))
    gap = rng.normal(0.1, 0.1, size=(30, 1))
    res = noise_comparison(gap, ceiling, [1.0], [True], n_boot=100)
    u = float(np.mean(1.0 - ceiling))
    assert res.noise[0] == pytest.approx(u / (2.0 - u), abs=1e-14)


def test_zero_gap_is_within_noise() -> None:
    gap = np.array([[0.1, 0.01], [-0.1, -0.01], [0.2, 0.02], [-0.2, -0.02]])
    ceiling = np.array([[0.9, 0.05], [0.95, 0.04], [0.92, 0.06], [0.97, 0.05]])
    res = noise_comparison(gap, ceiling, [1.0, 0.0], [True, False], n_boot=2_000, keep_samples=True)
    assert res.gap.tolist() == [0.0, 0.0]
    assert np.all(res.noise > 0)
    assert res.label == (WITHIN_NOISE, WITHIN_NOISE)
    assert res.samples is not None
    assert np.all(res.samples <= 0)


def test_lower_quantile_matches_numpy_on_finite_input() -> None:
    rng = np.random.default_rng(7)
    for n_rows in (1, 2, 3, 7, 40, 999, 1_000, 10_000):
        values = np.sort(rng.normal(size=(n_rows, 5)), axis=0)
        for q in (0.0, 0.005, 0.025, 0.05, 0.1, 0.5, 0.9, 0.975, 1.0):
            ours = _lower_quantile(values, q)
            np.testing.assert_array_equal(ours, np.quantile(values, q, axis=0))


def test_lower_quantile_minus_infinity_rule() -> None:
    finite = np.linspace(-1.0, 1.0, 100)
    # (100 - 1) * 0.025 = 2.475: interpolates between order statistics 2 and 3 (0-based).
    two_inf = np.sort(np.concatenate([[-np.inf, -np.inf], finite[2:]]))[:, None]
    three_inf = np.sort(np.concatenate([[-np.inf] * 3, finite[3:]]))[:, None]
    four_inf = np.sort(np.concatenate([[-np.inf] * 4, finite[4:]]))[:, None]
    assert np.isfinite(_lower_quantile(two_inf, 0.025)[0])
    assert _lower_quantile(two_inf, 0.025)[0] == pytest.approx(
        finite[2] + 0.475 * (finite[3] - finite[2]), abs=1e-15
    )
    assert _lower_quantile(three_inf, 0.025)[0] == -np.inf
    assert _lower_quantile(four_inf, 0.025)[0] == -np.inf
    # np.quantile gives NaN where the rule gives minus infinity.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(np.quantile(three_inf, 0.025, axis=0)[0])


def test_minus_infinity_when_resampled_ceiling_not_positive() -> None:
    # Observed c = (3 * 0.9 - 0.95) / 4 = 0.4375 > 0, but a resample drawing P2 twice or more
    # has c_r <= 0 (chance about 26%, far above 2.5%): L must be minus infinity.
    gap = _col([0.5, 0.5, 0.5, 0.5])
    ceiling = _col([0.9, -0.95, 0.9, 0.9])
    res = noise_comparison(gap, ceiling, [1.0], [True], n_boot=5_000, keep_samples=True)
    assert res.noise[0] == pytest.approx((1 - 0.4375) / 1.4375, abs=1e-15)
    assert res.samples is not None
    share = float(np.mean(np.isneginf(res.samples[:, 0])))
    assert 0.2 < share < 0.32
    assert res.excess_low[0] == -np.inf
    assert res.label == (WITHIN_NOISE,)
    # No resample affected: everything finite.
    clean = noise_comparison(gap, _col([0.9, 0.85, 0.9, 0.9]), [1.0], [True], n_boot=5_000)
    assert np.isfinite(clean.excess_low[0])
    assert clean.label == (BEYOND_NOISE,)


def test_minus_infinity_when_resample_misses_all_gap_rows() -> None:
    # Only 2 of 40 rows have a gap: a resample misses both with chance (38/40)^40 = 13%.
    gap = np.full((40, 1), np.nan)
    gap[:2, 0] = [0.5, 0.6]
    ceiling = np.full((40, 1), 0.02)
    res = noise_comparison(gap, ceiling, [0.0], [False], n_boot=2_000, keep_samples=True)
    assert res.n_gap.tolist() == [2]
    assert res.samples is not None
    assert np.isneginf(res.samples[:, 0]).any()
    assert res.excess_low[0] == -np.inf
    assert res.label == (WITHIN_NOISE,)


def test_minus_infinity_rule_follows_sorted_samples() -> None:
    # 3 of 8 rows have a gap, so a resample misses all of them with chance (5/8)^8 = 2.3%,
    # close to the 2.5% quantile: depending on the seed, the order statistic at the quantile
    # (index floor(399 * 0.025) = 9 of 400) is minus infinity or finite. Both cases occur.
    outcomes = set()
    for seed in range(30):
        rng = np.random.default_rng(seed)
        gap = np.full((8, 1), np.nan)
        gap[:3, 0] = rng.normal(0.5, 0.05, 3)
        ceiling = np.full((8, 1), 0.02)
        res = noise_comparison(
            gap, ceiling, [0.0], [False], n_boot=400, seed=seed, keep_samples=True
        )
        assert res.samples is not None
        ordered = np.sort(res.samples[:, 0])
        lo = math.floor((400 - 1) * 0.025)
        if np.isneginf(ordered[lo]):
            assert res.excess_low[0] == -np.inf
            assert res.label == (WITHIN_NOISE,)
            outcomes.add("minus infinity")
        else:
            assert np.isfinite(res.excess_low[0])
            assert res.excess_low[0] == np.quantile(ordered, 0.025)
            outcomes.add("finite, some resamples -inf" if np.isneginf(ordered[0]) else "finite")
    assert {"minus infinity", "finite, some resamples -inf"} <= outcomes


# --------------------------------------------------------------------------------------------
# Groups, seeds, consistency with bootstrap_mean
# --------------------------------------------------------------------------------------------


def _grouped_data() -> tuple[FloatArray, FloatArray, list[str]]:
    """6 groups of 12 rows; the gap is mostly a group effect, so rows of a group agree."""
    rng = np.random.default_rng(42)
    effects = np.array([-0.15, -0.05, 0.1, 0.25, 0.4, 0.5])
    gap = (np.repeat(effects, 12) + rng.normal(0.0, 0.01, 72))[:, None]
    ceiling = np.abs(rng.normal(0.08, 0.005, 72))[:, None]
    labels = [f"donor{g}" for g in range(6) for _ in range(12)]
    return gap, ceiling, labels


def test_grouping_can_turn_beyond_into_within() -> None:
    gap, ceiling, labels = _grouped_data()
    plain = noise_comparison(gap, ceiling, [0.0], [False], n_boot=4_000, seed=1)
    grouped = noise_comparison(gap, ceiling, [0.0], [False], n_boot=4_000, seed=1, groups=labels)
    assert plain.gap[0] == grouped.gap[0]
    assert plain.noise[0] == grouped.noise[0]
    assert plain.label == (BEYOND_NOISE,)
    assert grouped.label == (WITHIN_NOISE,)
    assert grouped.excess_low[0] < plain.excess_low[0]


def test_every_row_its_own_group_equals_ungrouped() -> None:
    rng = np.random.default_rng(9)
    gap = rng.normal(0.15, 0.1, size=(25, 2))
    ceiling = np.column_stack(
        [np.clip(0.85 + rng.normal(0, 0.05, 25), 0, 1), np.abs(rng.normal(0.05, 0.01, 25))]
    )
    kwargs = {"n_boot": 1_000, "seed": 4, "keep_samples": True}
    plain = noise_comparison(gap, ceiling, [1.0, 0.0], [True, False], **kwargs)  # type: ignore[arg-type]
    own = noise_comparison(
        gap,
        ceiling,
        [1.0, 0.0],
        [True, False],
        groups=list(range(25)),
        **kwargs,  # type: ignore[arg-type]
    )
    assert plain.samples is not None
    assert own.samples is not None
    np.testing.assert_array_equal(own.samples, plain.samples)
    np.testing.assert_array_equal(own.excess_low, plain.excess_low)
    assert own.label == plain.label


def test_same_seed_identical_and_generator_seed() -> None:
    gap, ceiling, _ = _grouped_data()
    one = noise_comparison(gap, ceiling, [0.0], [False], n_boot=500, seed=8, keep_samples=True)
    two = noise_comparison(gap, ceiling, [0.0], [False], n_boot=500, seed=8, keep_samples=True)
    gen = noise_comparison(
        gap, ceiling, [0.0], [False], n_boot=500, seed=np.random.default_rng(8), keep_samples=True
    )
    other = noise_comparison(gap, ceiling, [0.0], [False], n_boot=500, seed=9, keep_samples=True)
    assert one.samples is not None
    assert two.samples is not None
    assert gen.samples is not None
    assert other.samples is not None
    np.testing.assert_array_equal(one.samples, two.samples)
    np.testing.assert_array_equal(one.samples, gen.samples)
    assert not np.array_equal(one.samples, other.samples)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("ceiling_value", [0.0, 0.0625])
def test_resamples_are_those_of_bootstrap_mean(grouped: bool, ceiling_value: float) -> None:
    # Error-metric columns with a constant ceiling (exactly representable), so N_r is constant
    # and E_r = sign(D) * D_r - N exactly; D_r must be bootstrap_mean's resampled mean.
    rng = np.random.default_rng(31)
    gap = np.column_stack([rng.normal(0.1, 0.1, 30), rng.normal(-0.1, 0.1, 30)])
    gap[[3, 17], 0] = np.nan
    ceiling = np.full((30, 2), ceiling_value)
    groups = [f"g{i // 3}" for i in range(30)] if grouped else None
    res = noise_comparison(
        gap, ceiling, [0.0, 0.0], [False, False], n_boot=1_500, seed=12, groups=groups,
        keep_samples=True,
    )  # fmt: skip
    boot = bootstrap_mean(gap, n_boot=1_500, seed=12, groups=groups, keep_samples=True)
    assert res.samples is not None
    assert boot.samples is not None
    np.testing.assert_array_equal(res.noise, [ceiling_value, ceiling_value])
    expected = np.sign(res.gap) * boot.samples - ceiling_value
    np.testing.assert_array_equal(res.samples, expected)
    np.testing.assert_array_equal(res.gap, boot.estimate)


def test_samples_shape_and_level() -> None:
    res = _run1(n_boot=321, level=0.9, keep_samples=True)
    assert res.samples is not None
    assert res.samples.shape == (321, 1)
    assert res.level == 0.9
    assert res.n_boot == 321
    expected = np.quantile(np.sort(res.samples[:, 0]), 0.05)
    assert res.excess_low[0] == expected


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gap": np.zeros((4, 2))}, "same shape"),
        ({"gap": np.zeros(4), "ceiling": np.zeros(4)}, "2-D"),
        ({"gap": np.zeros((0, 1)), "ceiling": np.zeros((0, 1))}, "empty"),
        ({"best": [1.0, 0.0]}, "best"),
        ({"spearman_brown": [True, False]}, "spearman_brown"),
        ({"spearman_brown": [0.5]}, "spearman_brown"),
        ({"best": [0.5], "spearman_brown": [False]}, "best"),
        ({"best": [0.0]}, "Spearman-Brown"),
        ({"best": [math.nan]}, "Spearman-Brown"),
        ({"gap": _col([0.1, np.inf, 0.2, 0.3])}, "infinite"),
        ({"ceiling": _col([0.1, -np.inf, 0.2, 0.3])}, "infinite"),
        ({"n_boot": 0}, "n_boot"),
        ({"level": 1.0}, "level"),
        ({"level": 0.0}, "level"),
        ({"groups": ["a", "b", "c"]}, "one label per row"),
        ({"groups": ["a", None, "b", "b"]}, "missing label"),
    ],
)
def test_validation_errors(kwargs: dict[str, object], message: str) -> None:
    gap, ceiling = _example1()
    args: dict[str, object] = {
        "gap": gap,
        "ceiling": ceiling,
        "best": [1.0],
        "spearman_brown": [True],
        "n_boot": 100,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        noise_comparison(**args)  # type: ignore[arg-type]


def test_result_is_frozen() -> None:
    res = _run1(n_boot=50)
    with pytest.raises(AttributeError):
        res.label = (WITHIN_NOISE,)  # type: ignore[misc]
