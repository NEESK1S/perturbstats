"""Tests for the public API ``perturbstats.compare`` (checklist item API-01).

The first test runs the example of SPEC.md section 4 verbatim on the cell-eval fixtures. The
others check that ``compare`` only wires the existing statistics together (its numbers equal
direct calls to them), that one metric's numbers do not depend on the other metrics, and the
optional inputs (ceiling, groups, direction overrides).
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import perturbstats as ps
from perturbstats import CeilingWarning, ComparisonResult, compare, read_ceiling, read_pair
from perturbstats.comparison import TABLE_COLUMNS, ComparisonSettings
from perturbstats.metrics import METRICS
from perturbstats.stats import (
    A_BETTER,
    B_BETTER,
    NO_CLEAR_DIFFERENCE,
    NOISE_LABELS,
    NOISE_NOT_AVAILABLE,
    VERDICTS,
    adjust_pvalues,
    bootstrap_mean,
    noise_comparison,
    sign_flip_test,
    signed_gap,
    verdicts,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
CEILING_CSV = FIXTURES / "real" / "ceiling_results.csv"
N_PERTURBATIONS = 24
N_DONORS = 4

EXPECTED_COLUMNS = [
    "metric",
    "direction",
    "n",
    "mean_a",
    "mean_b",
    "gap",
    "gap_low",
    "gap_high",
    "p_value",
    "p_adjusted",
    "verdict",
    "noise",
    "noise_basis",
    "excess",
    "excess_low",
    "noise_label",
    "noise_reason",
    "n_ceiling",
    "n_groups",
]
NOT_COMPARED = {
    "de_spearman_sig",
    "pearson_edistance",
    "clustering_agreement",
    "de_nsig_counts_real",
    "de_nsig_counts_pred",
}
# Small resample counts keep the suite fast; the SPEC example uses the defaults.
FAST = {"n_boot": 500, "n_perm": 1000}


def _raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"perturbation": str})


def _file_metrics() -> list[str]:
    return [c for c in _raw(A_CSV).columns if c != "perturbation"]


def _compared_metrics() -> list[str]:
    return [m for m in _file_metrics() if m not in NOT_COMPARED]


@pytest.fixture(scope="module")
def spec_result() -> ComparisonResult:
    """The SPEC.md example's result (default n_boot/n_perm), computed once for the module."""
    return compare(A_CSV, B_CSV, ceiling=CEILING_CSV, n_boot=10_000, seed=0)


@pytest.fixture(scope="module")
def fast_result() -> ComparisonResult:
    return compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST)


# --------------------------------------------------------------------------------------------
# the SPEC.md section 4 example, verbatim
# --------------------------------------------------------------------------------------------


def test_spec_example_runs_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    from matplotlib.figure import Figure

    monkeypatch.chdir(FIXTURES)
    import perturbstats as ps

    res = ps.compare(
        "modelA/results.csv",
        "modelB/results.csv",
        ceiling="real/ceiling_results.csv",
        n_boot=10_000,
        seed=0,
    )
    res.table  # pandas DataFrame  # noqa: B018
    res.to_markdown()  # summary text
    res.plot()  # matplotlib figure

    compared = _compared_metrics()
    assert isinstance(res.table, pd.DataFrame)
    assert list(res.table.columns) == EXPECTED_COLUMNS
    assert list(res.table["metric"]) == compared
    assert len(res.table) == 23
    assert isinstance(res.table.index, pd.RangeIndex)

    text = res.to_markdown()
    assert isinstance(text, str)
    for metric in compared:
        assert f"`{metric}`" in text
    assert set(res.table["verdict"]) <= set(VERDICTS)
    assert set(res.table["noise_label"]) <= set(NOISE_LABELS)
    # Model B is worse than A on every metric of the fixtures.
    assert B_BETTER not in set(res.table["verdict"])
    assert (res.table["gap"] > 0).all()

    figure = res.plot()
    assert isinstance(figure, Figure)
    assert len(figure.axes) == len(compared)


def test_spec_example_numbers(spec_result: ComparisonResult) -> None:
    table = spec_result.table
    assert (table["n"] == N_PERTURBATIONS).all()
    assert (table["n_ceiling"] == N_PERTURBATIONS).all()
    assert table["n_groups"].isna().all()
    assert (table["gap_low"] <= table["gap"]).all()
    assert (table["gap"] <= table["gap_high"]).all()
    assert (table["noise_reason"] == "").all()
    # 24 perturbations: Monte Carlo test, smallest p is 1 / 10_001.
    assert (table["p_value"] >= 1 / 10_001).all()
    assert (table["verdict"] == A_BETTER).sum() >= 15


def test_skipped_metrics(spec_result: ComparisonResult) -> None:
    skipped = spec_result.skipped
    assert list(skipped.columns) == ["metric", "reason"]
    assert set(skipped["metric"]) == NOT_COMPARED
    order = [m for m in _file_metrics() if m in NOT_COMPARED]
    assert list(skipped["metric"]) == order
    reasons = dict(zip(skipped["metric"], skipped["reason"], strict=True))
    assert "run-level" in reasons["de_spearman_sig"]
    assert "not a score" in reasons["de_nsig_counts_real"]
    assert all(isinstance(r, str) and r for r in reasons.values())


def test_settings(spec_result: ComparisonResult) -> None:
    settings = spec_result.settings
    assert isinstance(settings, ComparisonSettings)
    assert settings.n_perturbations == N_PERTURBATIONS
    assert settings.n_boot == 10_000
    assert settings.n_perm == 10_000
    assert settings.level == 0.95
    assert settings.alpha == 0.05
    assert settings.method == "bh"
    assert settings.seed == 0
    assert settings.grouped is False
    assert settings.ceiling is True
    with pytest.raises(AttributeError):
        settings.seed = 1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        spec_result.table = pd.DataFrame()  # type: ignore[misc]


def test_table_columns_constant() -> None:
    assert list(TABLE_COLUMNS) == EXPECTED_COLUMNS


def test_importing_perturbstats_does_not_import_matplotlib() -> None:
    code = (
        "import sys, perturbstats; "
        "assert perturbstats.compare is not None; "
        "print(any(m == 'matplotlib' or m.startswith('matplotlib.') for m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False"


def test_compare_is_the_function() -> None:
    assert callable(ps.compare)
    assert ps.compare is compare
    assert "compare" in ps.__all__
    assert "ComparisonResult" in ps.__all__


# --------------------------------------------------------------------------------------------
# the numbers are those of the statistics functions
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["pearson_delta", "mae"])
def test_numbers_equal_direct_calls(fast_result: ComparisonResult, metric: str) -> None:
    pair = read_pair(A_CSV, B_CSV)
    ceiling = read_ceiling(CEILING_CSV, pair)
    j = pair.metrics.index(metric)
    info = METRICS[metric]
    sign = 1.0 if info.direction == "higher" else -1.0
    d = signed_gap(pair.a[:, [j]], pair.b[:, [j]], [sign])
    boot = bootstrap_mean(d, n_boot=FAST["n_boot"], level=0.95, seed=0)
    test = sign_flip_test(d, n_perm=FAST["n_perm"], seed=0)
    noise = noise_comparison(
        d,
        ceiling.values[:, [j]],  # noqa: PD011 (a CeilingScores field, not pandas)
        [info.best],
        [info.spearman_brown],
        n_boot=FAST["n_boot"],
        level=0.95,
        seed=0,
    )
    row = fast_result.table.set_index("metric").loc[metric]
    assert row["direction"] == info.direction
    assert row["n"] == boot.n[0]
    assert row["gap"] == boot.estimate[0]
    assert row["gap_low"] == boot.low[0]
    assert row["gap_high"] == boot.high[0]
    assert row["p_value"] == test.p_value[0]
    assert row["noise"] == noise.noise[0]
    assert row["excess"] == noise.excess[0]
    assert row["excess_low"] == noise.excess_low[0]
    assert row["noise_label"] == noise.label[0]
    assert row["noise_basis"] == noise.basis[0]
    assert row["n_ceiling"] == noise.n_ceiling[0]
    assert row["mean_a"] == pytest.approx(np.mean(pair.a[:, j]))
    assert row["mean_b"] == pytest.approx(np.mean(pair.b[:, j]))
    # Raw means in the metric's own units: for mae (lower is better) A's mean is the smaller.
    if metric == "mae":
        assert row["mean_a"] < row["mean_b"]
        assert row["gap"] == pytest.approx(row["mean_b"] - row["mean_a"])
    else:
        assert row["gap"] == pytest.approx(row["mean_a"] - row["mean_b"])


def test_all_metrics_at_once_match_closely(fast_result: ComparisonResult) -> None:
    """One call on all columns gives the same numbers (up to rounding in matrix products)."""
    pair = read_pair(A_CSV, B_CSV)
    compared = _compared_metrics()
    cols = [pair.metrics.index(m) for m in compared]
    signs = [1.0 if METRICS[m].direction == "higher" else -1.0 for m in compared]
    d = signed_gap(pair.a[:, cols], pair.b[:, cols], signs)
    boot = bootstrap_mean(d, n_boot=FAST["n_boot"], seed=0)
    test = sign_flip_test(d, n_perm=FAST["n_perm"], seed=0)
    table = fast_result.table
    np.testing.assert_allclose(table["gap"], boot.estimate, rtol=1e-12)
    np.testing.assert_allclose(table["gap_low"], boot.low, rtol=1e-9)
    np.testing.assert_allclose(table["gap_high"], boot.high, rtol=1e-9)
    np.testing.assert_array_equal(table["p_value"], test.p_value)
    adjusted = adjust_pvalues(test.p_value, method="bh")
    np.testing.assert_array_equal(table["p_adjusted"], adjusted)
    assert list(table["verdict"]) == verdicts(boot.estimate, adjusted, alpha=0.05)


def test_same_seed_identical_and_other_seed_differs(fast_result: ComparisonResult) -> None:
    again = compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST)
    pd.testing.assert_frame_equal(fast_result.table, again.table)
    pd.testing.assert_frame_equal(fast_result.skipped, again.skipped)
    assert fast_result.to_markdown() == again.to_markdown()

    other = compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=1, **FAST)
    pd.testing.assert_series_equal(fast_result.table["gap"], other.table["gap"])
    pd.testing.assert_series_equal(fast_result.table["noise"], other.table["noise"])
    assert not np.array_equal(fast_result.table["gap_low"], other.table["gap_low"])
    assert not np.array_equal(fast_result.table["gap_high"], other.table["gap_high"])


def test_metric_numbers_do_not_depend_on_other_metrics(fast_result: ComparisonResult) -> None:
    subset = ["mae", "pearson_delta", "de_nsig_counts_real", "overlap_at_N", "mse"]
    a = _raw(A_CSV)[["perturbation", *subset]]
    b = _raw(B_CSV)[["perturbation", *reversed(subset)]]
    small = compare(a, b, ceiling=CEILING_CSV, seed=0, **FAST)
    assert list(small.table["metric"]) == ["mae", "pearson_delta", "overlap_at_N", "mse"]
    assert list(small.skipped["metric"]) == ["de_nsig_counts_real"]
    order = list(fast_result.table["metric"])
    positions = [order.index(m) for m in small.table["metric"]]
    full = fast_result.table.iloc[positions].reset_index(drop=True)
    family_dependent = ["p_adjusted", "verdict"]
    pd.testing.assert_frame_equal(
        small.table.drop(columns=family_dependent), full.drop(columns=family_dependent)
    )
    assert not np.array_equal(small.table["p_adjusted"], full["p_adjusted"])


# --------------------------------------------------------------------------------------------
# options and inputs
# --------------------------------------------------------------------------------------------


def test_no_ceiling() -> None:
    res = compare(A_CSV, B_CSV, seed=0, **FAST)
    table = res.table
    assert len(table) == 23
    assert table["noise"].isna().all()
    assert table["excess"].isna().all()
    assert table["excess_low"].isna().all()
    assert (table["noise_label"] == NOISE_NOT_AVAILABLE).all()
    assert (table["noise_reason"] == "no ceiling file given").all()
    assert (table["noise_basis"] == "").all()
    assert (table["n_ceiling"] == 0).all()
    assert res.settings.ceiling is False
    # Without a ceiling the gap, range and test are unchanged.
    with_ceiling = compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST).table
    cols = ["gap", "gap_low", "gap_high", "p_value", "p_adjusted", "verdict"]
    pd.testing.assert_frame_equal(table[cols], with_ceiling[cols])
    text = res.to_markdown()
    assert "no ceiling file given" in text


def test_ceiling_missing_a_metric() -> None:
    ceiling = _raw(CEILING_CSV).drop(columns=["pr_auc"])
    with pytest.warns(CeilingWarning, match="pr_auc"):
        res = compare(A_CSV, B_CSV, ceiling=ceiling, seed=0, **FAST)
    row = res.table.set_index("metric").loc["pr_auc"]
    assert row["noise_label"] == NOISE_NOT_AVAILABLE
    assert row["noise_reason"] == "no ceiling values for this metric"
    assert np.isnan(row["noise"])
    assert row["n_ceiling"] == 0
    others = res.table[res.table["metric"] != "pr_auc"]
    assert (others["noise_label"] != NOISE_NOT_AVAILABLE).all()


def _donor_of(perturbation: str) -> str:
    return f"D{int(perturbation[1:]) % N_DONORS:02d}"


def _with_donor(path: Path) -> pd.DataFrame:
    frame = _raw(path)
    frame["donor"] = [_donor_of(p) for p in frame["perturbation"]]
    return frame


def test_grouped() -> None:
    a, b = _with_donor(A_CSV), _with_donor(B_CSV)
    res = compare(a, b, ceiling=CEILING_CSV, group_col="donor", seed=0, **FAST)
    table = res.table
    assert res.settings.grouped is True
    assert table["n_groups"].dtype == "Int64"
    assert (table["n_groups"] == N_DONORS).all()
    # 4 donors: the exact test's smallest p is 2 / 16, so no win is possible.
    assert (table["p_value"] >= 2 / 16).all()
    assert (table["verdict"] == NO_CLEAR_DIFFERENCE).all()

    pair = read_pair(a, b, group_col="donor")
    j = pair.metrics.index("pearson_delta")
    d = signed_gap(pair.a[:, [j]], pair.b[:, [j]], [1.0])
    boot = bootstrap_mean(d, n_boot=FAST["n_boot"], seed=0, groups=pair.groups)
    row = table.set_index("metric").loc["pearson_delta"]
    assert row["gap_low"] == boot.low[0]
    assert row["gap_high"] == boot.high[0]

    # The same labels from a separate mapping give the same table.
    mapping = {p: _donor_of(p) for p in a["perturbation"]}
    via_mapping = compare(A_CSV, B_CSV, ceiling=CEILING_CSV, groups=mapping, seed=0, **FAST)
    pd.testing.assert_frame_equal(table, via_mapping.table)
    assert "4 groups" in res.to_markdown()


def test_holm() -> None:
    bh = compare(A_CSV, B_CSV, seed=0, **FAST).table
    holm = compare(A_CSV, B_CSV, seed=0, method="holm", **FAST)
    assert holm.settings.method == "holm"
    np.testing.assert_array_equal(
        holm.table["p_adjusted"], adjust_pvalues(holm.table["p_value"], method="holm")
    )
    assert (holm.table["p_adjusted"] >= bh["p_adjusted"]).all()
    assert "Holm" in holm.to_markdown()


def test_dataframe_inputs_equal_paths(fast_result: ComparisonResult) -> None:
    res = compare(_raw(A_CSV), _raw(B_CSV), ceiling=_raw(CEILING_CSV), seed=0, **FAST)
    pd.testing.assert_frame_equal(res.table, fast_result.table)


def test_all_nan_metric_in_one_model() -> None:
    a = _raw(A_CSV)
    a["pearson_delta"] = np.nan
    res = compare(a, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST)
    table = res.table
    row = table.set_index("metric").loc["pearson_delta"]
    assert row["n"] == 0
    for column in ("mean_a", "mean_b", "gap", "gap_low", "gap_high", "p_value", "p_adjusted"):
        assert np.isnan(row[column]), column
    assert row["verdict"] == NO_CLEAR_DIFFERENCE
    assert row["noise_label"] == NOISE_NOT_AVAILABLE
    assert row["noise_reason"] == "fewer than 2 perturbations with a gap"
    # The untestable metric is left out of the adjustment family.
    others = table["metric"] != "pearson_delta"
    np.testing.assert_array_equal(
        table.loc[others, "p_adjusted"], adjust_pvalues(table.loc[others, "p_value"])
    )
    assert "pearson_delta" in res.to_markdown()


def test_direction_overrides() -> None:
    a = _raw(A_CSV)[["perturbation", "pearson_delta", "mae"]].assign(
        my_score=lambda f: f["pearson_delta"] * 2
    )
    b = _raw(B_CSV)[["perturbation", "pearson_delta", "mae"]].assign(
        my_score=lambda f: f["pearson_delta"] * 2
    )
    with pytest.raises(ps.UnknownMetricError):
        compare(a, b, **FAST)
    with pytest.warns(CeilingWarning, match="my_score"):
        res = compare(
            a,
            b,
            ceiling=CEILING_CSV,
            directions={"my_score": "higher", "mae": "none"},
            seed=0,
            **FAST,
        )
    assert list(res.table["metric"]) == ["pearson_delta", "my_score"]
    row = res.table.set_index("metric").loc["my_score"]
    assert row["direction"] == "higher"
    assert row["noise_label"] == NOISE_NOT_AVAILABLE
    assert row["noise_reason"] == "metric has no best value"
    assert row["gap"] == pytest.approx(
        2 * res.table.set_index("metric").loc["pearson_delta", "gap"]
    )
    skipped = dict(zip(res.skipped["metric"], res.skipped["reason"], strict=True))
    assert list(skipped) == ["mae"]
    assert "'none'" in skipped["mae"]


def test_planted_gap_on_simulated_scores() -> None:
    sim = ps.simulate_scores(
        60,
        ["pearson_delta", "mae"],
        gap={"pearson_delta": 0.1, "mae": 0.02},
        gap_sd={"pearson_delta": 0.05, "mae": 0.01},
        noise=0.01,
        seed=3,
    )
    res = compare(sim.a, sim.b, ceiling=sim.ceiling, seed=0, **FAST)
    table = res.table.set_index("metric")
    assert list(table.index) == ["pearson_delta", "mae"]
    assert (table["verdict"] == A_BETTER).all()
    assert table.loc["mae", "mean_a"] < table.loc["mae", "mean_b"]
    assert table.loc["pearson_delta", "mean_a"] > table.loc["pearson_delta", "mean_b"]
    assert (table["gap_low"] > 0).all()
    assert table.loc["pearson_delta", "gap"] == pytest.approx(0.1, abs=0.03)
    assert table.loc["mae", "gap"] == pytest.approx(0.02, abs=0.006)
    assert (table["noise_label"] == "beyond data noise").all()


def test_nothing_comparable() -> None:
    a = _raw(A_CSV)[["perturbation", "de_spearman_sig", "de_nsig_counts_real"]]
    b = _raw(B_CSV)[["perturbation", "de_spearman_sig", "de_nsig_counts_real"]]
    res = compare(a, b, ceiling=CEILING_CSV, **FAST)
    assert res.table.empty
    assert list(res.table.columns) == EXPECTED_COLUMNS
    assert len(res.skipped) == 2
    text = res.to_markdown()
    assert "No metric could be compared" in text
    figure = res.plot()
    assert len(figure.axes) == 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_boot": 0}, "n_boot"),
        ({"n_boot": 1.5}, "n_boot"),
        ({"n_boot": True}, "n_boot"),
        ({"n_perm": 0}, "n_perm"),
        ({"n_perm": "100"}, "n_perm"),
        ({"level": 1.0}, "level"),
        ({"level": 0}, "level"),
        ({"level": "0.95"}, "level"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.5}, "alpha"),
        ({"alpha": None}, "alpha"),
        ({"method": "bonferroni"}, "method"),
        ({"seed": -1}, "seed"),
        ({"seed": 1.0}, "seed"),
        ({"seed": None}, "seed"),
    ],
)
def test_bad_arguments(kwargs: dict[str, object], match: str) -> None:
    # Arguments are checked before any file is read: the paths below do not exist.
    with pytest.raises(ValueError, match=match):
        compare("missing_a.csv", "missing_b.csv", **kwargs)  # type: ignore[arg-type]


def test_bad_direction_override() -> None:
    with pytest.raises(ValueError, match="direction"):
        compare(A_CSV, B_CSV, directions={"mae": "smaller"}, **FAST)


# --------------------------------------------------------------------------------------------
# Markdown summary
# --------------------------------------------------------------------------------------------


def test_markdown_layout(spec_result: ComparisonResult) -> None:
    text = spec_result.to_markdown()
    assert text.endswith("\n")
    assert text.startswith("# ")
    assert text == spec_result.to_markdown()
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("| Metric"))
    assert header == (
        "| Metric | Gap (A \u2212 B, positive = A better) | 95% range | Adjusted p | Verdict "
        "| Noise comparison |"
    )
    rows = [line for line in lines if line.startswith("| `")]
    assert len(rows) == 23
    assert all(line.count("|") == 7 for line in rows)
    table = spec_result.table
    n_a = int((table["verdict"] == A_BETTER).sum())
    n_none = int((table["verdict"] == NO_CLEAR_DIFFERENCE).sum())
    assert f"A better on {n_a} of 23 metrics, B better on 0, no clear difference on {n_none}" in (
        text
    )
    assert "24 paired perturbations" in text
    assert "## Not compared" in text
    for metric in NOT_COMPARED:
        assert f"`{metric}`" in text
    assert "## How to read this" in text
    assert "<0.001" in text
    assert "10,000" in text


def test_markdown_uses_the_level() -> None:
    res = compare(A_CSV, B_CSV, seed=0, level=0.9, **FAST)
    text = res.to_markdown()
    assert "| 90% range |" in text
    assert "95% range" not in text


def test_markdown_number_format() -> None:
    from perturbstats.comparison import _format_number, _format_p

    assert _format_number(0.123456) == "0.123"
    assert _format_number(-0.0012345) == "-0.00123"
    assert _format_number(0.123456, signed=True) == "+0.123"
    assert _format_number(float("nan")) == "n/a"
    assert _format_p(0.0001) == "<0.001"
    assert _format_p(0.04567) == "0.0457"
    assert _format_p(1.0) == "1"
    assert _format_p(float("nan")) == "n/a"


def test_markdown_escapes_pipes() -> None:
    a = _raw(A_CSV)[["perturbation", "mae"]].rename(columns={"mae": "a|b"})
    b = _raw(B_CSV)[["perturbation", "mae"]].rename(columns={"mae": "a|b"})
    res = compare(a, b, directions={"a|b": "lower"}, **FAST)
    rows = [line for line in res.to_markdown().splitlines() if line.startswith("| `")]
    assert len(rows) == 1
    assert rows[0].count("|") - rows[0].count("\\|") == 7


# --------------------------------------------------------------------------------------------
# result object
# --------------------------------------------------------------------------------------------


def test_result_is_frozen_and_not_hashable_by_value(fast_result: ComparisonResult) -> None:
    with pytest.raises(AttributeError):
        fast_result.skipped = pd.DataFrame()  # type: ignore[misc]
    assert fast_result == fast_result
    other = compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST)
    assert fast_result != other  # eq=False: identity comparison


def test_plot_saves(tmp_path: Path, fast_result: ComparisonResult) -> None:
    figure = fast_result.plot()
    out = tmp_path / "forest.png"
    figure.savefig(out)
    assert out.stat().st_size > 0


def test_no_warnings_on_clean_input() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST).plot()
