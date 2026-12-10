"""Tests for the simulation harness (checklist item VAL-01)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import perturbstats
from perturbstats import SimulatedScores, read_ceiling, read_pair, simulate_scores
from perturbstats.metrics import metric_info
from perturbstats.stats import BEYOND_NOISE, noise_comparison, sign_flip_test, signed_gap

METRICS = ("pearson_delta", "mae")


def _signs(metrics: tuple[str, ...] | list[str]) -> list[int]:
    return [1 if metric_info(m).direction == "higher" else -1 for m in metrics]


def _read_quietly(
    sim: SimulatedScores,
) -> tuple[perturbstats.PairedScores, perturbstats.CeilingScores]:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pair = read_pair(sim.a, sim.b, group_col=sim.group_col)
        ceiling = read_ceiling(sim.ceiling, pair, group_col=sim.group_col)
    return pair, ceiling


# --------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------


def test_exported_from_top_level_package() -> None:
    assert perturbstats.simulate_scores is simulate_scores
    assert perturbstats.SimulatedScores is SimulatedScores
    assert "simulate_scores" in perturbstats.__all__
    assert "SimulatedScores" in perturbstats.__all__


@pytest.mark.parametrize("n_groups", [None, 4])
def test_layout_of_the_three_tables(n_groups: int | None) -> None:
    sim = simulate_scores(30, METRICS, n_groups=n_groups, seed=1)
    expected = ["perturbation", *METRICS] + (["group"] if n_groups else [])
    assert sim.group_col == ("group" if n_groups else None)
    for table in (sim.a, sim.b, sim.ceiling):
        assert list(table.columns) == expected
        assert table.shape == (30, len(expected))
        assert pd.api.types.is_string_dtype(table["perturbation"])
        assert table["perturbation"].tolist() == [f"p{i:04d}" for i in range(1, 31)]
        for metric in METRICS:
            assert table[metric].dtype == np.float64
        assert list(table.index) == list(range(30))
    if n_groups:
        assert sim.a["group"].tolist() == sim.ceiling["group"].tolist() == sim.b["group"].tolist()


def test_id_widths() -> None:
    sim = simulate_scores(12_345, ["mae"], n_groups=150, seed=0)
    ids = sim.a["perturbation"].tolist()
    assert ids[0] == "p00001" and ids[-1] == "p12345"
    assert len({len(i) for i in ids}) == 1
    labels = sim.a["group"].tolist()
    assert labels[0] == "g001" and "g150" in labels
    assert len({len(g) for g in labels}) == 1
    small = simulate_scores(5, ["mae"], n_groups=3, seed=0)
    assert small.a["perturbation"].tolist() == ["p0001", "p0002", "p0003", "p0004", "p0005"]
    assert small.a["group"].tolist() == ["g01", "g02", "g03", "g01", "g02"]


@pytest.mark.parametrize("n_groups", [None, 5])
def test_tables_pass_through_readers_without_warnings(n_groups: int | None) -> None:
    metrics = ("pearson_delta", "mae", "overlap_at_N", "mse_delta")
    sim = simulate_scores(40, metrics, n_groups=n_groups, seed=3)
    pair, ceiling = _read_quietly(sim)
    assert pair.metrics == metrics
    assert pair.n_perturbations == 40
    np.testing.assert_array_equal(pair.a, sim.a[list(metrics)].to_numpy())
    np.testing.assert_array_equal(pair.b, sim.b[list(metrics)].to_numpy())
    np.testing.assert_array_equal(ceiling.values, sim.ceiling[list(metrics)].to_numpy())
    if n_groups is None:
        assert pair.groups is None
    else:
        assert pair.groups == tuple(sim.a["group"])
        assert pair.n_groups == 5


def test_custom_group_col() -> None:
    sim = simulate_scores(20, METRICS, n_groups=4, group_col="donor", seed=0)
    assert sim.group_col == "donor"
    assert list(sim.a.columns)[-1] == "donor"
    pair, _ = _read_quietly(sim)
    assert pair.n_groups == 4


# --------------------------------------------------------------------------------------------
# Planted gap
# --------------------------------------------------------------------------------------------


def test_signed_difference_equals_planted_gap() -> None:
    sim = simulate_scores(500, METRICS, gap={"pearson_delta": 0.1, "mae": 0.02}, seed=5)
    signs = np.array(_signs(METRICS))
    diff = signs * (sim.a[list(METRICS)].to_numpy() - sim.b[list(METRICS)].to_numpy())
    np.testing.assert_allclose(diff, sim.gaps[list(METRICS)].to_numpy(), rtol=0, atol=1e-14)
    assert sim.gaps["perturbation"].tolist() == sim.a["perturbation"].tolist()
    # B's scores are the shared level; A adds the signed gap.
    assert np.all(sim.gaps[list(METRICS)].notna())


@pytest.mark.parametrize("metric", ["pearson_delta", "mae"])
def test_mean_signed_gap_matches_planted_gap(metric: str) -> None:
    n, gap, gap_sd = 20_000, 0.03, 0.1
    sim = simulate_scores(n, [metric], gap=gap, gap_sd=gap_sd, seed=11)
    d = signed_gap(sim.a[[metric]].to_numpy(), sim.b[[metric]].to_numpy(), _signs([metric]))
    se = gap_sd / np.sqrt(n)
    assert abs(float(d.mean()) - gap) < 4 * se
    if metric == "mae":
        # Positive gap = A better = A's error lower.
        assert sim.a["mae"].mean() < sim.b["mae"].mean()
    else:
        assert sim.a["pearson_delta"].mean() > sim.b["pearson_delta"].mean()


def test_score_levels_are_plausible() -> None:
    sim = simulate_scores(20_000, METRICS, gap=0.0, seed=2)
    assert abs(sim.b["pearson_delta"].mean() - 0.5) < 0.01
    assert abs(sim.b["pearson_delta"].std() - 0.1) < 0.01
    assert abs(sim.b["mae"].mean() - 0.2) < 0.002
    assert abs(sim.b["mae"].std() - 0.03) < 0.003
    assert (sim.b["mae"] > 0).all()


# --------------------------------------------------------------------------------------------
# Planted noise
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("metric", "noise"), [("pearson_delta", 0.08), ("mae", 0.05)])
def test_noise_comparison_recovers_planted_noise(metric: str, noise: float) -> None:
    sim = simulate_scores(20_000, [metric], noise=noise, gap=0.0, seed=21)
    pair, ceiling = _read_quietly(sim)
    info = metric_info(metric)
    d = signed_gap(pair.a, pair.b, _signs([metric]))
    res = noise_comparison(d, ceiling.values, [info.best], [info.spearman_brown], n_boot=50, seed=0)
    assert abs(res.noise[0] - noise) / noise < 0.02, res.noise[0]


def test_best_one_ceiling_within_bounds() -> None:
    metrics = ("pearson_delta", "overlap_at_N", "pr_auc")
    sim = simulate_scores(5_000, metrics, noise={"pearson_delta": 0.6, "pr_auc": 0.01}, seed=4)
    values = sim.ceiling[list(metrics)].to_numpy()
    assert np.all((values >= 0.0) & (values <= 1.0))


def test_error_metric_ceiling_non_negative() -> None:
    sim = simulate_scores(5_000, ["mse", "mae_delta"], noise=0.3, seed=4)
    assert np.all(sim.ceiling[["mse", "mae_delta"]].to_numpy() >= 0.0)


def test_zero_noise_gives_perfect_ceiling() -> None:
    sim = simulate_scores(50, METRICS, noise=0.0, seed=0)
    assert np.all(sim.ceiling["pearson_delta"] == 1.0)
    assert np.all(sim.ceiling["mae"] == 0.0)
    pair, ceiling = _read_quietly(sim)
    d = signed_gap(pair.a, pair.b, _signs(METRICS))
    res = noise_comparison(d, ceiling.values, [1.0, 0.0], [True, False], n_boot=20)
    np.testing.assert_array_equal(res.noise, [0.0, 0.0])


# --------------------------------------------------------------------------------------------
# Per-metric mappings
# --------------------------------------------------------------------------------------------


def test_per_metric_mappings() -> None:
    sim = simulate_scores(
        100,
        METRICS,
        gap={"pearson_delta": 0.2, "mae": 0.01},
        noise={"pearson_delta": 0.05, "mae": 0.02},
        gap_sd={"pearson_delta": 0.0, "mae": 0.05},
        seed=0,
    )
    truth = sim.truth.set_index("metric")
    assert truth.loc["pearson_delta", "gap"] == 0.2
    assert truth.loc["mae", "gap"] == 0.01
    assert truth.loc["pearson_delta", "noise"] == 0.05
    assert truth.loc["mae", "noise"] == 0.02
    assert truth.loc["mae", "gap_sd"] == 0.05
    # gap_sd 0 and no groups: every per-perturbation gap equals the planted gap.
    np.testing.assert_allclose(sim.gaps["pearson_delta"], 0.2, rtol=0, atol=0)
    assert sim.gaps["mae"].std() > 0.0


def test_mapping_missing_key_uses_default() -> None:
    sim = simulate_scores(10, METRICS, gap={"mae": 0.01}, seed=0)
    truth = sim.truth.set_index("metric")
    assert truth.loc["pearson_delta", "gap"] == 0.0
    assert truth.loc["pearson_delta", "noise"] == 0.1


@pytest.mark.parametrize("argument", ["gap", "noise", "gap_sd", "group_sd"])
def test_mapping_with_unknown_key_raises(argument: str) -> None:
    kwargs: dict[str, object] = {argument: {"pearson_delta": 0.1, "pearson_deta": 0.1}}
    if argument == "group_sd":
        kwargs["n_groups"] = 4
    with pytest.raises(ValueError, match="pearson_deta"):
        simulate_scores(10, METRICS, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------------------------


def test_balanced_group_assignment() -> None:
    sim = simulate_scores(103, METRICS, n_groups=10, seed=0)
    counts = sim.a["group"].value_counts()
    assert len(counts) == 10
    assert counts.max() - counts.min() <= 1
    assert sim.a["group"].iloc[0] == "g01"
    assert sim.a["group"].iloc[10] == "g01"


def _group_mean_variance(sim: SimulatedScores, metric: str) -> float:
    gaps = sim.gaps[metric].groupby(sim.a["group"]).mean()
    return float(gaps.var(ddof=1))


def test_group_effect_increases_between_group_variance() -> None:
    n, n_groups, gap_sd = 2_000, 20, 0.1
    size = n // n_groups
    within_only = gap_sd**2 / size
    plain = simulate_scores(n, ["pearson_delta"], n_groups=n_groups, gap_sd=gap_sd, seed=8)
    grouped = simulate_scores(
        n, ["pearson_delta"], n_groups=n_groups, gap_sd=gap_sd, group_sd=0.1, seed=8
    )
    var_plain = _group_mean_variance(plain, "pearson_delta")
    var_grouped = _group_mean_variance(grouped, "pearson_delta")
    assert 0.3 * within_only < var_plain < 3.0 * within_only
    assert var_grouped > 20 * within_only
    assert grouped.truth["group_sd"].iloc[0] == 0.1


def test_one_group_and_every_perturbation_its_own_group() -> None:
    one = simulate_scores(10, METRICS, n_groups=1, seed=0)
    assert set(one.a["group"]) == {"g01"}
    own = simulate_scores(10, METRICS, n_groups=10, seed=0)
    assert own.a["group"].nunique() == 10


# --------------------------------------------------------------------------------------------
# Missing values
# --------------------------------------------------------------------------------------------


def test_missing_rate() -> None:
    sim = simulate_scores(10_000, METRICS, missing_rate=0.1, seed=6)
    for table in (sim.a, sim.b):
        share = float(table[list(METRICS)].isna().to_numpy().mean())
        # Binomial sd over 20,000 cells is about 0.002.
        assert abs(share - 0.1) < 0.01, share
    assert not sim.ceiling[list(METRICS)].isna().to_numpy().any()
    # A and B are masked independently.
    both = (sim.a[list(METRICS)].isna() & sim.b[list(METRICS)].isna()).to_numpy().mean()
    assert abs(float(both) - 0.01) < 0.005
    assert not sim.gaps[list(METRICS)].isna().to_numpy().any()


def test_no_missing_by_default() -> None:
    sim = simulate_scores(200, METRICS, seed=0)
    for table in (sim.a, sim.b, sim.ceiling):
        assert not table.isna().to_numpy().any()


# --------------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------------


def _frames(sim: SimulatedScores) -> list[pd.DataFrame]:
    return [sim.a, sim.b, sim.ceiling, sim.gaps, sim.truth]


def test_same_seed_identical_frames() -> None:
    kwargs: dict[str, object] = {"n_groups": 4, "group_sd": 0.1, "missing_rate": 0.1}
    first = simulate_scores(50, METRICS, seed=123, **kwargs)  # type: ignore[arg-type]
    second = simulate_scores(50, METRICS, seed=123, **kwargs)  # type: ignore[arg-type]
    for left, right in zip(_frames(first), _frames(second), strict=True):
        pd.testing.assert_frame_equal(left, right)
    from_generator = simulate_scores(
        50,
        METRICS,
        seed=np.random.default_rng(123),
        **kwargs,  # type: ignore[arg-type]
    )
    pd.testing.assert_frame_equal(first.a, from_generator.a)


def test_different_seeds_differ() -> None:
    first = simulate_scores(50, METRICS, seed=1)
    second = simulate_scores(50, METRICS, seed=2)
    for left, right in zip(_frames(first)[:3], _frames(second)[:3], strict=True):
        assert not left[list(METRICS)].equals(right[list(METRICS)])


def test_metrics_get_independent_draws() -> None:
    sim = simulate_scores(5_000, ["pearson_delta", "pr_auc"], seed=0)
    a = sim.b["pearson_delta"].to_numpy()
    b = sim.b["pr_auc"].to_numpy()
    assert not np.array_equal(a, b)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.05


# --------------------------------------------------------------------------------------------
# write()
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_groups", [None, 3])
def test_write_round_trip(tmp_path: Path, n_groups: int | None) -> None:
    sim = simulate_scores(60, METRICS, n_groups=n_groups, missing_rate=0.05, seed=9)
    paths = sim.write(tmp_path / "out")
    assert set(paths) == {"a", "b", "ceiling"}
    assert paths["a"] == tmp_path / "out" / "modelA" / "results.csv"
    assert paths["b"] == tmp_path / "out" / "modelB" / "results.csv"
    assert paths["ceiling"] == tmp_path / "out" / "real" / "ceiling_results.csv"
    for path in paths.values():
        assert path.is_file()

    mem_pair, mem_ceiling = _read_quietly(sim)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        disk_pair = read_pair(paths["a"], paths["b"], group_col=sim.group_col)
        disk_ceiling = read_ceiling(paths["ceiling"], disk_pair, group_col=sim.group_col)
    assert disk_pair.perturbations == mem_pair.perturbations
    assert disk_pair.metrics == mem_pair.metrics
    assert disk_pair.groups == mem_pair.groups
    np.testing.assert_allclose(disk_pair.a, mem_pair.a, rtol=1e-15, atol=0, equal_nan=True)
    np.testing.assert_allclose(disk_pair.b, mem_pair.b, rtol=1e-15, atol=0, equal_nan=True)
    np.testing.assert_allclose(
        disk_ceiling.values, mem_ceiling.values, rtol=1e-15, atol=0, equal_nan=True
    )


def test_write_accepts_str_and_existing_directory(tmp_path: Path) -> None:
    sim = simulate_scores(5, METRICS, seed=0)
    sim.write(str(tmp_path))
    paths = sim.write(str(tmp_path))  # writing again overwrites
    assert paths["a"].read_text().splitlines()[0] == "perturbation,pearson_delta,mae"


# --------------------------------------------------------------------------------------------
# truth
# --------------------------------------------------------------------------------------------


def test_truth_content() -> None:
    sim = simulate_scores(
        10,
        ("pearson_delta", "mae", "overlap_at_N"),
        gap={"pearson_delta": 0.1, "mae": 0.02, "overlap_at_N": -0.05},
        noise=0.07,
        gap_sd=0.2,
        n_groups=2,
        group_sd={"mae": 0.03},
        seed=0,
    )
    truth = sim.truth
    assert list(truth.columns) == [
        "metric",
        "direction",
        "gap",
        "noise",
        "gap_sd",
        "group_sd",
        "best",
        "spearman_brown",
    ]
    assert truth["metric"].tolist() == ["pearson_delta", "mae", "overlap_at_N"]
    assert truth["direction"].tolist() == ["higher", "lower", "higher"]
    assert truth["gap"].tolist() == [0.1, 0.02, -0.05]
    assert truth["noise"].tolist() == [0.07, 0.07, 0.07]
    assert truth["gap_sd"].tolist() == [0.2, 0.2, 0.2]
    assert truth["group_sd"].tolist() == [0.0, 0.03, 0.0]
    assert truth["best"].tolist() == [1.0, 0.0, 1.0]
    assert truth["spearman_brown"].tolist() == [True, False, True]
    assert truth["spearman_brown"].dtype == bool


# --------------------------------------------------------------------------------------------
# Validation errors
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"metrics": ["clustering_agreement"]}, "clustering_agreement.*run-level"),
        ({"metrics": ["de_spearman_sig"]}, "de_spearman_sig.*run-level"),
        ({"metrics": ["de_nsig_counts_real"]}, "de_nsig_counts_real.*direction"),
        ({"metrics": ["not_a_metric"]}, "not_a_metric.*unknown"),
        ({"metrics": []}, "at least one metric"),
        ({"metrics": ["mae", "mae"]}, "mae.*more than once"),
        ({"noise": 1.0}, "pearson_delta.*noise"),
        ({"noise": -0.1}, "noise"),
        ({"noise": {"mae": -0.01}}, "noise of metric .mae."),
        ({"noise": float("nan")}, "noise"),
        ({"gap": float("inf")}, "gap"),
        ({"gap_sd": -0.1}, "gap_sd"),
        ({"group_sd": 0.1}, "group_sd.*n_groups"),
        ({"group_sd": -0.1, "n_groups": 2}, "group_sd"),
        ({"n_groups": 0}, "n_groups"),
        ({"n_groups": 11}, "n_groups"),
        ({"missing_rate": 1.0}, "missing_rate"),
        ({"missing_rate": -0.1}, "missing_rate"),
        ({"n_perturbations": 0}, "n_perturbations"),
        ({"n_perturbations": 2.5}, "n_perturbations"),
        ({"group_col": "perturbation", "n_groups": 2}, "group_col"),
        ({"group_col": "mae", "n_groups": 2}, "group_col"),
        ({"group_col": "", "n_groups": 2}, "group_col"),
    ],
)
def test_validation_errors(kwargs: dict[str, object], match: str) -> None:
    arguments: dict[str, object] = {"n_perturbations": 10, "metrics": METRICS, "seed": 0}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=match):
        simulate_scores(**arguments)  # type: ignore[arg-type]


def test_error_metric_noise_may_exceed_one() -> None:
    # An error metric may have noise >= 1 (its units are not bounded by 1).
    sim = simulate_scores(10, ["mae"], noise=1.5, seed=0)
    assert sim.truth["noise"].iloc[0] == 1.5


def test_overlap_at_k_pattern_metric_accepted() -> None:
    sim = simulate_scores(10, ["overlap_at_25"], seed=0)
    assert list(sim.a.columns) == ["perturbation", "overlap_at_25"]
    assert sim.truth["spearman_brown"].iloc[0]


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------


def test_end_to_end_planted_gap_detected_and_beyond_noise() -> None:
    sim = simulate_scores(200, ["pearson_delta"], gap=0.3, noise=0.05, seed=0)
    pair, ceiling = _read_quietly(sim)
    d = signed_gap(pair.a, pair.b, [1])
    assert sign_flip_test(d, seed=0).p_value[0] < 0.01
    res = noise_comparison(d, ceiling.values, [1.0], [True], n_boot=2_000, seed=0)
    assert res.label == (BEYOND_NOISE,)
