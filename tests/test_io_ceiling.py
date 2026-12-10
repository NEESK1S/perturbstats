"""Tests for reading cell-eval's real-versus-real ceiling output (checklist item IO-04).

``ceiling_results.csv`` has the same layout as ``results.csv`` (docs/cell-eval-schema.md,
section 5) and holds the raw half-versus-half score per perturbation (section 9).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import perturbstats
from _exact_csv import read_csv_exact
from perturbstats import (
    CeilingScores,
    CeilingWarning,
    PairedScores,
    SchemaError,
    read_ceiling,
    read_pair,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
CEILING_CSV = FIXTURES / "real" / "ceiling_results.csv"
N_PERTURBATIONS = 24
N_METRICS = 28


@pytest.fixture(scope="module")
def pair() -> PairedScores:
    return read_pair(A_CSV, B_CSV)


def _values(ceiling: CeilingScores) -> npt.NDArray[np.float64]:
    # CeilingScores.values is a numpy array, not a pandas attribute (ruff PD011 matches the name).
    return ceiling.values  # noqa: PD011


def _raw() -> pd.DataFrame:
    """The ceiling fixture exactly as pandas reads it."""
    return read_csv_exact(CEILING_CSV, dtype={"perturbation": str})


def _write(tmp_path: Path, frame: pd.DataFrame, name: str = "ceiling_results.csv") -> Path:
    path = tmp_path / name
    frame.to_csv(path, index=False, na_rep="NaN")
    return path


def _read_quietly(source: Path | pd.DataFrame, pair: PairedScores) -> CeilingScores:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CeilingWarning)
        return read_ceiling(source, pair)


def _single_warning(source: Path | pd.DataFrame, pair: PairedScores) -> tuple[CeilingScores, str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ceiling = read_ceiling(source, pair)
    assert len(caught) == 1, [str(w.message) for w in caught]
    assert issubclass(caught[0].category, CeilingWarning)
    message = str(caught[0].message)
    assert message.endswith("The noise comparison is unavailable for metrics without a ceiling.")
    return ceiling, message


# --------------------------------------------------------------------------------------------
# complete ceiling
# --------------------------------------------------------------------------------------------


def test_read_ceiling_fixture(pair: PairedScores) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # complete ceiling: no warning at all
        ceiling = read_ceiling(CEILING_CSV, pair)
    assert isinstance(ceiling, CeilingScores)
    assert _values(ceiling).shape == (N_PERTURBATIONS, N_METRICS)
    assert _values(ceiling).dtype == np.float64
    assert ceiling.perturbations == pair.perturbations
    assert ceiling.metrics == pair.metrics
    raw = _raw().set_index("perturbation")
    for i, perturbation in enumerate(ceiling.perturbations):
        for j, metric in enumerate(ceiling.metrics):
            assert _values(ceiling)[i, j] == raw.loc[perturbation, metric]
    assert ceiling.missing_metrics == ()
    assert ceiling.n_available == dict.fromkeys(pair.metrics, N_PERTURBATIONS)
    assert _values(ceiling)[ceiling.perturbations.index("G0000"), 0] == 0.56


def test_read_ceiling_accepts_str_path(pair: PairedScores) -> None:
    assert read_ceiling(str(CEILING_CSV), pair) == read_ceiling(CEILING_CSV, pair)


def test_read_ceiling_order_independent(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    rng = np.random.default_rng(0)
    metrics = list(raw.columns[1:])
    shuffled_metrics = [metrics[k] for k in rng.permutation(len(metrics))]
    shuffled = raw.iloc[rng.permutation(len(raw))][["perturbation", *shuffled_metrics]]
    path = _write(tmp_path, shuffled)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert read_ceiling(path, pair) == read_ceiling(CEILING_CSV, pair)


def test_read_ceiling_dataframe_input(pair: PairedScores) -> None:
    raw = _raw()
    before = raw.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_frame = read_ceiling(raw, pair)
        from_indexed = read_ceiling(raw.set_index("perturbation"), pair)
    assert from_frame == read_ceiling(CEILING_CSV, pair)
    assert from_indexed == from_frame
    pd.testing.assert_frame_equal(raw, before)  # input not modified


def test_read_ceiling_extra_metric_and_perturbation_ignored(
    tmp_path: Path, pair: PairedScores
) -> None:
    raw = _raw()
    raw["extra_metric"] = 0.5
    extra_row = raw.iloc[[0]].copy()
    extra_row["perturbation"] = "G_EXTRA"
    path = _write(tmp_path, pd.concat([raw, extra_row], ignore_index=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ceiling = read_ceiling(path, pair)
    assert ceiling == read_ceiling(CEILING_CSV, pair)
    assert "extra_metric" not in ceiling.metrics
    assert "G_EXTRA" not in ceiling.perturbations


# --------------------------------------------------------------------------------------------
# missing ceiling is reported, not filled
# --------------------------------------------------------------------------------------------


def test_read_ceiling_missing_metric_columns(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    path = _write(tmp_path, raw.drop(columns=["mse", "pr_auc"]))
    ceiling, message = _single_warning(path, pair)
    assert ceiling.metrics == pair.metrics
    assert set(ceiling.missing_metrics) == {"mse", "pr_auc"}
    # missing_metrics follows the pair's metric order
    assert list(ceiling.missing_metrics) == [m for m in pair.metrics if m in {"mse", "pr_auc"}]
    for metric in ("mse", "pr_auc"):
        assert np.isnan(_values(ceiling)[:, ceiling.metrics.index(metric)]).all()
        assert ceiling.n_available[metric] == 0
    complete = read_ceiling(CEILING_CSV, pair)
    kept = [j for j, m in enumerate(pair.metrics) if m not in {"mse", "pr_auc"}]
    np.testing.assert_array_equal(_values(ceiling)[:, kept], _values(complete)[:, kept])
    assert "2 of 28 metrics" in message
    assert "mse" in message and "pr_auc" in message
    assert "only some perturbations" not in message
    assert "no ceiling row" not in message


def test_read_ceiling_all_nan_column_reported_like_absent(
    tmp_path: Path, pair: PairedScores
) -> None:
    raw = _raw()
    raw["mae"] = np.nan  # written as the text NaN
    path = _write(tmp_path, raw)
    assert "NaN" in path.read_text(encoding="utf-8")
    ceiling, message = _single_warning(path, pair)
    assert ceiling.missing_metrics == ("mae",)
    assert ceiling.n_available["mae"] == 0
    assert "1 of 28 metrics" in message
    assert "mae" in message
    assert "only some perturbations" not in message


def test_read_ceiling_more_than_five_missing_metrics_truncated(
    tmp_path: Path, pair: PairedScores
) -> None:
    raw = _raw()
    dropped = list(pair.metrics[:7])
    path = _write(tmp_path, raw.drop(columns=dropped))
    ceiling, message = _single_warning(path, pair)
    assert ceiling.missing_metrics == tuple(dropped)
    assert "7 of 28 metrics" in message
    assert ", ".join(dropped[:5]) + ", ..." in message
    assert dropped[5] not in message.split("...")[0]


def test_read_ceiling_missing_perturbation_rows(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    dropped = ["G0003", "G0010", "G0017"]
    path = _write(tmp_path, raw[~raw["perturbation"].isin(dropped)])
    ceiling, message = _single_warning(path, pair)
    assert ceiling.perturbations == pair.perturbations
    for perturbation in dropped:
        assert np.isnan(_values(ceiling)[ceiling.perturbations.index(perturbation)]).all()
    kept = [i for i, p in enumerate(pair.perturbations) if p not in dropped]
    np.testing.assert_array_equal(
        _values(ceiling)[kept], _values(read_ceiling(CEILING_CSV, pair))[kept]
    )
    assert ceiling.n_available == dict.fromkeys(pair.metrics, N_PERTURBATIONS - 3)
    assert ceiling.missing_metrics == ()
    assert "3 of 24" in message
    assert "no ceiling at all" not in message


def test_read_ceiling_single_nan_cell(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    raw.loc[raw["perturbation"] == "G0005", "roc_auc"] = np.nan
    path = _write(tmp_path, raw)
    ceiling, message = _single_warning(path, pair)
    assert ceiling.missing_metrics == ()
    assert ceiling.n_available["roc_auc"] == N_PERTURBATIONS - 1
    assert all(n == N_PERTURBATIONS for m, n in ceiling.n_available.items() if m != "roc_auc")
    assert np.isnan(
        _values(ceiling)[ceiling.perturbations.index("G0005"), ceiling.metrics.index("roc_auc")]
    )
    assert "1 metric has a ceiling for only some perturbations" in message
    assert "no ceiling at all" not in message
    assert "no ceiling row" not in message


def test_read_ceiling_empty_field_is_nan(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    raw.loc[raw["perturbation"] == "G0001", "de_direction_match"] = np.nan
    path = tmp_path / "ceiling_results.csv"
    raw.to_csv(path, index=False)  # NaN written as an empty field (polars null)
    ceiling, _ = _single_warning(path, pair)
    assert ceiling.n_available["de_direction_match"] == N_PERTURBATIONS - 1


def test_read_ceiling_coverage(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw().drop(columns=["mse"])
    raw.loc[raw["perturbation"].isin(["G0000", "G0001"]), "pearson_delta"] = np.nan
    ceiling, message = _single_warning(_write(tmp_path, raw), pair)
    assert "1 of 28 metrics" in message
    assert "1 metric has a ceiling for only some perturbations" in message
    coverage = ceiling.coverage()
    assert list(coverage.columns) == ["metric", "n_perturbations", "n_with_ceiling", "has_ceiling"]
    assert list(coverage["metric"]) == list(pair.metrics)
    assert (coverage["n_perturbations"] == N_PERTURBATIONS).all()
    by_metric = coverage.set_index("metric")
    assert by_metric.loc["mse", "n_with_ceiling"] == 0
    assert not by_metric.loc["mse", "has_ceiling"]
    assert by_metric.loc["pearson_delta", "n_with_ceiling"] == N_PERTURBATIONS - 2
    assert by_metric.loc["pearson_delta", "has_ceiling"]
    others = by_metric.drop(index=["mse", "pearson_delta"])
    assert (others["n_with_ceiling"] == N_PERTURBATIONS).all()
    assert others["has_ceiling"].all()
    assert coverage["has_ceiling"].dtype == bool


# --------------------------------------------------------------------------------------------
# wrong or malformed files
# --------------------------------------------------------------------------------------------


def test_read_ceiling_no_shared_perturbation(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    raw["perturbation"] = "X" + raw["perturbation"]
    with pytest.raises(SchemaError, match="perturbation"):
        read_ceiling(_write(tmp_path, raw), pair)


def test_read_ceiling_no_shared_metric(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw()
    raw.columns = pd.Index(["perturbation", *[f"other_{c}" for c in raw.columns[1:]]])
    with pytest.raises(SchemaError, match="metric"):
        read_ceiling(_write(tmp_path, raw), pair)


def test_read_ceiling_malformed_file(tmp_path: Path, pair: PairedScores) -> None:
    raw = _raw().rename(columns={"perturbation": "gene"})
    path = _write(tmp_path, raw)
    with pytest.raises(SchemaError, match="no 'perturbation' column") as error:
        read_ceiling(path, pair)
    assert "ceiling" in str(error.value)


def test_read_ceiling_does_not_read_agg_file(tmp_path: Path, pair: PairedScores) -> None:
    # The aggregate file has no perturbation column, so passing it by mistake is an error.
    with pytest.raises(SchemaError):
        read_ceiling(FIXTURES / "real" / "agg_ceiling_results.csv", pair)


# --------------------------------------------------------------------------------------------
# CeilingScores
# --------------------------------------------------------------------------------------------


def test_ceiling_scores_values_read_only(pair: PairedScores) -> None:
    ceiling = read_ceiling(CEILING_CSV, pair)
    assert not _values(ceiling).flags.writeable
    with pytest.raises(ValueError):
        _values(ceiling)[0, 0] = 1.0


def test_ceiling_scores_copies_and_validates() -> None:
    values = np.zeros((2, 3))
    ceiling = CeilingScores(("p1", "p2"), ("m1", "m2", "m3"), values)
    values[0, 0] = 5.0
    assert _values(ceiling)[0, 0] == 0.0
    with pytest.raises(ValueError, match="shape"):
        CeilingScores(("p1",), ("m1", "m2", "m3"), values)
    with pytest.raises(ValueError, match="unique"):
        CeilingScores(("p1", "p1"), ("m1", "m2", "m3"), values)
    with pytest.raises(AttributeError):
        ceiling.metrics = ("x",)  # type: ignore[misc]


def test_ceiling_scores_equality_treats_nan_as_equal() -> None:
    values = np.array([[np.nan, 1.0]])
    first = CeilingScores(("p",), ("m1", "m2"), values)
    assert first == CeilingScores(("p",), ("m1", "m2"), values.copy())
    assert first != CeilingScores(("p",), ("m1", "m2"), np.array([[np.nan, 2.0]]))
    assert first != CeilingScores(("q",), ("m1", "m2"), values)
    assert first.missing_metrics == ("m1",)
    assert first.n_available == {"m1": 0, "m2": 1}
    with pytest.raises(TypeError):
        hash(first)


def test_public_exports() -> None:
    for name in ("read_ceiling", "CeilingScores", "CeilingWarning"):
        assert name in perturbstats.__all__
        assert name in perturbstats.io.__all__
    assert issubclass(CeilingWarning, UserWarning)
