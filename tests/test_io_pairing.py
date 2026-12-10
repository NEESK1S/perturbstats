"""Tests for reading and pairing two models' cell-eval score tables (checklist item IO-02).

The fixtures under tests/fixtures/cell_eval/ are real cell-eval 0.8.2 output (item IO-01); the
file layout is documented in docs/cell-eval-schema.md.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import perturbstats
from _exact_csv import read_csv_exact
from perturbstats import PairedScores, PairingWarning, SchemaError, read_pair, read_scores

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
N_PERTURBATIONS = 24
N_METRICS = 28


def _raw(path: Path) -> pd.DataFrame:
    """The fixture exactly as pandas reads it, for comparing against the reader."""
    return read_csv_exact(path, dtype={"perturbation": str})


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------------
# read_scores
# --------------------------------------------------------------------------------------------


def test_read_scores_fixture_shape_index_and_dtypes() -> None:
    scores = read_scores(A_CSV)
    raw = _raw(A_CSV)
    assert scores.shape == (N_PERTURBATIONS, N_METRICS)
    assert scores.index.name == "perturbation"
    assert all(isinstance(p, str) for p in scores.index)
    assert list(scores.index) == list(raw["perturbation"])
    assert list(scores.columns) == list(raw.columns[1:])  # file order
    assert all(dtype == np.float64 for dtype in scores.dtypes)
    assert scores.loc["G0000", "pearson_delta"] == 0.8722168207168579
    assert scores.loc["G0000", "de_nsig_counts_real"] == 46.0


def test_read_scores_accepts_str_path() -> None:
    pd.testing.assert_frame_equal(read_scores(str(A_CSV)), read_scores(A_CSV))


def test_read_scores_dataframe_input_is_copied() -> None:
    raw = _raw(A_CSV)
    scores = read_scores(raw)
    pd.testing.assert_frame_equal(scores, read_scores(A_CSV))
    scores.iloc[0, 0] = -99.0
    assert raw.iloc[0, 1] != -99.0


def test_read_scores_accepts_its_own_output() -> None:
    scores = read_scores(A_CSV)
    pd.testing.assert_frame_equal(read_scores(scores), scores)


def test_read_scores_keeps_empty_and_nan_text_as_nan(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1,m2\nP1,,0.5\nP2,NaN,0.25\nP3,1.0,0.75\n")
    scores = read_scores(path)
    assert scores.shape == (3, 2)
    assert np.isnan(scores.loc["P1", "m1"])
    assert np.isnan(scores.loc["P2", "m1"])
    assert scores.loc["P3", "m1"] == 1.0
    assert scores["m1"].dtype == np.float64


def test_read_scores_perturbation_ids_are_strings(tmp_path: Path) -> None:
    # ids that look like numbers or like pandas NA markers must stay exactly as written
    path = _write(tmp_path, "r.csv", "perturbation,m1\n001,1.0\nNA,2.0\nnan,3.0\n")
    scores = read_scores(path)
    assert list(scores.index) == ["001", "NA", "nan"]


def test_read_scores_missing_perturbation_column(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "target_gene,m1\nP1,1.0\n")
    with pytest.raises(SchemaError, match="perturbation") as info:
        read_scores(path)
    assert "r.csv" in str(info.value)
    assert "target_gene" in str(info.value)  # columns found


def test_read_scores_duplicate_perturbation(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1\nP1,1.0\nP2,2.0\nP1,3.0\n")
    with pytest.raises(SchemaError, match=r"[Dd]uplicate.*P1"):
        read_scores(path)


def test_read_scores_duplicate_names_at_most_five(tmp_path: Path) -> None:
    rows = "".join(f"P{i},1.0\nP{i},2.0\n" for i in range(8))
    path = _write(tmp_path, "r.csv", "perturbation,m1\n" + rows)
    with pytest.raises(SchemaError) as info:
        read_scores(path)
    message = str(info.value)
    assert "P4" in message
    assert "P5" not in message
    assert "8" in message  # how many in total


def test_read_scores_missing_perturbation_id(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1\nP1,1.0\n,2.0\n")
    with pytest.raises(SchemaError, match=r"[Mm]issing perturbation id"):
        read_scores(path)


def test_read_scores_missing_perturbation_id_in_dataframe() -> None:
    frame = pd.DataFrame({"perturbation": ["P1", None], "m1": [1.0, 2.0]})
    with pytest.raises(SchemaError, match=r"[Mm]issing perturbation id"):
        read_scores(frame)


def test_read_scores_no_metric_columns(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation\nP1\nP2\n")
    with pytest.raises(SchemaError, match="no metric columns"):
        read_scores(path)


def test_read_scores_non_numeric_metric(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1,m2\nP1,1.0,high\nP2,2.0,0.5\n")
    with pytest.raises(SchemaError, match=r"m2.*not numeric|not numeric.*m2") as info:
        read_scores(path)
    assert "high" in str(info.value)


def test_read_scores_non_numeric_metric_in_dataframe() -> None:
    frame = pd.DataFrame({"perturbation": ["P1", "P2"], "m1": [True, False]})
    with pytest.raises(SchemaError, match="m1"):
        read_scores(frame)


def test_read_scores_infinite_value(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1,m2\nP1,1.0,inf\nP2,2.0,0.5\n")
    with pytest.raises(SchemaError, match=r"[Ii]nfinite.*m2"):
        read_scores(path)


def test_read_scores_duplicate_metric_column(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1,m1\nP1,1.0,2.0\n")
    with pytest.raises(SchemaError, match=r"[Dd]uplicate column.*m1"):
        read_scores(path)


def test_read_scores_empty_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "")
    with pytest.raises(SchemaError, match=r"r\.csv"):
        read_scores(path)


def test_read_scores_header_only(tmp_path: Path) -> None:
    path = _write(tmp_path, "r.csv", "perturbation,m1\n")
    with pytest.raises(SchemaError, match="no perturbation rows"):
        read_scores(path)


def test_schema_error_is_value_error() -> None:
    assert issubclass(SchemaError, ValueError)
    assert issubclass(PairingWarning, UserWarning)


# --------------------------------------------------------------------------------------------
# read_pair on the fixtures
# --------------------------------------------------------------------------------------------


def test_read_pair_fixtures() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # matching files: no warning at all
        paired = read_pair(A_CSV, B_CSV)
    raw_a, raw_b = _raw(A_CSV), _raw(B_CSV)
    assert isinstance(paired, PairedScores)
    assert paired.n_perturbations == N_PERTURBATIONS
    assert paired.n_metrics == N_METRICS
    assert paired.a.shape == paired.b.shape == (N_PERTURBATIONS, N_METRICS)
    assert paired.a.dtype == paired.b.dtype == np.float64
    assert paired.perturbations == tuple(sorted(raw_a["perturbation"]))
    assert paired.metrics == tuple(raw_a.columns[1:])

    i = paired.perturbations.index("G0007")
    j = paired.metrics.index("pearson_delta")
    expected_a = raw_a.loc[raw_a["perturbation"] == "G0007", "pearson_delta"].item()
    expected_b = raw_b.loc[raw_b["perturbation"] == "G0007", "pearson_delta"].item()
    assert paired.a[i, j] == expected_a
    assert paired.b[i, j] == expected_b
    assert paired.a[i, j] != paired.b[i, j]

    # the whole table, cell by cell
    a_indexed = raw_a.set_index("perturbation")
    b_indexed = raw_b.set_index("perturbation")
    np.testing.assert_array_equal(
        paired.a, a_indexed.loc[list(paired.perturbations), list(paired.metrics)].to_numpy()
    )
    np.testing.assert_array_equal(
        paired.b, b_indexed.loc[list(paired.perturbations), list(paired.metrics)].to_numpy()
    )


def test_read_pair_shuffled_rows_and_columns_give_identical_result(tmp_path: Path) -> None:
    baseline = read_pair(A_CSV, B_CSV)
    raw_b = _raw(B_CSV)
    rng = np.random.default_rng(0)
    metric_order = list(rng.permutation(list(raw_b.columns[1:])))
    shuffled = raw_b.iloc[rng.permutation(len(raw_b))][["perturbation", *metric_order]]
    path = tmp_path / "results.csv"
    shuffled.to_csv(path, index=False)

    for b_source in (path, shuffled):
        paired = read_pair(A_CSV, b_source)
        assert paired.perturbations == baseline.perturbations
        assert paired.metrics == baseline.metrics  # A's column order
        np.testing.assert_array_equal(paired.a, baseline.a)
        np.testing.assert_array_equal(paired.b, baseline.b)
        assert paired == baseline


def test_read_pair_shuffled_rows_in_a_sorts_perturbations() -> None:
    raw_a = _raw(A_CSV)
    shuffled = raw_a.iloc[::-1]
    paired = read_pair(shuffled, B_CSV)
    assert paired == read_pair(A_CSV, B_CSV)
    assert list(paired.perturbations) == sorted(paired.perturbations)


def test_read_pair_dataframe_inputs() -> None:
    paired = read_pair(_raw(A_CSV), _raw(B_CSV))
    assert paired == read_pair(A_CSV, B_CSV)
    paired_from_scores = read_pair(read_scores(A_CSV), read_scores(B_CSV))
    assert paired_from_scores == paired


# --------------------------------------------------------------------------------------------
# read_pair: perturbations in only one file
# --------------------------------------------------------------------------------------------


def test_read_pair_drops_unshared_perturbations_with_one_warning() -> None:
    raw_a, raw_b = _raw(A_CSV), _raw(B_CSV)
    only_b = {"G0003"}
    only_a = {"G0010", "G0020"}
    a = raw_a[~raw_a["perturbation"].isin(only_b)]
    b = raw_b[~raw_b["perturbation"].isin(only_a)]
    message = (
        r"Dropped 3 perturbation\(s\) found in only one file \(2 only in A, 1 only in B\); "
        r"21 paired perturbations remain\."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paired = read_pair(a, b)
    pairing = [w for w in caught if issubclass(w.category, PairingWarning)]
    assert len(pairing) == 1
    assert len(caught) == 1

    with pytest.warns(PairingWarning, match=message):
        paired = read_pair(a, b)
    assert paired.n_perturbations == 21
    assert not (set(paired.perturbations) & (only_a | only_b))
    # remaining rows still hold the right values
    full = read_pair(A_CSV, B_CSV)
    keep = [full.perturbations.index(p) for p in paired.perturbations]
    np.testing.assert_array_equal(paired.a, full.a[keep])
    np.testing.assert_array_equal(paired.b, full.b[keep])


def test_read_pair_warning_only_in_b(tmp_path: Path) -> None:
    a = _write(tmp_path, "a.csv", "perturbation,m1\nP1,1.0\nP2,2.0\n")
    b = _write(tmp_path, "b.csv", "perturbation,m1\nP1,1.5\nP2,2.5\nP3,3.5\n")
    with pytest.warns(
        PairingWarning,
        match=r"Dropped 1 perturbation\(s\) .*\(0 only in A, 1 only in B\); "
        r"2 paired perturbations remain",
    ):
        paired = read_pair(a, b)
    assert paired.perturbations == ("P1", "P2")


def test_read_pair_no_shared_perturbations(tmp_path: Path) -> None:
    a = _write(tmp_path, "a.csv", "perturbation,m1\nP1,1.0\n")
    b = _write(tmp_path, "b.csv", "perturbation,m1\nQ1,1.0\n")
    with pytest.raises(SchemaError, match=r"[Nn]o perturbation"):
        read_pair(a, b)


# --------------------------------------------------------------------------------------------
# read_pair: metric sets
# --------------------------------------------------------------------------------------------


def test_read_pair_mismatched_metrics_names_missing_metric() -> None:
    b = _raw(B_CSV).drop(columns=["pr_auc"])  # cell-eval silently omits a metric that errored
    with pytest.raises(SchemaError, match="pr_auc") as info:
        read_pair(A_CSV, b)
    message = str(info.value)
    assert "only in A" in message
    assert "only in B" in message


def test_read_pair_mismatched_metrics_both_sides(tmp_path: Path) -> None:
    a = _write(tmp_path, "a.csv", "perturbation,m1,m2\nP1,1.0,2.0\n")
    b = _write(tmp_path, "b.csv", "perturbation,m1,m3\nP1,1.0,2.0\n")
    with pytest.raises(SchemaError, match=r"only in A: m2.*only in B: m3"):
        read_pair(a, b)


# --------------------------------------------------------------------------------------------
# read_pair: missing values and immutability
# --------------------------------------------------------------------------------------------


def test_read_pair_preserves_nan(tmp_path: Path) -> None:
    a = _write(tmp_path, "a.csv", "perturbation,m1,m2\nP1,,0.5\nP2,NaN,0.25\nP3,1.0,0.75\n")
    b = _write(tmp_path, "b.csv", "perturbation,m2,m1\nP3,0.7,2.0\nP2,NaN,3.0\nP1,0.1,\n")
    paired = read_pair(a, b)
    assert paired.perturbations == ("P1", "P2", "P3")
    assert paired.metrics == ("m1", "m2")
    np.testing.assert_array_equal(paired.a, [[np.nan, 0.5], [np.nan, 0.25], [1.0, 0.75]])
    np.testing.assert_array_equal(paired.b, [[np.nan, 0.1], [3.0, np.nan], [2.0, 0.7]])


def test_paired_scores_arrays_are_read_only() -> None:
    paired = read_pair(A_CSV, B_CSV)
    assert not paired.a.flags.writeable
    assert not paired.b.flags.writeable
    with pytest.raises(ValueError):
        paired.a[0, 0] = 1.0
    with pytest.raises(AttributeError):
        paired.a = np.zeros((1, 1))  # type: ignore[misc]


def test_paired_scores_copies_input_arrays() -> None:
    a = np.array([[1.0, 2.0]])
    b = np.array([[3.0, 4.0]])
    paired = PairedScores(perturbations=("P1",), metrics=("m1", "m2"), a=a, b=b)
    a[0, 0] = 99.0
    assert paired.a[0, 0] == 1.0
    assert a.flags.writeable  # the caller's array is untouched


def test_paired_scores_validates_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        PairedScores(
            perturbations=("P1", "P2"),
            metrics=("m1",),
            a=np.zeros((2, 1)),
            b=np.zeros((1, 2)),
        )
    with pytest.raises(ValueError, match="shape"):
        PairedScores(perturbations=("P1",), metrics=("m1",), a=np.zeros(1), b=np.zeros(1))


def test_paired_scores_to_frame() -> None:
    paired = read_pair(A_CSV, B_CSV)
    tidy = paired.to_frame()
    assert list(tidy.columns) == ["perturbation", "metric", "a", "b"]
    assert len(tidy) == N_PERTURBATIONS * N_METRICS
    row = tidy[(tidy["perturbation"] == "G0007") & (tidy["metric"] == "pearson_delta")]
    i = paired.perturbations.index("G0007")
    j = paired.metrics.index("pearson_delta")
    assert row["a"].item() == paired.a[i, j]
    assert row["b"].item() == paired.b[i, j]


def test_public_exports() -> None:
    for name in ("read_scores", "read_pair", "PairedScores", "SchemaError", "PairingWarning"):
        assert name in perturbstats.__all__
        assert hasattr(perturbstats, name)
