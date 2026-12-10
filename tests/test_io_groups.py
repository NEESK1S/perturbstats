"""Tests for the optional grouping input, e.g. donor (checklist item IO-05).

cell-eval's own files have no group column; the grouping comes either from an extra text column
of the score tables (``group_col``) or from a separate mapping of perturbation id to group label
(``groups``). See SPEC.md section 3.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _exact_csv import read_csv_exact
from perturbstats import (
    CeilingWarning,
    PairedScores,
    PairingWarning,
    SchemaError,
    read_ceiling,
    read_pair,
    read_scores,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
CEILING_CSV = FIXTURES / "real" / "ceiling_results.csv"
N_PERTURBATIONS = 24
N_DONORS = 4


def _raw(path: Path) -> pd.DataFrame:
    return read_csv_exact(path, dtype={"perturbation": str})


def _donor_of(perturbation: str) -> str:
    return f"D{int(perturbation[1:]) % N_DONORS:02d}"


def _with_donor(path: Path, position: int | None = None) -> pd.DataFrame:
    """The fixture with a text ``donor`` column (last, or at ``position``)."""
    frame = _raw(path)
    donors = [_donor_of(p) for p in frame["perturbation"]]
    if position is None:
        frame["donor"] = donors
    else:
        frame.insert(position, "donor", donors)
    return frame


def _toy(rows: dict[str, tuple[object, float]], group_col: str = "donor") -> pd.DataFrame:
    """A tiny score table: perturbation id -> (group label, score of metric ``m1``)."""
    return pd.DataFrame(
        {
            "perturbation": list(rows),
            group_col: [label for label, _ in rows.values()],
            "m1": [score for _, score in rows.values()],
            "m2": [score * 2 for _, score in rows.values()],
        }
    )


def _scores_only(frame: pd.DataFrame, group_col: str = "donor") -> pd.DataFrame:
    return frame.drop(columns=[group_col])


def _read_pair_quietly(*args: object, **kwargs: object) -> PairedScores:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PairingWarning)
        return read_pair(*args, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# group column inside the score tables
# --------------------------------------------------------------------------------------------


def test_group_column_in_both_tables() -> None:
    a = _with_donor(A_CSV, position=1)
    b = _with_donor(B_CSV)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PairingWarning)
        grouped = read_pair(a, b, group_col="donor")
    plain = read_pair(A_CSV, B_CSV)

    assert plain.groups is None
    assert plain.n_groups is None
    assert grouped.groups is not None
    assert grouped.groups == tuple(_donor_of(p) for p in grouped.perturbations)
    assert grouped.n_groups == N_DONORS
    assert "donor" not in grouped.metrics
    assert grouped.metrics == plain.metrics
    assert grouped.perturbations == plain.perturbations
    np.testing.assert_array_equal(grouped.a, plain.a)
    np.testing.assert_array_equal(grouped.b, plain.b)


def test_groups_follow_sorted_perturbations() -> None:
    a = _toy({"P3": ("x", 0.3), "P1": ("y", 0.1), "P2": ("x", 0.2)})
    b = _toy({"P2": ("x", 0.5), "P3": ("x", 0.6), "P1": ("y", 0.4)})
    pair = read_pair(a, b, group_col="donor")
    assert pair.perturbations == ("P1", "P2", "P3")
    assert pair.groups == ("y", "x", "x")
    assert pair.n_groups == 2
    assert pair.metrics == ("m1", "m2")
    np.testing.assert_array_equal(pair.a[:, 0], [0.1, 0.2, 0.3])


def test_group_column_only_in_a() -> None:
    a = _with_donor(A_CSV)
    pair = read_pair(a, B_CSV, group_col="donor")
    assert pair.groups == tuple(_donor_of(p) for p in pair.perturbations)
    assert pair == read_pair(a, _with_donor(B_CSV), group_col="donor")


def test_group_column_only_in_b() -> None:
    b = _with_donor(B_CSV)
    pair = read_pair(A_CSV, b, group_col="donor")
    assert pair.groups == tuple(_donor_of(p) for p in pair.perturbations)
    assert pair.n_groups == N_DONORS


def test_group_column_in_neither_table() -> None:
    with pytest.raises(SchemaError, match=r"'donor'") as info:
        read_pair(A_CSV, B_CSV, group_col="donor")
    message = str(info.value)
    assert "columns found" in message
    assert "perturbation" in message


def test_group_labels_disagree_between_tables() -> None:
    a = _with_donor(A_CSV)
    b = _with_donor(B_CSV)
    flipped = ["G0003", "G0007", "G0011", "G0013", "G0017", "G0019", "G0021"]
    b.loc[b["perturbation"].isin(flipped), "donor"] = "D99"
    with pytest.raises(SchemaError, match="disagree") as info:
        read_pair(a, b, group_col="donor")
    message = str(info.value)
    assert "7 of 24" in message
    assert "G0003, G0007, G0011, G0013, G0017, ..." in message
    assert "G0019" not in message


def test_label_disagreement_only_on_unpaired_row_is_ignored() -> None:
    a = _toy({"P1": ("x", 0.1), "P2": ("y", 0.2), "P3": ("x", 0.3)})
    b = _toy({"P1": ("x", 0.4), "P2": ("y", 0.5), "P4": ("z", 0.6)})
    with pytest.warns(PairingWarning, match="2 paired perturbations remain"):
        pair = read_pair(a, b, group_col="donor")
    assert pair.groups == ("x", "y")


@pytest.mark.parametrize("missing", ["", "   ", None, np.nan])
def test_paired_rows_without_group_raise(missing: object) -> None:
    a = _toy({"P1": ("x", 0.1), "P2": (missing, 0.2), "P3": ("y", 0.3), "P4": (missing, 0.4)})
    b = _scores_only(_toy({"P1": ("x", 0.5), "P2": ("x", 0.6), "P3": ("y", 0.7), "P4": ("", 1)}))
    with pytest.raises(SchemaError, match="no group") as info:
        read_pair(a, b, group_col="donor")
    message = str(info.value)
    assert "2 of 4 paired perturbations" in message
    assert "P2, P4" in message
    assert "'donor'" in message


def test_missing_group_in_csv_file(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("perturbation,donor,m1\nP1,D1,0.1\nP2,,0.2\nP3,  ,0.3\nP4,NaN,0.4\n")
    b.write_text("perturbation,m1\nP1,0.5\nP2,0.6\nP3,0.7\nP4,0.8\n")
    with pytest.raises(SchemaError, match=r"2 of 4 paired perturbations") as info:
        read_pair(a, b, group_col="donor")
    assert "P2, P3" in str(info.value)


def test_more_than_five_rows_without_group_are_truncated() -> None:
    a = _with_donor(A_CSV)
    a.loc[a.index[:8], "donor"] = ""
    with pytest.raises(SchemaError, match=r"8 of 24 paired perturbations") as info:
        read_pair(a, B_CSV, group_col="donor")
    assert "G0000, G0001, G0002, G0003, G0004, ..." in str(info.value)


def test_row_without_group_dropped_by_pairing_does_not_raise() -> None:
    a = _toy({"P1": ("x", 0.1), "P2": ("y", 0.2), "P9": ("", 0.9)})
    b = _toy({"P1": ("x", 0.4), "P2": ("y", 0.5), "P8": (None, 0.8)})
    with pytest.warns(PairingWarning, match=r"Dropped 2 perturbation\(s\)"):
        pair = read_pair(a, b, group_col="donor")
    assert pair.perturbations == ("P1", "P2")
    assert pair.groups == ("x", "y")


def test_numeric_group_labels_become_strings() -> None:
    a = _toy({"P1": (3, 0.1), "P2": (12, 0.2), "P3": (3, 0.3)})
    b = _toy({"P1": (3, 0.4), "P2": (12, 0.5), "P3": (3, 0.6)})
    pair = read_pair(a, b, group_col="donor")
    assert pair.groups == ("3", "12", "3")
    assert pair.n_groups == 2


def test_group_labels_are_stripped_and_kept_as_written(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    a.write_text("perturbation,donor,m1,m2\nP1, D03 ,0.1,1\nP2,003,0.2,1\nP3,d03,0.3,1\n")
    b = _scores_only(_toy({"P1": ("", 0.4), "P2": ("", 0.5), "P3": ("", 0.6)}))
    pair = read_pair(a, b, group_col="donor")
    assert pair.groups == ("D03", "003", "d03")
    assert pair.n_groups == 3


def test_group_col_perturbation_is_rejected() -> None:
    with pytest.raises(ValueError, match="perturbation"):
        read_pair(A_CSV, B_CSV, group_col="perturbation")


def test_pairing_warning_still_raised_with_grouping() -> None:
    a = _with_donor(A_CSV)
    b = _with_donor(B_CSV).iloc[:20]
    with pytest.warns(PairingWarning, match=r"4 only in A, 0 only in B"):
        pair = read_pair(a, b, group_col="donor")
    assert pair.n_perturbations == 20
    assert pair.groups is not None
    assert len(pair.groups) == 20


# --------------------------------------------------------------------------------------------
# separate group source
# --------------------------------------------------------------------------------------------


def test_groups_from_mapping() -> None:
    mapping = {f"G{i:04d}": _donor_of(f"G{i:04d}") for i in range(N_PERTURBATIONS)}
    pair = read_pair(A_CSV, B_CSV, groups=mapping)
    assert pair.groups == tuple(_donor_of(p) for p in pair.perturbations)
    assert pair.n_groups == N_DONORS
    assert pair.metrics == read_pair(A_CSV, B_CSV).metrics


def test_groups_from_two_column_dataframe_without_group_col() -> None:
    table = pd.DataFrame({"perturbation": ["P1", "P2", "P3"], "batch": ["b1", "b2", "b1"]})
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2), "P3": ("", 0.3)}))
    pair = read_pair(a, a, groups=table)
    assert pair.groups == ("b1", "b2", "b1")


def test_groups_from_wide_dataframe_with_group_col() -> None:
    table = pd.DataFrame(
        {
            "perturbation": ["P1", "P2", "P3"],
            "cytokine": ["IL2", "IL2", "IFNG"],
            "donor": ["D01", "D02", "D01"],
        }
    )
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2), "P3": ("", 0.3)}))
    pair = read_pair(a, a, group_col="donor", groups=table)
    assert pair.groups == ("D01", "D02", "D01")


def test_groups_from_wide_dataframe_without_group_col_raises() -> None:
    table = pd.DataFrame(
        {"perturbation": ["P1"], "cytokine": ["IL2"], "donor": ["D01"]},
    )
    a = _scores_only(_toy({"P1": ("", 0.1)}))
    with pytest.raises(SchemaError, match="group_col") as info:
        read_pair(a, a, groups=table)
    assert "cytokine" in str(info.value)
    assert "donor" in str(info.value)


def test_groups_table_without_named_column_raises() -> None:
    table = pd.DataFrame({"perturbation": ["P1"], "batch": ["b1"]})
    a = _scores_only(_toy({"P1": ("", 0.1)}))
    with pytest.raises(SchemaError, match=r"'donor'"):
        read_pair(a, a, group_col="donor", groups=table)


def test_groups_table_without_perturbation_column_raises() -> None:
    table = pd.DataFrame({"id": ["P1"], "donor": ["D01"]})
    a = _scores_only(_toy({"P1": ("", 0.1)}))
    with pytest.raises(SchemaError, match="perturbation"):
        read_pair(a, a, groups=table)


def test_groups_from_csv_path(tmp_path: Path) -> None:
    path = tmp_path / "donors.csv"
    path.write_text("perturbation,donor\nP3,7\nP1,D01\nP2,D02\nP4,D04\n")
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2), "P3": ("", 0.3)}))
    pair = read_pair(a, a, groups=path)
    assert pair.groups == ("D01", "D02", "7")
    assert read_pair(a, a, groups=str(path)) == pair


def test_groups_table_duplicate_ids_raise(tmp_path: Path) -> None:
    path = tmp_path / "donors.csv"
    path.write_text("perturbation,donor\nP1,D01\nP2,D02\nP1,D03\n")
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2)}))
    with pytest.raises(SchemaError, match="duplicate") as info:
        read_pair(a, a, groups=path)
    assert "P1" in str(info.value)


def test_paired_perturbation_missing_from_mapping_raises() -> None:
    mapping = {f"G{i:04d}": "D01" for i in range(N_PERTURBATIONS) if i not in (5, 9)}
    with pytest.raises(SchemaError, match=r"2 of 24 paired perturbations") as info:
        read_pair(A_CSV, B_CSV, groups=mapping)
    message = str(info.value)
    assert "G0005, G0009" in message
    assert "mapping" in message


def test_empty_label_in_mapping_counts_as_no_group() -> None:
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2)}))
    with pytest.raises(SchemaError, match=r"1 of 2 paired perturbations"):
        read_pair(a, a, groups={"P1": "D01", "P2": "  "})


def test_extra_ids_in_group_source_are_ignored() -> None:
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2)}))
    pair = read_pair(a, a, groups={"P1": "D01", "P2": "D02", "P3": "D03", "P4": ""})
    assert pair.groups == ("D01", "D02")
    assert pair.n_groups == 2


def test_separate_groups_override_group_column_in_scores() -> None:
    a = _with_donor(A_CSV)
    b = _raw(B_CSV)
    mapping = dict.fromkeys(a["perturbation"], "same")
    pair = read_pair(a, b, group_col="donor", groups=mapping)
    assert "donor" not in pair.metrics
    assert pair.groups == ("same",) * N_PERTURBATIONS
    assert pair.n_groups == 1


def test_group_column_in_scores_not_required_with_separate_groups() -> None:
    table = pd.DataFrame({"perturbation": ["P1", "P2"], "donor": ["D1", "D2"]})
    a = _scores_only(_toy({"P1": ("", 0.1), "P2": ("", 0.2)}))
    pair = read_pair(a, a, group_col="donor", groups=table)
    assert pair.groups == ("D1", "D2")


# --------------------------------------------------------------------------------------------
# no grouping requested: behaviour unchanged
# --------------------------------------------------------------------------------------------


def test_text_column_without_grouping_is_still_not_numeric() -> None:
    a = _with_donor(A_CSV)
    with pytest.raises(SchemaError, match=r"metric column 'donor' is not numeric"):
        read_pair(a, B_CSV)
    with pytest.raises(SchemaError, match=r"metric column 'donor' is not numeric"):
        read_scores(a)


def test_no_grouping_gives_none() -> None:
    pair = read_pair(A_CSV, B_CSV)
    assert pair.groups is None
    assert pair.n_groups is None
    assert "group" not in pair.to_frame().columns


# --------------------------------------------------------------------------------------------
# read_scores and read_ceiling
# --------------------------------------------------------------------------------------------


def test_read_scores_drops_group_column() -> None:
    scores = read_scores(_with_donor(A_CSV, position=3), group_col="donor")
    pd.testing.assert_frame_equal(scores, read_scores(A_CSV))


def test_read_scores_missing_group_column_raises() -> None:
    with pytest.raises(SchemaError, match=r"'donor'"):
        read_scores(A_CSV, group_col="donor")


def test_read_scores_group_col_perturbation_rejected() -> None:
    with pytest.raises(ValueError, match="perturbation"):
        read_scores(A_CSV, group_col="perturbation")


def test_read_ceiling_ignores_group_column() -> None:
    pair = read_pair(_with_donor(A_CSV), _with_donor(B_CSV), group_col="donor")
    plain_pair = read_pair(A_CSV, B_CSV)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CeilingWarning)
        with_column = read_ceiling(_with_donor(CEILING_CSV), pair, group_col="donor")
        without_column = read_ceiling(CEILING_CSV, pair, group_col="donor")
    expected = read_ceiling(CEILING_CSV, plain_pair)
    assert with_column == expected
    assert without_column == expected


def test_read_ceiling_text_group_column_without_group_col_still_fails() -> None:
    pair = read_pair(A_CSV, B_CSV)
    with pytest.raises(SchemaError, match="not numeric"):
        read_ceiling(_with_donor(CEILING_CSV), pair)


def test_read_ceiling_does_not_define_groups() -> None:
    pair = read_pair(A_CSV, B_CSV)
    ceiling_table = _with_donor(CEILING_CSV)
    ceiling_table.loc[ceiling_table.index[0], "donor"] = ""
    with warnings.catch_warnings():
        warnings.simplefilter("error", CeilingWarning)
        ceiling = read_ceiling(ceiling_table, pair, group_col="donor")
    assert ceiling.perturbations == pair.perturbations


# --------------------------------------------------------------------------------------------
# PairedScores with groups
# --------------------------------------------------------------------------------------------


def _small(groups: tuple[str, ...] | None) -> PairedScores:
    return PairedScores(
        perturbations=("P1", "P2"),
        metrics=("m1", "m2"),
        a=np.array([[1.0, 2.0], [3.0, 4.0]]),
        b=np.array([[0.5, 1.5], [2.5, 3.5]]),
        groups=groups,
    )


def test_to_frame_has_group_column_only_when_grouped() -> None:
    plain = _small(None).to_frame()
    grouped = _small(("x", "y")).to_frame()
    assert list(plain.columns) == ["perturbation", "metric", "a", "b"]
    assert list(grouped.columns) == ["perturbation", "group", "metric", "a", "b"]
    assert list(grouped["group"]) == ["x", "x", "y", "y"]
    pd.testing.assert_frame_equal(grouped.drop(columns=["group"]), plain)


def test_equality_distinguishes_groups() -> None:
    assert _small(("x", "y")) == _small(("x", "y"))
    assert _small(("x", "y")) != _small(("x", "x"))
    assert _small(("x", "y")) != _small(None)
    assert _small(None) == _small(None)


def test_groups_list_is_stored_as_tuple() -> None:
    pair = _small(["x", "y"])  # type: ignore[arg-type]
    assert pair.groups == ("x", "y")
    assert pair.n_groups == 2


def test_groups_validation() -> None:
    with pytest.raises(ValueError, match=re.escape("2")):
        _small(("x",))
    with pytest.raises(TypeError, match="str"):
        _small(("x", 3))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        _small(("x", " "))
    with pytest.raises(ValueError, match="empty"):
        _small(("x", ""))


def test_groups_default_is_none() -> None:
    pair = PairedScores(
        perturbations=("P1",), metrics=("m1",), a=np.array([[1.0]]), b=np.array([[2.0]])
    )
    assert pair.groups is None
