"""Checks on the cell-eval fixture files and docs/cell-eval-schema.md (checklist item IO-01).

The fixtures under tests/fixtures/cell_eval/ are real cell-eval 0.8.2 output on synthetic data,
made by scripts/make_cell_eval_fixtures.py. These tests only need pandas and pytest.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "cell_eval"
SCHEMA_DOC = REPO_ROOT / "docs" / "cell-eval-schema.md"

FIXTURE_FILES = [
    FIXTURES / "modelA" / "results.csv",
    FIXTURES / "modelA" / "agg_results.csv",
    FIXTURES / "modelB" / "results.csv",
    FIXTURES / "modelB" / "agg_results.csv",
    FIXTURES / "real" / "ceiling_results.csv",
    FIXTURES / "real" / "agg_ceiling_results.csv",
]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=lambda p: str(p.relative_to(FIXTURES)))
def test_fixture_file_exists_and_parses(path: Path) -> None:
    assert path.is_file(), f"missing fixture {path}"
    frame = _read(path)
    assert frame.shape[0] > 0
    assert frame.shape[1] > 1


def test_model_results_have_identical_columns_and_perturbations() -> None:
    a = _read(FIXTURES / "modelA" / "results.csv")
    b = _read(FIXTURES / "modelB" / "results.csv")
    assert list(a.columns) == list(b.columns)
    assert "perturbation" in a.columns
    assert a["perturbation"].is_unique
    assert b["perturbation"].is_unique
    assert set(a["perturbation"]) == set(b["perturbation"])


def test_model_results_differ_between_models() -> None:
    a = _read(FIXTURES / "modelA" / "results.csv").set_index("perturbation").sort_index()
    b = _read(FIXTURES / "modelB" / "results.csv").set_index("perturbation").sort_index()
    assert not a["pearson_delta"].equals(b["pearson_delta"])


def _documented_columns() -> str:
    return SCHEMA_DOC.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "path",
    [FIXTURES / "modelA" / "results.csv", FIXTURES / "real" / "ceiling_results.csv"],
    ids=["results.csv", "ceiling_results.csv"],
)
def test_every_column_is_documented_in_backticks(path: Path) -> None:
    doc = _documented_columns()
    columns = list(_read(path).columns)
    missing = [c for c in columns if f"`{c}`" not in doc]
    assert not missing, f"columns of {path.name} not in backticks in {SCHEMA_DOC.name}: {missing}"


def test_doc_records_cell_eval_version() -> None:
    assert "0.8.2" in _documented_columns()
