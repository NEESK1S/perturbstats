"""Tests for the metric direction registry (checklist item IO-03).

The registry in perturbstats.metrics must cover every cell-eval metric column in the fixtures and
in docs/cell-eval-schema.md, agree with cell-eval's own ``best_value`` and ``SB_METRICS`` as
recorded in section 7 of that doc, and agree row for row with the section 11 table.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

import perturbstats as ps
from perturbstats.metrics import (
    METRICS,
    MetricInfo,
    UnknownMetricError,
    direction_sign,
    metric_info,
    resolve_directions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "cell_eval"
SCHEMA_DOC = REPO_ROOT / "docs" / "cell-eval-schema.md"

PER_PERTURBATION_FILES = [
    FIXTURES / "modelA" / "results.csv",
    FIXTURES / "modelB" / "results.csv",
    FIXTURES / "real" / "ceiling_results.csv",
]

RUN_LEVEL = {"de_spearman_sig", "pearson_edistance", "clustering_agreement"}


def _metric_columns(path: Path) -> list[str]:
    return [c for c in pd.read_csv(path).columns if c != "perturbation"]


def _section(heading_prefix: str) -> str:
    """Text of the section whose ``## `` heading starts with ``heading_prefix``."""
    text = SCHEMA_DOC.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.MULTILINE)
    matches = [p for p in parts if p.startswith(heading_prefix)]
    assert len(matches) == 1, f"expected one section starting {heading_prefix!r} in the doc"
    return matches[0]


def _table_rows(section: str) -> list[list[str]]:
    """Cells of every markdown table row whose first cell is a backticked name."""
    rows = []
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if re.fullmatch(r"`[^`]+`", cells[0]):
            cells[0] = cells[0].strip("`")
            rows.append(cells)
    return rows


# --- coverage of the fixtures -------------------------------------------------------------


@pytest.mark.parametrize("path", PER_PERTURBATION_FILES, ids=lambda p: str(p.relative_to(FIXTURES)))
def test_every_fixture_metric_column_has_a_direction(path: Path) -> None:
    columns = _metric_columns(path)
    assert len(columns) == 28
    # Raises UnknownMetricError naming every unregistered column if one is missing.
    directions = resolve_directions(columns)
    assert list(directions) == columns


def test_unregistered_column_makes_the_fixture_check_fail() -> None:
    columns = [*_metric_columns(PER_PERTURBATION_FILES[0]), "made_up_metric"]
    with pytest.raises(UnknownMetricError, match="made_up_metric"):
        resolve_directions(columns)


def test_registry_order_matches_fixture_column_order() -> None:
    assert list(METRICS) == _metric_columns(PER_PERTURBATION_FILES[0])


# --- agreement with the schema doc --------------------------------------------------------


def test_every_metric_in_section_7_is_registered_with_matching_best_and_sb() -> None:
    rows = _table_rows(_section("7. "))
    assert len(rows) == 28
    best_map: dict[str, float | None] = {"ONE": 1.0, "ZERO": 0.0, "NONE": None}
    problems = []
    for cells in rows:
        name, best_cell, sb_cell = cells[0], cells[4], cells[5]
        if name not in METRICS:
            problems.append(f"{name}: not in METRICS")
            continue
        info = METRICS[name]
        expected_best = best_map[best_cell.split()[0]]
        if info.best != expected_best:
            problems.append(f"{name}: best {info.best} vs doc {best_cell}")
        expected_sb = {"yes": True, "no": False}[sb_cell]
        if info.spearman_brown != expected_sb:
            problems.append(f"{name}: spearman_brown {info.spearman_brown} vs doc {sb_cell}")
    assert not problems, problems
    assert [c[0] for c in rows] == list(METRICS)


def _fmt_best(best: float | None) -> str:
    return "none" if best is None else f"{best:g}"


def test_section_11_table_matches_registry_row_for_row() -> None:
    rows = _table_rows(_section("11. "))
    expected = [
        [
            info.name,
            info.direction,
            _fmt_best(info.best),
            "yes" if info.run_level else "no",
            "yes" if info.spearman_brown else "no",
        ]
        for info in METRICS.values()
    ]
    assert rows == expected


# --- registry content -----------------------------------------------------------------------


def test_registry_has_28_entries_and_is_read_only() -> None:
    assert len(METRICS) == 28
    with pytest.raises(TypeError):
        METRICS["x"] = METRICS["mse"]  # type: ignore[index]


def test_entries_are_consistent() -> None:
    for name, info in METRICS.items():
        assert info.name == name
        assert info.description.strip()
        assert "\n" not in info.description
        expected = {1.0: "higher", 0.0: "lower", None: "none"}[info.best]
        assert info.direction == expected


def test_specific_directions() -> None:
    assert METRICS["pearson_delta"].direction == "higher"
    assert METRICS["mse"].direction == "lower"
    assert METRICS["mae_delta"].direction == "lower"
    assert METRICS["de_nsig_counts_real"].direction == "none"
    assert METRICS["de_nsig_counts_pred"].direction == "none"
    assert sum(info.spearman_brown for info in METRICS.values()) == 20


def test_metric_info_rejects_inconsistent_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        MetricInfo(
            name="x",
            direction="lower",
            best=1.0,
            run_level=False,
            spearman_brown=False,
            description="x",
        )


def test_exactly_three_run_level_metrics() -> None:
    assert {n for n, info in METRICS.items() if info.run_level} == RUN_LEVEL


@pytest.mark.parametrize("path", PER_PERTURBATION_FILES, ids=lambda p: str(p.relative_to(FIXTURES)))
def test_run_level_columns_are_constant_in_fixtures(path: Path) -> None:
    frame = pd.read_csv(path)
    for name in RUN_LEVEL:
        values = frame[name].to_numpy()
        assert len(values) > 1, name
        assert (values == values[0]).all(), name


# --- lookup and pattern rule ----------------------------------------------------------------


def test_metric_info_lookup() -> None:
    assert metric_info("mse") is METRICS["mse"]


@pytest.mark.parametrize("name", ["overlap_at_25", "precision_at_1000"])
def test_pattern_rule_for_other_k(name: str) -> None:
    info = metric_info(name)
    assert info.name == name
    assert info.direction == "higher"
    template = METRICS["overlap_at_N" if name.startswith("overlap") else "precision_at_N"]
    assert info.best == template.best
    assert info.spearman_brown == template.spearman_brown
    assert info.run_level is False
    assert resolve_directions([name]) == {name: "higher"}


def test_pattern_rule_does_not_match_non_numeric_k() -> None:
    with pytest.raises(UnknownMetricError, match="overlap_at_x"):
        metric_info("overlap_at_x")


def test_unknown_metric_error_message_mentions_override() -> None:
    with pytest.raises(UnknownMetricError) as excinfo:
        metric_info("my_score")
    message = str(excinfo.value)
    assert "my_score" in message
    assert "override" in message
    assert isinstance(excinfo.value, ValueError)


# --- overrides ------------------------------------------------------------------------------


def test_resolve_without_overrides_keeps_order() -> None:
    names = ["mse", "pearson_delta", "de_nsig_counts_real"]
    assert resolve_directions(names) == {
        "mse": "lower",
        "pearson_delta": "higher",
        "de_nsig_counts_real": "none",
    }
    assert list(resolve_directions(names)) == names


def test_override_flips_registered_metric() -> None:
    result = resolve_directions(["mse", "pearson_delta"], {"mse": "higher"})
    assert result == {"mse": "higher", "pearson_delta": "higher"}


def test_override_registers_unknown_metric() -> None:
    result = resolve_directions(["mse", "my_score"], {"my_score": "lower"})
    assert result == {"mse": "lower", "my_score": "lower"}


def test_override_with_bad_value() -> None:
    with pytest.raises(ValueError, match=r"mse.*'up'"):
        resolve_directions(["mse"], {"mse": "up"})


def test_override_key_not_in_metrics_gives_close_match_hint() -> None:
    with pytest.raises(ValueError, match="pearsn_delta") as excinfo:
        resolve_directions(["pearson_delta", "mse"], {"pearsn_delta": "lower"})
    assert "pearson_delta" in str(excinfo.value)
    assert not isinstance(excinfo.value, UnknownMetricError)


def test_several_unknown_metrics_reported_together() -> None:
    with pytest.raises(UnknownMetricError) as excinfo:
        resolve_directions(["foo_score", "mse", "bar_score"])
    message = str(excinfo.value)
    assert "foo_score" in message
    assert "bar_score" in message
    assert excinfo.value.metrics == ("foo_score", "bar_score")


# --- direction_sign and exports -------------------------------------------------------------


def test_direction_sign() -> None:
    assert direction_sign("higher") == 1
    assert direction_sign("lower") == -1
    with pytest.raises(ValueError, match="none"):
        direction_sign("none")


def test_public_exports() -> None:
    for name in [
        "METRICS",
        "MetricInfo",
        "Direction",
        "metric_info",
        "resolve_directions",
        "UnknownMetricError",
    ]:
        assert hasattr(ps, name)
        assert name in ps.__all__
