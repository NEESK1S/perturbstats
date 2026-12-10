"""Tests for the forest plot (checklist item API-01; the noise band comes with API-03).

The figures are built with ``matplotlib.figure.Figure`` directly, so they need no display and
are never registered with pyplot (no window, no global state to clean up).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from perturbstats.plotting import forest_plot


def _table(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["metric", "gap", "gap_low", "gap_high"])


def test_one_axis_per_metric_with_name_and_zero_line() -> None:
    table = _table([("pearson_delta", 0.3, 0.2, 0.4), ("mae", -0.01, -0.02, 0.005)])
    figure = forest_plot(table)
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
    for ax, row in zip(figure.axes, table.itertuples(), strict=True):
        assert ax.get_ylabel() == row.metric
        low, high = ax.get_xlim()
        # Zero, the gap and the whole range are visible on each metric's own scale.
        assert low < min(0.0, row.gap_low) and high > max(0.0, row.gap_high)
        xs = [line.get_xdata() for line in ax.get_lines()]
        assert any(np.allclose(x, [0.0, 0.0]) for x in xs)  # vertical line at 0
        assert any(np.allclose(x, [row.gap]) for x in xs)  # the point
        segments = [
            seg
            for coll in ax.collections
            if isinstance(coll, LineCollection)
            for seg in coll.get_segments()
        ]
        assert any(
            np.allclose(seg[:, 0], [row.gap_low, row.gap_high]) for seg in segments
        )  # the range


def test_independent_scales() -> None:
    table = _table([("big", 50.0, 40.0, 60.0), ("small", 0.001, 0.0005, 0.0015)])
    big, small = forest_plot(table).axes
    assert big.get_xlim()[1] > 50
    assert small.get_xlim()[1] < 0.01


def test_missing_values_are_drawn_without_error() -> None:
    nan = math.nan
    table = _table([("no_range", 0.2, nan, nan), ("no_gap", nan, nan, nan), ("zero", 0, 0, 0)])
    figure = forest_plot(table)
    assert len(figure.axes) == 3
    no_gap = figure.axes[1]
    assert any("n/a" in text.get_text() for text in no_gap.texts)
    for ax in figure.axes:
        low, high = ax.get_xlim()
        assert np.isfinite([low, high]).all() and low < high


def test_empty_table() -> None:
    figure = forest_plot(_table([]))
    assert len(figure.axes) == 0
    assert any("No metric" in text.get_text() for text in figure.texts)


def test_size_and_title() -> None:
    table = _table([(f"m{i}", 0.1, 0.0, 0.2) for i in range(10)])
    figure = forest_plot(table, width=5.0, row_height=0.4, title="A vs B")
    w, h = figure.get_size_inches()
    assert w == pytest.approx(5.0)
    assert h >= 10 * 0.4
    assert figure.get_suptitle() == "A vs B"


def test_bad_arguments() -> None:
    with pytest.raises(ValueError, match="missing column"):
        forest_plot(pd.DataFrame({"metric": ["x"], "gap": [0.1]}))
    with pytest.raises(ValueError, match="width"):
        forest_plot(_table([]), width=0)
    with pytest.raises(ValueError, match="row_height"):
        forest_plot(_table([]), row_height=-1)


def test_none_and_pandas_na_cells_are_missing() -> None:
    # Object columns keep None and pandas.NA as they are (a float column would turn them to NaN).
    table = pd.DataFrame(
        {
            "metric": ["m1", "m2"],
            "gap": pd.Series([0.1, pd.NA], dtype=object),
            "gap_low": pd.Series([None, 0.0], dtype=object),
            "gap_high": [0.2, 0.3],
        }
    )
    figure = forest_plot(table)
    assert len(figure.axes) == 2
    assert any("n/a" in text.get_text() for text in figure.axes[1].texts)


def test_non_numeric_cell_is_rejected() -> None:
    with pytest.raises(TypeError, match="expected a number"):
        forest_plot(_table([("m", "big", 0.0, 1.0)]))  # type: ignore[list-item]
