"""Tests for the forest plot (checklist items API-01 and API-03).

API-03 verify step: an image test produces a PNG, and a test checks one row per metric. The
other API-03 tests cover the noise band, the verdict marking, the legend and the title.

The figures are built with ``matplotlib.figure.Figure`` directly, so they need no display and
are never registered with pyplot (no window, no global state to clean up). Artists are found by
the gid the plot gives them (``"noise-band"``, ``"gap-point"``, ``"gap-range"``,
``"verdict-label"``, ``"noise-label"``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from perturbstats import ComparisonResult, compare, simulate_scores
from perturbstats.plotting import (
    DEFAULT_TITLE,
    NEUTRAL_STYLE,
    VERDICT_STYLES,
    X_LABEL,
    forest_plot,
)
from perturbstats.stats import (
    A_BETTER,
    B_BETTER,
    BEYOND_NOISE,
    NO_CLEAR_DIFFERENCE,
    NOISE_NOT_AVAILABLE,
    VERDICTS,
    WITHIN_NOISE,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
CEILING_CSV = FIXTURES / "real" / "ceiling_results.csv"
FAST = {"n_boot": 300, "n_perm": 500}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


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


def test_size_and_custom_title() -> None:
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


# --- API-03 -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_result() -> ComparisonResult:
    return compare(A_CSV, B_CSV, ceiling=CEILING_CSV, seed=0, **FAST)


def _by_gid(ax: Axes, gid: str) -> list[Artist]:
    return [child for child in ax.get_children() if child.get_gid() == gid]


def _one(ax: Axes, gid: str) -> Artist:
    found = _by_gid(ax, gid)
    assert len(found) == 1, f"expected one {gid!r} artist, found {len(found)}"
    return found[0]


def _legend_texts(figure: Figure) -> list[str]:
    assert len(figure.legends) == 1, "expected exactly one figure-level legend"
    return [text.get_text() for text in figure.legends[0].get_texts()]


def _full_table(rows: list[tuple[str, float, float, float, float, str, str]]) -> pd.DataFrame:
    columns = ["metric", "gap", "gap_low", "gap_high", "noise", "verdict", "noise_label"]
    return pd.DataFrame(rows, columns=columns)


def test_fixture_plot_saves_png_with_one_row_per_metric(
    fixture_result: ComparisonResult, tmp_path: Path
) -> None:
    """Verify step of API-03: the image test produces a PNG; one row per metric."""
    figure = fixture_result.plot()
    path = tmp_path / "forest.png"
    dpi = 50
    figure.savefig(path, dpi=dpi)
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 10_000
    pixels = imread(path)
    width, height = figure.get_size_inches()
    # matplotlib truncates a fractional pixel count; allow that one pixel.
    assert abs(pixels.shape[0] - height * dpi) < 1 and abs(pixels.shape[1] - width * dpi) < 1
    assert float(pixels[..., :3].std()) > 0.0  # not a blank image

    table = fixture_result.table
    assert len(table) == 23
    assert len(figure.axes) == len(table)
    assert [ax.get_ylabel() for ax in figure.axes] == list(table["metric"])


def test_fixture_plot_marks_each_row(fixture_result: ComparisonResult) -> None:
    figure = fixture_result.plot()
    for ax, row in zip(figure.axes, fixture_result.table.itertuples(), strict=True):
        # The discrimination scores have noise 0 on the fixtures: no band for them.
        assert len(_by_gid(ax, "noise-band")) == (1 if row.noise > 0 else 0)
        assert _one(ax, "verdict-label").get_text() == row.verdict  # type: ignore[attr-defined]
        assert _one(ax, "noise-label").get_text() == row.noise_label  # type: ignore[attr-defined]
    assert figure.get_suptitle() == DEFAULT_TITLE
    assert figure.get_size_inches()[0] == pytest.approx(9.0)


def test_noise_band_spans_minus_to_plus_noise() -> None:
    nan = math.nan
    table = _full_table(
        [
            ("wide", 0.01, -0.01, 0.03, 0.2, NO_CLEAR_DIFFERENCE, WITHIN_NOISE),
            ("narrow", 0.5, 0.4, 0.6, 0.05, A_BETTER, BEYOND_NOISE),
            ("none", 0.5, 0.4, 0.6, nan, A_BETTER, NOISE_NOT_AVAILABLE),
            ("zero", 0.5, 0.4, 0.6, 0.0, A_BETTER, BEYOND_NOISE),
        ]
    )
    figure = forest_plot(table)
    for ax, row in zip(figure.axes, table.itertuples(), strict=True):
        bands = _by_gid(ax, "noise-band")
        low, high = ax.get_xlim()
        if row.noise > 0:
            assert len(bands) == 1
            band = bands[0]
            assert isinstance(band, Rectangle)
            assert band.get_x() == pytest.approx(-row.noise)
            assert band.get_x() + band.get_width() == pytest.approx(row.noise)
            assert to_hex(band.get_facecolor()) == "#e3e3e3"
            assert band.get_linewidth() == 0
            # Behind the zero line, the range and the point.
            assert band.get_zorder() < min(line.get_zorder() for line in ax.get_lines())
            assert low < -row.noise and high > row.noise
        else:
            assert bands == []
    assert "data noise" in " ".join(_legend_texts(figure))


def test_no_noise_columns_draws_no_band() -> None:
    figure = forest_plot(_table([("m1", 0.3, 0.2, 0.4), ("m2", -0.1, -0.2, 0.0)]))
    assert len(figure.axes) == 2
    for ax in figure.axes:
        assert _by_gid(ax, "noise-band") == []
        assert _by_gid(ax, "verdict-label") == []
        assert _by_gid(ax, "noise-label") == []
        # No verdict column: the neutral (gray hollow) style.
        point = _one(ax, "gap-point")
        assert isinstance(point, Line2D)
        assert point.get_marker() == NEUTRAL_STYLE.marker
    texts = _legend_texts(figure)
    assert not any("data noise" in text for text in texts)
    assert "95% range" in texts


def test_verdict_styles_and_labels() -> None:
    table = _full_table(
        [
            ("a_wins", 0.3, 0.2, 0.4, 0.1, A_BETTER, BEYOND_NOISE),
            ("b_wins", -0.3, -0.4, -0.2, 0.5, B_BETTER, WITHIN_NOISE),
            ("tie", 0.01, -0.05, 0.07, math.nan, NO_CLEAR_DIFFERENCE, NOISE_NOT_AVAILABLE),
        ]
    )
    figure = forest_plot(table)
    assert set(VERDICT_STYLES) == set(VERDICTS)
    # Never by colour alone: the three styles differ in marker or fill, not only in colour.
    shapes = {(s.marker, s.face == "#ffffff") for s in VERDICT_STYLES.values()}
    assert len(shapes) == 3
    for ax, row in zip(figure.axes, table.itertuples(), strict=True):
        style = VERDICT_STYLES[row.verdict]
        point = _one(ax, "gap-point")
        assert isinstance(point, Line2D)
        assert point.get_marker() == style.marker
        assert to_hex(point.get_markerfacecolor()) == style.face
        assert to_hex(point.get_markeredgecolor()) == style.edge
        assert np.allclose(point.get_xdata(), [row.gap])
        line = _one(ax, "gap-range")
        assert isinstance(line, LineCollection)
        assert to_hex(line.get_colors()[0]) == style.line
        assert np.allclose(line.get_segments()[0][:, 0], [row.gap_low, row.gap_high])
        verdict = _one(ax, "verdict-label")
        noise = _one(ax, "noise-label")
        assert isinstance(verdict, Text) and isinstance(noise, Text)
        assert verdict.get_text() == row.verdict
        assert to_hex(verdict.get_color()) == "#191919"  # text ink, never the series colour
        assert to_hex(noise.get_color()) == "#666666"
        expected = (
            "noise: not available" if row.noise_label == NOISE_NOT_AVAILABLE else row.noise_label
        )
        assert noise.get_text() == expected
        # Outside the data area, at the right.
        assert verdict.get_position()[0] > 1.0 and noise.get_position()[0] > 1.0

    texts = _legend_texts(figure)
    for words in (A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE):
        assert words in texts
    assert "95% range" in texts
    assert any(text.startswith("data noise") for text in texts)


def test_style_values() -> None:
    assert VERDICT_STYLES[A_BETTER].marker == "o"
    assert VERDICT_STYLES[A_BETTER].face == VERDICT_STYLES[A_BETTER].edge == "#257de0"
    assert VERDICT_STYLES[B_BETTER].marker == "s"
    assert VERDICT_STYLES[B_BETTER].face == VERDICT_STYLES[B_BETTER].edge == "#f47230"
    tie = VERDICT_STYLES[NO_CLEAR_DIFFERENCE]
    assert (tie.marker, tie.face, tie.edge, tie.line) == ("o", "#ffffff", "#666666", "#666666")
    assert tie == NEUTRAL_STYLE


def test_unknown_or_missing_verdict_is_neutral() -> None:
    table = pd.DataFrame(
        {
            "metric": ["odd", "missing"],
            "gap": [0.1, 0.2],
            "gap_low": [0.0, 0.1],
            "gap_high": [0.2, 0.3],
            "verdict": ["maybe", None],
            "noise_label": [None, "something else"],
        }
    )
    figure = forest_plot(table)
    odd, missing = figure.axes
    for ax in (odd, missing):
        point = _one(ax, "gap-point")
        assert isinstance(point, Line2D)
        assert point.get_marker() == NEUTRAL_STYLE.marker
        assert to_hex(point.get_markerfacecolor()) == NEUTRAL_STYLE.face
    assert _one(odd, "verdict-label").get_text() == "maybe"  # type: ignore[attr-defined]
    assert _one(odd, "noise-label").get_text() == "noise: not available"  # type: ignore[attr-defined]
    assert _by_gid(missing, "verdict-label") == []
    assert _one(missing, "noise-label").get_text() == "something else"  # type: ignore[attr-defined]


def test_legend_level_and_entries() -> None:
    table = _full_table([("m", 0.3, 0.2, 0.4, 0.1, A_BETTER, BEYOND_NOISE)])
    texts = _legend_texts(forest_plot(table, level=0.9))
    assert "90% range" in texts
    assert "95% range" not in texts
    # All three verdict styles are listed even when only one occurs, so plots read alike.
    for words in (A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE):
        assert words in texts


def test_result_plot_passes_level() -> None:
    res = compare(A_CSV, B_CSV, seed=0, level=0.8, **FAST)
    assert "80% range" in _legend_texts(res.plot())


@pytest.mark.parametrize("level", [0.0, 1.0, math.nan, -0.5])
def test_bad_level(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        forest_plot(_table([]), level=level)


def test_x_limits_contain_everything() -> None:
    table = _full_table(
        [
            ("inside_noise", 0.001, -0.002, 0.004, 0.5, NO_CLEAR_DIFFERENCE, WITHIN_NOISE),
            ("far_right", 10.0, 9.0, 11.0, 0.5, A_BETTER, BEYOND_NOISE),
            ("far_left", -10.0, -11.0, -9.0, 0.5, B_BETTER, BEYOND_NOISE),
            ("no_noise", 0.2, 0.1, 0.3, math.nan, A_BETTER, NOISE_NOT_AVAILABLE),
        ]
    )
    figure = forest_plot(table)
    for ax, row in zip(figure.axes, table.itertuples(), strict=True):
        low, high = ax.get_xlim()
        values = [0.0, row.gap, row.gap_low, row.gap_high]
        if row.noise > 0:
            values += [-row.noise, row.noise]
        assert low < min(values) and high > max(values)
    # A gap far inside the noise looks small: the band sets the scale.
    low, high = figure.axes[0].get_xlim()
    assert high - low > 1.0


def test_nan_gap_row_with_verdict_and_noise() -> None:
    nan = math.nan
    table = _full_table([("broken", nan, nan, nan, 0.1, NO_CLEAR_DIFFERENCE, NOISE_NOT_AVAILABLE)])
    figure = forest_plot(table)
    (ax,) = figure.axes
    assert any(text.get_text() == "n/a" for text in ax.texts)
    assert _by_gid(ax, "gap-point") == []
    assert _by_gid(ax, "gap-range") == []
    assert len(_by_gid(ax, "noise-band")) == 1
    assert _one(ax, "verdict-label").get_text() == NO_CLEAR_DIFFERENCE  # type: ignore[attr-defined]


def test_titles() -> None:
    table = _table([("m", 0.1, 0.0, 0.2)])
    assert forest_plot(table).get_suptitle() == DEFAULT_TITLE
    assert forest_plot(table, title=None).get_suptitle() == DEFAULT_TITLE
    assert forest_plot(table, title="").get_suptitle() == ""
    assert forest_plot(table, title="Mine").get_suptitle() == "Mine"
    assert forest_plot(_table([])).get_suptitle() == DEFAULT_TITLE
    assert forest_plot(table).get_supxlabel() == X_LABEL


def test_default_width() -> None:
    assert forest_plot(_table([("m", 0.1, 0.0, 0.2)])).get_size_inches()[0] == pytest.approx(9.0)


def test_empty_table_with_all_columns() -> None:
    figure = forest_plot(_full_table([]))
    assert figure.axes == []
    assert any("No metric" in text.get_text() for text in figure.texts)


def test_planted_b_better_is_square_left_of_zero() -> None:
    sim = simulate_scores(
        200,
        ["pearson_delta", "mae"],
        gap={"pearson_delta": -0.1, "mae": 0.0},
        noise=0.02,
        gap_sd=0.05,
        seed=3,
    )
    res = compare(sim.a, sim.b, ceiling=sim.ceiling, seed=0, **FAST)
    table = res.table.set_index("metric")
    assert table.loc["pearson_delta", "verdict"] == B_BETTER
    assert table.loc["pearson_delta", "gap"] < 0
    ax = res.plot().axes[0]
    assert ax.get_ylabel() == "pearson_delta"
    point = _one(ax, "gap-point")
    assert isinstance(point, Line2D)
    assert point.get_marker() == VERDICT_STYLES[B_BETTER].marker
    assert to_hex(point.get_markerfacecolor()) == VERDICT_STYLES[B_BETTER].face
    assert point.get_xdata()[0] < 0.0
