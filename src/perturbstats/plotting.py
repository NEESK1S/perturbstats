"""Forest plot of the gap, its range, the data noise and the verdict per metric.

Metrics have very different units (a correlation near 1, an error near 0.01), so every metric
gets its own small axis with its own x scale, stacked one above the other, the metric name on
the left. Each row shows:

- a light gray band from ``-noise`` to ``+noise`` (the data noise of ``docs/methods.md``
  section 5) when the noise is known and positive; the x scale always includes the whole band,
  so a gap far inside the noise looks small;
- a dashed vertical line at 0 (no difference);
- the range as a horizontal line and the gap as a marker, styled by the verdict (shape and
  fill differ, not only colour, so the plot reads in grayscale and for colour-blind readers);
- at the right, the verdict words and, below them, the noise label.

One legend at the top explains the markers, the band and the range.

matplotlib is imported inside [`forest_plot`][] only, so ``import perturbstats`` does not load
it. The figure is a plain ``matplotlib.figure.Figure`` (not created through pyplot): no
window opens, nothing global is registered, and it is freed like any other object. Show it in a
notebook by evaluating it, or save it with ``figure.savefig(path)``.

Artists carry a gid so they can be found again: ``"noise-band"``, ``"gap-point"``,
``"gap-range"``, ``"verdict-label"`` and ``"noise-label"``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import pandas as pd

from perturbstats.stats import A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE, NOISE_NOT_AVAILABLE

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure

__all__ = [
    "DEFAULT_TITLE",
    "NEUTRAL_STYLE",
    "VERDICT_STYLES",
    "X_LABEL",
    "VerdictStyle",
    "draw_metric_row",
    "forest_plot",
]

REQUIRED_COLUMNS = ("metric", "gap", "gap_low", "gap_high")
"""Columns of the table that [`forest_plot`][] needs; ``noise``, ``verdict`` and
``noise_label`` are used when present."""

X_LABEL: Final = "Gap (A \u2212 B, positive = A better), each metric on its own scale"
DEFAULT_TITLE: Final = "Model A vs model B: gap per metric"
NOISE_LEGEND: Final = "data noise (\u00b1 noise from the real-versus-real ceiling)"


class VerdictStyle(NamedTuple):
    """How a row's gap point and range line look for one verdict."""

    marker: str
    face: str
    edge: str
    line: str


_BLUE = "#257de0"
_ORANGE = "#f47230"
_GRAY = "#666666"
_WHITE = "#ffffff"

VERDICT_STYLES: Final[dict[str, VerdictStyle]] = {
    A_BETTER: VerdictStyle(marker="o", face=_BLUE, edge=_BLUE, line=_BLUE),
    B_BETTER: VerdictStyle(marker="s", face=_ORANGE, edge=_ORANGE, line=_ORANGE),
    NO_CLEAR_DIFFERENCE: VerdictStyle(marker="o", face=_WHITE, edge=_GRAY, line=_GRAY),
}
"""Marker and range-line style per verdict."""

NEUTRAL_STYLE: Final = VERDICT_STYLES[NO_CLEAR_DIFFERENCE]
"""Style of a row without a verdict or with an unknown one (gray, hollow)."""

_NOISE_TEXT: Final = "noise: not available"
_TEXT_INK = "#191919"
_SECONDARY_INK = _GRAY
_BAND_COLOR = "#e3e3e3"
_ZERO_COLOR = "#7f7f7f"
_SPINE_COLOR = "#b0b0b0"
_MARKER_SIZE = 6.0
_RANGE_WIDTH = 2.0
_LABEL_X = 1.02  # axes fraction: the verdict text starts just right of the data area
_EMPTY_HEIGHT = 1.5  # inches, figure with no metric
_TITLE_HEIGHT = 0.35  # inches
_LEGEND_ROW_HEIGHT = 0.22  # inches per line of legend entries
_LEGEND_PAD = 0.1  # inches
_X_LABEL_HEIGHT = 0.45  # inches for the last row's tick labels and the x label
_ONE_LINE_LEGEND_WIDTH = 8.0  # inches: from this width the legend fits on one line
_SIDE_PAD = 0.12  # inches of white space left of the metric names and right of the verdicts


def forest_plot(
    table: pd.DataFrame,
    *,
    width: float = 9.0,
    row_height: float = 0.55,
    title: str | None = None,
    level: float = 0.95,
) -> Figure:
    """Draw one small axis per metric: noise band, gap with its range, verdict.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per metric with columns ``metric``, ``gap``, ``gap_low`` and ``gap_high``
        (as in [`ComparisonResult.table`][perturbstats.comparison.ComparisonResult]).
        Optional columns: ``noise`` (a band from ``-noise`` to ``+noise`` is shaded when it is
        finite and positive), ``verdict``
        (marker style and the text at the right) and ``noise_label`` (second line of that
        text). Other columns are ignored. Rows are drawn top to bottom in table order. NaN is
        allowed: a missing range is not drawn, a missing gap is shown as "n/a".
    width : float, default 9.0
        Figure width in inches.
    row_height : float, default 0.55
        Height of one metric's row in inches.
    title : str, optional
        Title above the figure; None gives [`DEFAULT_TITLE`][], ``""`` gives no title.
    level : float, default 0.95
        Level of the ranges, only for the legend ("95% range"); strictly between 0 and 1.

    Returns
    -------
    matplotlib.figure.Figure
        One axis per row of ``table`` (``figure.axes[i]`` is row ``i``) and one figure-level
        legend; no axis and no legend when the table is empty, in which case the figure says so
        in a line of text.

    Raises
    ------
    ValueError
        If a required column is missing, ``width`` or ``row_height`` is not positive, or
        ``level`` is not strictly between 0 and 1.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"table is missing column(s) {', '.join(missing)}")
    if not width > 0:
        raise ValueError(f"width must be positive, got {width!r}")
    if not row_height > 0:
        raise ValueError(f"row_height must be positive, got {row_height!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level!r}")

    from matplotlib.figure import Figure
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    text = DEFAULT_TITLE if title is None else title
    n_rows = len(table)
    if n_rows == 0:
        figure = Figure(figsize=(width, _EMPTY_HEIGHT), layout="constrained")
        if text:
            figure.suptitle(text, fontsize="medium", color=_TEXT_INK)
        figure.text(0.5, 0.5, "No metric was compared.", ha="center", va="center")
        return figure

    has_noise = "noise" in table.columns
    has_verdict = "verdict" in table.columns
    has_label = "noise_label" in table.columns
    records = table.to_dict("records")
    noises = [_as_float(r["noise"]) if has_noise else math.nan for r in records]
    any_band = any(_draws_band(n) for n in noises)
    n_entries = len(VERDICT_STYLES) + 1 + int(any_band)
    n_cols = n_entries if width >= _ONE_LINE_LEGEND_WIDTH else 3
    legend_height = _LEGEND_ROW_HEIGHT * math.ceil(n_entries / n_cols) + _LEGEND_PAD
    body_height = n_rows * row_height + _X_LABEL_HEIGHT
    title_height = _TITLE_HEIGHT if text else 0.0
    figure = Figure(
        figsize=(width, title_height + legend_height + body_height),
        layout=ConstrainedLayoutEngine(w_pad=_SIDE_PAD),
    )
    if text:
        figure.suptitle(text, fontsize="medium", color=_TEXT_INK)
    # The legend gets its own strip under the title: constrained layout puts an "outside"
    # legend at the very edge of the figure, where it would overlap the title.
    strips = figure.subfigures(2, 1, squeeze=False, height_ratios=[legend_height, body_height])
    legend_strip: SubFigure = strips[0, 0]
    body: SubFigure = strips[1, 0]
    axes = body.subplots(n_rows, 1, squeeze=False)[:, 0]
    for ax, row, noise in zip(axes, records, noises, strict=True):
        draw_metric_row(
            ax,
            metric=str(row["metric"]),
            gap=_as_float(row["gap"]),
            low=_as_float(row["gap_low"]),
            high=_as_float(row["gap_high"]),
            noise=noise,
            verdict=_as_text(row["verdict"]) if has_verdict else None,
            noise_label=_noise_text(row["noise_label"]) if has_label else None,
        )
    figure.supxlabel(X_LABEL, fontsize="small", color=_SECONDARY_INK)
    _add_legend(figure, legend_strip, level=level, noise_band=any_band, n_cols=n_cols)
    return figure


def draw_metric_row(
    ax: Axes,
    *,
    metric: str,
    gap: float,
    low: float,
    high: float,
    noise: float = math.nan,
    verdict: str | None = None,
    noise_label: str | None = None,
) -> None:
    """Draw one metric on its own axis.

    The noise band (only when ``noise`` is finite and positive), the line at 0, the range and
    the gap point in the verdict's style ([`VERDICT_STYLES`][], [`NEUTRAL_STYLE`][] for
    None or an unknown verdict), the metric name at the left and, at the right, ``verdict`` and
    below it ``noise_label`` (each only when given). With the defaults this is a plain row:
    no band, gray hollow point, no text at the right.
    """
    style = VERDICT_STYLES.get(verdict, NEUTRAL_STYLE) if verdict else NEUTRAL_STYLE
    band = _draws_band(noise)
    if band:
        patch = ax.axvspan(-noise, noise, facecolor=_BAND_COLOR, linewidth=0, zorder=0)
        patch.set_gid("noise-band")
    ax.axvline(0.0, color=_ZERO_COLOR, linewidth=0.8, linestyle="--", zorder=1)
    if math.isfinite(low) and math.isfinite(high):
        lines = ax.hlines(0.0, low, high, color=style.line, linewidth=_RANGE_WIDTH, zorder=2)
        lines.set_gid("gap-range")
    if math.isfinite(gap):
        (point,) = ax.plot(
            [gap],
            [0.0],
            linestyle="none",
            marker=style.marker,
            markersize=_MARKER_SIZE,
            markerfacecolor=style.face,
            markeredgecolor=style.edge,
            markeredgewidth=1.3,
            zorder=3,
        )
        point.set_gid("gap-point")
    else:
        ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center", color=_TEXT_INK)

    bounds = (-noise, noise) if band else ()
    ax.set_xlim(*_x_limits(gap, low, high, *bounds))
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([])
    ax.set_ylabel(metric, rotation=0, ha="right", va="center", fontsize="small", color=_TEXT_INK)
    _right_labels(ax, verdict=verdict, noise_label=noise_label)

    ax.tick_params(
        axis="x",
        labelsize="x-small",
        labelcolor=_SECONDARY_INK,
        color=_SPINE_COLOR,
        width=0.6,
        length=2.5,
        pad=1.5,
    )
    ax.spines["bottom"].set_color(_SPINE_COLOR)
    ax.spines["bottom"].set_linewidth(0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def _right_labels(ax: Axes, *, verdict: str | None, noise_label: str | None) -> None:
    """Verdict words (text ink) and, below, the noise label (secondary ink) right of the axis."""
    lines: list[tuple[str, str, str]] = []
    if verdict:
        lines.append((verdict, _TEXT_INK, "verdict-label"))
    if noise_label:
        lines.append((noise_label, _SECONDARY_INK, "noise-label"))
    positions = {1: [("center", 0.5)], 2: [("bottom", 0.55), ("top", 0.45)]}.get(len(lines), [])
    for (text, color, gid), (va, y) in zip(lines, positions, strict=True):
        artist = ax.text(
            _LABEL_X,
            y,
            text,
            transform=ax.transAxes,
            ha="left",
            va=va,
            fontsize="x-small",
            color=color,
            clip_on=False,
        )
        artist.set_gid(gid)


def _add_legend(
    figure: Figure, strip: SubFigure, *, level: float, noise_band: bool, n_cols: int
) -> None:
    """One figure legend, centred in ``strip``: verdict markers, range and (if drawn) band."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles: list[Artist] = []
    labels: list[str] = []
    for words in (A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE):
        style = VERDICT_STYLES[words]
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=style.marker,
                markersize=_MARKER_SIZE,
                markerfacecolor=style.face,
                markeredgecolor=style.edge,
                markeredgewidth=1.3,
            )
        )
        labels.append(words)
    handles.append(Line2D([], [], color=_GRAY, linewidth=_RANGE_WIDTH))
    labels.append(f"{level * 100:.10g}% range")
    if noise_band:
        handles.append(Patch(facecolor=_BAND_COLOR, linewidth=0))
        labels.append(NOISE_LEGEND)
    figure.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.0, 0.0, 1.0, 1.0),
        bbox_transform=strip.transSubfigure,
        ncols=n_cols,
        frameon=False,
        fontsize="x-small",
        labelcolor=_TEXT_INK,
        handlelength=1.6,
        columnspacing=1.4,
    )


def _draws_band(noise: float) -> bool:
    return math.isfinite(noise) and noise > 0.0


def _noise_text(value: object) -> str:
    """The second line at the right of a row: the noise label in plain words."""
    text = _as_text(value)
    return _NOISE_TEXT if text in (None, NOISE_NOT_AVAILABLE) else text


def _as_text(value: object) -> str | None:
    """A table cell as text; None for a missing value (NaN, None, pandas NA or empty)."""
    return value if isinstance(value, str) and value else None


def _x_limits(*values: float) -> tuple[float, float]:
    """Limits that show 0 and every finite value, with a margin; never an empty interval."""
    finite = [v for v in (0.0, *values) if math.isfinite(v)]
    lo, hi = min(finite), max(finite)
    span = hi - lo
    if span == 0.0:
        span = abs(hi) if hi != 0.0 else 1.0
    margin = 0.1 * span
    return lo - margin, hi + margin


def _as_float(value: object) -> float:
    """A table cell as a float; NaN for a missing value (NaN, None or pandas NA)."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if value is None or value is pd.NA:
        return math.nan
    raise TypeError(f"expected a number, got {value!r}")
