"""Forest plot of the gap and its range per metric.

Metrics have very different units (a correlation near 1, an error near 0.01), so every metric
gets its own small axis with its own x scale, stacked one above the other, the metric name on
the left. Each row shows the gap as a point, its range as a horizontal line and a vertical line
at 0 (no difference).

matplotlib is imported inside :func:`forest_plot` only, so ``import perturbstats`` does not load
it. The figure is a plain :class:`matplotlib.figure.Figure` (not created through pyplot): no
window opens, nothing global is registered, and it is freed like any other object. Show it in a
notebook by evaluating it, or save it with ``figure.savefig(path)``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["forest_plot"]

REQUIRED_COLUMNS = ("metric", "gap", "gap_low", "gap_high")
"""Columns of the table that :func:`forest_plot` reads."""

X_LABEL = "Gap (A \u2212 B, positive = A better), each metric on its own scale"

_POINT_COLOR = "#1f4e79"
_ZERO_COLOR = "#7f7f7f"
_EMPTY_HEIGHT = 1.5  # inches, figure with no metric
_EXTRA_HEIGHT = 0.9  # inches for the x label and title


def forest_plot(
    table: pd.DataFrame,
    *,
    width: float = 7.0,
    row_height: float = 0.55,
    title: str | None = None,
) -> Figure:
    """Draw one small axis per metric with its gap, its range and a line at 0.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per metric with columns ``metric``, ``gap``, ``gap_low`` and ``gap_high`` (as
        in :attr:`perturbstats.ComparisonResult.table`); other columns are ignored. Rows are
        drawn top to bottom in table order. NaN is allowed: a missing range is not drawn, a
        missing gap is shown as "n/a".
    width : float, default 7.0
        Figure width in inches.
    row_height : float, default 0.55
        Height of one metric's row in inches.
    title : str, optional
        Title above the figure.

    Returns
    -------
    matplotlib.figure.Figure
        One axis per row of ``table`` (``figure.axes[i]`` is row ``i``); none when the table is
        empty, in which case the figure says so in a line of text.

    Raises
    ------
    ValueError
        If a required column is missing, or ``width`` or ``row_height`` is not positive.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"table is missing column(s) {', '.join(missing)}")
    if not width > 0:
        raise ValueError(f"width must be positive, got {width!r}")
    if not row_height > 0:
        raise ValueError(f"row_height must be positive, got {row_height!r}")

    from matplotlib.figure import Figure

    n_rows = len(table)
    height = _EMPTY_HEIGHT if n_rows == 0 else n_rows * row_height + _EXTRA_HEIGHT
    figure = Figure(figsize=(width, height), layout="constrained")
    if title is not None:
        figure.suptitle(title)
    if n_rows == 0:
        figure.text(0.5, 0.5, "No metric was compared.", ha="center", va="center")
        return figure

    axes = figure.subplots(n_rows, 1, squeeze=False)[:, 0]
    for ax, row in zip(axes, table.itertuples(index=False), strict=True):
        draw_metric_row(
            ax,
            metric=str(row.metric),
            gap=_as_float(row.gap),
            low=_as_float(row.gap_low),
            high=_as_float(row.gap_high),
        )
    figure.supxlabel(X_LABEL, fontsize="small")
    return figure


def draw_metric_row(ax: Axes, *, metric: str, gap: float, low: float, high: float) -> None:
    """Draw one metric on its own axis: the line at 0, the range, the gap point and the name.

    Later additions to a row (the noise band, a verdict marker) go here, so every metric's row
    is drawn by this one function.
    """
    ax.axvline(0.0, color=_ZERO_COLOR, linewidth=0.8, linestyle="--", zorder=1)
    if math.isfinite(low) and math.isfinite(high):
        ax.hlines(0.0, low, high, color=_POINT_COLOR, linewidth=2.0, zorder=2)
    if math.isfinite(gap):
        ax.plot([gap], [0.0], marker="o", color=_POINT_COLOR, markersize=5, zorder=3)
    else:
        ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center")

    ax.set_xlim(*_x_limits(gap, low, high))
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([])
    ax.set_ylabel(metric, rotation=0, ha="right", va="center", fontsize="small")
    ax.tick_params(axis="x", labelsize="x-small")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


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
