"""The public comparison: does model A really beat model B? (checklist item API-01).

[`compare`][] reads two cell-eval score tables (and optionally the real-versus-real ceiling),
runs the statistics of ``perturbstats.stats`` on every metric that can be compared and
returns a [`ComparisonResult`][] with a tidy table, a Markdown summary and a forest plot.
``docs/methods.md`` describes every step; section 8 there summarises this module.

The module is named ``comparison`` (not ``compare``) so that ``perturbstats.compare`` is the
function, not a submodule.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from perturbstats.io import CeilingScores, ScoreSource, read_ceiling, read_pair
from perturbstats.metrics import (
    Direction,
    MetricInfo,
    UnknownMetricError,
    direction_sign,
    metric_info,
    resolve_directions,
)
from perturbstats.stats import (
    A_BETTER,
    B_BETTER,
    BEYOND_NOISE,
    NO_CLEAR_DIFFERENCE,
    NOISE_NOT_AVAILABLE,
    WITHIN_NOISE,
    adjust_pvalues,
    bootstrap_mean,
    noise_comparison,
    sign_flip_test,
    signed_gap,
    verdicts,
)
from perturbstats.stats.multitest import Method

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["TABLE_COLUMNS", "ComparisonResult", "ComparisonSettings", "compare"]

TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "metric",
    "direction",
    "n",
    "mean_a",
    "mean_b",
    "gap",
    "gap_low",
    "gap_high",
    "p_value",
    "p_adjusted",
    "verdict",
    "noise",
    "noise_basis",
    "excess",
    "excess_low",
    "noise_label",
    "noise_reason",
    "n_ceiling",
    "n_groups",
)
"""Columns of [`ComparisonResult.table`][perturbstats.comparison.ComparisonResult], in order."""

NO_CEILING_REASON: Final = "no ceiling file given"
"""``noise_reason`` of every metric when [`compare`][] was called without a ceiling."""

_NOT_A_SCORE: Final = (
    "not a score: neither a higher nor a lower value is better (for example a count of "
    "significant genes)"
)
_OVERRIDDEN_NONE: Final = "direction set to 'none' in the directions argument"
_RUN_LEVEL: Final = (
    "run-level: cell-eval computes one value for the whole run and writes it on every row, "
    "so there is nothing per perturbation to resample or test"
)
_METHOD_NAMES: Final[dict[str, str]] = {"bh": "Benjamini-Hochberg", "holm": "Holm"}

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ComparisonSettings:
    """The settings a comparison ran with (read-only).

    Attributes
    ----------
    n_perturbations : int
        Number of paired perturbations (present in both score tables).
    n_boot, n_perm : int
        Bootstrap resamples and sign-flip patterns (the most patterns; fewer units are
        enumerated exactly).
    level : float
        Width of the ranges and of the noise comparison's bound, e.g. 0.95.
    alpha : float
        Level at or below which an adjusted p-value is a win.
    method : {"bh", "holm"}
        Multiple-testing adjustment across the compared metrics.
    seed : int
        Seed used for every metric.
    grouped : bool
        Whether whole groups (e.g. donors) were resampled and flipped.
    ceiling : bool
        Whether a ceiling file was given (noise comparison attempted).
    n_groups : int or None
        Number of distinct groups, or None when not grouped.
    """

    n_perturbations: int
    n_boot: int
    n_perm: int
    level: float
    alpha: float
    method: Method
    seed: int
    grouped: bool
    ceiling: bool
    n_groups: int | None = None


@dataclass(frozen=True, eq=False)
class ComparisonResult:
    """Result of [`compare`][].

    Attributes
    ----------
    table : pandas.DataFrame
        One row per compared metric, in the score file's column order, with the columns of
        [`TABLE_COLUMNS`][]:

        - ``metric``, ``direction`` (``"higher"`` or ``"lower"`` is better);
        - ``n``: perturbations with both models' scores (the rows used for this metric);
        - ``mean_a``, ``mean_b``: raw mean score of each model over those rows, in the metric's
          own units (not sign-flipped);
        - ``gap``: mean signed gap, positive when A is better; ``gap_low``, ``gap_high``: its
          paired-bootstrap range at ``settings.level``;
        - ``p_value``: two-sided sign-flip test; ``p_adjusted``: adjusted across the compared
          metrics (NaN p-values are left out of the family); ``verdict``: ``"A better"``,
          ``"B better"`` or ``"no clear difference"``;
        - ``noise``, ``noise_basis``, ``excess``, ``excess_low``, ``noise_label``,
          ``noise_reason``, ``n_ceiling``: the noise comparison (``docs/methods.md``, section
          5). ``noise_reason`` is ``""`` when a label was produced;
        - ``n_groups``: groups with a gap value (nullable integer), NA when not grouped.
    skipped : pandas.DataFrame
        Metrics that were not compared, in file order, with columns ``metric`` and ``reason``.
    settings : ComparisonSettings
        The settings used.
    """

    table: pd.DataFrame
    skipped: pd.DataFrame
    settings: ComparisonSettings

    def to_markdown(self) -> str:
        """Return a short Markdown summary: settings, a table per metric, counts, how to read.

        The text is deterministic (the same result always gives the same text) and ends with
        a newline. Numbers have 3 significant digits; p-values below 0.001 show as ``<0.001``.
        """
        return _markdown(self)

    def plot(
        self, *, width: float = 9.0, row_height: float = 0.55, title: str | None = None
    ) -> Figure:
        """Return a forest plot: one small axis per compared metric, gap with its range.

        Each metric has its own x scale (their units differ); a dashed line marks 0, a gray
        band the data noise (when known), and the marker shows the verdict. The legend names
        the range by ``settings.level``. See [`perturbstats.plotting.forest_plot`][] for the
        parameters (``title=None`` gives the default title, ``""`` none). The figure is not
        registered with pyplot; save it with ``figure.savefig(path)``.
        """
        from perturbstats.plotting import forest_plot

        return forest_plot(
            self.table,
            width=width,
            row_height=row_height,
            title=title,
            level=self.settings.level,
        )


def compare(
    a: ScoreSource,
    b: ScoreSource,
    *,
    ceiling: ScoreSource | None = None,
    group_col: str | None = None,
    groups: ScoreSource | Mapping[str, str] | None = None,
    directions: Mapping[str, str] | None = None,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    level: float = 0.95,
    alpha: float = 0.05,
    method: Method = "bh",
    seed: int = 0,
) -> ComparisonResult:
    """Compare model A with model B on every metric of their cell-eval score tables.

    Parameters
    ----------
    a, b : str, os.PathLike or pandas.DataFrame
        cell-eval ``results.csv`` of model A and model B (see [`perturbstats.read_pair`][];
        rows are paired by perturbation id).
    ceiling : str, os.PathLike or pandas.DataFrame, optional
        cell-eval's real-versus-real ``ceiling_results.csv`` (see
        [`perturbstats.read_ceiling`][]). Without it the noise comparison is "not available".
    group_col, groups : optional
        Grouping for resampling whole groups (e.g. donors), as in
        [`perturbstats.read_pair`][].
    directions : mapping of str to str, optional
        Direction overrides (``"higher"``, ``"lower"`` or ``"none"``) per metric, as in
        [`perturbstats.resolve_directions`][]. An override also makes an unknown metric
        usable; it then has no best value, so its noise comparison is "not available".
    n_boot : int, default 10_000
        Bootstrap resamples for the ranges and the noise comparison.
    n_perm : int, default 10_000
        Random sign patterns of the sign-flip test (all patterns when ``2 ** units <= n_perm``).
    level : float, default 0.95
        Width of the ranges and of the noise comparison's bound, strictly between 0 and 1.
    alpha : float, default 0.05
        Verdict level for the adjusted p-values, strictly between 0 and 1.
    method : {"bh", "holm"}, default "bh"
        Adjustment across the compared metrics: Benjamini-Hochberg or Holm.
    seed : int, default 0
        Seed (a non-negative int). Every metric uses this same seed, so a metric's numbers do
        not depend on which other metrics the file has or on their order, and its range and
        noise comparison use the same resamples.

    Returns
    -------
    ComparisonResult

    Raises
    ------
    ValueError
        If an argument is invalid (checked before any file is read), or a direction override
        is invalid. [`perturbstats.SchemaError`][] (a ValueError) if a table is malformed,
        and [`perturbstats.UnknownMetricError`][] if a metric is unknown and has no
        override.

    Warns
    -----
    PairingWarning, CeilingWarning
        As [`perturbstats.read_pair`][] and [`perturbstats.read_ceiling`][].

    Notes
    -----
    A metric is compared when its direction is "higher" or "lower" and it is not run-level;
    the others are listed in ``result.skipped`` with the reason. Per compared metric:
    ``signed_gap`` -> ``bootstrap_mean`` (gap and range) -> ``sign_flip_test`` (p-value) ->
    ``noise_comparison`` (when a ceiling is given). Then the p-values of all compared metrics
    are adjusted together (``adjust_pvalues``) and turned into verdicts (``verdicts``).

    Examples
    --------
    >>> import perturbstats as ps
    >>> sim = ps.simulate_scores(40, ["pearson_delta", "mae"], gap=0.2, seed=1)
    >>> res = ps.compare(sim.a, sim.b, ceiling=sim.ceiling, n_boot=500, n_perm=500)
    >>> res.table[["metric", "verdict"]]
              metric   verdict
    0  pearson_delta  A better
    1            mae  A better
    """
    _check_count(n_boot, "n_boot")
    _check_count(n_perm, "n_perm")
    _check_fraction(level, "level")
    _check_fraction(alpha, "alpha")
    adjust_pvalues(np.empty(0), method=method)  # validates method
    _check_seed(seed)

    pair = read_pair(a, b, group_col=group_col, groups=groups)
    resolved = resolve_directions(pair.metrics, directions)
    overridden = set(directions or {})
    ceiling_scores: CeilingScores | None = None
    if ceiling is not None:
        ceiling_scores = read_ceiling(ceiling, pair, group_col=group_col)

    rows: list[dict[str, object]] = []
    skipped: list[tuple[str, str]] = []
    for j, metric in enumerate(pair.metrics):
        direction = resolved[metric]
        info = _registry_entry(metric)
        if direction == "none":
            skipped.append((metric, _OVERRIDDEN_NONE if metric in overridden else _NOT_A_SCORE))
            continue
        if info is not None and info.run_level:
            skipped.append((metric, _RUN_LEVEL))
            continue
        rows.append(
            _compare_metric(
                metric,
                direction,
                info,
                pair.a[:, j],
                pair.b[:, j],
                None if ceiling_scores is None else ceiling_scores.values[:, j],  # noqa: PD011
                groups=pair.groups,
                n_boot=n_boot,
                n_perm=n_perm,
                level=level,
                seed=seed,
            )
        )

    gaps = np.array([row["gap"] for row in rows], dtype=np.float64)
    p_values = np.array([row["p_value"] for row in rows], dtype=np.float64)
    p_adjusted = adjust_pvalues(p_values, method=method)
    labels = verdicts(gaps, p_adjusted, alpha=alpha)
    for row, p_adj, label in zip(rows, p_adjusted.tolist(), labels, strict=True):
        row["p_adjusted"] = p_adj
        row["verdict"] = label

    settings = ComparisonSettings(
        n_perturbations=pair.n_perturbations,
        n_boot=int(n_boot),
        n_perm=int(n_perm),
        level=float(level),
        alpha=float(alpha),
        method=method,
        seed=int(seed),
        grouped=pair.groups is not None,
        ceiling=ceiling_scores is not None,
        n_groups=pair.n_groups,
    )
    return ComparisonResult(table=_table(rows), skipped=_skipped_table(skipped), settings=settings)


# --------------------------------------------------------------------------------------------
# one metric
# --------------------------------------------------------------------------------------------


def _compare_metric(
    metric: str,
    direction: Direction,
    info: MetricInfo | None,
    a: FloatArray,
    b: FloatArray,
    ceiling: FloatArray | None,
    *,
    groups: tuple[str, ...] | None,
    n_boot: int,
    n_perm: int,
    level: float,
    seed: int,
) -> dict[str, object]:
    """Gap, range, raw p-value and noise comparison of one metric (one column at a time)."""
    d = signed_gap(a[:, None], b[:, None], [direction_sign(direction)])
    boot = bootstrap_mean(d, n_boot=n_boot, level=level, seed=seed, groups=groups)
    test = sign_flip_test(d, n_perm=n_perm, seed=seed, groups=groups)
    used = ~np.isnan(d[:, 0])

    row: dict[str, object] = {
        "metric": metric,
        "direction": direction,
        "n": int(boot.n[0]),
        "mean_a": float(a[used].mean()) if used.any() else math.nan,
        "mean_b": float(b[used].mean()) if used.any() else math.nan,
        "gap": float(boot.estimate[0]),
        "gap_low": float(boot.low[0]),
        "gap_high": float(boot.high[0]),
        "p_value": float(test.p_value[0]),
    }
    if ceiling is None:
        row.update(
            noise=math.nan,
            noise_basis="",
            excess=math.nan,
            excess_low=math.nan,
            noise_label=NOISE_NOT_AVAILABLE,
            noise_reason=NO_CEILING_REASON,
            n_ceiling=0,
        )
    else:
        best = math.nan if info is None or info.best is None else info.best
        noise = noise_comparison(
            d,
            ceiling[:, None],
            [best],
            [info is not None and info.spearman_brown],
            n_boot=n_boot,
            level=level,
            seed=seed,
            groups=groups,
        )
        row.update(
            noise=float(noise.noise[0]),
            noise_basis=noise.basis[0],
            excess=float(noise.excess[0]),
            excess_low=float(noise.excess_low[0]),
            noise_label=noise.label[0],
            noise_reason=noise.reason[0],
            n_ceiling=int(noise.n_ceiling[0]),
        )
    row["n_groups"] = None if boot.n_groups is None else int(boot.n_groups[0])
    return row


def _registry_entry(metric: str) -> MetricInfo | None:
    """The registry entry of ``metric``, or None for a metric known only by an override."""
    try:
        return metric_info(metric)
    except UnknownMetricError:
        return None


def _table(rows: list[dict[str, object]]) -> pd.DataFrame:
    def column(name: str) -> list[object]:
        return [row[name] for row in rows]

    floats = {
        "mean_a",
        "mean_b",
        "gap",
        "gap_low",
        "gap_high",
        "p_value",
        "p_adjusted",
        "noise",
        "excess",
        "excess_low",
    }
    data: dict[str, object] = {}
    for name in TABLE_COLUMNS:
        values = column(name)
        if name in floats:
            data[name] = np.array(values, dtype=np.float64)
        elif name in ("n", "n_ceiling"):
            data[name] = np.array(values, dtype=np.int64)
        elif name == "n_groups":
            counts = [v if isinstance(v, int) else None for v in values]
            data[name] = pd.array(counts, dtype="Int64")
        else:
            data[name] = pd.Series(values, dtype=object)
    table: pd.DataFrame = pd.DataFrame(data, columns=list(TABLE_COLUMNS))
    return table


def _skipped_table(skipped: list[tuple[str, str]]) -> pd.DataFrame:
    table: pd.DataFrame = pd.DataFrame(
        {
            "metric": pd.Series([m for m, _ in skipped], dtype=object),
            "reason": pd.Series([r for _, r in skipped], dtype=object),
        }
    )
    return table


# --------------------------------------------------------------------------------------------
# argument checks
# --------------------------------------------------------------------------------------------


def _is_whole(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_count(value: object, name: str) -> None:
    if not (isinstance(value, (int, np.integer)) and _is_whole(value) and value >= 1):
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")


def _check_fraction(value: object, name: str) -> None:
    if not (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and 0.0 < float(value) < 1.0
    ):
        raise ValueError(f"{name} must be a number strictly between 0 and 1, got {value!r}")


def _check_seed(value: object) -> None:
    if not (isinstance(value, (int, np.integer)) and _is_whole(value) and value >= 0):
        raise ValueError(
            f"seed must be a non-negative whole number (one seed shared by every metric), "
            f"got {value!r}"
        )


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _format_number(value: float, *, signed: bool = False) -> str:
    """3 significant digits; ``n/a`` for NaN; a leading ``+`` for positive values if signed."""
    if not math.isfinite(value):
        return "n/a" if math.isnan(value) else ("-inf" if value < 0 else "inf")
    return f"{value:+.3g}" if signed and value != 0 else f"{value:.3g}"


def _format_p(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3g}"


def _percent(level: float) -> str:
    return f"{level * 100:.10g}%"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _noise_cell(row: pd.Series) -> str:
    label = str(row["noise_label"])
    if label == NOISE_NOT_AVAILABLE:
        return f"{label} ({row['noise_reason']})"
    return f"{label} (noise {_format_number(float(row['noise']))})"


def _count(n: int, singular: str, plural: str) -> str:
    return f"{n:,} {singular if n == 1 else plural}"


def count_lines(result: ComparisonResult) -> list[str]:
    """The verdict count line and, with a ceiling, the noise count line of the summary.

    Shared by [`ComparisonResult.to_markdown`][] and the command line's short report. Plain
    text (no Markdown markup); a single "No metric could be compared." line when no metric was
    compared.
    """
    table, s = result.table, result.settings
    n_metrics = len(table)
    if n_metrics == 0:
        return ["No metric could be compared."]
    verdict = table["verdict"]
    n_a = int((verdict == A_BETTER).sum())
    n_b = int((verdict == B_BETTER).sum())
    n_none = int((verdict == NO_CLEAR_DIFFERENCE).sum())
    lines = [
        f"A better on {n_a} of {_count(n_metrics, 'metric', 'metrics')}, B better on {n_b}, "
        f"no clear difference on {n_none}."
    ]
    if s.ceiling:
        label = table["noise_label"]
        n_beyond = int((label == BEYOND_NOISE).sum())
        n_within = int((label == WITHIN_NOISE).sum())
        n_unavailable = int((label == NOISE_NOT_AVAILABLE).sum())
        holds = int(((verdict != NO_CLEAR_DIFFERENCE) & (label == BEYOND_NOISE)).sum())
        lines.append(
            f"Noise comparison: {n_beyond} beyond data noise, {n_within} within data noise, "
            f"{n_unavailable} not available. "
            f"{_count(holds, 'win holds', 'wins hold')} up (a win that is also beyond "
            "data noise)."
        )
    return lines


def _markdown(result: ComparisonResult) -> str:
    table, skipped, s = result.table, result.skipped, result.settings
    n_metrics = len(table)
    range_name = f"{_percent(s.level)} range"
    lines = ["# Model A vs model B: perturbstats comparison", ""]

    grouping = (
        f"resampling and flipping whole groups ({_count(s.n_groups or 0, 'group', 'groups')})"
        if s.grouped
        else "perturbations resampled one by one (no grouping)"
    )
    ceiling = (
        "gaps compared with the real-versus-real ceiling"
        if s.ceiling
        else "no ceiling file given, so no noise comparison"
    )
    lines.append(
        f"Compared model A with model B on "
        f"{_count(s.n_perturbations, 'paired perturbation', 'paired perturbations')} and "
        f"{_count(n_metrics, 'metric', 'metrics')}: {range_name}s from a paired bootstrap with "
        f"{s.n_boot:,} resamples, sign-flip tests with up to {s.n_perm:,} sign patterns, "
        f"p-values adjusted across the compared metrics by {_METHOD_NAMES[s.method]}, "
        f"verdicts at level {s.alpha:g}, seed {s.seed}, {grouping}, {ceiling}."
    )
    lines.append("")

    if n_metrics == 0:
        lines.extend(count_lines(result))
        lines.append("")
    else:
        lines.append(
            "| Metric | Gap (A \u2212 B, positive = A better) "
            f"| {range_name} | Adjusted p | Verdict | Noise comparison |"
        )
        lines.append("|---|---:|---|---:|---|---|")
        for _, row in table.iterrows():
            low, high = float(row["gap_low"]), float(row["gap_high"])
            interval = (
                "n/a"
                if math.isnan(low) or math.isnan(high)
                else f"[{_format_number(low)}, {_format_number(high)}]"
            )
            cells = [
                f"`{row['metric']}`",
                _format_number(float(row["gap"]), signed=True),
                interval,
                _format_p(float(row["p_adjusted"])),
                str(row["verdict"]),
                _noise_cell(row),
            ]
            lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
        lines.append("")
        lines.extend(count_lines(result))
        lines.append("")

    if len(skipped):
        lines.append("## Not compared")
        lines.append("")
        for metric, reason in zip(skipped["metric"], skipped["reason"], strict=True):
            lines.append(f"- `{metric}`: {reason}.")
        lines.append("")

    lines.append("## How to read this")
    lines.append("")
    lines.append(
        "The gap is the mean over perturbations of model A's score minus model B's, signed by "
        "each metric's direction so that a positive gap always means A is better (for error "
        "metrics such as `mae`, lower scores are better). The "
        f"{range_name} comes from resampling the same perturbations for both models; it shows "
        "how much the gap would vary over similar sets of perturbations. The verdict is "
        f'"A better" or "B better" when the adjusted p-value is at or below {s.alpha:g}, and '
        '"no clear difference" otherwise. "Within data noise" means the gap is not clearly '
        "larger than the disagreement between two halves of the real data (cell-eval's "
        'ceiling run); a win that is also "beyond data noise" holds up. Definitions: '
        "`docs/methods.md`."
    )
    return "\n".join(lines) + "\n"
