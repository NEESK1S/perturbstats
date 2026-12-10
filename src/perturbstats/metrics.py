"""Metric direction registry for cell-eval metrics (checklist item IO-03).

Every metric column of cell-eval 0.8.2's ``full`` profile has an entry saying whether a higher or a
lower score is better, taken from cell-eval's own ``best_value`` (ONE -> higher, ZERO -> lower,
NONE -> not a score). See docs/cell-eval-schema.md, sections 7, 9 and 11.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, get_args

Direction = Literal["higher", "lower", "none"]
"""``"higher"``: higher is better; ``"lower"``: lower is better; ``"none"``: never compared."""

_DIRECTIONS: tuple[str, ...] = get_args(Direction)
_PATTERN = re.compile(r"^(overlap|precision)_at_(N|\d+)$")


class UnknownMetricError(ValueError):
    """Raised when one or more metrics have no registry entry and no direction override."""

    def __init__(self, metrics: Sequence[str]) -> None:
        self.metrics: tuple[str, ...] = tuple(metrics)
        names = ", ".join(repr(m) for m in self.metrics)
        noun = "metric" if len(self.metrics) == 1 else "metrics"
        super().__init__(
            f"unknown {noun} {names}: perturbstats does not know whether higher or lower is "
            f"better; pass a direction override, e.g. overrides={{{self.metrics[0]!r}: 'higher'}} "
            f"(allowed values: 'higher', 'lower', 'none')"
        )


def _direction_for_best(best: float | None) -> Direction:
    if best is None:
        return "none"
    if best == 1.0:
        return "higher"
    if best == 0.0:
        return "lower"
    raise ValueError(f"best must be 1.0, 0.0 or None, got {best!r}")


@dataclass(frozen=True)
class MetricInfo:
    """What perturbstats knows about one cell-eval metric column.

    Attributes
    ----------
    name : str
        Column name in cell-eval's ``results.csv``.
    direction : Direction
        ``"higher"`` or ``"lower"`` is better, or ``"none"`` (not a score).
    best : float or None
        Score of a perfect prediction (cell-eval ``best_value``: ONE -> 1.0, ZERO -> 0.0,
        NONE -> None).
    run_level : bool
        True if cell-eval computes one value per run and repeats it on every row; such a metric
        cannot be resampled over perturbations.
    spearman_brown : bool
        True if the metric is in cell-eval's ``SB_METRICS`` (its aggregate ceiling is
        Spearman-Brown corrected).
    description : str
        One-line description.
    """

    name: str
    direction: Direction
    best: float | None
    run_level: bool
    spearman_brown: bool
    description: str

    def __post_init__(self) -> None:
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"metric {self.name!r}: invalid direction {self.direction!r}")
        expected = _direction_for_best(self.best)
        if self.direction != expected:
            raise ValueError(
                f"metric {self.name!r}: direction {self.direction!r} does not match "
                f"best={self.best!r} (expected direction {expected!r})"
            )


def _m(
    name: str,
    best: float | None,
    description: str,
    *,
    run_level: bool = False,
    spearman_brown: bool = True,
) -> MetricInfo:
    return MetricInfo(
        name=name,
        direction=_direction_for_best(best),
        best=best,
        run_level=run_level,
        spearman_brown=spearman_brown,
        description=description,
    )


_ENTRIES: tuple[MetricInfo, ...] = (
    _m("overlap_at_N", 1.0, "Top-k DE gene overlap, k = number of real significant genes"),
    _m("overlap_at_50", 1.0, "Top-k DE gene overlap, k = min(50, real significant)"),
    _m("overlap_at_100", 1.0, "Top-k DE gene overlap, k = min(100, real significant)"),
    _m("overlap_at_200", 1.0, "Top-k DE gene overlap, k = min(200, real significant)"),
    _m("overlap_at_500", 1.0, "Top-k DE gene overlap, k = min(500, real significant)"),
    _m("precision_at_N", 1.0, "Top-k DE overlap, k = number of predicted significant genes"),
    _m("precision_at_50", 1.0, "Top-k DE overlap, k = min(50, predicted significant)"),
    _m("precision_at_100", 1.0, "Top-k DE overlap, k = min(100, predicted significant)"),
    _m("precision_at_200", 1.0, "Top-k DE overlap, k = min(200, predicted significant)"),
    _m("precision_at_500", 1.0, "Top-k DE overlap, k = min(500, predicted significant)"),
    _m(
        "de_spearman_sig",
        1.0,
        "Spearman of significant-gene counts across perturbations (one value per run)",
        run_level=True,
    ),
    _m("de_direction_match", 1.0, "Fraction of real significant genes with matching LFC sign"),
    _m("de_spearman_lfc_sig", 1.0, "Spearman of real vs predicted log2FC on real sig genes"),
    _m("de_sig_genes_recall", 1.0, "Fraction of real significant genes also significant in pred"),
    _m(
        "de_nsig_counts_real",
        None,
        "Number of significant DE genes in the real data (a count, not a score)",
        spearman_brown=False,
    ),
    _m(
        "de_nsig_counts_pred",
        None,
        "Number of significant DE genes in the prediction (a count, not a score)",
        spearman_brown=False,
    ),
    _m("pr_auc", 1.0, "Average precision of recovering real significant genes"),
    _m("roc_auc", 1.0, "ROC AUC of recovering real significant genes"),
    _m("pearson_delta", 1.0, "Pearson r of predicted vs real pseudobulk deltas"),
    _m("mse", 0.0, "MSE of predicted vs real pseudobulk means", spearman_brown=False),
    _m("mae", 0.0, "MAE of predicted vs real pseudobulk means", spearman_brown=False),
    _m("mse_delta", 0.0, "MSE of predicted vs real pseudobulk deltas", spearman_brown=False),
    _m("mae_delta", 0.0, "MAE of predicted vs real pseudobulk deltas", spearman_brown=False),
    _m("discrimination_score_l1", 1.0, "Normalized rank of the true perturbation, L1 distance"),
    _m("discrimination_score_l2", 1.0, "Normalized rank of the true perturbation, L2 distance"),
    _m(
        "discrimination_score_cosine",
        1.0,
        "Normalized rank of the true perturbation, cosine distance",
    ),
    _m(
        "pearson_edistance",
        1.0,
        "Pearson r of energy distances to control across perturbations (one value per run)",
        run_level=True,
        spearman_brown=False,
    ),
    _m(
        "clustering_agreement",
        1.0,
        "AMI of Leiden clusterings of real vs predicted centroids (one value per run)",
        run_level=True,
        spearman_brown=False,
    ),
)

METRICS: Mapping[str, MetricInfo] = MappingProxyType({info.name: info for info in _ENTRIES})
"""Read-only registry: one entry per metric column of cell-eval 0.8.2's ``full`` profile."""


def metric_info(name: str) -> MetricInfo:
    """Return the registry entry for ``name``.

    Names like ``overlap_at_25`` or ``precision_at_1000`` (other k values cell-eval can be
    configured with) get the settings of ``overlap_at_N`` / ``precision_at_N``.

    Raises
    ------
    UnknownMetricError
        If ``name`` has no entry and does not match that pattern.
    """
    info = METRICS.get(name)
    if info is not None:
        return info
    match = _PATTERN.match(name)
    if match is not None:
        return replace(METRICS[f"{match.group(1)}_at_N"], name=name)
    raise UnknownMetricError([name])


def resolve_directions(
    metrics: Sequence[str], overrides: Mapping[str, str] | None = None
) -> dict[str, Direction]:
    """Return the direction of each metric in ``metrics``, in order.

    An override wins over the registry and also makes an unregistered metric usable.

    Raises
    ------
    ValueError
        If an override value is not ``"higher"``, ``"lower"`` or ``"none"``, or an override key
        is not one of ``metrics``.
    UnknownMetricError
        Listing every metric with no registry entry and no override.
    """
    overrides = dict(overrides or {})
    for key, value in overrides.items():
        if value not in _DIRECTIONS:
            raise ValueError(
                f"invalid direction override for metric {key!r}: {value!r}; "
                f"allowed values are 'higher', 'lower', 'none'"
            )
    metric_list = list(metrics)
    stray = [key for key in overrides if key not in metric_list]
    if stray:
        parts = []
        for key in stray:
            close = difflib.get_close_matches(key, metric_list)
            hint = f" (did you mean {', '.join(repr(c) for c in close)}?)" if close else ""
            parts.append(f"{key!r}{hint}")
        raise ValueError(
            "direction override given for metric(s) not being compared: " + "; ".join(parts)
        )

    result: dict[str, Direction] = {}
    unknown: list[str] = []
    for name in metric_list:
        if name in overrides:
            result[name] = _as_direction(overrides[name])
            continue
        try:
            result[name] = metric_info(name).direction
        except UnknownMetricError:
            unknown.append(name)
    if unknown:
        raise UnknownMetricError(unknown)
    return result


def _as_direction(value: str) -> Direction:
    if value == "higher":
        return "higher"
    if value == "lower":
        return "lower"
    if value == "none":
        return "none"
    raise ValueError(f"invalid direction {value!r}")


def direction_sign(direction: Direction) -> int:
    """Return +1 for ``"higher"`` and -1 for ``"lower"``.

    Raises
    ------
    ValueError
        For ``"none"`` (or any other value); such metrics are never compared.
    """
    if direction == "higher":
        return 1
    if direction == "lower":
        return -1
    raise ValueError(f"direction {direction!r} has no sign: metrics with it are not compared")
