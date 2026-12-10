"""Noise comparison: is the gap larger than the disagreement within the real data itself?

cell-eval's ceiling run splits each perturbation's real cells into two halves and scores one
half against the other. How far that half-versus-half score falls short of the metric's best
value is the noise in the real data, in the metric's own units. :func:`noise_comparison`
compares the gap between two models with that noise and labels each metric
``"beyond data noise"`` or ``"within data noise"`` (or ``"not available"``). The definition,
with two worked examples, is ``docs/methods.md``, section 5; this module implements it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from perturbstats.stats._common import (
    FloatArray,
    GroupsLike,
    SeedLike,
    _column_sums,
    _group_index,
)
from perturbstats.stats.bootstrap import (
    _constant_columns,
    _groups_per_column,
    resample_weights,
    weighted_means,
)

__all__ = [
    "BEYOND_NOISE",
    "FULL_DEPTH",
    "HALF_DEPTH",
    "NOISE_LABELS",
    "NOISE_NOT_AVAILABLE",
    "WITHIN_NOISE",
    "NoiseLabel",
    "NoiseResult",
    "noise_comparison",
]

#: Label for a metric whose gap is confidently larger than the noise in the real data.
BEYOND_NOISE: Final = "beyond data noise"
#: Label for a metric whose gap is not confidently larger than the noise in the real data.
WITHIN_NOISE: Final = "within data noise"
#: Label for a metric without a usable noise estimate (see ``NoiseResult.reason``).
NOISE_NOT_AVAILABLE: Final = "not available"

#: A per-metric noise label.
NoiseLabel = Literal["beyond data noise", "within data noise", "not available"]

#: Every possible noise label, in a fixed order.
NOISE_LABELS: Final[tuple[NoiseLabel, NoiseLabel, NoiseLabel]] = (
    BEYOND_NOISE,
    WITHIN_NOISE,
    NOISE_NOT_AVAILABLE,
)

#: Noise basis of a Spearman-Brown metric: cell-eval's depth-corrected ceiling.
FULL_DEPTH: Final = "full depth (Spearman-Brown)"
#: Noise basis of any other metric with a best value: the raw half-versus-half score.
HALF_DEPTH: Final = "half depth (uncorrected)"

_NO_BEST: Final = "metric has no best value"
_NO_CEILING: Final = "no ceiling values for this metric"
_FEW_CEILING_ROWS: Final = "fewer than 2 perturbations with a ceiling value"
_FEW_CEILING_GROUPS: Final = "fewer than 2 groups with a ceiling value"
_MEAN_NOT_POSITIVE: Final = (
    "mean ceiling score is not above 0, so cell-eval's correction is undefined"
)
_FEW_GAP_ROWS: Final = "fewer than 2 perturbations with a gap"
_FEW_GAP_GROUPS: Final = "fewer than 2 groups with a gap"


@dataclass(frozen=True, eq=False)
class NoiseResult:
    """Gap, noise and noise label of each metric (``docs/methods.md``, section 5).

    Attributes
    ----------
    gap : numpy.ndarray of float64, shape (m,)
        ``D``, the mean of the non-missing signed gaps (equal to
        :func:`bootstrap_mean`'s ``estimate``). NaN for a metric without any gap value.
    noise : numpy.ndarray of float64, shape (m,)
        ``N``, the noise in the real data: ``(1 - c) / (1 + c)`` for a Spearman-Brown metric
        (``c`` = mean ceiling score), else the mean of ``|best - c_i|``. NaN when the label is
        "not available".
    excess : numpy.ndarray of float64, shape (m,)
        ``E = |D| - N``; positive when the gap is larger than the noise. NaN when not
        available.
    excess_low : numpy.ndarray of float64, shape (m,)
        ``L``, the ``(1 - level) / 2`` quantile of the resampled excesses ``E_r``. May be
        minus infinity (see :func:`noise_comparison`). NaN when not available.
    label : tuple of str
        ``"beyond data noise"`` if ``L > 0``, ``"within data noise"`` otherwise, or
        ``"not available"``.
    basis : tuple of str
        ``"full depth (Spearman-Brown)"`` or ``"half depth (uncorrected)"``; ``""`` when not
        available.
    reason : tuple of str
        Why the label is "not available", as a short sentence; ``""`` otherwise.
    n_gap : numpy.ndarray of int64, shape (m,)
        Number of perturbations with a gap value (both model scores present).
    n_ceiling : numpy.ndarray of int64, shape (m,)
        Number of perturbations with a ceiling value.
    level : float
        Confidence level, e.g. 0.95.
    n_boot : int
        Number of bootstrap resamples.
    samples : numpy.ndarray of float64, shape (n_boot, m), or None
        The resampled excesses ``E_r`` (minus infinity where a resample could not be
        assessed), kept only when requested. All NaN in a column that is not available.
    """

    gap: FloatArray
    noise: FloatArray
    excess: FloatArray
    excess_low: FloatArray
    label: tuple[NoiseLabel, ...]
    basis: tuple[str, ...]
    reason: tuple[str, ...]
    n_gap: npt.NDArray[np.int64]
    n_ceiling: npt.NDArray[np.int64]
    level: float
    n_boot: int
    samples: FloatArray | None = None


def noise_comparison(
    gap: npt.ArrayLike,
    ceiling: npt.ArrayLike,
    best: npt.ArrayLike,
    spearman_brown: npt.ArrayLike,
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: SeedLike = 0,
    groups: GroupsLike | None = None,
    keep_samples: bool = False,
) -> NoiseResult:
    """Label each metric "beyond data noise" or "within data noise".

    Implements ``docs/methods.md``, section 5. The noise ``N`` is how far the real data's
    half-versus-half ceiling score falls short of the metric's best value (depth-corrected
    with cell-eval's Spearman-Brown formula where cell-eval uses it). The excess ``E = |D| -
    N`` is bootstrapped together with the gap, and the metric is "beyond data noise" when the
    lower end ``L`` of the excess's range is above 0.

    Parameters
    ----------
    gap : array_like of float, shape (n, m)
        Per-perturbation signed gap ``d_i`` (the output of :func:`signed_gap`); one row per
        perturbation, one column per metric. NaN marks a missing gap.
    ceiling : array_like of float, shape (n, m)
        Raw half-versus-half ceiling scores ``c_i`` from cell-eval's ``ceiling_results.csv``,
        aligned to the same rows and columns as ``gap``. NaN marks a missing ceiling value.
    best : array_like of float, shape (m,)
        Each metric's best value: 1.0, 0.0, or NaN when the metric has none.
    spearman_brown : array_like of bool, shape (m,)
        Whether cell-eval corrects the metric's ceiling with the Spearman-Brown formula (the
        registry's ``spearman_brown`` flag). Such a metric must have ``best == 1``.
    n_boot : int, default 10_000
        Number of bootstrap resamples.
    level : float, default 0.95
        Confidence level, strictly between 0 and 1; ``L`` is the ``(1 - level) / 2`` quantile.
    seed : int, numpy.random.Generator or None, default 0
        Source of randomness, as in :func:`bootstrap_mean`. For the same ``seed``, ``n_boot``
        and ``groups`` the resamples are exactly those of :func:`bootstrap_mean`.
    groups : sequence of hashable or numpy.ndarray, shape (n,), optional
        Group label of each row (e.g. the donor); whole groups are then resampled.
    keep_samples : bool, default False
        Whether to keep the ``(n_boot, m)`` array of resampled excesses ``E_r``.

    Returns
    -------
    NoiseResult

    Raises
    ------
    ValueError
        If ``gap`` and ``ceiling`` are not non-empty 2-D arrays of the same shape or hold an
        infinite value; ``best`` or ``spearman_brown`` does not have one entry per column;
        a best value is not 1, 0 or NaN; a Spearman-Brown metric's best value is not 1;
        ``spearman_brown`` is not boolean; ``n_boot < 1``; ``level`` is not strictly between
        0 and 1; or ``groups`` does not have one label per row or holds a missing label.

    Notes
    -----
    For one metric, with ``u_i = |best - c_i|`` and ``u``, ``c`` the means of ``u_i`` and
    ``c_i`` over the perturbations with a ceiling value::

        N   = (1 - c) / (1 + c)     Spearman-Brown metric, needs c > 0 ("full depth")
        N   = u                     any other metric with a best value ("half depth")
        E   = |D| - N
        E_r = sign(D) * D_r - N_r   in each bootstrap resample r
        L   = quantile of the E_r at (1 - level) / 2

    ``D_r``, ``c_r`` and ``u_r`` are weighted means over the same resampled perturbations
    (each quantity over the rows it has), and ``N_r`` follows from them as ``N`` does. A
    resample in which ``D_r`` or ``N_r`` cannot be computed (it drew no row with a gap or no
    row with a ceiling value, or a Spearman-Brown metric has ``c_r <= 0``) gives ``E_r =
    -inf``. ``L`` uses linear interpolation (as ``numpy.quantile``), except that ``L`` is
    minus infinity when either order statistic it interpolates between is. The label is
    "beyond data noise" if ``L > 0``, else "within data noise".

    The label is "not available" (with a reason) when the metric has no best value, has no
    ceiling value, has fewer than 2 perturbations (or, with groups, groups) with a ceiling
    value, is a Spearman-Brown metric with ``c <= 0``, or has fewer than 2 perturbations (or
    groups) with a gap. Other metrics are unaffected: every column is computed on its own, so
    its results are bit-identical whatever other columns the arrays hold.
    """
    d, c_values, best_arr, sb = _validated_inputs(gap, ceiling, best, spearman_brown)
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")
    n_rows, n_cols = d.shape
    grouping = None if groups is None else _group_index(groups, n_rows)
    rng = np.random.default_rng(seed)

    has_gap = ~np.isnan(d)
    has_ceiling = ~np.isnan(c_values)
    n_gap = has_gap.sum(axis=0).astype(np.int64)
    n_ceiling = has_ceiling.sum(axis=0).astype(np.int64)
    gap_mean = _column_means(d, has_gap)
    constant = _constant_columns(d, has_gap)
    gap_mean[constant] = d[np.argmax(has_gap, axis=0), np.arange(n_cols)][constant]
    # u_i is NaN wherever c_i is missing (or best is unknown), so it shares c_i's rows.
    u_values: FloatArray = np.abs(best_arr - c_values)
    c_mean = _column_means(c_values, has_ceiling)
    u_mean = _column_means(u_values, has_ceiling)

    gap_groups = ceiling_groups = None
    if grouping is not None:
        gap_groups = _groups_per_column(*grouping, has_gap)
        ceiling_groups = _groups_per_column(*grouping, has_ceiling)

    reasons: list[str] = []
    for j in range(n_cols):
        if np.isnan(best_arr[j]):
            reasons.append(_NO_BEST)
        elif n_ceiling[j] == 0:
            reasons.append(_NO_CEILING)
        elif n_ceiling[j] < 2:
            reasons.append(_FEW_CEILING_ROWS)
        elif ceiling_groups is not None and ceiling_groups[j] < 2:
            reasons.append(_FEW_CEILING_GROUPS)
        elif sb[j] and not c_mean[j] > 0.0:
            reasons.append(_MEAN_NOT_POSITIVE)
        elif n_gap[j] < 2:
            reasons.append(_FEW_GAP_ROWS)
        elif gap_groups is not None and gap_groups[j] < 2:
            reasons.append(_FEW_GAP_GROUPS)
        else:
            reasons.append("")
    available = np.array([reason == "" for reason in reasons], dtype=bool)

    noise = np.full(n_cols, np.nan)
    noise[available] = np.where(
        sb[available], _spearman_brown_noise(c_mean[available]), u_mean[available]
    )
    excess = np.abs(gap_mean) - noise

    samples = np.full((n_boot, n_cols), np.nan)
    cols = np.flatnonzero(available)
    direction = np.sign(gap_mean[cols])
    sb_cols = sb[cols]
    c_cols = c_values[:, cols]
    u_cols = u_values[:, cols]
    start = 0
    for weights in resample_weights(n_rows, n_boot, rng, groups=groups):
        stop = start + weights.shape[0]
        # weighted_means computes each column on its own, so D_r is bit-identical to
        # bootstrap_mean's samples for the same column whatever other columns are present.
        gap_r = weighted_means(weights, d[:, cols])
        noise_r = np.where(
            sb_cols,
            _spearman_brown_noise(weighted_means(weights, c_cols)),
            weighted_means(weights, u_cols),
        )
        excess_r = direction * gap_r - noise_r
        excess_r[np.isnan(gap_r) | np.isnan(noise_r)] = -np.inf
        samples[start:stop, cols] = excess_r
        start = stop

    excess_low = np.full(n_cols, np.nan)
    if cols.size:
        excess_low[cols] = _lower_quantile(np.sort(samples[:, cols], axis=0), (1.0 - level) / 2)

    labels: list[NoiseLabel] = []
    bases: list[str] = []
    for j in range(n_cols):
        if not available[j]:
            labels.append(NOISE_NOT_AVAILABLE)
            bases.append("")
            continue
        labels.append(BEYOND_NOISE if excess_low[j] > 0.0 else WITHIN_NOISE)
        bases.append(FULL_DEPTH if sb[j] else HALF_DEPTH)

    return NoiseResult(
        gap=gap_mean,
        noise=noise,
        excess=excess,
        excess_low=excess_low,
        label=tuple(labels),
        basis=tuple(bases),
        reason=tuple(reasons),
        n_gap=n_gap,
        n_ceiling=n_ceiling,
        level=float(level),
        n_boot=int(n_boot),
        samples=samples if keep_samples else None,
    )


def _validated_inputs(
    gap: npt.ArrayLike,
    ceiling: npt.ArrayLike,
    best: npt.ArrayLike,
    spearman_brown: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    d = np.asarray(gap, dtype=np.float64)
    c_values = np.asarray(ceiling, dtype=np.float64)
    if d.ndim != 2 or c_values.ndim != 2:
        raise ValueError(
            f"gap and ceiling must be 2-D (perturbations x metrics), got shapes {d.shape} "
            f"and {c_values.shape}"
        )
    if d.shape != c_values.shape:
        raise ValueError(
            f"gap and ceiling must have the same shape, got {d.shape} and {c_values.shape}"
        )
    if d.size == 0:
        raise ValueError(f"gap is empty (shape {d.shape})")
    if np.isinf(d).any() or np.isinf(c_values).any():
        raise ValueError(
            "gap or ceiling contains infinite entries; only finite values or NaN allowed"
        )
    n_cols = d.shape[1]
    best_arr = np.asarray(best, dtype=np.float64)
    if best_arr.shape != (n_cols,):
        raise ValueError(f"best must have shape ({n_cols},) (one per metric), got {best_arr.shape}")
    if not np.all(np.isnan(best_arr) | (best_arr == 1.0) | (best_arr == 0.0)):
        raise ValueError(f"every best value must be 1, 0 or NaN, got {best_arr.tolist()}")
    sb_raw = np.asarray(spearman_brown)
    if sb_raw.shape != (n_cols,):
        raise ValueError(
            f"spearman_brown must have shape ({n_cols},) (one per metric), got {sb_raw.shape}"
        )
    if sb_raw.dtype != np.bool_ and not (
        np.issubdtype(sb_raw.dtype, np.number) and np.all((sb_raw == 0) | (sb_raw == 1))
    ):
        raise ValueError(f"spearman_brown must be boolean, got {sb_raw.tolist()}")
    sb = sb_raw.astype(bool)
    wrong = sb & (best_arr != 1.0)
    if wrong.any():
        raise ValueError(
            "a Spearman-Brown metric must have best value 1; got best "
            f"{best_arr[wrong].tolist()} at columns {np.flatnonzero(wrong).tolist()}"
        )
    return d, c_values, best_arr, sb


def _column_means(values: FloatArray, present: npt.NDArray[np.bool_]) -> FloatArray:
    """Mean of the present entries of each column (as in bootstrap_mean), NaN if none."""
    counts = present.sum(axis=0)
    totals = _column_sums(np.where(present, values, 0.0))
    out = np.full(values.shape[1], np.nan)
    np.divide(totals, counts, out=out, where=counts > 0)
    return out


def _spearman_brown_noise(c: FloatArray) -> FloatArray:
    """``(1 - c) / (1 + c)`` where ``c > 0``; NaN where ``c`` is NaN or not above 0."""
    out = np.full(c.shape, np.nan)
    np.divide(1.0 - c, 1.0 + c, out=out, where=c > 0.0)
    return out


def _lower_quantile(sorted_values: FloatArray, q: float) -> FloatArray:
    """Quantile ``q`` of each column of an ascending-sorted ``(B, k)`` array.

    Linear interpolation, computed exactly as ``numpy.quantile`` does, except that the result
    is minus infinity when an order statistic it interpolates between is minus infinity
    (``numpy.quantile`` gives NaN there). Only the lower one needs checking: the array is
    sorted, so the upper one is minus infinity only if the lower one is too.
    """
    n_rows = sorted_values.shape[0]
    virtual = (n_rows - 1) * q
    if virtual >= n_rows - 1:
        result: FloatArray = sorted_values[-1].copy()
        return result
    lower = math.floor(virtual)
    gamma = virtual - lower
    below = sorted_values[lower]
    above = sorted_values[lower + 1]
    with np.errstate(invalid="ignore"):
        diff = above - below
        if gamma >= 0.5:
            out: FloatArray = above - diff * (1.0 - gamma)
        else:
            out = below + diff * gamma
    out[np.isneginf(below)] = -np.inf
    return out
