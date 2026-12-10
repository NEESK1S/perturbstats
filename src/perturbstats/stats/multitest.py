"""Multiple-testing adjustment across metrics and the per-metric verdict.

Comparing two models on many metrics runs one test per metric. Even when the models are
equally good, some of those tests will come out "significant" by chance, and the more
metrics there are, the more such false wins appear. :func:`adjust_pvalues` raises each
p-value to account for the number of metrics tested, and :func:`verdicts` turns the
adjusted p-values and the signed gaps into the labels ``"A better"``, ``"B better"`` and
``"no clear difference"``.
"""

from __future__ import annotations

from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from perturbstats.stats._common import FloatArray

__all__ = [
    "A_BETTER",
    "B_BETTER",
    "NO_CLEAR_DIFFERENCE",
    "VERDICTS",
    "Method",
    "Verdict",
    "adjust_pvalues",
    "verdicts",
]

#: Name of a multiple-testing adjustment: Benjamini-Hochberg or Holm.
Method = Literal["bh", "holm"]

_METHODS: Final[tuple[Method, ...]] = ("bh", "holm")

#: Verdict for a metric on which model A is clearly better.
A_BETTER: Final = "A better"
#: Verdict for a metric on which model B is clearly better.
B_BETTER: Final = "B better"
#: Verdict for a metric on which neither model is clearly better.
NO_CLEAR_DIFFERENCE: Final = "no clear difference"

#: A per-metric verdict label.
Verdict = Literal["A better", "B better", "no clear difference"]

#: Every possible verdict label, in a fixed order.
VERDICTS: Final[tuple[Verdict, Verdict, Verdict]] = (A_BETTER, B_BETTER, NO_CLEAR_DIFFERENCE)


def adjust_pvalues(p_values: npt.ArrayLike, method: Method = "bh") -> FloatArray:
    """Adjust p-values for testing many metrics at once.

    A metric is declared a win when its adjusted p-value is at or below the chosen level
    ``alpha`` (see :func:`verdicts`).

    Parameters
    ----------
    p_values : array_like of float, shape (m,)
        One p-value per metric, each in [0, 1]. NaN marks a metric that could not be tested;
        it is left out of the family (it does not count towards the number of tests) and
        stays NaN in the output.
    method : {"bh", "holm"}, default "bh"
        ``"bh"``, Benjamini-Hochberg (the default), controls the false discovery rate: among
        the wins reported, at most about a share ``alpha`` are expected to be false. It
        suits screening many metrics, where a few false wins among many real ones are
        acceptable, and it finds more real differences than Holm.

        ``"holm"``, Holm's step-down procedure, controls the family-wise error rate: the
        chance of reporting even one false win across all metrics is at most ``alpha``.
        Pick it when even one false win would be costly, for example when a single
        reported win would decide which model is shipped or published.

    Returns
    -------
    numpy.ndarray of float64, shape (m,)
        Adjusted p-values in the input order, each at least the raw p-value and at most 1.
        NaN where the input was NaN.

    Raises
    ------
    ValueError
        If ``p_values`` is not 1-D, if a p-value is outside [0, 1], or if ``method`` is not
        one of ``"bh"`` and ``"holm"``.

    Notes
    -----
    Let ``m`` be the number of non-NaN p-values and ``p_(1) <= ... <= p_(m)`` those p-values
    sorted, with ``j`` the rank.

    - Benjamini-Hochberg (step-up): ``adjusted p_(i) = min over j >= i of (m / j) * p_(j)``.
    - Holm (step-down): ``adjusted p_(i) = max over j <= i of (m - j + 1) * p_(j)``.

    Both are capped at 1. Tied p-values get the same adjusted value. The results match
    ``statsmodels.stats.multitest.multipletests`` with ``method="fdr_bh"`` and
    ``method="holm"``. Benjamini-Hochberg's guarantee holds for independent tests and for
    tests that are positively dependent, the usual case for metrics computed on the same
    perturbations.

    Examples
    --------
    >>> adjust_pvalues([0.01, 0.04, 0.03, 0.005])
    array([0.02, 0.04, 0.04, 0.02])
    >>> adjust_pvalues([0.01, 0.04, 0.03, 0.005], method="holm")
    array([0.03, 0.06, 0.06, 0.02])
    """
    if method not in _METHODS:
        allowed = ", ".join(repr(name) for name in _METHODS)
        raise ValueError(f"unknown method {method!r}; allowed: {allowed}")
    p = _validated_p_values(p_values, "p_values")

    adjusted = np.full(p.shape, np.nan, dtype=np.float64)
    tested = np.flatnonzero(~np.isnan(p))
    m = tested.size
    if m == 0:
        return adjusted

    order = np.argsort(p[tested], kind="stable")
    p_sorted = p[tested][order]
    if method == "bh":
        # (m / j) * p_(j), written as p / (j / m) to follow statsmodels' arithmetic exactly.
        raw = p_sorted / (np.arange(1, m + 1, dtype=np.float64) / m)
        # Running minimum from the largest p-value down.
        stepped = np.minimum.accumulate(raw[::-1])[::-1]
    else:
        raw = p_sorted * np.arange(m, 0, -1, dtype=np.float64)
        stepped = np.maximum.accumulate(raw)
    np.minimum(stepped, 1.0, out=stepped)

    adjusted[tested[order]] = stepped
    return adjusted


def verdicts(
    gap: npt.ArrayLike,
    p_adjusted: npt.ArrayLike,
    *,
    alpha: float = 0.05,
) -> list[Verdict]:
    """Turn signed gaps and adjusted p-values into a verdict per metric.

    Parameters
    ----------
    gap : array_like of float, shape (m,)
        Signed mean gap per metric, positive when model A is better.
    p_adjusted : array_like of float, shape (m,)
        Adjusted p-value per metric (from :func:`adjust_pvalues`), each in [0, 1] or NaN.
    alpha : float, default 0.05
        Level at or below which an adjusted p-value counts as a win. Must be in (0, 1).

    Returns
    -------
    list of str
        One of ``"A better"``, ``"B better"`` and ``"no clear difference"`` per metric:
        ``"A better"`` when ``p_adjusted <= alpha`` and ``gap > 0``, ``"B better"`` when
        ``p_adjusted <= alpha`` and ``gap < 0``, else ``"no clear difference"`` (which
        includes a NaN p-value, a NaN gap and a gap of exactly 0). The comparison is
        ``<=``, the same rule statsmodels uses for its ``reject`` output.

    Raises
    ------
    ValueError
        If ``gap`` and ``p_adjusted`` are not 1-D arrays of the same shape, if an adjusted
        p-value is outside [0, 1], or if ``alpha`` is not in (0, 1).

    Examples
    --------
    >>> verdicts([0.3, -0.2, 0.1], [0.01, 0.02, 0.4])
    ['A better', 'B better', 'no clear difference']
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    gaps = np.asarray(gap, dtype=np.float64)
    p = np.asarray(p_adjusted, dtype=np.float64)
    if gaps.shape != p.shape:
        raise ValueError(
            f"gap and p_adjusted must have the same shape, got {gaps.shape} and {p.shape}"
        )
    if gaps.ndim != 1:
        raise ValueError(f"gap and p_adjusted must be 1-D, got {gaps.ndim} dimensions")
    p = _validated_p_values(p, "p_adjusted")

    # NaN compares False everywhere, so a NaN p-value or gap falls through to "no clear".
    win = p <= alpha
    labels: list[Verdict] = []
    for is_win, value in zip(win.tolist(), gaps.tolist(), strict=True):
        if is_win and value > 0:
            labels.append(A_BETTER)
        elif is_win and value < 0:
            labels.append(B_BETTER)
        else:
            labels.append(NO_CLEAR_DIFFERENCE)
    return labels


def _validated_p_values(p_values: npt.ArrayLike, name: str) -> FloatArray:
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {p.ndim} dimensions")
    outside = ~np.isnan(p) & ((p < 0.0) | (p > 1.0))
    if outside.any():
        position = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"{name} must be in [0, 1] (or NaN), got {float(p[position])!r} at position {position}"
        )
    return p
