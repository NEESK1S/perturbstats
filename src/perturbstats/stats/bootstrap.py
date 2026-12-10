"""Paired bootstrap over perturbations.

The statistics in this package work on the *signed gap* between two models, one row per
perturbation and one column per metric (see :func:`signed_gap`). Resampling is split into two
building blocks so that later analyses can reuse the very same resamples for several arrays:

* :func:`resample_weights` draws the resamples, as count vectors over the rows, in chunks
  (optionally resampling whole groups of rows, such as donors);
* :func:`weighted_means` turns a chunk of count vectors into per-column means.

:func:`bootstrap_mean` combines them into a percentile range for the mean of each column.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "BootstrapResult",
    "bootstrap_mean",
    "resample_weights",
    "signed_gap",
    "weighted_means",
]

FloatArray = npt.NDArray[np.float64]
SeedLike = int | np.random.Generator | None
GroupsLike = Sequence[Hashable] | npt.NDArray[Any]


def signed_gap(a: npt.ArrayLike, b: npt.ArrayLike, signs: npt.ArrayLike) -> FloatArray:
    """Return the per-perturbation gap between two models, signed so that positive favours A.

    Parameters
    ----------
    a, b : array_like of float, shape (n, m)
        Scores of model A and model B; row ``i`` is the same perturbation in both, column ``j``
        the same metric. NaN marks a missing score.
    signs : array_like, shape (m,)
        Direction of each metric: ``+1`` if higher is better, ``-1`` if lower is better.

    Returns
    -------
    numpy.ndarray of float64, shape (n, m)
        ``signs * (a - b)``. Positive values always mean "A is better". NaN where either score
        is NaN.

    Raises
    ------
    ValueError
        If ``a`` and ``b`` are not 2-D arrays of the same shape, or ``signs`` is not a 1-D
        array of ``+1``/``-1`` with one entry per column.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    sign_arr = np.asarray(signs, dtype=np.float64)
    if a_arr.ndim != 2 or a_arr.shape != b_arr.shape:
        raise ValueError(
            f"a and b must be 2-D arrays of the same shape, got {a_arr.shape} and {b_arr.shape}"
        )
    if sign_arr.shape != (a_arr.shape[1],):
        raise ValueError(
            f"signs must have shape ({a_arr.shape[1]},) (one per metric), got {sign_arr.shape}"
        )
    if not np.all((sign_arr == 1.0) | (sign_arr == -1.0)):
        raise ValueError(f"every sign must be +1 or -1, got {sign_arr.tolist()}")
    gap: FloatArray = sign_arr * (a_arr - b_arr)
    return gap


def resample_weights(
    n_rows: int,
    n_boot: int,
    rng: np.random.Generator,
    *,
    groups: GroupsLike | None = None,
    chunk_size: int = 500,
) -> Iterator[FloatArray]:
    """Yield bootstrap resamples of ``n_rows`` rows as count vectors, a chunk at a time.

    Parameters
    ----------
    n_rows : int
        Number of rows (perturbations) to resample; each resample has this size.
    n_boot : int
        Total number of resamples to yield.
    rng : numpy.random.Generator
        Source of randomness. It is advanced by the draws.
    groups : sequence of hashable or numpy.ndarray, shape (n_rows,), optional
        Group label of each row (for example the donor). When given, whole groups are
        resampled instead of single rows; see Notes. Labels must not be None, NaN or the
        empty string.
    chunk_size : int, default 500
        Maximum number of resamples per yielded array. It only bounds memory: the sequence of
        resamples is the same for every ``chunk_size``.

    Yields
    ------
    numpy.ndarray of float64, shape (k, n_rows)
        ``k <= chunk_size``; the ``k`` add up to ``n_boot``. Entry ``[r, i]`` is how many times
        row ``i`` was drawn in resample ``r`` (draws with replacement, so each row is a
        Multinomial(n_rows, 1/n_rows) count vector summing to ``n_rows``). With ``groups``,
        it is how many times the group of row ``i`` was drawn.

    Raises
    ------
    ValueError
        If any of ``n_rows``, ``n_boot`` or ``chunk_size`` is less than 1, or ``groups`` is
        not 1-D with one label per row, or holds a missing label (None, NaN, empty string).

    Notes
    -----
    Each resample draws ``n_rows`` uniform row indices and counts them. The indices of
    consecutive resamples are consecutive draws from ``rng``, which is why the stream does not
    depend on ``chunk_size``.

    *Grouped resampling.* With ``groups``, let ``G`` be the number of distinct labels. Groups
    are numbered by their sorted label (so the numbering does not depend on row order), and
    each resample draws ``G`` group numbers with replacement exactly as rows are drawn above;
    every row then gets its group's count as weight. If every row is its own group and the
    labels sort in row order, the stream is identical to the ungrouped one.
    """
    if n_rows < 1:
        raise ValueError(f"n_rows must be at least 1, got {n_rows}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    if groups is None:
        group_of_row = None
        n_units = n_rows
    else:
        group_of_row, n_units = _group_index(groups, n_rows)
    done = 0
    while done < n_boot:
        k = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n_units, size=(k, n_units), dtype=np.int64)
        # Offset each resample's indices into its own block so one bincount counts them all.
        idx += (np.arange(k, dtype=np.int64) * n_units)[:, None]
        counts = np.bincount(idx.ravel(), minlength=k * n_units).reshape(k, n_units)
        if group_of_row is not None:
            # take() keeps C order (fancy indexing on axis 1 would give an F-ordered array,
            # which changes the summation order in later matrix products).
            counts = np.take(counts, group_of_row, axis=1)
        yield counts.astype(np.float64, order="C")
        done += k


def weighted_means(weights: npt.ArrayLike, values: npt.ArrayLike) -> FloatArray:
    """Mean of each column under each resample, ignoring missing values.

    Parameters
    ----------
    weights : array_like of float, shape (k, n)
        Count vectors over the ``n`` rows, one per resample (as yielded by
        :func:`resample_weights`).
    values : array_like of float, shape (n, m)
        The data; non-finite entries (NaN) are treated as missing.

    Returns
    -------
    numpy.ndarray of float64, shape (k, m)
        Entry ``[r, j]`` is the mean of column ``j`` over the rows of resample ``r`` that are
        not missing in that column, i.e. ``(weights @ values_with_zeros) / (weights @
        not_missing)``. NaN where the resample contains no non-missing row of the column; no
        warning is raised for that case.

    Raises
    ------
    ValueError
        If the arrays are not 2-D or their inner dimensions differ.

    Notes
    -----
    This equals "take the rows of each resample, then ``nanmean`` each column", computed by two
    matrix products instead of materialising the resampled data.
    """
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if w.ndim != 2 or v.ndim != 2 or w.shape[1] != v.shape[0]:
        raise ValueError(f"weights must be (k, n) and values (n, m); got {w.shape} and {v.shape}")
    present = np.isfinite(v)
    totals = w @ np.where(present, v, 0.0)
    counts = w @ present.astype(np.float64)
    out = np.full(totals.shape, np.nan)
    np.divide(totals, counts, out=out, where=counts > 0)
    return out


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """Point estimate and bootstrap percentile range of the mean of each column.

    Attributes
    ----------
    estimate : numpy.ndarray of float64, shape (m,)
        Mean of the non-missing values of each column (NaN for a column with none).
    low, high : numpy.ndarray of float64, shape (m,)
        Lower and upper ends of the percentile range at ``level``. NaN for a column with fewer
        than two non-missing values, and with groups also for a column whose non-missing
        values lie in fewer than two groups.
    n : numpy.ndarray of int64, shape (m,)
        Number of non-missing rows in each column.
    level : float
        Confidence level of the range, e.g. 0.95.
    n_boot : int
        Number of bootstrap resamples.
    samples : numpy.ndarray of float64, shape (n_boot, m), or None
        Bootstrap means (one row per resample), kept only when requested. A resample with no
        non-missing row in a column has a NaN mean there.
    n_groups : numpy.ndarray of int64, shape (m,), or None
        With grouped resampling, the number of distinct groups that have at least one
        non-missing row in each column; None when rows were resampled singly.
    """

    estimate: FloatArray
    low: FloatArray
    high: FloatArray
    n: npt.NDArray[np.int64]
    level: float
    n_boot: int
    samples: FloatArray | None = None
    n_groups: npt.NDArray[np.int64] | None = None


def bootstrap_mean(
    values: npt.ArrayLike,
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: SeedLike = 0,
    groups: GroupsLike | None = None,
    keep_samples: bool = False,
) -> BootstrapResult:
    """Bootstrap percentile range for the mean of each column, resampling rows or groups.

    Parameters
    ----------
    values : array_like of float, shape (n, m) or (n,)
        One row per perturbation, one column per metric, typically the output of
        :func:`signed_gap`. A 1-D input is treated as a single column. NaN marks a missing
        value.
    n_boot : int, default 10_000
        Number of bootstrap resamples.
    level : float, default 0.95
        Confidence level of the range, strictly between 0 and 1.
    seed : int, numpy.random.Generator or None, default 0
        An int or a Generator gives reproducible output (the same seed gives bit-identical
        arrays; ``seed=5`` and ``numpy.random.default_rng(5)`` are the same). None draws fresh
        entropy.
    groups : sequence of hashable or numpy.ndarray, shape (n,), optional
        Group label of each row, for example the donor. When given, whole groups are resampled
        instead of single rows (grouped bootstrap; see Notes). Labels may be ints, strings or
        any sortable hashable, but not None, NaN or the empty string.
    keep_samples : bool, default False
        Whether to keep the ``(n_boot, m)`` array of bootstrap means in the result.

    Returns
    -------
    BootstrapResult

    Raises
    ------
    ValueError
        If ``n_boot < 1``, ``level`` is not strictly between 0 and 1, ``values`` is empty or
        has more than two dimensions, ``values`` holds an infinite value, or ``groups`` does
        not have one label per row or holds a missing label (None, NaN, empty string).

    Notes
    -----
    *Paired bootstrap over perturbations.* The gap between models A and B is taken per
    perturbation before resampling, so every resample uses the same perturbations for both
    models and the range reflects the paired design. Each resample draws ``n`` rows with
    replacement; the bootstrap mean of a column is the mean of its non-missing values in that
    resample. ``low`` and ``high`` are the ``(1 - level) / 2`` and ``1 - (1 - level) / 2``
    quantiles of the bootstrap means (``numpy.nanquantile``, linear interpolation).

    Edge cases:

    * Missing values are handled per column; other columns are unaffected. A resample that
      contains no non-missing row of a column gives no mean for it and is left out of that
      column's quantiles (if no resample gives a mean, the range is NaN).
    * A column with fewer than two non-missing values has its single value (or NaN) as
      ``estimate`` and NaN ``low`` and ``high``: one perturbation cannot show how much the
      mean varies.
    * A constant column has ``low == high == estimate`` exactly.

    *Grouped bootstrap.* Use ``groups`` when rows are not independent: for example when each
    row is one donor-and-cytokine pair, rows of the same donor share that donor's quirks, and
    resampling single rows would make the range too narrow. Each resample then draws ``G``
    groups with replacement (``G`` = number of distinct labels) and keeps all rows of every
    group drawn, so the correlation within a group stays inside each resample. The estimate
    is still the plain mean over non-missing rows, and each bootstrap mean is the mean over
    the rows of the resample, so larger groups weigh more, as in the plain mean. With
    groups, a column needs non-missing values in at least two groups for a range; otherwise
    ``low`` and ``high`` are NaN (one donor cannot show donor-to-donor variation).
    ``n_groups`` reports that count per column. With few groups (fewer than about 10) the
    percentile range is only approximate and tends to be too narrow, because the bootstrap
    sees little of the between-group spread.
    """
    data = _validated_values(values)
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")
    n_rows, n_cols = data.shape
    grouping = None if groups is None else _group_index(groups, n_rows)
    rng = np.random.default_rng(seed)

    present = ~np.isnan(data)
    n = present.sum(axis=0).astype(np.int64)
    totals = np.where(present, data, 0.0).sum(axis=0)
    estimate = np.full(n_cols, np.nan)
    np.divide(totals, n, out=estimate, where=n > 0)

    samples = np.empty((n_boot, n_cols))
    start = 0
    for weights in resample_weights(n_rows, n_boot, rng, groups=groups):
        stop = start + weights.shape[0]
        samples[start:stop] = weighted_means(weights, data)
        start = stop

    alpha = (1.0 - level) / 2.0
    low = np.full(n_cols, np.nan)
    high = np.full(n_cols, np.nan)
    ranged = n >= 2
    n_groups: npt.NDArray[np.int64] | None = None
    if grouping is not None:
        n_groups = _groups_per_column(*grouping, present)
        ranged &= n_groups >= 2
    if ranged.any():
        with warnings.catch_warnings():
            # A column whose resamples all missed its few non-missing rows has no quantile.
            warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
            quantiles = np.nanquantile(samples[:, ranged], [alpha, 1.0 - alpha], axis=0)
        low[ranged] = quantiles[0]
        high[ranged] = quantiles[1]

    # Constant columns: report the constant itself, free of rounding in the sums above.
    constant = _constant_columns(data, present)
    first = data[np.argmax(present, axis=0), np.arange(n_cols)]
    estimate[constant] = first[constant]
    low[constant & ranged] = first[constant & ranged]
    high[constant & ranged] = first[constant & ranged]

    return BootstrapResult(
        estimate=estimate,
        low=low,
        high=high,
        n=n,
        level=float(level),
        n_boot=int(n_boot),
        samples=samples if keep_samples else None,
        n_groups=n_groups,
    )


def _validated_values(values: npt.ArrayLike) -> FloatArray:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError(f"values must be 1-D or 2-D, got {data.ndim} dimensions")
    if data.size == 0:
        raise ValueError(f"values is empty (shape {data.shape})")
    if np.isinf(data).any():
        raise ValueError("values contains infinite entries; only finite values or NaN allowed")
    return data


def _constant_columns(data: FloatArray, present: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Columns whose non-missing values (at least one) are all equal."""
    col_max = np.where(present, data, -np.inf).max(axis=0)
    col_min = np.where(present, data, np.inf).min(axis=0)
    result: npt.NDArray[np.bool_] = present.any(axis=0) & (col_max == col_min)
    return result


def _group_index(groups: GroupsLike, n_rows: int) -> tuple[npt.NDArray[np.int64], int]:
    """Number each row's group by the sorted order of the distinct labels.

    Returns the group number of every row and the number of distinct groups. Labels are
    compared as they are when they can be sorted, else as strings.
    """
    if isinstance(groups, np.ndarray):
        labels = groups
        if labels.ndim != 1:
            raise ValueError(f"groups must be 1-D (one label per row), got shape {labels.shape}")
    else:
        items = list(groups)
        # Fill element by element so tuple labels stay single objects instead of a 2-D array.
        labels = np.empty(len(items), dtype=object)
        for i, item in enumerate(items):
            labels[i] = item
    if labels.shape[0] != n_rows:
        raise ValueError(
            f"groups must have one label per row: got {labels.shape[0]} labels for {n_rows} rows"
        )
    for position, label in enumerate(labels.tolist()):
        if _is_missing_label(label):
            raise ValueError(f"groups has a missing label ({label!r}) at row {position}")
    try:
        distinct, inverse = np.unique(labels, return_inverse=True)
    except TypeError:
        # Labels of mixed, mutually unorderable types: order them by their text instead.
        distinct, inverse = np.unique(labels.astype(str), return_inverse=True)
    return inverse.reshape(-1).astype(np.int64), int(distinct.size)


def _is_missing_label(label: object) -> bool:
    if label is None:
        return True
    if isinstance(label, str):
        return label == ""
    if isinstance(label, float | np.floating):
        return bool(np.isnan(label))
    return False


def _groups_per_column(
    group_of_row: npt.NDArray[np.int64], n_units: int, present: npt.NDArray[np.bool_]
) -> npt.NDArray[np.int64]:
    """Number of distinct groups with at least one non-missing row, per column."""
    rows_per_group = np.zeros((n_units, present.shape[1]), dtype=np.int64)
    np.add.at(rows_per_group, group_of_row, present.astype(np.int64))
    result: npt.NDArray[np.int64] = (rows_per_group > 0).sum(axis=0).astype(np.int64)
    return result
