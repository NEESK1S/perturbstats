"""Paired sign-flip permutation test over perturbations.

Under the null hypothesis that models A and B are equally good, swapping the labels A and B
for a perturbation only flips the sign of its gap. :func:`sign_flip_test` compares the
observed mean gap of each metric with its distribution under random sign flips and gives a
two-sided p-value per metric.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from perturbstats.stats._common import (
    FloatArray,
    GroupsLike,
    SeedLike,
    _column_sums,
    _group_index,
    _validated_values,
)

__all__ = ["PermutationResult", "sign_flip_test"]

#: Most units for which every sign pattern may be enumerated (2**22, about 4 million).
MAX_EXACT_UNITS = 22

# Upper bound on the number of entries of the sign patterns built per chunk.
_CHUNK_ENTRIES = 4_000_000

# Relative tolerance for ties between a flipped statistic and the observed one. See the
# comment in sign_flip_test.
_TIE_RTOL = 1e-12


@dataclass(frozen=True, eq=False)
class PermutationResult:
    """Result of a paired sign-flip permutation test, one entry per column.

    Attributes
    ----------
    statistic : numpy.ndarray of float64, shape (m,)
        Observed mean of the non-missing values of each column (NaN for a column with none).
    p_value : numpy.ndarray of float64, shape (m,)
        Two-sided p-value for "the mean gap is zero". NaN for a column with no non-missing
        value.
    n : numpy.ndarray of int64, shape (m,)
        Number of non-missing rows in each column.
    n_units : numpy.ndarray of int64, shape (m,)
        Number of units (rows, or groups when ``groups`` was given) with at least one
        non-missing value in each column.
    n_perm : int
        Number of sign patterns actually evaluated: ``2 ** U`` (``U`` = number of units) when
        exact, else the requested number of random patterns.
    exact : bool
        Whether every sign pattern was enumerated (True) or patterns were sampled (False).
    """

    statistic: FloatArray
    p_value: FloatArray
    n: npt.NDArray[np.int64]
    n_units: npt.NDArray[np.int64]
    n_perm: int
    exact: bool


def sign_flip_test(
    values: npt.ArrayLike,
    *,
    n_perm: int = 10_000,
    seed: SeedLike = 0,
    groups: GroupsLike | None = None,
    exact: bool | None = None,
) -> PermutationResult:
    """Two-sided paired sign-flip permutation test of a zero mean, per column.

    Parameters
    ----------
    values : array_like of float, shape (n, m) or (n,)
        Signed gap per perturbation (row) and metric (column), typically the output of
        :func:`signed_gap`. A 1-D input is treated as a single column. NaN marks a missing
        value.
    n_perm : int, default 10_000
        Number of random sign patterns for the Monte Carlo p-value. Also decides the automatic
        switch to exact enumeration (see ``exact``).
    seed : int, numpy.random.Generator or None, default 0
        Randomness of the Monte Carlo patterns. An int or a Generator gives reproducible
        output; None draws fresh entropy. Exact results do not depend on it.
    groups : sequence of hashable or numpy.ndarray, shape (n,), optional
        Group label of each row, for example the donor. When given, all rows of a group flip
        sign together (see Notes). Labels may be ints, strings or any sortable hashable, but
        not None, NaN or the empty string.
    exact : bool or None, default None
        None: enumerate all ``2 ** U`` sign patterns when that is at most ``n_perm`` (that
        is, ``U <= floor(log2(n_perm))``), else sample ``n_perm`` random patterns. True:
        always enumerate (allowed for at most 22 units). False: always sample.

    Returns
    -------
    PermutationResult

    Raises
    ------
    ValueError
        If ``n_perm < 1``; ``exact=True`` with more than 22 units; ``values`` is empty, has
        more than two dimensions or holds an infinite value; or ``groups`` does not have one
        label per row or holds a missing label (None, NaN, empty string).

    Notes
    -----
    *Null hypothesis.* The gap of each unit (row, or group) is symmetrically distributed
    around zero, independently across units: A and B are exchangeable, so swapping their
    labels for a unit, which flips the sign of its gap, gives an equally likely dataset. No
    normality is assumed; skewed magnitudes are fine as long as the sign is symmetric.

    *Statistic.* For column ``j`` the statistic is ``T = mean`` of its non-missing values.
    Let ``S[u, j]`` be the sum of the non-missing values of unit ``u`` in column ``j`` and
    ``n_j`` the number of non-missing rows. A sign pattern ``s`` gives
    ``T* = (s @ S)[j] / n_j``. The same patterns are used for every column, so the columns'
    p-values come from one shared set of flips.

    *P-values.* Exact: ``p = #{patterns with |T*| >= |T|} / 2 ** U``; the identity pattern
    is one of them, so with ``U`` units the smallest possible two-sided p is ``2 / 2 ** U``
    (all-plus and all-minus). At least 6 units are therefore needed to reach p < 0.05
    (``2 / 64 = 0.031``; 5 units give at best ``2 / 32 = 0.0625``). Monte Carlo:
    ``p = (1 + #{|T*| >= |T|}) / (n_perm + 1)``, which counts the observed data as one of
    the patterns, is never 0 (smallest value ``1 / (n_perm + 1)``) and is a valid p-value.
    Ties ``|T*| == |T|`` count as at least as extreme, with a tiny tolerance for
    floating-point rounding.

    *Grouped flips.* Use ``groups`` when rows are not independent, for example several
    rows per donor: those rows share the donor's quirks, and flipping them one by one would
    treat the donor's shared deviation as many independent pieces of evidence, giving
    p-values that are far too small. With groups, a unit is a whole group and all its rows
    flip together, for the same reason the grouped bootstrap resamples whole groups. Then
    ``U`` is the number of groups, so few groups mean coarse p-values (4 groups: at best
    ``2 / 16 = 0.125``).

    Edge cases:

    * Every column is computed on its own, so its statistic and p-value are bit-identical
      whatever other columns ``values`` holds (with the same ``seed`` and ``groups``).
    * Missing values are handled per column; other columns are unaffected. A unit with no
      non-missing value in a column contributes 0 to every flipped sum there.
    * A column with no non-missing value has NaN ``statistic`` and ``p_value``.
    * A column whose data lie in a single unit has ``p_value == 1.0``: one perturbation (or
      one donor) can never be significant.
    * An all-zero column has ``statistic == 0`` and ``p_value == 1.0``.
    * Zeros among non-zero values are kept: they count in ``n`` and in the mean, and
      flipping them changes nothing.
    """
    data = _validated_values(values)
    if n_perm < 1:
        raise ValueError(f"n_perm must be at least 1, got {n_perm}")
    n_rows, n_cols = data.shape
    present = ~np.isnan(data)
    filled = np.where(present, data, 0.0)
    if groups is None:
        unit_sums = filled
        unit_has_data = present
    else:
        group_of_row, n_groups = _group_index(groups, n_rows)
        unit_sums = np.zeros((n_groups, n_cols))
        np.add.at(unit_sums, group_of_row, filled)
        counts = np.zeros((n_groups, n_cols), dtype=np.int64)
        np.add.at(counts, group_of_row, present.astype(np.int64))
        unit_has_data = counts > 0
    n_units_total = unit_sums.shape[0]

    if exact is None:
        use_exact = n_units_total <= MAX_EXACT_UNITS and (1 << n_units_total) <= n_perm
    elif exact:
        if n_units_total > MAX_EXACT_UNITS:
            raise ValueError(
                f"exact=True enumerates 2**U sign patterns and allows at most "
                f"{MAX_EXACT_UNITS} units, got U = {n_units_total}"
            )
        use_exact = True
    else:
        use_exact = False

    n = present.sum(axis=0).astype(np.int64)
    n_units = unit_has_data.sum(axis=0).astype(np.int64)
    observed = _column_sums(unit_sums)
    statistic = np.full(n_cols, np.nan)
    np.divide(observed, n, out=statistic, where=n > 0)

    # Ties: patterns whose flipped sum equals the observed one in exact arithmetic (for
    # example the identity and the all-minus pattern, or any pattern when only one unit has
    # data or all gaps are zero) must count as "at least as extreme", but the product
    # may round them a few ulps below |observed|. Its rounding error is bounded by a small
    # multiple of eps * sum_u |S[u, j]|, so we lower the threshold by 1e-12 times that scale
    # (far above rounding, far below any real difference between distinct sums). Comparing
    # sums instead of means is equivalent because n_j > 0 is the same for every pattern.
    scale = _column_sums(np.abs(unit_sums))
    threshold = np.abs(observed) - _TIE_RTOL * scale

    hits = np.zeros(n_cols, dtype=np.int64)
    # Each column is flipped on its own, by a matrix-vector product with that column alone, and
    # the chunk size does not depend on the number of columns: a column's flipped sums, and so
    # its p-value, are then bit-identical whatever other columns are present (see the note on
    # column independence in _common.py).
    chunk = max(1, _CHUNK_ENTRIES // n_units_total)
    columns = [np.ascontiguousarray(unit_sums[:, j]) for j in range(n_cols)]
    if use_exact:
        patterns: Iterator[FloatArray] = _all_sign_patterns(n_units_total, chunk)
        n_evaluated = 1 << n_units_total
    else:
        patterns = _random_sign_patterns(n_units_total, n_perm, chunk, np.random.default_rng(seed))
        n_evaluated = int(n_perm)
    for signs in patterns:
        for j, column in enumerate(columns):
            hits[j] += np.count_nonzero(np.abs(signs @ column) >= threshold[j])

    # Exact: share of all patterns. Monte Carlo: add-one estimator (observed data counted once).
    raw_p = hits / float(n_evaluated) if use_exact else (1.0 + hits) / (n_evaluated + 1.0)
    p_value = np.asarray(np.minimum(raw_p, 1.0), dtype=np.float64)
    p_value[n == 0] = np.nan

    return PermutationResult(
        statistic=statistic,
        p_value=p_value,
        n=n,
        n_units=n_units,
        n_perm=n_evaluated,
        exact=use_exact,
    )


def _all_sign_patterns(n_units: int, chunk: int) -> Iterator[FloatArray]:
    """Yield all ``2 ** n_units`` sign vectors (code 0 is all plus), ``chunk`` rows at a time.

    Pattern number ``c`` has sign ``-1`` for unit ``u`` exactly when bit ``u`` of ``c`` is set.
    """
    total = 1 << n_units
    bit = np.arange(n_units, dtype=np.int64)
    for start in range(0, total, chunk):
        codes = np.arange(start, min(start + chunk, total), dtype=np.int64)
        bits = (codes[:, None] >> bit) & 1
        yield 1.0 - 2.0 * bits.astype(np.float64)


def _random_sign_patterns(
    n_units: int, n_perm: int, chunk: int, rng: np.random.Generator
) -> Iterator[FloatArray]:
    """Yield ``n_perm`` uniform random sign vectors, ``chunk`` rows at a time.

    Signs come from consecutive ``rng.random()`` doubles (``< 0.5`` means minus), so the
    stream of patterns does not depend on ``chunk`` and hence not on the number of columns.
    """
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        yield np.where(rng.random((k, n_units)) < 0.5, -1.0, 1.0)
        done += k
