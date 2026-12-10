"""Private helpers shared by the statistics modules (validation, group labels, type aliases)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
SeedLike = int | np.random.Generator | None
GroupsLike = Sequence[Hashable] | npt.NDArray[Any]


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


# Column independence
# -------------------
# A metric's numbers must not depend, even in the last bit, on which other metrics are in the
# same array (compare() computes one metric at a time; direct callers may pass many). Two
# NumPy operations break that when applied to a whole (n, m) array at once:
#
# * ``left @ values`` is one matrix-matrix product (BLAS gemm). How gemm splits and orders the
#   additions for a column depends on the CPU kernel OpenBLAS picks and on the other columns,
#   so a column's result can differ from the product with that column alone.
# * ``values.sum(axis=0)`` adds the rows one after another for m > 1 columns but uses
#   pairwise summation for a single (contiguous) column.
#
# The helpers below therefore work on one contiguous column at a time: every column goes
# through exactly the same computation whatever other columns are present, on every kernel.
# For a single column they give the same bits as the whole-array expressions did.


def _column_sums(values: FloatArray) -> FloatArray:
    """Sum of each column of a 2-D array, each computed on its own (see above)."""
    out = np.empty(values.shape[1], dtype=np.float64)
    for j in range(values.shape[1]):
        out[j] = np.ascontiguousarray(values[:, j]).sum()
    return out


def _column_products(left: FloatArray, right: FloatArray) -> FloatArray:
    """``left @ right`` for ``(k, n)`` and ``(n, m)`` arrays, one column of ``right`` at a time.

    Each column is a matrix-vector product of ``left`` with that column alone (see above).
    """
    out = np.empty((left.shape[0], right.shape[1]), dtype=np.float64)
    for j in range(right.shape[1]):
        out[:, j] = left @ np.ascontiguousarray(right[:, j])
    return out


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
