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
