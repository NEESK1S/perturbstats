"""Readers for cell-eval output files.

The file layout is documented in ``docs/cell-eval-schema.md``: cell-eval's per-perturbation
``results.csv`` is a wide table whose first column, ``perturbation``, holds the perturbation id,
followed by one float column per metric. Rows must be joined on ``perturbation``, never on
position, and a metric that errored in cell-eval is silently missing as a column.

cell-eval's real-versus-real ``ceiling_results.csv`` has exactly the same layout; it holds the raw
half-versus-half score of each perturbation (no Spearman-Brown correction, see section 9 of the
schema document) and is read with :func:`read_ceiling`.

cell-eval's files have no group column. For grouped resampling (e.g. by donor) the group label of
each perturbation comes either from an extra text column of the score tables (``group_col``) or
from a separate perturbation-to-group mapping (``groups``); see :func:`read_pair`.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = [
    "CeilingScores",
    "CeilingWarning",
    "PairedScores",
    "PairingWarning",
    "SchemaError",
    "read_ceiling",
    "read_pair",
    "read_scores",
]

PERTURBATION_COLUMN = "perturbation"
"""Name of the perturbation id column in every cell-eval per-perturbation file."""

ScoreSource = Union[str, "os.PathLike[str]", pd.DataFrame]
"""A path to a cell-eval per-perturbation CSV, or the same table already loaded as a DataFrame."""

_GroupLabels = dict[str, str | None]
"""Perturbation id -> group label (stripped text), None where the row has no group."""

_MAX_NAMED = 5


class SchemaError(ValueError):
    """A score table does not have the layout cell-eval writes, or two tables cannot be paired."""


class PairingWarning(UserWarning):
    """Rows were dropped while pairing two score tables (perturbations present in only one)."""


class CeilingWarning(UserWarning):
    """The real-versus-real ceiling is missing for some metrics or perturbations of a pair."""


@dataclass(frozen=True, eq=False)
class PairedScores:
    """Scores of two models on the same perturbations and metrics, aligned row by row.

    Parameters
    ----------
    perturbations : tuple of str
        Perturbation ids; row ``i`` of ``a`` and ``b`` belongs to ``perturbations[i]``.
    metrics : tuple of str
        Metric names; column ``j`` of ``a`` and ``b`` belongs to ``metrics[j]``.
    a : numpy.ndarray of float64, shape (n_perturbations, n_metrics)
        Scores of model A. May contain NaN (a missing score).
    b : numpy.ndarray of float64, shape (n_perturbations, n_metrics)
        Scores of model B, aligned with ``a``.
    groups : tuple of str, optional
        Group label (e.g. donor) of each perturbation, in the order of ``perturbations``, for
        grouped resampling; None (the default) when no grouping was requested. Every label is a
        non-empty string.

    Notes
    -----
    The arrays are copied on construction and made read-only, so a ``PairedScores`` cannot be
    changed after it is built. Two instances compare equal when their ids, metric names, arrays
    (NaN equal to NaN) and groups are equal.
    """

    perturbations: tuple[str, ...]
    metrics: tuple[str, ...]
    a: npt.NDArray[np.float64]
    b: npt.NDArray[np.float64]
    groups: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        perturbations = _validated_names(self.perturbations, "perturbation")
        metrics = _validated_names(self.metrics, "metric")
        expected = (len(perturbations), len(metrics))
        object.__setattr__(self, "perturbations", perturbations)
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "a", _frozen_array(self.a, "a", expected))
        object.__setattr__(self, "b", _frozen_array(self.b, "b", expected))
        if self.groups is not None:
            object.__setattr__(self, "groups", _validated_groups(self.groups, len(perturbations)))

    @property
    def n_perturbations(self) -> int:
        """Number of paired perturbations (rows)."""
        return len(self.perturbations)

    @property
    def n_metrics(self) -> int:
        """Number of metrics (columns)."""
        return len(self.metrics)

    @property
    def n_groups(self) -> int | None:
        """Number of distinct group labels, or None when no grouping was requested."""
        return None if self.groups is None else len(set(self.groups))

    def to_frame(self) -> pd.DataFrame:
        """Return the scores as a long, tidy table.

        Returns
        -------
        pandas.DataFrame
            One row per (perturbation, metric) pair, perturbation-major, with columns
            ``perturbation``, ``metric``, ``a`` and ``b``; when groups are present, a ``group``
            column follows ``perturbation``.
        """
        columns: dict[str, npt.NDArray[np.generic]] = {
            "perturbation": np.repeat(np.array(self.perturbations, dtype=object), self.n_metrics)
        }
        if self.groups is not None:
            columns["group"] = np.repeat(np.array(self.groups, dtype=object), self.n_metrics)
        columns["metric"] = np.tile(np.array(self.metrics, dtype=object), self.n_perturbations)
        columns["a"] = self.a.ravel()
        columns["b"] = self.b.ravel()
        tidy: pd.DataFrame = pd.DataFrame(columns)
        return tidy

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PairedScores):
            return NotImplemented
        return (
            self.perturbations == other.perturbations
            and self.metrics == other.metrics
            and bool(np.array_equal(self.a, other.a, equal_nan=True))
            and bool(np.array_equal(self.b, other.b, equal_nan=True))
            and self.groups == other.groups
        )

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True, eq=False)
class CeilingScores:
    """Real-versus-real ceiling scores aligned to the perturbations and metrics of a pair.

    Parameters
    ----------
    perturbations : tuple of str
        Perturbation ids; row ``i`` of ``values`` belongs to ``perturbations[i]``.
    metrics : tuple of str
        Metric names; column ``j`` of ``values`` belongs to ``metrics[j]``.
    values : numpy.ndarray of float64, shape (n_perturbations, n_metrics)
        cell-eval's raw half-versus-half score per perturbation and metric, as written in
        ``ceiling_results.csv`` (no Spearman-Brown correction, no aggregation). NaN where there
        is no ceiling value: the metric or the perturbation is absent from the ceiling file, or
        cell-eval wrote no value.

    Notes
    -----
    The array is copied on construction and made read-only. Two instances compare equal when
    their ids, metric names and values are equal (NaN equal to NaN).
    """

    perturbations: tuple[str, ...]
    metrics: tuple[str, ...]
    values: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        perturbations = _validated_names(self.perturbations, "perturbation")
        metrics = _validated_names(self.metrics, "metric")
        expected = (len(perturbations), len(metrics))
        object.__setattr__(self, "perturbations", perturbations)
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "values", _frozen_array(self.values, "values", expected))

    @property
    def n_available(self) -> dict[str, int]:
        """Per metric (in metric order), the number of perturbations with a finite ceiling."""
        counts = np.isfinite(self.values).sum(axis=0)
        return {metric: int(count) for metric, count in zip(self.metrics, counts, strict=True)}

    @property
    def missing_metrics(self) -> tuple[str, ...]:
        """Metrics without any ceiling value (their column is entirely NaN), in metric order."""
        return tuple(metric for metric, count in self.n_available.items() if count == 0)

    def coverage(self) -> pd.DataFrame:
        """Return how much of each metric has a ceiling.

        Returns
        -------
        pandas.DataFrame
            One row per metric, in metric order, with columns ``metric``, ``n_perturbations``
            (number of paired perturbations), ``n_with_ceiling`` (perturbations with a finite
            ceiling value) and ``has_ceiling`` (bool, at least one such perturbation).
        """
        available = self.n_available
        n_with = np.array([available[m] for m in self.metrics], dtype=np.int64)
        table: pd.DataFrame = pd.DataFrame(
            {
                "metric": np.array(self.metrics, dtype=object),
                "n_perturbations": np.full(len(self.metrics), len(self.perturbations), np.int64),
                "n_with_ceiling": n_with,
                "has_ceiling": n_with > 0,
            }
        )
        return table

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CeilingScores):
            return NotImplemented
        return (
            self.perturbations == other.perturbations
            and self.metrics == other.metrics
            and bool(np.array_equal(self.values, other.values, equal_nan=True))
        )

    __hash__ = None  # type: ignore[assignment]


def read_scores(source: ScoreSource, *, group_col: str | None = None) -> pd.DataFrame:
    """Read one cell-eval per-perturbation score table (``results.csv``).

    Parameters
    ----------
    source : str, os.PathLike or pandas.DataFrame
        Path to the CSV file, or the wide table already loaded (it is copied, never modified).
        A DataFrame may hold the ids in a ``perturbation`` column or in an index of that name
        (as returned by this function).
    group_col : str, optional
        Name of a group column (e.g. ``donor``) that the table carries besides the metrics. It
        must exist and is left out of the returned table; its values are not checked.

    Returns
    -------
    pandas.DataFrame
        Indexed by perturbation id (index name ``perturbation``, string values, file order),
        with one float64 column per metric in file order. Empty fields and the text ``NaN`` are
        kept as NaN; nothing is dropped or filled.

    Raises
    ------
    SchemaError
        If the table has no ``perturbation`` column, a missing or duplicated perturbation id, a
        duplicated column name, no metric columns, no rows, a metric column that is not numeric,
        or an infinite value. The message names the file and the columns found. Also if
        ``group_col`` is given and the table has no such column.
    ValueError
        If ``group_col`` is ``"perturbation"``.
    """
    _check_group_col(group_col)
    label = _describe(source)
    scores, labels = _read_scores(source, label, group_col)
    if group_col is not None and labels is None:
        raise SchemaError(_no_group_column(label, group_col, source))
    return scores


def read_pair(
    a: ScoreSource,
    b: ScoreSource,
    *,
    group_col: str | None = None,
    groups: ScoreSource | Mapping[str, str] | None = None,
) -> PairedScores:
    """Read two models' per-perturbation score tables and pair them by perturbation and metric.

    Parameters
    ----------
    a, b : str, os.PathLike or pandas.DataFrame
        Score tables of model A and model B, each as accepted by :func:`read_scores`.
    group_col : str, optional
        Name of the group column (e.g. ``donor``). Without ``groups``, the score tables hold the
        group label of each perturbation in this column; it must be in at least one of them,
        and where it is in both, the labels of every paired perturbation must agree (a label
        missing on one side is taken from the other). With ``groups``, it names the label
        column of that table. Either way the column is never read as a metric.
    groups : str, os.PathLike, pandas.DataFrame or Mapping of str to str, optional
        A separate source of group labels: a mapping from perturbation id to label, or a CSV
        path or DataFrame with a ``perturbation`` column and the label column (named by
        ``group_col``, or else the table's only other column). When given, a ``group_col``
        column of the score tables is dropped but its values are not used. Ids that are not
        paired are ignored.

    Returns
    -------
    PairedScores
        Scores of the perturbations present in both tables, sorted by perturbation id so the
        result does not depend on the row order of the inputs. Metrics are in A's column order.
        ``groups`` holds each paired perturbation's label (stripped text, numbers written as
        text), or None if neither ``group_col`` nor ``groups`` was given.

    Raises
    ------
    SchemaError
        If either table is malformed (see :func:`read_scores`), if the two tables do not have
        the same set of metric columns (cell-eval omits a metric that errored), or if they share
        no perturbation. When grouping is requested: if the group column is in neither table,
        if A and B give different labels to a paired perturbation, if the separate group table
        is malformed (no ``perturbation`` column, duplicate ids, label column not found or not
        unique), or if any paired perturbation has no group (missing, empty or blank label).
    ValueError
        If ``group_col`` is ``"perturbation"``.

    Warns
    -----
    PairingWarning
        Once, if perturbations present in only one table were dropped; the message says how
        many from each side and how many remain.
    """
    _check_group_col(group_col)
    label_a = f"model A ({_describe(a)})"
    label_b = f"model B ({_describe(b)})"
    scores_a, labels_a = _read_scores(a, label_a, group_col)
    scores_b, labels_b = _read_scores(b, label_b, group_col)

    metrics_a = list(scores_a.columns)
    metrics_b = list(scores_b.columns)
    set_a, set_b = set(metrics_a), set(metrics_b)
    only_a_metrics = [m for m in metrics_a if m not in set_b]
    only_b_metrics = [m for m in metrics_b if m not in set_a]
    if only_a_metrics or only_b_metrics:
        raise SchemaError(
            f"{label_a} and {label_b} have different metric columns "
            f"(only in A: {_join(only_a_metrics)}; only in B: {_join(only_b_metrics)}). "
            "cell-eval leaves out a metric whose computation failed; rerun it or drop the "
            "metric from both tables."
        )

    ids_a = set(scores_a.index)
    ids_b = set(scores_b.index)
    shared = sorted(ids_a & ids_b)
    n_only_a = len(ids_a - ids_b)
    n_only_b = len(ids_b - ids_a)
    if not shared:
        raise SchemaError(
            f"No perturbation is present in both {label_a} and {label_b} "
            f"({len(ids_a)} in A, {len(ids_b)} in B); nothing can be paired."
        )
    if n_only_a or n_only_b:
        warnings.warn(
            f"Dropped {n_only_a + n_only_b} perturbation(s) found in only one file "
            f"({n_only_a} only in A, {n_only_b} only in B); "
            f"{len(shared)} paired perturbations remain.",
            PairingWarning,
            stacklevel=2,
        )

    paired_groups: tuple[str, ...] | None = None
    if groups is not None:
        labels, origin = _read_group_source(groups, group_col)
        paired_groups = _paired_groups(shared, labels, origin)
    elif group_col is not None:
        labels, origin = _labels_from_columns(
            group_col, (label_a, labels_a, a), (label_b, labels_b, b), shared
        )
        paired_groups = _paired_groups(shared, labels, origin)

    return PairedScores(
        perturbations=tuple(shared),
        metrics=tuple(metrics_a),
        a=scores_a.loc[shared, metrics_a].to_numpy(dtype=np.float64),
        b=scores_b.loc[shared, metrics_a].to_numpy(dtype=np.float64),
        groups=paired_groups,
    )


def read_ceiling(
    source: ScoreSource, pair: PairedScores, *, group_col: str | None = None
) -> CeilingScores:
    """Read cell-eval's real-versus-real ceiling and align it to a pair of models' scores.

    Parameters
    ----------
    source : str, os.PathLike or pandas.DataFrame
        cell-eval's ``ceiling_results.csv`` (same layout as ``results.csv``; see
        :func:`read_scores`). Not ``agg_ceiling_results.csv``, which has no per-perturbation
        rows.
    pair : PairedScores
        The paired model scores, e.g. from :func:`read_pair`. The ceiling is aligned to its
        perturbations (rows) and metrics (columns) by id and by name, never by position.
    group_col : str, optional
        Name of a group column (e.g. ``donor``) that the ceiling file may carry besides the
        metrics. If present it is ignored (the ceiling never defines the groups); if absent,
        that is fine.

    Returns
    -------
    CeilingScores
        The raw per-perturbation half-versus-half scores, exactly as written (no Spearman-Brown
        correction, no aggregation), with the pair's perturbations and metrics in the pair's
        order. A pair metric without a column in the ceiling file, and a paired perturbation
        without a row in it (cell-eval drops perturbations with fewer than 2 cells from the
        ceiling), are NaN; nothing is filled. Metrics and perturbations of the ceiling file that
        are not in the pair are ignored.

    Raises
    ------
    SchemaError
        If the ceiling table is malformed (see :func:`read_scores`), or shares no perturbation
        or no metric with the pair (it is then almost certainly the wrong file).
    ValueError
        If ``group_col`` is ``"perturbation"``.

    Warns
    -----
    CeilingWarning
        Once, if any ceiling value is missing: the message says which metrics have no ceiling at
        all, how many have a ceiling for only some perturbations, and how many paired
        perturbations have no ceiling row.
    """
    _check_group_col(group_col)
    label = f"ceiling ({_describe(source)})"
    scores, _ = _read_scores(source, label, group_col)

    ceiling_ids = set(scores.index)
    ceiling_metrics = set(scores.columns)
    if not any(p in ceiling_ids for p in pair.perturbations):
        raise SchemaError(
            f"{label}: no perturbation of the ceiling file is among the "
            f"{pair.n_perturbations} paired perturbations (the ceiling file has "
            f"{len(ceiling_ids)}, e.g. {_first(sorted(ceiling_ids))}); is it the ceiling of "
            "another dataset?"
        )
    if not any(m in ceiling_metrics for m in pair.metrics):
        raise SchemaError(
            f"{label}: no metric column of the ceiling file is among the {pair.n_metrics} "
            f"metrics of the pair (the ceiling file has {_first(list(scores.columns))}); is it "
            "the right file?"
        )

    aligned = scores.reindex(index=list(pair.perturbations), columns=list(pair.metrics))
    ceiling = CeilingScores(
        perturbations=pair.perturbations,
        metrics=pair.metrics,
        values=aligned.to_numpy(dtype=np.float64, na_value=np.nan),
    )

    message = _ceiling_gaps(ceiling, [p for p in pair.perturbations if p not in ceiling_ids])
    if message:
        warnings.warn(f"{label}: {message}", CeilingWarning, stacklevel=2)
    return ceiling


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _validated_names(names: tuple[str, ...], kind: str) -> tuple[str, ...]:
    result = tuple(names)
    if not all(isinstance(name, str) for name in result):
        raise TypeError(f"every {kind} name must be a str")
    if len(set(result)) != len(result):
        raise ValueError(f"{kind} names must be unique")
    return result


def _validated_groups(groups: tuple[str, ...], n_perturbations: int) -> tuple[str, ...]:
    result = tuple(groups)
    if len(result) != n_perturbations:
        raise ValueError(
            f"groups has {len(result)} labels, expected {n_perturbations} (one per perturbation)"
        )
    if not all(isinstance(label, str) for label in result):
        raise TypeError("every group label must be a str")
    if not all(label.strip() for label in result):
        raise ValueError("every group label must be a non-empty str")
    return result


def _frozen_array(
    values: npt.ArrayLike, field_name: str, expected: tuple[int, int]
) -> npt.NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.shape != expected:
        raise ValueError(
            f"{field_name} has shape {array.shape}, expected {expected} "
            "(n_perturbations, n_metrics)"
        )
    array.setflags(write=False)
    return array


def _ceiling_gaps(ceiling: CeilingScores, rows_absent: list[str]) -> str:
    """Describe what is missing from an aligned ceiling; an empty string if nothing is."""
    n_metrics = len(ceiling.metrics)
    n_perturbations = len(ceiling.perturbations)
    available = ceiling.n_available
    missing = list(ceiling.missing_metrics)
    # A metric is "partial" when it lacks a value in a row that exists; rows absent from the
    # file are reported separately and must not make every metric look partial.
    n_rows_present = n_perturbations - len(rows_absent)
    n_partial = sum(1 for count in available.values() if 0 < count < n_rows_present)

    parts: list[str] = []
    if missing:
        verb = "has" if len(missing) == 1 else "have"
        parts.append(
            f"{len(missing)} of {n_metrics} metrics {verb} no ceiling at all: {_first(missing)}."
        )
    if n_partial:
        noun, verb = ("metric", "has") if n_partial == 1 else ("metrics", "have")
        parts.append(f"{n_partial} {noun} {verb} a ceiling for only some perturbations.")
    if rows_absent:
        verb = "has" if len(rows_absent) == 1 else "have"
        parts.append(
            f"{len(rows_absent)} of {n_perturbations} paired perturbations {verb} no ceiling "
            f"row ({_first(rows_absent)}); cell-eval leaves out perturbations with fewer than "
            "2 cells."
        )
    if not parts:
        return ""
    parts.append("The noise comparison is unavailable for metrics without a ceiling.")
    return " ".join(parts)


def _describe(source: ScoreSource) -> str:
    if isinstance(source, pd.DataFrame):
        return "DataFrame input"
    return os.fspath(source)


def _join(names: list[str]) -> str:
    return ", ".join(names) if names else "none"


def _first(names: list[str]) -> str:
    shown = ", ".join(names[:_MAX_NAMED])
    return shown + (", ..." if len(names) > _MAX_NAMED else "")


def _load_raw(source: ScoreSource, label: str) -> pd.DataFrame:
    """Return the table with object/str columns as written, duplicate column names kept."""
    if isinstance(source, pd.DataFrame):
        frame: pd.DataFrame = source.copy()
        if PERTURBATION_COLUMN not in frame.columns and frame.index.name == PERTURBATION_COLUMN:
            frame = frame.reset_index()
        return frame
    path = Path(source)
    try:
        # header=None keeps duplicate column names (pandas would rename them "x.1"); all cells
        # are read as raw text so ids such as "NA" or "001" stay exactly as written.
        raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as error:
        raise SchemaError(f"{label}: the file is empty") from error
    except pd.errors.ParserError as error:
        raise SchemaError(f"{label}: not a readable CSV file ({error})") from error
    header = list(raw.iloc[0])
    body: pd.DataFrame = raw.iloc[1:].reset_index(drop=True)
    body.columns = pd.Index(header, dtype=object)
    return body


def _found(columns: Sequence[object]) -> str:
    return f"columns found: {_first([str(c) for c in columns])} ({len(columns)} in total)"


def _checked_columns(raw: pd.DataFrame, label: str, hint: str) -> list[str]:
    """Return the column names after checking they are unique strings including the id column."""
    columns = list(raw.columns)
    found = _found(columns)
    if not all(isinstance(column, str) for column in columns):
        raise SchemaError(f"{label}: every column name must be a string; {found}")
    duplicated_columns = sorted({c for c in columns if columns.count(c) > 1})
    if duplicated_columns:
        raise SchemaError(
            f"{label}: duplicate column name(s) {_first(duplicated_columns)}; {found}"
        )
    if PERTURBATION_COLUMN not in columns:
        raise SchemaError(f"{label}: no '{PERTURBATION_COLUMN}' column{hint}; {found}")
    return [str(c) for c in columns]


def _read_scores(
    source: ScoreSource, label: str, group_col: str | None = None
) -> tuple[pd.DataFrame, _GroupLabels | None]:
    """Read and check a score table.

    Returns the metric table and, when ``group_col`` names a column of the table, the group
    label of each row (that column is never a metric). The labels are None when ``group_col`` is
    None or the table has no such column; the caller decides whether that is an error.
    """
    raw = _load_raw(source, label)
    columns = _checked_columns(raw, label, " (cell-eval always writes it first)")
    found = _found(list(raw.columns))
    has_group = group_col is not None and group_col in columns
    metrics = [
        c for c in columns if c != PERTURBATION_COLUMN and not (has_group and c == group_col)
    ]
    if not metrics:
        raise SchemaError(f"{label}: no metric columns besides '{PERTURBATION_COLUMN}'; {found}")
    if len(raw) == 0:
        raise SchemaError(f"{label}: no perturbation rows; {found}")

    ids = _perturbation_ids(raw[PERTURBATION_COLUMN], label)
    values = {metric: _metric_values(raw[metric], metric, label) for metric in metrics}

    scores: pd.DataFrame = pd.DataFrame(
        values, index=pd.Index(ids, name=PERTURBATION_COLUMN), columns=metrics
    )
    labels: _GroupLabels | None = None
    if has_group:
        labels = dict(zip(ids, (_group_label(v) for v in raw[group_col].tolist()), strict=True))
    return scores, labels


def _check_group_col(group_col: str | None) -> None:
    if group_col == PERTURBATION_COLUMN:
        raise ValueError(
            f"group_col cannot be '{PERTURBATION_COLUMN}': that column holds the perturbation ids"
        )


def _group_label(value: object) -> str | None:
    """Return a group label as stripped text; None if missing, empty or only whitespace."""
    if _is_missing(value):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        # A numeric DataFrame column that also holds NaN is float; 3.0 there was written as 3.
        text = str(int(value))
    else:
        text = str(value).strip()
    return text or None


def _no_group_column(label: str, group_col: str, source: ScoreSource) -> str:
    raw = _load_raw(source, label)
    return f"{label}: no group column '{group_col}'; {_found(list(raw.columns))}"


def _labels_from_columns(
    group_col: str,
    side_a: tuple[str, _GroupLabels | None, ScoreSource],
    side_b: tuple[str, _GroupLabels | None, ScoreSource],
    shared: list[str],
) -> tuple[_GroupLabels, str]:
    """Combine the group column of the two score tables; return the labels and their origin."""
    label_a, labels_a, source_a = side_a
    label_b, labels_b, source_b = side_b
    if labels_a is None:
        if labels_b is None:
            raise SchemaError(
                f"Group column '{group_col}' was requested but is in neither score table "
                f"({_no_group_column(label_a, group_col, source_a)}; "
                f"{_no_group_column(label_b, group_col, source_b)})."
            )
        return labels_b, f"column '{group_col}' of {label_b}"
    if labels_b is None:
        return labels_a, f"column '{group_col}' of {label_a}"

    disagree = [
        p
        for p in shared
        if labels_a[p] is not None and labels_b[p] is not None and labels_a[p] != labels_b[p]
    ]
    if disagree:
        raise SchemaError(
            f"{label_a} and {label_b} disagree on the group column '{group_col}' for "
            f"{len(disagree)} of {len(shared)} paired perturbations ({_first(disagree)})."
        )
    combined: _GroupLabels = {p: labels_a[p] or labels_b[p] for p in shared}
    return combined, f"column '{group_col}' of {label_a} and {label_b}"


def _read_group_source(
    groups: ScoreSource | Mapping[str, str], group_col: str | None
) -> tuple[_GroupLabels, str]:
    """Read a separate perturbation-to-group source; return the labels and their origin."""
    if isinstance(groups, Mapping):
        labels: _GroupLabels = {str(key): _group_label(value) for key, value in groups.items()}
        return labels, "the group mapping"

    label = f"group table ({_describe(groups)})"
    raw = _load_raw(groups, label)
    columns = _checked_columns(raw, label, "")
    others = [c for c in columns if c != PERTURBATION_COLUMN]
    found = _found(list(raw.columns))
    if group_col is None:
        if len(others) != 1:
            raise SchemaError(
                f"{label}: cannot tell which column holds the group label; pass group_col to "
                f"name one of {_first(others)}; {found}"
                if others
                else f"{label}: no group column besides '{PERTURBATION_COLUMN}'; {found}"
            )
        column = others[0]
    else:
        if group_col not in columns:
            raise SchemaError(f"{label}: no group column '{group_col}'; {found}")
        column = group_col
    ids = _perturbation_ids(raw[PERTURBATION_COLUMN], label)
    labels = dict(zip(ids, (_group_label(v) for v in raw[column].tolist()), strict=True))
    return labels, f"column '{column}' of {label}"


def _paired_groups(shared: list[str], labels: _GroupLabels, origin: str) -> tuple[str, ...]:
    """Return the label of every paired perturbation; SchemaError if any has none."""
    paired = [labels.get(p) for p in shared]
    without = [p for p, group in zip(shared, paired, strict=True) if group is None]
    if without:
        verb = "has" if len(without) == 1 else "have"
        raise SchemaError(
            f"Grouping was requested but {len(without)} of {len(shared)} paired perturbations "
            f"{verb} no group in {origin} (missing, empty or blank label): {_first(without)} "
            "(every paired perturbation needs a group label)."
        )
    return tuple(group for group in paired if group is not None)


def _perturbation_ids(column: pd.Series, label: str) -> list[str]:
    ids: list[str] = []
    missing_rows: list[str] = []
    for row, value in enumerate(column.tolist(), start=1):
        if _is_missing(value) or (isinstance(value, str) and not value.strip()):
            missing_rows.append(str(row))
            ids.append("")
        else:
            ids.append(str(value))
    if missing_rows:
        raise SchemaError(
            f"{label}: missing perturbation id in {len(missing_rows)} row(s) "
            f"(data row {_first(missing_rows)})"
        )
    counts = pd.Series(ids).value_counts(sort=False)
    duplicated = [str(p) for p in counts.index[counts.to_numpy() > 1]]
    if duplicated:
        raise SchemaError(
            f"{label}: duplicate perturbation id(s), {len(duplicated)} in total: "
            f"{_first(duplicated)}"
        )
    return ids


def _metric_values(column: pd.Series, metric: str, label: str) -> npt.NDArray[np.float64]:
    if pd.api.types.is_bool_dtype(column.dtype):
        raise SchemaError(f"{label}: metric column '{metric}' is not numeric (boolean values)")
    values: npt.NDArray[np.float64]
    if pd.api.types.is_numeric_dtype(column.dtype) and not pd.api.types.is_complex_dtype(
        column.dtype
    ):
        values = column.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        parsed: list[float] = []
        bad: list[str] = []
        for value in column.tolist():
            number = _parse_float(value)
            if number is None:
                bad.append(repr(value))
            else:
                parsed.append(number)
        if bad:
            raise SchemaError(
                f"{label}: metric column '{metric}' is not numeric "
                f"({len(bad)} value(s) such as {_first(bad)})"
            )
        values = np.array(parsed, dtype=np.float64)
    if np.isinf(values).any():
        raise SchemaError(f"{label}: infinite value in metric column '{metric}'")
    return values


def _is_missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value))


def _parse_float(value: object) -> float | None:
    """Return ``value`` as a float, NaN for an empty field or a missing value, None if invalid."""
    if _is_missing(value):
        return math.nan
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return math.nan
        try:
            return float(text)
        except ValueError:
            return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return None
