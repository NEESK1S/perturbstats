"""Readers for cell-eval output files.

The file layout is documented in ``docs/cell-eval-schema.md``: cell-eval's per-perturbation
``results.csv`` is a wide table whose first column, ``perturbation``, holds the perturbation id,
followed by one float column per metric. Rows must be joined on ``perturbation``, never on
position, and a metric that errored in cell-eval is silently missing as a column.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = ["PairedScores", "PairingWarning", "SchemaError", "read_pair", "read_scores"]

PERTURBATION_COLUMN = "perturbation"
"""Name of the perturbation id column in every cell-eval per-perturbation file."""

ScoreSource = Union[str, "os.PathLike[str]", pd.DataFrame]
"""A path to a cell-eval per-perturbation CSV, or the same table already loaded as a DataFrame."""

_MAX_NAMED = 5


class SchemaError(ValueError):
    """A score table does not have the layout cell-eval writes, or two tables cannot be paired."""


class PairingWarning(UserWarning):
    """Rows were dropped while pairing two score tables (perturbations present in only one)."""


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

    Notes
    -----
    The arrays are copied on construction and made read-only, so a ``PairedScores`` cannot be
    changed after it is built. Two instances compare equal when their ids, metric names and
    arrays are equal (NaN equal to NaN).
    """

    perturbations: tuple[str, ...]
    metrics: tuple[str, ...]
    a: npt.NDArray[np.float64]
    b: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        perturbations = tuple(self.perturbations)
        metrics = tuple(self.metrics)
        for kind, names in (("perturbation", perturbations), ("metric", metrics)):
            if not all(isinstance(name, str) for name in names):
                raise TypeError(f"every {kind} name must be a str")
            if len(set(names)) != len(names):
                raise ValueError(f"{kind} names must be unique")
        expected = (len(perturbations), len(metrics))
        arrays: dict[str, npt.NDArray[np.float64]] = {}
        for field_name in ("a", "b"):
            array = np.array(getattr(self, field_name), dtype=np.float64, copy=True)
            if array.shape != expected:
                raise ValueError(
                    f"{field_name} has shape {array.shape}, expected {expected} "
                    "(n_perturbations, n_metrics)"
                )
            array.setflags(write=False)
            arrays[field_name] = array
        object.__setattr__(self, "perturbations", perturbations)
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "a", arrays["a"])
        object.__setattr__(self, "b", arrays["b"])

    @property
    def n_perturbations(self) -> int:
        """Number of paired perturbations (rows)."""
        return len(self.perturbations)

    @property
    def n_metrics(self) -> int:
        """Number of metrics (columns)."""
        return len(self.metrics)

    def to_frame(self) -> pd.DataFrame:
        """Return the scores as a long, tidy table.

        Returns
        -------
        pandas.DataFrame
            One row per (perturbation, metric) pair, perturbation-major, with columns
            ``perturbation``, ``metric``, ``a`` and ``b``.
        """
        tidy: pd.DataFrame = pd.DataFrame(
            {
                "perturbation": np.repeat(
                    np.array(self.perturbations, dtype=object), self.n_metrics
                ),
                "metric": np.tile(np.array(self.metrics, dtype=object), self.n_perturbations),
                "a": self.a.ravel(),
                "b": self.b.ravel(),
            }
        )
        return tidy

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PairedScores):
            return NotImplemented
        return (
            self.perturbations == other.perturbations
            and self.metrics == other.metrics
            and bool(np.array_equal(self.a, other.a, equal_nan=True))
            and bool(np.array_equal(self.b, other.b, equal_nan=True))
        )

    __hash__ = None  # type: ignore[assignment]


def read_scores(source: ScoreSource) -> pd.DataFrame:
    """Read one cell-eval per-perturbation score table (``results.csv``).

    Parameters
    ----------
    source : str, os.PathLike or pandas.DataFrame
        Path to the CSV file, or the wide table already loaded (it is copied, never modified).
        A DataFrame may hold the ids in a ``perturbation`` column or in an index of that name
        (as returned by this function).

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
        or an infinite value. The message names the file and the columns found.
    """
    return _read_scores(source, _describe(source))


def read_pair(a: ScoreSource, b: ScoreSource) -> PairedScores:
    """Read two models' per-perturbation score tables and pair them by perturbation and metric.

    Parameters
    ----------
    a, b : str, os.PathLike or pandas.DataFrame
        Score tables of model A and model B, each as accepted by :func:`read_scores`.

    Returns
    -------
    PairedScores
        Scores of the perturbations present in both tables, sorted by perturbation id so the
        result does not depend on the row order of the inputs. Metrics are in A's column order.

    Raises
    ------
    SchemaError
        If either table is malformed (see :func:`read_scores`), if the two tables do not have
        the same set of metric columns (cell-eval omits a metric that errored), or if they share
        no perturbation.

    Warns
    -----
    PairingWarning
        Once, if perturbations present in only one table were dropped; the message says how
        many from each side and how many remain.
    """
    label_a = f"model A ({_describe(a)})"
    label_b = f"model B ({_describe(b)})"
    scores_a = _read_scores(a, label_a)
    scores_b = _read_scores(b, label_b)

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

    return PairedScores(
        perturbations=tuple(shared),
        metrics=tuple(metrics_a),
        a=scores_a.loc[shared, metrics_a].to_numpy(dtype=np.float64),
        b=scores_b.loc[shared, metrics_a].to_numpy(dtype=np.float64),
    )


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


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


def _read_scores(source: ScoreSource, label: str) -> pd.DataFrame:
    raw = _load_raw(source, label)
    columns = list(raw.columns)
    found = f"columns found: {_first([str(c) for c in columns])} ({len(columns)} in total)"

    if not all(isinstance(column, str) for column in columns):
        raise SchemaError(f"{label}: every column name must be a string; {found}")
    duplicated_columns = sorted({c for c in columns if columns.count(c) > 1})
    if duplicated_columns:
        raise SchemaError(
            f"{label}: duplicate column name(s) {_first(duplicated_columns)}; {found}"
        )
    if PERTURBATION_COLUMN not in columns:
        raise SchemaError(
            f"{label}: no '{PERTURBATION_COLUMN}' column (cell-eval always writes it first); "
            f"{found}"
        )
    metrics = [c for c in columns if c != PERTURBATION_COLUMN]
    if not metrics:
        raise SchemaError(f"{label}: no metric columns besides '{PERTURBATION_COLUMN}'; {found}")
    if len(raw) == 0:
        raise SchemaError(f"{label}: no perturbation rows; {found}")

    ids = _perturbation_ids(raw[PERTURBATION_COLUMN], label)
    values = {metric: _metric_values(raw[metric], metric, label) for metric in metrics}

    scores: pd.DataFrame = pd.DataFrame(
        values, index=pd.Index(ids, name=PERTURBATION_COLUMN), columns=metrics
    )
    return scores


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
