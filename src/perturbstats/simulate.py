"""Simulated score tables with a known gap and a known data noise (checklist item VAL-01).

:func:`simulate_scores` writes what cell-eval would write for two models and for the real data's
half-versus-half ceiling, but with the truth planted: the mean signed gap between the models and
the noise ``N`` of ``docs/methods.md`` (section 5) are chosen by the caller. The tables use
cell-eval's own wide layout, so they go through :func:`perturbstats.read_pair` and
:func:`perturbstats.read_ceiling` like real output. ``docs/validation.md`` describes the model in
plain words.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from perturbstats.io import PERTURBATION_COLUMN
from perturbstats.metrics import MetricInfo, UnknownMetricError, direction_sign, metric_info

__all__ = ["SimulatedScores", "simulate_scores"]

FloatArray = npt.NDArray[np.float64]
PerMetric = float | Mapping[str, float]
"""One value for every metric, or a mapping from metric name to value."""

# Shared per-perturbation score level q_i (what both models score before the gap).
_LEVEL_BEST_ONE = (0.5, 0.1)  # mean, sd of a normal distribution
_LEVEL_BEST_ZERO = (0.2, 0.03)  # mean, sd of a (positive) gamma distribution
# Spread of the ceiling's self-disagreement u_i around its mean.
_BETA_CONCENTRATION = 20.0  # Spearman-Brown metrics: u_i ~ Beta, alpha + beta = 20
_GAMMA_SHAPE = 8.0  # error metrics: u_i ~ Gamma(shape 8)

_DEFAULTS: dict[str, float] = {"gap": 0.0, "noise": 0.1, "gap_sd": 0.1, "group_sd": 0.0}

_TRUTH_COLUMNS = (
    "metric",
    "direction",
    "gap",
    "noise",
    "gap_sd",
    "group_sd",
    "best",
    "spearman_brown",
)


@dataclass(frozen=True, eq=False)
class SimulatedScores:
    """Score tables of two simulated models and the real data's ceiling, with the truth.

    Attributes
    ----------
    a, b : pandas.DataFrame
        Per-perturbation scores of model A and model B in cell-eval's ``results.csv`` layout:
        a ``perturbation`` column (ids ``p0001``, ``p0002``, ...), one float64 column per
        metric, then the group column when the simulation has groups. A missing score is NaN.
    ceiling : pandas.DataFrame
        Half-versus-half ceiling scores in the layout of cell-eval's ``ceiling_results.csv``
        (same columns as ``a``); never missing.
    group_col : str or None
        Name of the group column of the three tables, or None when there are no groups. Pass it
        on as ``read_pair(sim.a, sim.b, group_col=sim.group_col)``.
    truth : pandas.DataFrame
        One row per metric, columns ``metric, direction, gap, noise, gap_sd, group_sd, best,
        spearman_brown``: the planted mean signed gap (positive = A better), the planted noise
        ``N``, the spread of the per-perturbation gaps and of the group effects, and the
        registry's best value and Spearman-Brown flag.
    gaps : pandas.DataFrame
        The planted per-perturbation signed gaps ``d_i`` (same layout as ``a``, never missing,
        also where ``a`` or ``b`` has a missing score): ``s * (a - b)`` equals them up to
        floating-point rounding.
    """

    a: pd.DataFrame
    b: pd.DataFrame
    ceiling: pd.DataFrame
    group_col: str | None
    truth: pd.DataFrame
    gaps: pd.DataFrame

    def write(self, directory: str | os.PathLike[str]) -> dict[str, Path]:
        """Write the three tables as CSV files laid out like cell-eval's output folders.

        Parameters
        ----------
        directory : str or os.PathLike
            Folder to write into; it and the subfolders are created when missing, and existing
            files of the same name are overwritten.

        Returns
        -------
        dict of str to pathlib.Path
            ``"a"``: ``directory/modelA/results.csv``; ``"b"``: ``directory/modelB/results.csv``;
            ``"ceiling"``: ``directory/real/ceiling_results.csv``. A missing score is written as
            an empty field.
        """
        root = Path(directory)
        paths = {
            "a": root / "modelA" / "results.csv",
            "b": root / "modelB" / "results.csv",
            "ceiling": root / "real" / "ceiling_results.csv",
        }
        tables = {"a": self.a, "b": self.b, "ceiling": self.ceiling}
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            tables[key].to_csv(path, index=False)
        return paths


def simulate_scores(
    n_perturbations: int = 100,
    metrics: Sequence[str] = ("pearson_delta", "mae"),
    *,
    gap: PerMetric = 0.0,
    noise: PerMetric = 0.1,
    gap_sd: PerMetric = 0.1,
    n_groups: int | None = None,
    group_sd: PerMetric = 0.0,
    missing_rate: float = 0.0,
    seed: int | np.random.Generator | None = 0,
    group_col: str = "group",
) -> SimulatedScores:
    """Simulate two models' cell-eval scores and the real data's ceiling with a known truth.

    For metric ``j`` with direction sign ``s`` (+1 higher is better, -1 lower is better) and
    perturbation ``i``::

        d_i = gap + g_group(i) + e_i        e_i ~ Normal(0, gap_sd), g ~ Normal(0, group_sd)
        b_i = q_i                           shared level of both models (perturbation difficulty)
        a_i = q_i + s * d_i                 so s * (a_i - b_i) = d_i: positive = A better

    ``q_i`` is Normal(0.5, 0.1) for metrics whose best value is 1 and a positive Gamma with
    mean 0.2 and sd 0.03 for the error metrics (best value 0). The ceiling ``c_i`` is drawn so
    that the population noise ``N`` of ``docs/methods.md`` section 5 equals ``noise``:

    - Spearman-Brown metrics: ``N = (1 - c) / (1 + c)`` with ``c`` the mean ceiling, so
      ``1 - c_i ~ Beta`` with mean ``1 - c = 2 N / (1 + N)`` (concentration 20); every ``c_i``
      lies in [0, 1].
    - Other metrics (best value 0): ``N = mean(c_i)``, so ``c_i ~ Gamma(shape 8)`` with mean
      ``N``.

    Scores are not clipped to a metric's natural range (a Pearson r above 1, a negative error),
    so that the planted gap holds exactly in expectation.

    Parameters
    ----------
    n_perturbations : int, default 100
        Number of perturbations (rows), at least 1.
    metrics : sequence of str, default ("pearson_delta", "mae")
        Metric columns, in order. Each must be in the registry (:func:`perturbstats.metric_info`)
        with direction "higher" or "lower" and not run-level.
    gap : float or mapping of str to float, default 0.0
        Planted mean signed gap in the metric's own units, positive = A better whatever the
        direction (for ``mae`` a positive gap means A's error is lower). A mapping gives one
        value per metric; metrics it leaves out take the default.
    noise : float or mapping of str to float, default 0.1
        Planted noise ``N``. Spearman-Brown metrics need ``0 <= noise < 1``, the others
        ``noise >= 0``. ``0`` gives a perfect ceiling (every ``c_i`` equal to the best value).
    gap_sd : float or mapping of str to float, default 0.1
        Standard deviation of the per-perturbation gaps around ``gap`` (within groups), >= 0.
    n_groups : int, optional
        Number of groups (e.g. donors), between 1 and ``n_perturbations``. Perturbation ``i``
        (counting from 0) is in group ``i mod n_groups``, labelled ``g01``, ``g02``, ...
        Without it the tables have no group column.
    group_sd : float or mapping of str to float, default 0.0
        Standard deviation of the group effect added to the gap of every perturbation of a
        group, >= 0. Must be 0 without ``n_groups``.
    missing_rate : float, default 0.0
        Probability, in [0, 1), that each model score is independently set to NaN. The ceiling
        stays complete.
    seed : int, numpy.random.Generator or None, default 0
        Source of randomness; the same int gives identical tables. Each metric gets its own
        independent stream.
    group_col : str, default "group"
        Name of the group column; not "perturbation" and not one of ``metrics``.

    Returns
    -------
    SimulatedScores

    Raises
    ------
    ValueError
        If a metric is unknown, run-level, has no direction or is repeated; ``metrics`` is
        empty; a mapping names a metric not in ``metrics``; a value is not finite or out of
        range (see above); ``group_sd`` is not 0 without ``n_groups``; ``n_perturbations``,
        ``n_groups`` or ``missing_rate`` is out of range; or ``group_col`` is not allowed.

    Examples
    --------
    >>> import perturbstats as ps
    >>> sim = ps.simulate_scores(200, ["pearson_delta", "mae"], gap=0.05, noise=0.02, seed=1)
    >>> list(sim.a.columns)
    ['perturbation', 'pearson_delta', 'mae']
    >>> sim.a["perturbation"].iloc[:3].tolist()
    ['p0001', 'p0002', 'p0003']
    >>> sim.truth[["metric", "direction", "gap", "noise"]].to_dict("records")
    ... # doctest: +NORMALIZE_WHITESPACE
    [{'metric': 'pearson_delta', 'direction': 'higher', 'gap': 0.05, 'noise': 0.02},
     {'metric': 'mae', 'direction': 'lower', 'gap': 0.05, 'noise': 0.02}]
    >>> pair = ps.read_pair(sim.a, sim.b)
    >>> ceiling = ps.read_ceiling(sim.ceiling, pair)
    >>> pair.n_perturbations, pair.metrics
    (200, ('pearson_delta', 'mae'))
    >>> bool(sim.a["mae"].mean() < sim.b["mae"].mean())  # positive gap: A's error is lower
    True
    """
    n = _validated_count(n_perturbations)
    infos = _validated_metrics(metrics)
    names = [info.name for info in infos]
    if n_groups is not None:
        n_groups = _validated_n_groups(n_groups, n)
    rate = _as_float(missing_rate)
    if rate is None or not 0.0 <= rate < 1.0:
        raise ValueError(f"missing_rate must be in [0, 1), got {missing_rate!r}")
    if n_groups is not None:
        _validated_group_col(group_col, names)

    gaps = _per_metric(gap, "gap", names)
    noises = _per_metric(noise, "noise", names)
    gap_sds = _per_metric(gap_sd, "gap_sd", names)
    group_sds = _per_metric(group_sd, "group_sd", names)
    for name, info in zip(names, infos, strict=True):
        if gap_sds[name] < 0.0:
            raise ValueError(f"gap_sd of metric {name!r} must be >= 0, got {gap_sds[name]!r}")
        if group_sds[name] < 0.0:
            raise ValueError(f"group_sd of metric {name!r} must be >= 0, got {group_sds[name]!r}")
        if n_groups is None and group_sds[name] != 0.0:
            raise ValueError(
                f"group_sd of metric {name!r} is {group_sds[name]!r} but n_groups is not given; "
                "a group effect needs groups"
            )
        if info.spearman_brown and not 0.0 <= noises[name] < 1.0:
            raise ValueError(
                f"noise of metric {name!r} must be in [0, 1) (a Spearman-Brown metric's noise "
                f"(1 - c) / (1 + c) is below 1), got {noises[name]!r}"
            )
        if not info.spearman_brown and noises[name] < 0.0:
            raise ValueError(f"noise of metric {name!r} must be >= 0, got {noises[name]!r}")

    rng = np.random.default_rng(seed)
    # One independent child stream per metric, so a metric's draws do not depend on the others.
    child_seeds = rng.integers(0, 2**63, size=len(infos), dtype=np.int64)
    group_index = None if n_groups is None else np.arange(n) % n_groups

    a_cols: dict[str, FloatArray] = {}
    b_cols: dict[str, FloatArray] = {}
    c_cols: dict[str, FloatArray] = {}
    d_cols: dict[str, FloatArray] = {}
    for info, child_seed in zip(infos, child_seeds, strict=True):
        name = info.name
        child = np.random.default_rng(int(child_seed))
        level = _draw_level(child, info, n)
        d = gaps[name] + gap_sds[name] * child.standard_normal(n)
        if group_index is not None and n_groups is not None:
            effects = group_sds[name] * child.standard_normal(n_groups)
            d = d + effects[group_index]
        sign = direction_sign(info.direction)
        a_values = level + sign * d
        b_values = level.copy()
        c_cols[name] = _draw_ceiling(child, info, noises[name], n)
        a_values[child.random(n) < rate] = np.nan
        b_values[child.random(n) < rate] = np.nan
        a_cols[name], b_cols[name], d_cols[name] = a_values, b_values, d

    ids = _labels("p", n, 4)
    group_labels = None
    if n_groups is not None and group_index is not None:
        names_of_groups = _labels("g", n_groups, 2)
        group_labels = [names_of_groups[k] for k in group_index]
    used_col = None if group_labels is None else group_col

    truth = pd.DataFrame(
        {
            "metric": names,
            "direction": [info.direction for info in infos],
            "gap": [gaps[m] for m in names],
            "noise": [noises[m] for m in names],
            "gap_sd": [gap_sds[m] for m in names],
            "group_sd": [group_sds[m] for m in names],
            "best": [float(info.best) if info.best is not None else math.nan for info in infos],
            "spearman_brown": np.array([info.spearman_brown for info in infos], dtype=bool),
        },
        columns=list(_TRUTH_COLUMNS),
    )
    return SimulatedScores(
        a=_table(ids, names, a_cols, used_col, group_labels),
        b=_table(ids, names, b_cols, used_col, group_labels),
        ceiling=_table(ids, names, c_cols, used_col, group_labels),
        group_col=used_col,
        truth=truth,
        gaps=_table(ids, names, d_cols, used_col, group_labels),
    )


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _draw_level(rng: np.random.Generator, info: MetricInfo, n: int) -> FloatArray:
    if info.best == 1.0:
        mean, sd = _LEVEL_BEST_ONE
        return mean + sd * rng.standard_normal(n)
    mean, sd = _LEVEL_BEST_ZERO
    shape = (mean / sd) ** 2
    return rng.standard_gamma(shape, n) * (sd**2 / mean)


def _draw_ceiling(rng: np.random.Generator, info: MetricInfo, noise: float, n: int) -> FloatArray:
    """Draw c_i so that the population noise N of docs/methods.md section 5 equals ``noise``."""
    if info.spearman_brown:
        # N = (1 - c) / (1 + c)  <=>  1 - c = 2 N / (1 + N); u_i = 1 - c_i in [0, 1].
        shortfall = 2.0 * noise / (1.0 + noise)
        if shortfall == 0.0:
            return np.ones(n)
        u = rng.beta(
            shortfall * _BETA_CONCENTRATION, (1.0 - shortfall) * _BETA_CONCENTRATION, size=n
        )
        return 1.0 - u
    # best = 0: N = mean(|0 - c_i|) = mean(c_i).
    return rng.standard_gamma(_GAMMA_SHAPE, n) * (noise / _GAMMA_SHAPE)


def _table(
    ids: list[str],
    metrics: list[str],
    columns: Mapping[str, FloatArray],
    group_col: str | None,
    group_labels: list[str] | None,
) -> pd.DataFrame:
    data: dict[str, object] = {PERTURBATION_COLUMN: ids}
    for metric in metrics:
        data[metric] = columns[metric].astype(np.float64)
    if group_col is not None and group_labels is not None:
        data[group_col] = group_labels
    frame: pd.DataFrame = pd.DataFrame(data)
    return frame


def _labels(prefix: str, count: int, min_width: int) -> list[str]:
    width = max(min_width, len(str(count)))
    return [f"{prefix}{k:0{width}d}" for k in range(1, count + 1)]


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    return float(value)


def _validated_count(n_perturbations: object) -> int:
    count = _as_int(n_perturbations)
    if count is None or count < 1:
        raise ValueError(f"n_perturbations must be an integer >= 1, got {n_perturbations!r}")
    return count


def _validated_n_groups(n_groups: object, n: int) -> int:
    count = _as_int(n_groups)
    if count is None or not 1 <= count <= n:
        raise ValueError(
            f"n_groups must be an integer between 1 and n_perturbations ({n}), got {n_groups!r}"
        )
    return count


def _validated_group_col(group_col: object, metrics: list[str]) -> None:
    if not isinstance(group_col, str) or not group_col.strip():
        raise ValueError(f"group_col must be a non-empty string, got {group_col!r}")
    if group_col == PERTURBATION_COLUMN:
        raise ValueError(f"group_col cannot be {PERTURBATION_COLUMN!r}: it holds the ids")
    if group_col in metrics:
        raise ValueError(f"group_col {group_col!r} is also a metric name")


def _validated_metrics(metrics: Sequence[str]) -> list[MetricInfo]:
    if isinstance(metrics, str):
        raise ValueError("metrics must be a sequence of metric names, not a single string")
    names = list(metrics)
    if not names:
        raise ValueError("metrics must name at least one metric")
    infos: list[MetricInfo] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"metric {name!r} is named more than once")
        seen.add(name)
        try:
            info = metric_info(name)
        except UnknownMetricError as err:
            raise ValueError(
                f"metric {name!r} is unknown: it is not in perturbstats' metric registry, so its "
                "direction and best value are not known"
            ) from err
        if info.direction == "none":
            raise ValueError(
                f"metric {name!r} has direction 'none' (it is not a score), so it is never "
                "compared and cannot be simulated"
            )
        if info.run_level:
            raise ValueError(
                f"metric {name!r} is run-level (cell-eval writes one value per run), so it "
                "cannot be simulated per perturbation"
            )
        infos.append(info)
    return infos


def _per_metric(value: PerMetric, argument: str, metrics: list[str]) -> dict[str, float]:
    if isinstance(value, Mapping):
        stray = [key for key in value if key not in metrics]
        if stray:
            raise ValueError(
                f"{argument} names metric(s) not being simulated: "
                + ", ".join(repr(key) for key in stray)
                + f" (metrics: {', '.join(repr(m) for m in metrics)})"
            )
        result = {m: value.get(m, _DEFAULTS[argument]) for m in metrics}
    else:
        result = dict.fromkeys(metrics, value)
    checked: dict[str, float] = {}
    for metric, item in result.items():
        number = _as_float(item)
        if number is None:
            raise ValueError(f"{argument} of metric {metric!r} must be a number, got {item!r}")
        if not math.isfinite(number):
            raise ValueError(f"{argument} of metric {metric!r} must be finite, got {item!r}")
        checked[metric] = number
    return checked
