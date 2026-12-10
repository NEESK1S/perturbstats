"""Mean-response and linear baselines for the perturbstats showcase (checklist item NORM-01).

This file is self-contained on purpose: the Colab notebooks embed its source text (they cannot
clone the private repository), so it imports only numpy, pandas, scipy and anndata, and nothing
from perturbstats.

All arithmetic is in log-normalised expression space (``log1p`` of depth-normalised counts),
which is what GEARS's Norman 2019 data and cell-eval both use. A perturbation's *delta* is its
mean expression minus the control's mean expression, gene by gene.

The two baselines
-----------------
Mean-response baseline (``fit_mean_baseline``): the average delta over the training
perturbations, each perturbation weighing the same (not each cell). Every perturbation is
predicted by that same vector: "every perturbation looks like the average perturbation". It
captures the generic stress/response programme that most perturbations share.

Linear (additive) baseline (``fit_linear_baseline``): ``delta_p = intercept + sum of the
effects of the components of p``. The components of a label are its parts split on ``sep``
minus the ignored tokens: GEARS writes single-gene perturbations as ``"GENE+ctrl"`` (component
``GENE``) and doubles as ``"GENEA+GENEB"`` (components ``GENEA`` and ``GENEB``). Fitted by ridge
regression on a 0/1 design matrix, with no penalty on the intercept, in closed form for all genes
at once. A component never seen in training has effect 0, so an unseen single is predicted by the
intercept alone and an unseen combination of two seen genes by intercept + both effects.

Turning predicted means into cells (``predictions_to_anndata``)
------------------------------------------------------------------
cell-eval scores cells, not one vector per perturbation (its DE metrics run a rank test over
cells). For each predicted perturbation, control cells are drawn with replacement and the
perturbation's predicted delta is added to every drawn cell, clipping at ``clip_min`` (0: log
expression cannot be negative). The control cells themselves are included unchanged. The same
function is used for GEARS's (and CPA's) predicted means, so every model gets its cells the same
way and the cell-to-cell spread comes from real control cells for all of them; only the predicted
deltas differ. That keeps the comparison fair.

What cell-eval 0.8.2 needs as input (read from its source)
----------------------------------------------------------
Also in docs/cell-eval-schema.md, section 12. Files under ``cell_eval/`` of the 0.8.2 wheel:

- ``_types/_anndata.py`` (``PerturbationAnndataPair.__post_init__``): real and predicted AnnData
  must have the same number of genes and identical ``var_names`` **in the same order**; the
  perturbation column must exist in both ``obs``; the sets of labels (compared as strings) must be
  **identical** in real and pred, so pred must contain exactly the held-out perturbations of the
  real data plus the control; the control label must be present in both. Pseudobulks are the
  per-label means of ``X`` (sparse ``X`` is densified for that).
- ``_evaluator.py`` (``_build_anndata_pair``, ``_convert_to_normlog``) and ``utils.py``
  (``guess_is_lognorm``): each of real and pred is checked **separately**. If any value of ``X``
  (for sparse ``X``: any stored value) has a fractional part above ``1e-3``, the matrix is taken
  as already log-normalised and left alone; then a negative value raises, and so does a maximum
  of 15 or more (unless ``--allow-discrete``). Only if every value is a whole number is the
  matrix taken as raw counts and normalised by cell-eval itself (``scanpy.pp.normalize_total``
  then ``log1p``). So float log-normalised input is **not** normalised a second time, but real and
  pred must both be read the same way: integer counts in one and log values in the other would be
  compared on different scales. float16 ``X`` is cast to float32.
- ``_evaluator.py`` (``_build_pdex_kwargs``): DE is run by pdex with ``is_log1p=True`` (unless
  ``--allow-discrete``), so pdex back-transforms with ``expm1``; ``X`` must really be ``log1p``
  values.
- ``_evaluator.py`` (``_disjoint_halves``): with ``--ceiling`` the real control needs at least 2
  cells; perturbations with fewer than 2 real cells are dropped from the ceiling.
- NaN or infinite values are not rejected by cell-eval up front (NaN slips through
  ``guess_is_lognorm``; infinity fails its range check) but break the metrics, so
  ``validate_for_cell_eval`` rejects them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_MAX_CELLS",
    "LinearBaseline",
    "components",
    "fit_linear_baseline",
    "fit_mean_baseline",
    "mean_baseline_predictions",
    "perturbation_means",
    "predictions_to_anndata",
    "run_baselines",
    "validate_for_cell_eval",
]

DEFAULT_MAX_CELLS = 300
"""Default cells per predicted perturbation: the number of control cells, at most this."""

_CHUNK_ROWS = 10_000
"""Cells per block when summing expression, so a large matrix is never copied whole."""

_CHUNK_VALUES = 2**24
"""Values per block when checking a matrix for cell-eval (128 MiB as float64)."""

# cell-eval 0.8.2, utils.guess_is_lognorm: fractional-part threshold and log1p maximum.
_CELL_EVAL_FRACTION_EPS = 1e-3
_CELL_EVAL_MAX_LOG1P = 15.0


# ---------------------------------------------------------------------------------------------
# Helpers


def _labels(adata: ad.AnnData, pert_col: str) -> NDArray[Any]:
    if pert_col not in adata.obs.columns:
        raise ValueError(f"perturbation column {pert_col!r} not found in obs")
    return np.asarray(adata.obs[pert_col].astype(str).to_numpy(), dtype=object)


def _matrix(adata: ad.AnnData, layer: str | None) -> Any:
    x = adata.X if layer is None else adata.layers[layer]
    if x is None:
        raise ValueError("the AnnData has no expression matrix (X is None)")
    if not (sp.issparse(x) or isinstance(x, np.ndarray)):
        raise TypeError(f"unsupported expression matrix type {type(x).__name__}")
    return x


def _dense_rows(x: Any, rows: NDArray[Any] | slice, dtype: type[np.floating[Any]]) -> NDArray[Any]:
    block = x[rows]
    if sp.issparse(block):
        block = block.toarray()
    return np.asarray(block, dtype=dtype)


def _check_deltas(deltas: pd.DataFrame, what: str) -> None:
    if deltas.shape[0] == 0 or deltas.shape[1] == 0:
        raise ValueError(f"{what} is empty (shape {deltas.shape})")
    if not deltas.index.is_unique:
        dup = sorted({str(i) for i in deltas.index[deltas.index.duplicated()]})
        raise ValueError(f"{what} has duplicate perturbation labels: {dup[:5]}")
    if not deltas.columns.is_unique:
        dup = sorted({str(c) for c in deltas.columns[deltas.columns.duplicated()]})
        raise ValueError(f"{what} has duplicate gene columns: {dup[:5]}")
    values = deltas.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{what} contains NaN or infinite values")


def components(label: str, *, sep: str = "+", ignore: Iterable[str] = ("ctrl",)) -> tuple[str, ...]:
    """Components of a perturbation label: its parts split on ``sep``, minus ``ignore``.

    >>> components("KLF1+ctrl")
    ('KLF1',)
    >>> components("MAPK1+KLF1")
    ('KLF1', 'MAPK1')
    """
    skip = set(ignore)
    parts = {p.strip() for p in str(label).split(sep)}
    return tuple(sorted(p for p in parts if p and p not in skip))


def _design(
    labels: Sequence[str], vocabulary: Sequence[str], *, sep: str, ignore: Iterable[str]
) -> NDArray[Any]:
    """0/1 matrix, label x component of ``vocabulary``; components not in it are ignored."""
    position = {c: j for j, c in enumerate(vocabulary)}
    ignore_t = tuple(ignore)
    d = np.zeros((len(labels), len(position)), dtype=np.float64)
    for i, label in enumerate(labels):
        for c in components(label, sep=sep, ignore=ignore_t):
            if c in position:
                d[i, position[c]] = 1.0
    return d


# ---------------------------------------------------------------------------------------------
# Means and deltas


def perturbation_means(
    adata: ad.AnnData, *, pert_col: str, control: str, layer: str | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Mean expression per perturbation label, and the control's mean.

    Parameters
    ----------
    adata : anndata.AnnData
        Cells x genes, log-normalised; ``X`` (or ``layers[layer]``) dense or scipy-sparse.
    pert_col : str
        Column of ``obs`` with the perturbation label of each cell.
    control : str
        Label of the control cells.
    layer : str, optional
        Use this layer instead of ``X``.

    Returns
    -------
    means : pandas.DataFrame
        Perturbation x gene, the control excluded, rows sorted by label, float64.
    control_mean : pandas.Series
        Gene -> mean expression of the control cells.

    Deltas are ``means - control_mean``. The sums are taken over blocks of cells with a sparse
    group-indicator matrix, so a sparse matrix is never densified as a whole.
    """
    labels = _labels(adata, pert_col)
    x = _matrix(adata, layer)
    if not adata.var_names.is_unique:
        raise ValueError("var_names (gene names) are not unique")
    groups, inverse = np.unique(labels.astype(str), return_inverse=True)
    if control not in set(groups.tolist()):
        raise ValueError(f"control label {control!r} not found in obs[{pert_col!r}]")
    n_cells = labels.shape[0]
    sums = np.zeros((groups.shape[0], adata.n_vars), dtype=np.float64)
    for start in range(0, n_cells, _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, n_cells)
        size = stop - start
        indicator = sp.csr_matrix(
            (np.ones(size), (inverse[start:stop], np.arange(size))),
            shape=(groups.shape[0], size),
        )
        block = x[start:stop]
        if sp.issparse(block):
            part = indicator @ sp.csr_matrix(block, dtype=np.float64)
            sums += part.toarray()
        else:
            sums += indicator @ np.asarray(block, dtype=np.float64)
    counts = np.bincount(inverse, minlength=groups.shape[0]).astype(np.float64)
    table = pd.DataFrame(
        sums / counts[:, None], index=pd.Index(groups, name=pert_col), columns=adata.var_names
    )
    control_mean = pd.Series(
        table.loc[control].to_numpy(dtype=np.float64), index=table.columns, name="control_mean"
    )
    means = table.drop(index=control)
    return means, control_mean


# ---------------------------------------------------------------------------------------------
# Mean-response baseline


def fit_mean_baseline(train_deltas: pd.DataFrame) -> pd.Series:
    """Average delta over the training perturbations, each perturbation weighing the same.

    The prediction for any perturbation is this same vector (see
    ``mean_baseline_predictions``).
    """
    _check_deltas(train_deltas, "train_deltas")
    mean_delta: pd.Series = train_deltas.astype(np.float64).mean(axis=0).rename("mean_delta")
    return mean_delta


def mean_baseline_predictions(mean_delta: pd.Series, perturbations: Sequence[str]) -> pd.DataFrame:
    """Perturbation x gene table with ``mean_delta`` on every row."""
    labels = [str(p) for p in perturbations]
    if len(set(labels)) != len(labels):
        raise ValueError("perturbations contains duplicate labels")
    values = np.tile(mean_delta.to_numpy(dtype=np.float64), (len(labels), 1))
    table: pd.DataFrame = pd.DataFrame(values, index=pd.Index(labels), columns=mean_delta.index)
    return table


# ---------------------------------------------------------------------------------------------
# Linear (additive) baseline


@dataclass(frozen=True)
class LinearBaseline:
    """Fitted additive model ``delta_p = intercept + sum of effects of the components of p``.

    Attributes
    ----------
    intercept : pandas.Series
        Gene -> intercept (not penalised).
    effects : pandas.DataFrame
        Component x gene effects; components seen in training only, sorted.
    sep, ignore :
        How labels are split into components (see ``components``).
    ridge : float
        The penalty the effects were fitted with.
    """

    intercept: pd.Series
    effects: pd.DataFrame
    sep: str = "+"
    ignore: tuple[str, ...] = ("ctrl",)
    ridge: float = 1.0

    def design(self, perturbations: Sequence[str]) -> NDArray[Any]:
        """0/1 matrix, perturbation x known component (unseen components have no column)."""
        return _design(perturbations, list(self.effects.index), sep=self.sep, ignore=self.ignore)

    def predict(self, perturbations: Sequence[str]) -> pd.DataFrame:
        """Predicted deltas, perturbation x gene. Unseen components contribute 0."""
        labels = [str(p) for p in perturbations]
        if len(set(labels)) != len(labels):
            raise ValueError("perturbations contains duplicate labels")
        values = self.intercept.to_numpy(dtype=np.float64)[None, :] + self.design(
            labels
        ) @ self.effects.to_numpy(dtype=np.float64)
        table: pd.DataFrame = pd.DataFrame(
            values, index=pd.Index(labels), columns=self.intercept.index
        )
        return table


def fit_linear_baseline(
    train_deltas: pd.DataFrame,
    *,
    sep: str = "+",
    ignore: Sequence[str] = ("ctrl",),
    ridge: float = 1.0,
) -> LinearBaseline:
    """Fit the additive baseline by ridge regression on a 0/1 design matrix.

    With ``X = [1, D]`` (a column of ones, then one 0/1 column per component seen in training)
    and ``Y`` the training deltas (perturbation x gene), the coefficients solve the normal
    equations ``(X'X + ridge * P) B = X'Y`` once for all genes, where ``P`` is the identity with
    a 0 for the intercept (the intercept is not penalised). With ``ridge = 0`` the
    minimum-norm least-squares solution is used (``numpy.linalg.lstsq`` on ``X``), which also
    covers components that always occur together.

    With one-hot perturbations and no combinations (each label one component, each component in
    one training label, as in the cytokine set) this reduces to a shrunken per-perturbation mean:
    the intercept is the mean-response baseline (the average training delta) and a seen
    perturbation is predicted by ``intercept + (own delta - intercept) / (1 + ridge)``; an unseen
    one by the intercept alone.

    Raises
    ------
    ValueError
        On empty training data, duplicate perturbation labels, duplicate gene columns,
        non-finite values, or a negative (or non-finite) ``ridge``.
    """
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError(f"ridge must be a finite number >= 0, got {ridge!r}")
    _check_deltas(train_deltas, "train_deltas")
    ignore_t = tuple(ignore)
    labels = [str(i) for i in train_deltas.index]
    vocabulary = sorted(
        {c for label in labels for c in components(label, sep=sep, ignore=ignore_t)}
    )
    d = _design(labels, vocabulary, sep=sep, ignore=ignore_t)
    x = np.hstack([np.ones((len(labels), 1)), d])
    y = train_deltas.to_numpy(dtype=np.float64)
    if ridge > 0:
        penalty = np.eye(x.shape[1]) * float(ridge)
        penalty[0, 0] = 0.0
        coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    else:
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
    genes = train_deltas.columns
    return LinearBaseline(
        intercept=pd.Series(coef[0], index=genes, name="intercept"),
        effects=pd.DataFrame(coef[1:], index=pd.Index(vocabulary, name="component"), columns=genes),
        sep=sep,
        ignore=ignore_t,
        ridge=float(ridge),
    )


# ---------------------------------------------------------------------------------------------
# Predicted means -> cells


def predictions_to_anndata(
    pred_deltas: pd.DataFrame,
    control_cells: ad.AnnData,
    *,
    pert_col: str,
    control: str,
    n_cells: int | Mapping[str, int] | None = None,
    seed: int = 0,
    clip_min: float = 0.0,
) -> ad.AnnData:
    """Turn predicted deltas into cells that cell-eval can score.

    For each predicted perturbation (row of ``pred_deltas``, in row order) control cells are
    drawn with replacement and the perturbation's delta is added to each, then values below
    ``clip_min`` are set to ``clip_min`` (log expression cannot be negative). The control cells
    themselves are included unchanged, labelled ``control``. The same function is used for every
    model (the baselines and GEARS's or CPA's predicted means), so all models get cells the same
    way and the cell-to-cell spread comes from real control cells for all of them.

    A perturbation's pseudobulk then equals the mean of its drawn control cells plus the delta,
    except where clipping raised values; so it differs from ``control mean + delta`` by the
    sampling error of the drawn cells (the same for every model given the same seed and counts)
    and by clipping (which shrinks negative deltas of genes near zero).

    Parameters
    ----------
    pred_deltas : pandas.DataFrame
        Perturbation x gene predicted deltas (log-normalised space). Its genes must be exactly
        ``control_cells.var_names`` (any order; the output follows ``control_cells``).
    control_cells : anndata.AnnData
        Real control cells (log-normalised). If ``obs`` has ``pert_col``, every label must be
        ``control``.
    pert_col, control : str
        Name of the label column to write and the control label.
    n_cells : int or mapping of str to int, optional
        Cells per perturbation: one number for all, or a number per perturbation (for example
        the real cell counts, so predicted and real groups have the same size; extra keys are
        ignored). Default: the number of control cells, at most ``DEFAULT_MAX_CELLS`` (300).
    seed : int, default 0
        Seed of the draw. Two models given the same seed and counts get the same control cells.
    clip_min : float, default 0.0
        Lower bound applied to the perturbed cells.

    Returns
    -------
    anndata.AnnData
        Control cells first, then each perturbation's cells. ``obs[pert_col]`` is categorical
        (string labels), ``obs["source_cell"]`` the name of the control cell each row was made
        from; obs names ``"<label>_<k>"`` are unique; ``var_names`` equal
        ``control_cells.var_names`` in the same order; ``X`` is dense float32; ``uns`` is empty.
    """
    if control_cells.n_obs == 0:
        raise ValueError("control_cells has no cells")
    if pert_col in control_cells.obs.columns:
        found = set(_labels(control_cells, pert_col).tolist())
        if found != {control}:
            others = sorted(found - {control})
            raise ValueError(f"control_cells contains non-control labels: {others[:5]}")
    if not control_cells.var_names.is_unique:
        raise ValueError("control_cells.var_names (gene names) are not unique")
    _check_deltas(pred_deltas, "pred_deltas")
    labels = [str(i) for i in pred_deltas.index]
    if control in labels:
        raise ValueError(f"pred_deltas must not contain the control label {control!r}")
    genes = control_cells.var_names
    pred_genes = pd.Index([str(c) for c in pred_deltas.columns])
    missing = genes.difference(pred_genes)
    extra = pred_genes.difference(genes)
    if len(missing) or len(extra):
        raise ValueError(
            "pred_deltas genes do not match control_cells.var_names: "
            f"{len(missing)} missing (e.g. {list(missing[:5])}), "
            f"{len(extra)} extra (e.g. {list(extra[:5])})"
        )
    deltas = pred_deltas.set_axis(pred_genes, axis=1).loc[:, genes].to_numpy(dtype=np.float64)

    n_ctrl = control_cells.n_obs
    counts: list[int] = []
    for label in labels:
        if n_cells is None:
            k = min(n_ctrl, DEFAULT_MAX_CELLS)
        elif isinstance(n_cells, Mapping):
            if label not in n_cells:
                raise ValueError(f"n_cells has no entry for perturbation {label!r}")
            k = n_cells[label]
        else:
            k = n_cells
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"n_cells for {label!r} must be a positive integer, got {k!r}")
        counts.append(int(k))

    ctrl_x = _dense_rows(_matrix(control_cells, None), slice(None), np.float32)
    ctrl_names = np.asarray(control_cells.obs_names.astype(str), dtype=object)
    rng = np.random.default_rng(seed)
    # Filled block by block (one copy of the output in memory, not two as with np.vstack).
    x = np.empty((n_ctrl + sum(counts), ctrl_x.shape[1]), dtype=np.float32)
    x[:n_ctrl] = ctrl_x
    row = n_ctrl
    obs_labels: list[str] = [control] * n_ctrl
    sources: list[NDArray[Any]] = [ctrl_names]
    names: list[str] = [f"{control}_{k}" for k in range(n_ctrl)]
    for i, (label, k) in enumerate(zip(labels, counts, strict=True)):
        idx = rng.integers(0, n_ctrl, size=k)
        cells = ctrl_x[idx].astype(np.float64) + deltas[i][None, :]
        x[row : row + k] = np.maximum(cells, clip_min).astype(np.float32)
        row += k
        obs_labels.extend([label] * k)
        sources.append(ctrl_names[idx])
        names.extend(f"{label}_{j}" for j in range(k))

    categories = [control, *labels]
    obs = pd.DataFrame(
        {
            pert_col: pd.Categorical(obs_labels, categories=categories),
            "source_cell": np.concatenate(sources).astype(str),
        },
        index=pd.Index(names),
    )
    var = pd.DataFrame(index=genes.copy())
    return ad.AnnData(X=x, obs=obs, var=var)


# ---------------------------------------------------------------------------------------------
# Checking the cell-eval input


def _reads_as_lognorm(x: Any) -> tuple[bool, float, float]:
    """cell-eval 0.8.2's ``guess_is_lognorm`` decision, plus min and max of the values.

    The values are read in blocks of ``_CHUNK_VALUES`` (as float64), so a large dense matrix is
    never copied whole; the result is the same as for all values at once."""
    values = (x.data if sp.issparse(x) else np.asarray(x)).reshape(-1)
    if values.size == 0:
        return False, 0.0, 0.0
    has_decimals = False
    lows: list[float] = []
    highs: list[float] = []
    for start in range(0, values.size, _CHUNK_VALUES):
        block = np.asarray(values[start : start + _CHUNK_VALUES], dtype=np.float64)
        has_decimals = has_decimals or bool(np.any(np.modf(block)[0] > _CELL_EVAL_FRACTION_EPS))
        lows.append(float(np.min(block)))
        highs.append(float(np.max(block)))
    lo = float(np.min(lows))
    hi = float(np.max(highs))
    if sp.issparse(x) and x.nnz < x.shape[0] * x.shape[1]:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    return has_decimals, lo, hi


def validate_for_cell_eval(
    pred: ad.AnnData, real: ad.AnnData, *, pert_col: str, control: str
) -> None:
    """Check that ``cell-eval run`` (0.8.2) will accept this predicted/real pair.

    Checks what the cell-eval source requires (module docstring; docs/cell-eval-schema.md
    section 12): the label column in both; the control in both, with at least 2 real control
    cells (for ``--ceiling``); at least one non-control perturbation; the same set of labels in
    both; identical genes in the same order; finite values; and both matrices read the same way
    by cell-eval's log-normalised-or-counts guess, with log-normalised values in ``[0, 15)``.

    Raises
    ------
    ValueError
        Listing every violated requirement, one per line.
    """
    problems: list[str] = []
    label_sets: dict[str, set[str]] = {}
    for name, adata in (("pred", pred), ("real", real)):
        if pert_col not in adata.obs.columns:
            problems.append(f"{name}: perturbation column {pert_col!r} not found in obs")
            continue
        labels = _labels(adata, pert_col)
        label_sets[name] = set(labels.tolist())
        n_control = int(np.sum(labels == control))
        if n_control == 0:
            problems.append(f"{name}: no control cells (label {control!r})")
        elif name == "real" and n_control < 2:
            problems.append("real: fewer than 2 control cells (cell-eval --ceiling needs 2)")
        if not (label_sets[name] - {control}):
            problems.append(f"{name}: no non-control perturbation")
    if len(label_sets) == 2 and label_sets["pred"] != label_sets["real"]:
        only_pred = sorted(label_sets["pred"] - label_sets["real"])
        only_real = sorted(label_sets["real"] - label_sets["pred"])
        problems.append(
            "pred and real must have the same perturbation labels: "
            f"{len(only_pred)} only in pred (e.g. {only_pred[:5]}), "
            f"{len(only_real)} only in real (e.g. {only_real[:5]})"
        )

    if pred.n_vars != real.n_vars:
        problems.append(f"gene count differs: pred {pred.n_vars}, real {real.n_vars}")
    elif not np.array_equal(
        np.asarray(pred.var_names.astype(str)), np.asarray(real.var_names.astype(str))
    ):
        problems.append("var_names (genes) differ between pred and real, or are in another order")

    readings: dict[str, bool] = {}
    for name, adata in (("pred", pred), ("real", real)):
        x: Any = adata.X
        if x is None:
            problems.append(f"{name}: X is None")
            continue
        if not (sp.issparse(x) or isinstance(x, np.ndarray)):
            problems.append(f"{name}: unsupported X type {type(x).__name__}")
            continue
        values = x.data if sp.issparse(x) else x
        if not np.issubdtype(values.dtype, np.number):
            problems.append(f"{name}: X is not numeric ({values.dtype})")
            continue
        if not np.all(np.isfinite(values)):
            problems.append(f"{name}: X contains NaN or infinite values")
            continue
        lognorm, lo, hi = _reads_as_lognorm(x)
        readings[name] = lognorm
        if lognorm and lo < 0:
            problems.append(f"{name}: negative value {lo:.3g} (cell-eval rejects it)")
        if lognorm and hi >= _CELL_EVAL_MAX_LOG1P:
            problems.append(
                f"{name}: maximum {hi:.3g} >= {_CELL_EVAL_MAX_LOG1P:g}; cell-eval rejects "
                "non-integer data above its log1p range"
            )
    if len(readings) == 2 and readings["pred"] != readings["real"]:
        kind = {True: "log-normalised (left as is)", False: "integer counts (normalised)"}
        problems.append(
            "cell-eval would read pred as "
            f"{kind[readings['pred']]} and real as {kind[readings['real']]}: "
            "they would be compared on different scales"
        )

    if problems:
        raise ValueError("not valid cell-eval input:\n- " + "\n- ".join(problems))


# ---------------------------------------------------------------------------------------------
# Both baselines in one call


def run_baselines(
    train: ad.AnnData,
    test_perturbations: Sequence[str],
    *,
    pert_col: str,
    control: str,
    sep: str = "+",
    ignore: Sequence[str] = ("ctrl",),
    ridge: float = 1.0,
    n_cells: int | Mapping[str, int] | None = None,
    seed: int = 0,
) -> dict[str, ad.AnnData]:
    """Fit both baselines on ``train`` and return cell-eval-ready predictions for the test labels.

    Only the labels of the test perturbations are used: any cells in ``train`` that carry a test
    label are dropped before anything is computed, so the result depends only on the other
    cells (no leakage). The training control cells are used as ``control_cells`` of
    ``predictions_to_anndata``, with the same ``seed`` and ``n_cells`` for both models (so
    both get the same drawn control cells).

    Returns
    -------
    dict
        ``{"mean": AnnData, "linear": AnnData}``.
    """
    test = [str(p) for p in test_perturbations]
    if not test:
        raise ValueError("test_perturbations is empty")
    if len(set(test)) != len(test):
        raise ValueError("test_perturbations contains duplicate labels")
    if control in test:
        raise ValueError(f"test_perturbations must not contain the control label {control!r}")
    labels = _labels(train, pert_col)
    keep = ~np.isin(labels, np.asarray(test, dtype=object))
    train_only = train[keep]
    means, control_mean = perturbation_means(train_only, pert_col=pert_col, control=control)
    if means.shape[0] == 0:
        raise ValueError("no training perturbation left besides the control")
    deltas = means - control_mean
    control_cells = train_only[labels[keep] == control]

    mean_delta = fit_mean_baseline(deltas)
    linear = fit_linear_baseline(deltas, sep=sep, ignore=ignore, ridge=ridge)
    predictions = {
        "mean": mean_baseline_predictions(mean_delta, test),
        "linear": linear.predict(test),
    }
    return {
        name: predictions_to_anndata(
            table,
            control_cells,
            pert_col=pert_col,
            control=control,
            n_cells=n_cells,
            seed=seed,
        )
        for name, table in predictions.items()
    }
