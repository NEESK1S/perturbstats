"""Train CPA on one donor fold and predict its test donors' cytokine responses (CYTO-01).

This file runs inside the notebook's **CPA environment** (Python 3.10, ``cpa-tools==0.8.8`` and
the exact versions pinned in ``notebooks/parse_cpa.ipynb``), not in the repository's
environment: CPA 0.8.8 needs Python < 3.11, numpy < 1.24 and anndata < 0.10. It is
self-contained on purpose (the notebook embeds its text, like ``showcase/baselines.py``): it
imports numpy and pandas at the top and CPA, scvi-tools, torch and anndata only inside the
functions that need them, so that the repository's tests can check everything else without
CPA installed.

Inputs (written by ``showcase/cytokine.py`` in the cell-eval environment; plain numpy and CSV
files, which every numpy/pandas version reads the same way):

``train.npz`` + ``train_obs.csv``
    Log-normalised pseudobulks (``X``, float32, rows x genes; ``genes``) of the fold's
    training and validation donors, cytokine-treated and PBS wells, and per row
    ``cytokine``, ``cell_type``, ``donor`` and ``split`` (``train`` or ``valid``).
``counterfactual.npz`` + ``counterfactual_obs.csv``
    The test donors' PBS-well pseudobulks (same genes) with ``donor``, ``cell_type``,
    ``well``. This is all CPA sees of a test donor.
``requests.csv``
    ``donor``, ``cell_type``, ``cytokine``: the responses to predict.
``run.json``
    ``seed``, ``control``, ``use_gpu``, ``max_epochs`` (null = CPA's own default),
    ``check_val_every_n_epoch`` (null = CPA's default) and ``limit_train_batches`` (null =
    all).

What it does (read from the cpa-tools 0.8.8 source, ``cpa/_model.py`` and ``cpa/_module.py``):

1. ``CPA.setup_anndata`` with perturbation key ``cytokine``, control group ``PBS``, no dosage
   key (CPA then sets every dosage to 1.0), ``categorical_covariate_keys=["cell_type"]`` (not
   the donor: the test donors are unseen), ``is_count_data=False`` and ``max_comb_len=1``.
2. ``CPA(adata, split_key="split", train_split="train", valid_split="valid",
   test_split="ood", recon_loss="gauss", seed=...)``: every other hyperparameter is the
   package default (``CPAModule``, ``CPATrainingPlan`` and ``CPA.train`` signatures; all of
   them are written to ``cpa_settings.json``). The Gaussian likelihood is the one meant for
   log-normalised data (the default, ``nb``, expects counts).
3. ``model.train(...)`` with CPA's own early stopping and ``SaveBestState`` on its validation
   metric ``cpa_metric``: the model of the best validation check is kept.
4. Counterfactuals. In CPA a prediction encodes the given cells into a basal state, then adds
   the embedding of the perturbation label and of the covariates *of that row* and decodes
   (``CPAModule.inference``: ``z = z_basal + z_pert + z_covs``; ``get_expression`` returns
   the Gaussian mean). So for test donor d, cell type t and cytokine c the runner gives CPA
   that donor's PBS wells of t with the label set to c and the cell type to t, and averages
   the predicted profiles over the wells. ``predictions.npz`` holds those means; the delta
   (mean minus the donor's real PBS mean of t) is taken in the cell-eval environment.

Outputs (written under temporary names and renamed when complete): ``predictions.npz``
(``X``: requests x genes, float32, in the order of ``requests.csv``), ``history.csv`` (CPA's
epoch history) and ``cpa_settings.json`` (every hyperparameter, epochs, training seconds,
device, versions, peak memory).

Usage (inside the CPA environment)::

    python cpa_runner.py FOLD_DIR
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = [
    "CPA_FIXED_SETTINGS",
    "FoldInputs",
    "InputError",
    "check_inputs",
    "default_max_epochs",
    "group_requests",
    "kept_epoch",
    "load_inputs",
    "main",
    "write_atomic_npz",
]

CPA_FIXED_SETTINGS: Final[Mapping[str, Any]] = {
    "perturbation_key": "cytokine",
    "categorical_covariate_keys": ["cell_type"],
    "dosage_key": None,
    "is_count_data": False,
    "max_comb_len": 1,
    "recon_loss": "gauss",
    "split_key": "split",
    "train_split": "train",
    "valid_split": "valid",
    "test_split": "ood",
}
"""The settings this runner chooses; everything else is CPA's default."""

SPLITS: Final = ("train", "valid")
DEFAULT_CHECK_VAL_EVERY: Final = 10
"""``CPA.train``'s default ``check_val_every_n_epoch`` (cpa-tools 0.8.8)."""
DROP_LAST: Final = 2
"""scvi-tools ``drop_last``: drop a last batch shorter than this (i.e. of one row) only."""
GIB: Final = 2**30


class InputError(ValueError):
    """The fold's input files are inconsistent; the message says how."""


@dataclass(frozen=True)
class FoldInputs:
    """One fold's inputs, as read from its folder."""

    x_train: NDArray[np.float32]
    obs_train: pd.DataFrame
    x_control: NDArray[np.float32]
    obs_control: pd.DataFrame
    genes: list[str]
    requests: pd.DataFrame
    run: dict[str, Any]


def _read_npz(path: Path) -> tuple[NDArray[np.float32], list[str]]:
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["X"], dtype=np.float32)
        genes = [str(g) for g in data["genes"].tolist()]
    return x, genes


def _read_csv(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table


def load_inputs(folder: Path) -> FoldInputs:
    """Read a fold folder (see the module docstring) and check it with ``check_inputs``."""
    x_train, genes = _read_npz(folder / "train.npz")
    x_control, control_genes = _read_npz(folder / "counterfactual.npz")
    if control_genes != genes:
        raise InputError("train.npz and counterfactual.npz have different genes")
    inputs = FoldInputs(
        x_train=x_train,
        obs_train=_read_csv(folder / "train_obs.csv"),
        x_control=x_control,
        obs_control=_read_csv(folder / "counterfactual_obs.csv"),
        genes=genes,
        requests=_read_csv(folder / "requests.csv"),
        run=json.loads((folder / "run.json").read_text(encoding="utf-8")),
    )
    check_inputs(inputs)
    return inputs


def _need_columns(table: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise InputError(f"{what}: missing columns {missing}")


def check_inputs(inputs: FoldInputs) -> None:
    """Check shapes, labels and the split, and that no test donor is in the training data.

    Raises
    ------
    InputError
        On any inconsistency.
    """
    control = str(inputs.run.get("control", "PBS"))
    _need_columns(inputs.obs_train, ("cytokine", "cell_type", "donor", "split"), "train_obs")
    _need_columns(inputs.obs_control, ("donor", "cell_type", "well"), "counterfactual_obs")
    _need_columns(inputs.requests, ("donor", "cell_type", "cytokine"), "requests")
    n_genes = len(inputs.genes)
    if len(set(inputs.genes)) != n_genes or n_genes == 0:
        raise InputError("genes must be non-empty and unique")
    for name, x, obs in (
        ("train", inputs.x_train, inputs.obs_train),
        ("counterfactual", inputs.x_control, inputs.obs_control),
    ):
        if x.ndim != 2 or x.shape[1] != n_genes:
            raise InputError(f"{name}.npz: X has shape {x.shape}, expected (rows, {n_genes})")
        if x.shape[0] != len(obs):
            raise InputError(f"{name}.npz has {x.shape[0]} rows but its obs table {len(obs)}")
        if not np.isfinite(x).all():
            raise InputError(f"{name}.npz: X has NaN or infinite values")
        if x.size and float(np.min(x)) < 0:
            raise InputError(f"{name}.npz: X has negative values (log-normalised data expected)")
    splits = set(inputs.obs_train["split"])
    if not splits <= set(SPLITS) or "train" not in splits or "valid" not in splits:
        raise InputError(f"train_obs: split must hold 'train' and 'valid' only, got {splits}")
    train_donors = set(inputs.obs_train["donor"])
    test_donors = set(inputs.obs_control["donor"]) | set(inputs.requests["donor"])
    leaked = sorted(train_donors & test_donors)
    if leaked:
        raise InputError(f"test donors in the training data: {leaked}")
    train_labels = set(inputs.obs_train["cytokine"])
    if control not in train_labels:
        raise InputError(f"the control {control!r} is not in the training data")
    if control in set(inputs.requests["cytokine"]):
        raise InputError("the control cannot be requested as a cytokine")
    unseen = sorted(set(inputs.requests["cytokine"]) - (train_labels - {control}))
    if unseen:
        raise InputError(f"requested cytokines not in the training data: {unseen[:5]}")
    types = set(inputs.obs_train["cell_type"])
    unseen_types = sorted(set(inputs.requests["cell_type"]) - types)
    if unseen_types:
        raise InputError(f"requested cell types not in the training data: {unseen_types}")
    for label in train_labels | types:
        if "+" in label:
            raise InputError(f"label {label!r} contains '+', which CPA reads as a combination")
    if inputs.requests.duplicated().any():
        raise InputError("requests has duplicate rows")
    wells = inputs.obs_control.groupby(["donor", "cell_type"]).size()
    for donor, cell_type in inputs.requests[["donor", "cell_type"]].itertuples(index=False):
        if (donor, cell_type) not in wells.index:
            raise InputError(f"no PBS wells of {cell_type} for test donor {donor}")


def group_requests(
    requests: pd.DataFrame, obs_control: pd.DataFrame
) -> tuple[NDArray[np.int64], NDArray[np.int64], list[str]]:
    """The counterfactual rows: one copy of each request's PBS wells, labelled with its cytokine.

    Returns ``(control_rows, request_of_row, labels)``: for every counterfactual row, the row of
    ``obs_control`` it copies, the request it belongs to and the cytokine label it gets.
    """
    by_key: dict[tuple[str, str], list[int]] = {}
    for row, (donor, cell_type) in enumerate(
        obs_control[["donor", "cell_type"]].itertuples(index=False)
    ):
        by_key.setdefault((str(donor), str(cell_type)), []).append(row)
    control_rows: list[int] = []
    request_of_row: list[int] = []
    labels: list[str] = []
    for index, (donor, cell_type, cytokine) in enumerate(
        requests[["donor", "cell_type", "cytokine"]].itertuples(index=False)
    ):
        rows = by_key[(str(donor), str(cell_type))]
        control_rows.extend(rows)
        request_of_row.extend([index] * len(rows))
        labels.extend([str(cytokine)] * len(rows))
    return (
        np.asarray(control_rows, dtype=np.int64),
        np.asarray(request_of_row, dtype=np.int64),
        labels,
    )


def mean_by_request(
    values: NDArray[Any], request_of_row: NDArray[np.int64], n_requests: int
) -> NDArray[np.float32]:
    """Average the predicted rows of each request (float64 sums, float32 result)."""
    sums = np.zeros((n_requests, values.shape[1]), dtype=np.float64)
    np.add.at(sums, request_of_row, values.astype(np.float64))
    counts = np.bincount(request_of_row, minlength=n_requests).astype(np.float64)
    if (counts == 0).any():
        raise InputError("a request has no PBS wells")
    result: NDArray[np.float32] = (sums / counts[:, None]).astype(np.float32)
    return result


def default_max_epochs(n_obs: int) -> int:
    """``CPA.train``'s default number of epochs, as a plain ``int``.

    cpa-tools 0.8.8 computes ``np.min([round((20000 / n_obs) * 400), 400])`` when ``max_epochs``
    is None, which is a numpy integer; PyTorch Lightning 1.9.5 then stops with
    ``assert isinstance(self.max_epochs, int)`` before the first epoch. So the runner applies
    the same rule itself and always passes a plain ``int``.
    """
    if n_obs < 1:
        raise InputError("no rows to train on")
    return int(min(round((20000 / n_obs) * 400), 400))


def _plain_int(value: Any, name: str) -> int:
    """``value`` as a plain ``int`` (numpy integers and whole floats accepted)."""
    number = int(value)
    if isinstance(value, bool) or number != value or number < 1:
        raise InputError(f"run.json: {name} must be a whole number of 1 or more, got {value!r}")
    return number


def kept_epoch(checks: pd.DataFrame) -> int | None:
    """The epoch whose weights CPA keeps, by the rule of scvi-tools' ``SaveBestState``.

    ``SaveBestState(monitor="cpa_metric", mode="max")`` (scvi-tools 0.20.3,
    ``scvi/train/_callbacks.py``) stores the weights at the start of training and replaces them
    at a validation check only when ``current_epoch > 0`` and the metric is strictly larger than
    the best so far; at the end of training the stored weights are loaded. None means the
    initial (untrained) weights were kept (for example a 1-epoch smoke run).
    """
    best_value = -np.inf
    best: int | None = None
    for epoch, value in checks[["epoch", "cpa_metric"]].itertuples(index=False):
        if int(epoch) > 0 and float(value) > best_value:
            best_value = float(value)
            best = int(epoch)
    return best


def write_atomic_npz(path: Path, **arrays: Any) -> None:
    """Write an .npz file so that it exists only when complete."""
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)


def _write_atomic_text(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _defaults(function: Any) -> dict[str, Any]:
    """The keyword defaults of a function, JSON-friendly."""
    result: dict[str, Any] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.default is inspect.Parameter.empty or name in {"self", "kwargs"}:
            continue
        value = parameter.default
        result[name] = (
            value if isinstance(value, (int, float, str, bool, type(None))) else repr(value)
        )
    return result


def _peak_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 2)


def _versions() -> dict[str, str]:
    import importlib.metadata as metadata

    names = ("cpa-tools", "scvi-tools", "torch", "lightning", "anndata", "numpy", "pandas")
    versions = {"python": platform.python_version()}
    versions.update({name: metadata.version(name) for name in names})
    return versions


def run_fold(folder: Path) -> dict[str, Any]:  # pragma: no cover - needs CPA (CPA env only)
    """Train CPA on the fold in ``folder`` and write its counterfactual predictions."""
    import anndata as ad
    import cpa
    import pytorch_lightning as pl
    import torch
    from cpa._module import CPAModule
    from cpa._task import CPATrainingPlan
    from scvi import settings as scvi_settings

    inputs = load_inputs(folder)
    run = inputs.run

    # CPA trains with BatchNorm, which fails on a batch of one row, and its validation metric
    # (k-nearest-neighbour purity) fails on one row too; CPA's loaders keep a last batch of any
    # size. scvi-tools' ``drop_last=2`` drops the last batch only when it has a single row.
    import cpa._model as cpa_model

    class OneRowSafeSplitter(cpa_model.AnnDataSplitter):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("drop_last", DROP_LAST)
            super().__init__(*args, **kwargs)

    cpa_model.AnnDataSplitter = OneRowSafeSplitter
    seed = int(run["seed"])
    control = str(run.get("control", "PBS"))
    use_gpu = bool(run["use_gpu"])
    if use_gpu and not torch.cuda.is_available():
        raise SystemExit("use_gpu is set but torch sees no GPU")
    scvi_settings.seed = seed  # seeds Python, numpy and torch (lightning's seed_everything)

    obs = inputs.obs_train.copy()
    obs.index = pd.Index([f"train{i}" for i in range(len(obs))])
    for column in ("cytokine", "cell_type", "donor", "split"):
        obs[column] = pd.Categorical(obs[column].astype(str))
    adata = ad.AnnData(X=inputs.x_train, obs=obs, var=pd.DataFrame(index=inputs.genes))
    fixed = dict(CPA_FIXED_SETTINGS)
    cpa.CPA.setup_anndata(
        adata,
        perturbation_key=fixed["perturbation_key"],
        control_group=control,
        dosage_key=fixed["dosage_key"],
        categorical_covariate_keys=list(fixed["categorical_covariate_keys"]),
        is_count_data=fixed["is_count_data"],
        max_comb_len=fixed["max_comb_len"],
    )
    model = cpa.CPA(
        adata,
        split_key=fixed["split_key"],
        train_split=fixed["train_split"],
        valid_split=fixed["valid_split"],
        test_split=fixed["test_split"],
        recon_loss=fixed["recon_loss"],
        seed=seed,
    )
    # Every number handed to the trainer is a plain int (see ``default_max_epochs``); null in
    # run.json means CPA's own default, which the runner works out itself.
    n_obs = int(adata.n_obs)
    default_epochs = default_max_epochs(n_obs)
    train_kwargs: dict[str, Any] = {
        "max_epochs": default_epochs
        if run.get("max_epochs") is None
        else _plain_int(run["max_epochs"], "max_epochs"),
        "check_val_every_n_epoch": DEFAULT_CHECK_VAL_EVERY
        if run.get("check_val_every_n_epoch") is None
        else _plain_int(run["check_val_every_n_epoch"], "check_val_every_n_epoch"),
        "use_gpu": use_gpu,
        "save_path": str(folder / "cpa_model"),
        "enable_progress_bar": False,
    }
    if run.get("limit_train_batches") is not None:
        train_kwargs["limit_train_batches"] = _plain_int(
            run["limit_train_batches"], "limit_train_batches"
        )

    class ValidationRecorder(pl.Callback):  # type: ignore[misc]
        """Records CPA's validation metric at every check (CPA logs it but does not keep it)."""

        def __init__(self) -> None:
            self.rows: list[dict[str, float]] = []

        def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            value = trainer.callback_metrics.get("cpa_metric")
            if value is not None:
                self.rows.append({"epoch": int(trainer.current_epoch), "cpa_metric": float(value)})

    recorder = ValidationRecorder()
    train_kwargs["callbacks"] = [recorder]  # CPA.train adds its early stopping and SaveBestState
    started = time.time()
    model.train(**train_kwargs)
    seconds = round(time.time() - started, 1)
    history = model.epoch_history
    history.to_csv(folder / "history.csv", index=False)

    # Counterfactuals: the test donors' PBS wells, relabelled with each requested cytokine.
    rows, request_of_row, labels = group_requests(inputs.requests, inputs.obs_control)
    cf_obs = pd.DataFrame(
        {
            "cytokine": pd.Categorical(labels),
            "cell_type": pd.Categorical(
                inputs.obs_control["cell_type"].astype(str).to_numpy()[rows]
            ),
        },
        index=pd.Index([f"cf{i}" for i in range(len(rows))]),
    )
    cf = ad.AnnData(X=inputs.x_control[rows], obs=cf_obs, var=pd.DataFrame(index=inputs.genes))
    cpa.CPA.setup_anndata(  # same encoders as training (CPA keeps them on the class)
        cf,
        perturbation_key=fixed["perturbation_key"],
        control_group=control,
        dosage_key=fixed["dosage_key"],
        categorical_covariate_keys=list(fixed["categorical_covariate_keys"]),
        is_count_data=fixed["is_count_data"],
        max_comb_len=fixed["max_comb_len"],
    )
    # The "category" column (cell type + cytokine) only groups CPA's r2 metric; a combination
    # that never occurred in training would not transfer, so give every row a known one.
    category_key = "CPA_cat"
    cf.obs[category_key] = str(adata.obs[category_key].iloc[0])
    model.predict(cf, batch_size=1024)
    predicted = np.asarray(cf.obsm["CPA_pred"], dtype=np.float32)
    means = mean_by_request(predicted, request_of_row, len(inputs.requests))
    write_atomic_npz(folder / "predictions.npz", X=means, genes=np.asarray(inputs.genes))

    checks = pd.DataFrame(recorder.rows, columns=["epoch", "cpa_metric"])
    checks.to_csv(folder / "validation_checks.csv", index=False)
    best = kept_epoch(checks)
    record = {
        "fixed_settings": fixed,
        "module_defaults": _defaults(CPAModule.__init__),
        "training_plan_defaults": _defaults(CPATrainingPlan.__init__),
        "train_defaults": _defaults(cpa.CPA.train),
        "train_arguments": {
            k: v for k, v in train_kwargs.items() if k not in ("save_path", "callbacks")
        },
        "loader_drop_last": DROP_LAST,
        "default_max_epochs_rule": "min(round(20000 / n_obs * 400), 400)",
        "default_max_epochs": default_epochs,
        "epochs_run": int(history["epoch"].max()) + 1 if "epoch" in history.columns else None,
        "validation_checks": len(checks),
        "kept_model": "initial weights (no validation check after epoch 0)"
        if best is None
        else f"epoch {best} (best cpa_metric)",
        "best_validation_epoch": best,
        "n_obs": {split: int((obs["split"] == split).sum()) for split in SPLITS},
        "n_genes": len(inputs.genes),
        "n_requests": len(inputs.requests),
        "n_counterfactual_rows": len(rows),
        "seed": seed,
        "device": "cuda" if use_gpu else "cpu",
        "gpu": torch.cuda.get_device_name(0) if use_gpu else None,
        "training_seconds": seconds,
        "versions": _versions(),
        "peak_gib": _peak_gib(),
    }
    _write_atomic_text(folder / "cpa_settings.json", json.dumps(record, indent=1) + "\n")
    return record


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CPA env only
    parser = argparse.ArgumentParser(description="Train CPA on one fold (CPA environment).")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        record = run_fold(args.folder)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: record[k] for k in ("training_seconds", "epochs_run", "peak_gib")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
