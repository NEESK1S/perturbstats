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
    all). Optional: ``checkpoint_dir`` (null or absent = no checkpoints, see below),
    ``fold_fingerprint`` (a string the notebook computes; part of the checkpoint's
    fingerprint) and ``early_stopping_patience`` (null or absent = CPA's default of 10 checks;
    set only by the developers' tests, to make early stopping happen on a toy fold).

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
device, versions, peak memory, and the checkpoint facts below).

Checkpoints (``checkpoint_dir`` set; the notebook points it at Google Drive). After every
validation check (every 10 epochs with CPA's defaults), once CPA's early stopping and
``SaveBestState`` have done their bookkeeping for that check and the epoch has ended, the runner
writes ``checkpoint.pt``: under a temporary name in the same folder, flushed to disk; then the
current ``checkpoint.pt`` becomes ``checkpoint.previous.pt`` and the new file takes its name
(both ``os.replace``), so a complete checkpoint always exists, and the one before it is kept in
case the newest is lost or damaged (Google Drive uploads in the background: a runtime killed
just after a write can leave the newest file missing or cut short on Drive). A failed write
prints a warning and training goes on. Each file holds PyTorch Lightning's own checkpoint
(module weights, the three optimizers and learning-rate schedulers, the loop counters, early
stopping's state) plus, under ``"perturbstats"``: the fingerprint of the fold's inputs and
settings, ``SaveBestState``'s best weights, best value and counter, the training plan's epoch
history, the validation checks recorded so far, the random states (Python, numpy, torch CPU and
CUDA), the training seconds so far and the sessions. No checkpoint is written at a check that
ends training (early stopping or the last epoch): an interruption after it redoes at most the
last 10 epochs. At start, ``checkpoint.pt`` is resumed if its fingerprint matches (``continuing
fold from epoch N``) with ``Trainer.fit(ckpt_path=...)``, and the runner's own state is put back
at the start of the next epoch; if it is missing, unreadable or mismatching, a warning line is
printed and ``checkpoint.previous.pt`` is tried the same way (a refused newest file is then
deleted, so that the good older one stays the fallback); if neither can be used, the fold trains
from epoch 0. If continuing from an accepted checkpoint raises an error before the first resumed
epoch has finished (Lightning's restore, or that epoch), the runner prints the traceback and
``warning: continuing from the checkpoint failed (...)``, renames both checkpoints to
``*.failed`` and starts itself again (``os.execv``, same interpreter, flags and arguments): with
no checkpoint left the fold trains from epoch 0, exactly as an uninterrupted run, and cannot
loop. ``resume_failures`` in ``cpa_settings.json`` lists such failures. Errors after the first
resumed epoch are real errors and stop the runner as usual. On CPU a resumed fold gives bitwise
the same predictions and validation checks as an uninterrupted one (checked by the developers;
see notebooks/README.md). ``cpa_settings.json`` records ``resumed_from_epochs`` (epochs already
trained when each later session began), ``sessions``, ``checkpoints_written`` and
``training_seconds`` (the sum over sessions of the training that the result needed;
``training_seconds_this_session`` too).

Developers only, never set in Colab: ``PERTURBSTATS_TEST_DIE_AFTER_EPOCH=N`` (or
``N@TEXT``: only when the fold folder's path contains TEXT) makes the runner exit at once
(``os._exit``, exit code 75) at the end of epoch N, after that epoch's checkpoint, so that tests
can interrupt a fold at a chosen point. ``PERTURBSTATS_TEST_FAIL_RESUME=1`` raises a
RuntimeError at the start of the first resumed epoch (only when a checkpoint was accepted), to
test the way out above.

Usage (inside the CPA environment)::

    python cpa_runner.py FOLD_DIR             # train and predict
    python cpa_runner.py FOLD_DIR --describe  # print what cpa_settings.json will hold for
                                              # the fold (sizes, settings, versions); no training
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import platform
import random
import resource
import sys
import time
import traceback
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = [
    "CHECKPOINT_FORMAT",
    "CPA_FIXED_SETTINGS",
    "CheckpointChoice",
    "FoldInputs",
    "InputError",
    "check_inputs",
    "checkpoint_fingerprint",
    "checkpoint_problem",
    "choose_checkpoint",
    "content_sha256",
    "default_max_epochs",
    "describe",
    "die_after_epoch",
    "group_requests",
    "inherited_resume_failures",
    "kept_epoch",
    "load_inputs",
    "main",
    "resume_failure_line",
    "resume_failure_text",
    "set_aside_checkpoints",
    "should_checkpoint",
    "train_arguments",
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
INPUT_FILES: Final = (
    "train.npz",
    "train_obs.csv",
    "counterfactual.npz",
    "counterfactual_obs.csv",
    "requests.csv",
)
"""The fold's input files (with ``run.json``)."""
CHECKPOINT_FORMAT: Final = 1
"""Raise when the checkpoint's contents change; older checkpoints are then not resumed."""
CHECKPOINT_NAME: Final = "checkpoint.pt"
PREVIOUS_CHECKPOINT_NAME: Final = "checkpoint.previous.pt"
"""The checkpoint before the newest one, kept in case the newest is missing or damaged."""
NOT_TRAINING_SETTINGS: Final = ("checkpoint_dir", "fold_fingerprint")
"""run.json keys that say where to keep state, not how to train (left out of fingerprints)."""
DIE_HOOK: Final = "PERTURBSTATS_TEST_DIE_AFTER_EPOCH"
DIE_EXIT_CODE: Final = 75
FAIL_RESUME_HOOK: Final = "PERTURBSTATS_TEST_FAIL_RESUME"
RESUME_FAILURES_ENV: Final = "PERTURBSTATS_RESUME_FAILURES"
"""Set by the runner itself for the process it re-starts after a failed resume (JSON list)."""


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


def train_arguments(run: Mapping[str, Any], n_obs: int) -> dict[str, Any]:
    """What the runner hands to ``CPA.train`` (besides ``save_path`` and the callbacks).

    Every number is a plain int (see ``default_max_epochs``); null in run.json means CPA's own
    default, which the runner works out itself. ``n_obs`` counts training and validation rows
    (CPA's rule uses the AnnData's ``n_obs``).
    """
    default_epochs = default_max_epochs(n_obs)
    arguments: dict[str, Any] = {
        "max_epochs": default_epochs
        if run.get("max_epochs") is None
        else _plain_int(run["max_epochs"], "max_epochs"),
        "check_val_every_n_epoch": DEFAULT_CHECK_VAL_EVERY
        if run.get("check_val_every_n_epoch") is None
        else _plain_int(run["check_val_every_n_epoch"], "check_val_every_n_epoch"),
        "use_gpu": bool(run["use_gpu"]),
        "enable_progress_bar": False,
    }
    if run.get("limit_train_batches") is not None:
        arguments["limit_train_batches"] = _plain_int(
            run["limit_train_batches"], "limit_train_batches"
        )
    if run.get("early_stopping_patience") is not None:  # developers' tests only
        arguments["early_stopping_patience"] = _plain_int(
            run["early_stopping_patience"], "early_stopping_patience"
        )
    return arguments


def describe(inputs: FoldInputs) -> dict[str, Any]:
    """What ``cpa_settings.json`` will say about this fold's data and settings.

    The notebook compares a fold's files saved by hand with this before it uses them.
    ``versions`` (which needs the CPA environment) is added by ``main``.
    """
    run = inputs.run
    return {
        "genes": list(inputs.genes),
        "n_obs": {split: int((inputs.obs_train["split"] == split).sum()) for split in SPLITS},
        "n_genes": len(inputs.genes),
        "n_requests": len(inputs.requests),
        "seed": int(run["seed"]),
        "fixed_settings": json.loads(json.dumps(dict(CPA_FIXED_SETTINGS))),
        "train_arguments": train_arguments(run, len(inputs.obs_train)),
        "device": "cuda" if bool(run["use_gpu"]) else "cpu",
    }


def content_sha256(path: Path) -> str:
    """SHA-256 of a file's content; for an ``.npz`` file, of its members' names and bytes.

    An ``.npz`` file is a zip archive, whose headers can hold the time it was written; its
    members (``.npy`` files) are compared instead, so equal arrays give equal hashes.
    """
    digest = hashlib.sha256()
    if path.suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                data = archive.read(name)
                digest.update(f"{name}\0{len(data)}\0".encode())
                digest.update(data)
        return digest.hexdigest()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**24), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_fingerprint(folder: Path, run: Mapping[str, Any]) -> str:
    """What a checkpoint must match to be resumed: the fold's inputs and training settings.

    The input files' contents, run.json without ``NOT_TRAINING_SETTINGS``, the notebook's
    ``fold_fingerprint`` (which also covers the CPA packages) and ``CHECKPOINT_FORMAT``.
    """
    parts = {
        "format": CHECKPOINT_FORMAT,
        "inputs": {name: content_sha256(folder / name) for name in INPUT_FILES},
        "settings": {k: v for k, v in run.items() if k not in NOT_TRAINING_SETTINGS},
        "fold_fingerprint": run.get("fold_fingerprint"),
    }
    text = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


CHECKPOINT_KEYS: Final = (
    "format",
    "fingerprint",
    "epoch",
    "rng",
    "epoch_history",
    "validation_rows",
    "save_best",
    "training_seconds",
    "checkpoints_written",
    "resumed_from_epochs",
    "sessions",
)
"""The runner's own entries of a checkpoint (under ``"perturbstats"``)."""


def checkpoint_problem(state: Any, fingerprint: str, max_epochs: int) -> str | None:
    """Why a loaded checkpoint cannot be resumed, or None if it can."""
    if not isinstance(state, Mapping):
        return "it is not a checkpoint"
    for key in ("state_dict", "loops", "optimizer_states", "lr_schedulers", "callbacks"):
        if key not in state:
            return f"it has no {key!r}"
    own = state.get("perturbstats")
    if not isinstance(own, Mapping):
        return "it was not written by this runner"
    missing = [key for key in CHECKPOINT_KEYS if key not in own]
    if missing:
        return f"it lacks {', '.join(missing)}"
    if own["format"] != CHECKPOINT_FORMAT:
        return f"it has format {own['format']!r}, this runner writes {CHECKPOINT_FORMAT}"
    if own["fingerprint"] != fingerprint:
        return "it was made from other inputs or settings (fingerprint differs)"
    epoch = own["epoch"]
    if not isinstance(epoch, int) or isinstance(epoch, bool) or not 0 <= epoch < max_epochs - 1:
        return f"its epoch {epoch!r} is out of range for {max_epochs} epochs"
    return None


def should_checkpoint(validated: bool, should_stop: bool, epoch: int, max_epochs: int) -> bool:
    """Whether to write a checkpoint at the end of ``epoch`` (0-based).

    Only after a validation check, and not when training ends there (early stopping or the
    last epoch): PyTorch Lightning would skip ``on_train_end`` when resuming such a checkpoint,
    so ``SaveBestState`` would not load the best weights. Redoing those epochs is cheap.
    """
    return validated and not should_stop and epoch + 1 < max_epochs


def die_after_epoch(value: str | None, folder: Path) -> int | None:
    """The developers' interruption hook (``PERTURBSTATS_TEST_DIE_AFTER_EPOCH``), parsed.

    ``"N"``: exit at the end of epoch N; ``"N@TEXT"``: only for a fold folder whose path
    contains TEXT. None: not set, or not for this folder.
    """
    if not value:
        return None
    epoch_text, _, where = value.partition("@")
    try:
        epoch = int(epoch_text)
    except ValueError:
        raise InputError(f"{DIE_HOOK}={value!r}: expected N or N@TEXT") from None
    if epoch < 0:
        raise InputError(f"{DIE_HOOK}={value!r}: N must be 0 or more")
    if where and where not in str(folder):
        return None
    return epoch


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


@dataclass(frozen=True)
class CheckpointChoice:
    """Which checkpoint of a fold is resumed (``state`` None: train from epoch 0)."""

    state: Any
    path: Path | None
    lines: list[str]
    rejected: list[Path]
    """Files that exist but were refused (unreadable or not resumable)."""


def choose_checkpoint(
    folder: Path, load: Callable[[Path], Any], fingerprint: str, max_epochs: int
) -> CheckpointChoice:
    """Pick the checkpoint to resume: ``checkpoint.pt``, else ``checkpoint.previous.pt``.

    ``load`` reads a file (``torch.load`` in the runner). A missing, unreadable or refused
    file gives a line and the next file is tried; never raises for a bad file.
    """
    lines: list[str] = []
    rejected: list[Path] = []
    names = (CHECKPOINT_NAME, PREVIOUS_CHECKPOINT_NAME)
    for number, name in enumerate(names):
        path = folder / name
        fallback = (
            f"trying {PREVIOUS_CHECKPOINT_NAME} (written one validation check earlier)."
            if number == 0
            else "training this fold from epoch 0."
        )
        if not path.is_file():
            if number == 0 and (folder / names[1]).is_file():
                lines.append(f"warning: no {name} in {folder}; {fallback}")
            continue
        try:
            state = load(path)
        except Exception as error:  # any unreadable file: try the next, never crash
            rejected.append(path)
            lines.append(
                f"warning: the checkpoint {path} cannot be read ({type(error).__name__}: "
                f"{' '.join(str(error).split())[:200]}); {fallback}"
            )
            continue
        problem = checkpoint_problem(state, fingerprint, max_epochs)
        if problem is not None:
            rejected.append(path)
            lines.append(f"warning: the checkpoint {path} is not used ({problem}); {fallback}")
            continue
        own = state["perturbstats"]
        epoch = int(own["epoch"])
        lines.append(
            f"continuing fold from epoch {epoch + 1} ({name}, written after epoch {epoch}, "
            f"0-based; {len(own['validation_rows'])} validation checks so far)"
        )
        return CheckpointChoice(state, path, lines, rejected)
    if not lines:
        lines.append(f"No checkpoint of this fold in {folder}: training from epoch 0.")
    elif not lines[-1].endswith("from epoch 0."):
        lines.append(f"warning: no {names[1]} in {folder} either; training this fold from epoch 0.")
    return CheckpointChoice(None, None, lines, rejected)


def resume_failure_text(error: BaseException) -> str:
    """``Type: message`` of an error, on one line (as kept in ``resume_failures``)."""
    return f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"


def resume_failure_line(text: str) -> str:
    """The warning printed when continuing from a checkpoint failed with ``text``."""
    return (
        f"warning: continuing from the checkpoint failed ({text}); "
        "the checkpoint is set aside and this fold is trained from epoch 0"
    )


def set_aside_checkpoints(folder: Path) -> list[Path]:
    """Rename the fold's checkpoints to ``*.failed`` (replacing older ones); return them."""
    moved: list[Path] = []
    for name in (CHECKPOINT_NAME, PREVIOUS_CHECKPOINT_NAME):
        path = folder / name
        target = path.with_name(path.name + ".failed")
        try:
            os.replace(path, target)
        except FileNotFoundError:
            continue
        moved.append(target)
    return moved


def inherited_resume_failures(value: str | None) -> list[str]:
    """The resume failures a re-started runner was handed (``RESUME_FAILURES_ENV``)."""
    if not value:
        return []
    try:
        loaded = json.loads(value)
    except ValueError:
        return []
    if not isinstance(loaded, list):
        return []
    return [str(item) for item in loaded]


def _restart_without_checkpoint(
    error: BaseException, checkpoint_dir: Path, failures: Sequence[str]
) -> None:  # pragma: no cover - replaces the process (CPA env only)
    """Continuing from a checkpoint failed: set it aside and run this fold again from epoch 0.

    A fresh process (same interpreter, flags and arguments) gives the same result as a run
    that was never interrupted; after the rename there is no checkpoint, so it cannot loop.
    """
    traceback.print_exc()
    text = resume_failure_text(error)
    print(resume_failure_line(text), flush=True)
    for path in set_aside_checkpoints(checkpoint_dir):
        print(f"set aside: {path}", flush=True)
    os.environ[RESUME_FAILURES_ENV] = json.dumps([*failures, text])
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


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
    die_after = die_after_epoch(os.environ.get(DIE_HOOK), folder)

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
    n_obs = int(adata.n_obs)
    default_epochs = default_max_epochs(n_obs)
    train_kwargs: dict[str, Any] = train_arguments(run, n_obs)
    train_kwargs["save_path"] = str(folder / "cpa_model")

    class ValidationRecorder(pl.Callback):  # type: ignore[misc]
        """Records CPA's validation metric at every check (CPA logs it but does not keep it)."""

        def __init__(self) -> None:
            self.rows: list[dict[str, float]] = []

        def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            value = trainer.callback_metrics.get("cpa_metric")
            if value is not None:
                self.rows.append({"epoch": int(trainer.current_epoch), "cpa_metric": float(value)})

    recorder = ValidationRecorder()
    callbacks: list[Any] = [recorder]  # CPA.train adds its early stopping and SaveBestState

    checkpoint_dir = run.get("checkpoint_dir")
    keeper: Any = None
    if checkpoint_dir:
        from scvi.train import SaveBestState, TrainRunner
        from scvi.train import Trainer as ScviTrainer

        checkpoint = Path(str(checkpoint_dir)) / CHECKPOINT_NAME
        for stale in checkpoint.parent.glob(f"{CHECKPOINT_NAME}.partial-*"):
            with contextlib.suppress(OSError):  # left by a session cut off while writing
                stale.unlink()
        fingerprint = checkpoint_fingerprint(folder, run)
        previous = checkpoint.with_name(PREVIOUS_CHECKPOINT_NAME)
        choice = choose_checkpoint(
            checkpoint.parent,
            lambda path: torch.load(path, map_location="cpu"),
            fingerprint,
            int(train_kwargs["max_epochs"]),
        )
        for line in choice.lines:
            print(line, flush=True)
        resume = choice.state
        if resume is not None and choice.path == previous and checkpoint in choice.rejected:
            # The newest file is damaged: drop it, so that the next write keeps the good
            # previous one as the fallback instead of the damaged file.
            with contextlib.suppress(OSError):
                checkpoint.unlink()

        def rng_states() -> dict[str, Any]:
            return {
                "python": random.getstate(),
                "numpy": np.random.get_state(),  # noqa: NPY002 - the global state CPA uses
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }

        def set_rng_states(states: Mapping[str, Any]) -> None:
            random.setstate(states["python"])
            np.random.set_state(states["numpy"])  # noqa: NPY002
            torch.set_rng_state(states["torch"])
            if states["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(states["cuda"])

        class CheckpointKeeper(pl.Callback):  # type: ignore[misc]
            """Writes a checkpoint after each validation check; puts a resumed one back.

            Comes before CPA's EarlyStopping and SaveBestState in the callback list, so its
            ``on_train_end`` runs before SaveBestState loads the best weights.
            """

            def __init__(self, resume: Mapping[str, Any] | None) -> None:
                own = resume["perturbstats"] if resume is not None else None
                self.pending: Mapping[str, Any] | None = own
                self.validated = False
                self.trained = False
                self.written = int(own["checkpoints_written"]) if own else 0
                self.seconds_before = float(own["training_seconds"]) if own else 0.0
                self.resumed_from: list[int] = (
                    [*own["resumed_from_epochs"], int(own["epoch"]) + 1] if own else []
                )
                self.sessions = int(own["sessions"]) + 1 if own else 1
                self.session_started = time.time()
                self.resuming = own is not None
                self.resumed_epoch_done = False  # the first epoch trained after resuming
                self.resume_failures: list[str] = [
                    *(own.get("resume_failures", []) if own else []),
                    *inherited_resume_failures(os.environ.get(RESUME_FAILURES_ENV)),
                ]

            @staticmethod
            def save_best(trainer: Any) -> Any:
                found = [c for c in trainer.callbacks if isinstance(c, SaveBestState)]
                if len(found) != 1:
                    raise RuntimeError("expected one SaveBestState callback (CPA.train adds it)")
                return found[0]

            def restore(self, trainer: Any, pl_module: Any, *, rng: bool) -> None:
                own = self.pending
                assert own is not None
                best = self.save_best(trainer)
                best.best_module_state = own["save_best"]["best_module_state"]
                best.best_module_metric_val = own["save_best"]["best_module_metric_val"]
                best.epochs_since_last_check = own["save_best"]["epochs_since_last_check"]
                from collections import defaultdict

                pl_module.epoch_history = defaultdict(
                    list, {k: list(v) for k, v in own["epoch_history"].items()}
                )
                recorder.rows = [dict(row) for row in own["validation_rows"]]
                if rng:
                    set_rng_states(own["rng"])
                self.pending = None

            def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
                self.validated = False
                self.trained = False
                # Lightning first replays the (already finished) epoch of the checkpoint
                # without batches; the state is put back when the next real epoch starts.
                pending = self.pending
                if pending is not None and trainer.current_epoch == int(pending["epoch"]) + 1:
                    self.restore(trainer, pl_module, rng=True)
                    if os.environ.get(FAIL_RESUME_HOOK) == "1":
                        raise RuntimeError(f"{FAIL_RESUME_HOOK}: resuming fails (test hook)")

            def on_train_batch_end(self, *args: Any) -> None:
                self.trained = True

            def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
                if not trainer.sanity_checking:
                    self.validated = True

            def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
                if not self.trained:
                    return  # the replayed epoch of a resumed checkpoint
                epoch = int(trainer.current_epoch)
                if should_checkpoint(
                    self.validated, bool(trainer.should_stop), epoch, int(trainer.max_epochs)
                ):
                    self.write(trainer, pl_module, epoch)
                self.resumed_epoch_done = self.resuming
                if die_after is not None and epoch == die_after:
                    print(f"{DIE_HOOK}: exiting after epoch {epoch} (test hook)", flush=True)
                    sys.stderr.flush()
                    os._exit(DIE_EXIT_CODE)

            def on_train_end(self, trainer: Any, pl_module: Any) -> None:
                if self.pending is not None:  # no epoch was left to train (not expected)
                    self.restore(trainer, pl_module, rng=False)

            def write(self, trainer: Any, pl_module: Any, epoch: int) -> None:
                partial = checkpoint.with_name(f"{checkpoint.name}.partial-{os.getpid()}")
                try:
                    best = self.save_best(trainer)
                    state = trainer._checkpoint_connector.dump_checkpoint(weights_only=False)
                    state["perturbstats"] = {
                        "format": CHECKPOINT_FORMAT,
                        "fingerprint": fingerprint,
                        "epoch": epoch,
                        "global_step": int(trainer.global_step),
                        "rng": rng_states(),
                        "epoch_history": {k: list(v) for k, v in pl_module.epoch_history.items()},
                        "validation_rows": [dict(row) for row in recorder.rows],
                        "save_best": {
                            "best_module_state": best.best_module_state,
                            "best_module_metric_val": best.best_module_metric_val,
                            "epochs_since_last_check": best.epochs_since_last_check,
                        },
                        "training_seconds": self.seconds_before
                        + (time.time() - self.session_started),
                        "checkpoints_written": self.written + 1,
                        "resumed_from_epochs": list(self.resumed_from),
                        "sessions": self.sessions,
                        "resume_failures": list(self.resume_failures),
                    }
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    with partial.open("wb") as file:
                        torch.save(state, file)
                        file.flush()
                        os.fsync(file.fileno())
                    # The newest checkpoint becomes the fallback, then the new one takes its
                    # place: at every moment one complete checkpoint has a known name.
                    if checkpoint.is_file():
                        os.replace(checkpoint, previous)
                    os.replace(partial, checkpoint)
                    self.written += 1
                except Exception as error:  # a failed write must not stop the training
                    print(
                        f"warning: the checkpoint after epoch {epoch} could not be written "
                        f"({type(error).__name__}: {str(error)[:200]}); training goes on.",
                        flush=True,
                    )
                    with contextlib.suppress(OSError):
                        partial.unlink(missing_ok=True)

        keeper = CheckpointKeeper(resume)
        callbacks.append(keeper)
        resume_path = str(choice.path) if resume is not None else None
        del resume, choice  # Lightning reads the file again; do not hold two copies

        class ResumingTrainer(ScviTrainer):  # type: ignore[misc]
            """scvi-tools' Trainer, resuming from the checkpoint (``Trainer.fit(ckpt_path)``)."""

            def fit(self, *args: Any, **kwargs: Any) -> Any:
                if resume_path is not None:
                    kwargs["ckpt_path"] = resume_path
                return super().fit(*args, **kwargs)

        TrainRunner._trainer_cls = ResumingTrainer  # CPA.train runs scvi-tools' TrainRunner

    train_kwargs["callbacks"] = callbacks
    started = time.time()
    try:
        model.train(**train_kwargs)
    except Exception as error:
        if keeper is None or not keeper.resuming or keeper.resumed_epoch_done:
            raise  # not a failure of resuming: a real error
        _restart_without_checkpoint(error, Path(str(checkpoint_dir)), keeper.resume_failures)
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
        "training_seconds": round(keeper.seconds_before + seconds, 1) if keeper else seconds,
        "training_seconds_this_session": seconds,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
        "checkpoints_written": keeper.written if keeper else 0,
        "resumed_from_epochs": list(keeper.resumed_from) if keeper else [],
        "sessions": keeper.sessions if keeper else 1,
        "resume_failures": list(keeper.resume_failures) if keeper else [],
        "versions": _versions(),
        "peak_gib": _peak_gib(),
    }
    _write_atomic_text(folder / "cpa_settings.json", json.dumps(record, indent=1) + "\n")
    return record


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CPA env only
    parser = argparse.ArgumentParser(description="Train CPA on one fold (CPA environment).")
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--describe",
        action="store_true",
        help="print the fold's sizes, settings and versions as JSON; do not train",
    )
    args = parser.parse_args(argv)
    try:
        if args.describe:
            facts = describe(load_inputs(args.folder))
            facts["versions"] = _versions()
            print(json.dumps(facts))
            return 0
        record = run_fold(args.folder)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: record[k] for k in ("training_seconds", "epochs_run", "peak_gib")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
