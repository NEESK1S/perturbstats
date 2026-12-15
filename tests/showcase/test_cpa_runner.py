"""Tests for showcase/cpa_runner.py without CPA (CYTO-01).

CPA itself runs only in the notebook's CPA environment (Python 3.10); these tests cover the
input checks, the counterfactual grouping and averaging, and the rule that says which epoch's
weights CPA keeps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cpa_runner
from cpa_runner import CPA_FIXED_SETTINGS, FoldInputs, InputError

GENES = ["G1", "G2", "G3"]


def _inputs(**changes: object) -> FoldInputs:
    obs_train = pd.DataFrame(
        {
            "cytokine": ["PBS", "PBS", "IL-4", "IL-4", "IFN-beta", "PBS"],
            "cell_type": ["T1", "T2", "T1", "T2", "T1", "T1"],
            "donor": ["D1", "D1", "D1", "D2", "D2", "D2"],
            "split": ["train", "train", "train", "valid", "train", "valid"],
        }
    )
    obs_control = pd.DataFrame(
        {"donor": ["D3", "D3", "D3"], "cell_type": ["T1", "T1", "T2"], "well": ["A", "B", "A"]}
    )
    requests = pd.DataFrame(
        {
            "donor": ["D3", "D3", "D3"],
            "cell_type": ["T1", "T2", "T1"],
            "cytokine": ["IL-4", "IL-4", "IFN-beta"],
        }
    )
    values: dict[str, object] = {
        "x_train": np.ones((6, 3), dtype=np.float32),
        "obs_train": obs_train,
        "x_control": np.arange(9, dtype=np.float32).reshape(3, 3),
        "obs_control": obs_control,
        "genes": list(GENES),
        "requests": requests,
        "run": {"seed": 0, "control": "PBS"},
    }
    values.update(changes)
    return FoldInputs(**values)  # type: ignore[arg-type]


def test_fixed_settings_are_the_design() -> None:
    assert CPA_FIXED_SETTINGS["perturbation_key"] == "cytokine"
    assert CPA_FIXED_SETTINGS["categorical_covariate_keys"] == ["cell_type"]
    assert CPA_FIXED_SETTINGS["recon_loss"] == "gauss"
    assert CPA_FIXED_SETTINGS["is_count_data"] is False
    assert CPA_FIXED_SETTINGS["dosage_key"] is None
    assert CPA_FIXED_SETTINGS["max_comb_len"] == 1


def test_check_inputs_accepts_a_good_fold() -> None:
    cpa_runner.check_inputs(_inputs())


def _with(table: str, column: str, row: int, value: object) -> FoldInputs:
    base = _inputs()
    changed = getattr(base, table).copy()
    changed.loc[row, column] = value
    return _inputs(**{table: changed})


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (_with("obs_train", "donor", 0, "D3"), "test donors in the training data"),
        (_with("obs_train", "split", 0, "test"), "split must hold"),
        (_inputs(obs_train=_inputs().obs_train.assign(split="train")), "split must hold"),
        (_with("requests", "cytokine", 0, "IL-99"), "not in the training data"),
        (_with("requests", "cytokine", 0, "PBS"), "cannot be requested"),
        (_with("requests", "cell_type", 0, "T9"), "cell types not in the training data"),
        (_with("obs_train", "cytokine", 2, "IL-4+IL-2"), "contains '+'"),
        (_with("requests", "cytokine", 2, "IL-4"), "duplicate"),
        (_with("obs_control", "cell_type", 2, "T1"), "no PBS wells of T2"),
        (_inputs(x_train=np.ones((5, 3), dtype=np.float32)), "rows but its obs table"),
        (_inputs(x_control=np.ones((3, 2), dtype=np.float32)), "expected"),
        (_inputs(x_train=np.full((6, 3), np.nan, dtype=np.float32)), "NaN"),
        (_inputs(x_train=-np.ones((6, 3), dtype=np.float32)), "negative"),
        (_inputs(obs_train=_inputs().obs_train.drop(columns="split")), "missing columns"),
        (_inputs(run={"control": "ctrl"}), "control 'ctrl'"),
    ],
)
def test_check_inputs_refuses(inputs: FoldInputs, message: str) -> None:
    with pytest.raises(InputError, match=message.replace("+", r"\+")):
        cpa_runner.check_inputs(inputs)


def test_group_requests_and_mean() -> None:
    inputs = _inputs()
    rows, request_of_row, labels = cpa_runner.group_requests(inputs.requests, inputs.obs_control)
    # Request 0 (T1, IL-4): wells 0 and 1; request 1 (T2, IL-4): well 2; request 2 (T1, IFN-beta).
    assert rows.tolist() == [0, 1, 2, 0, 1]
    assert request_of_row.tolist() == [0, 0, 1, 2, 2]
    assert labels == ["IL-4", "IL-4", "IL-4", "IFN-beta", "IFN-beta"]
    predicted = inputs.x_control[rows] + np.array([[0.0], [0.0], [0.0], [10.0], [10.0]])
    means = cpa_runner.mean_by_request(predicted, request_of_row, 3)
    assert means.dtype == np.float32
    np.testing.assert_allclose(means[0], inputs.x_control[:2].mean(axis=0))
    np.testing.assert_allclose(means[1], inputs.x_control[2])
    np.testing.assert_allclose(means[2], inputs.x_control[:2].mean(axis=0) + 10)
    with pytest.raises(InputError, match="no PBS wells"):
        cpa_runner.mean_by_request(predicted, request_of_row, 4)


@pytest.mark.parametrize(
    ("epochs", "metrics", "kept"),
    [
        ([0], [5.0], None),  # a 1-epoch run keeps the initial weights
        ([0, 1, 2], [9.0, 1.0, 2.0], 2),  # epoch 0 never counts
        ([0, 1, 2, 3], [0.0, 3.0, 3.0, 2.0], 1),  # ties keep the earlier epoch
        ([9, 19, 29], [1.0, 4.0, 2.0], 19),
    ],
)
def test_kept_epoch(epochs: list[int], metrics: list[float], kept: int | None) -> None:
    checks = pd.DataFrame({"epoch": epochs, "cpa_metric": metrics})
    assert cpa_runner.kept_epoch(checks) == kept


def test_load_inputs_round_trip(tmp_path: Path) -> None:
    inputs = _inputs()
    genes = np.asarray(GENES, dtype=str)
    cpa_runner.write_atomic_npz(tmp_path / "train.npz", X=inputs.x_train, genes=genes)
    cpa_runner.write_atomic_npz(tmp_path / "counterfactual.npz", X=inputs.x_control, genes=genes)
    inputs.obs_train.to_csv(tmp_path / "train_obs.csv", index=False)
    inputs.obs_control.to_csv(tmp_path / "counterfactual_obs.csv", index=False)
    inputs.requests.to_csv(tmp_path / "requests.csv", index=False)
    (tmp_path / "run.json").write_text(json.dumps(inputs.run), encoding="utf-8")
    loaded = cpa_runner.load_inputs(tmp_path)
    assert loaded.genes == GENES
    np.testing.assert_array_equal(loaded.x_control, inputs.x_control)
    pd.testing.assert_frame_equal(loaded.requests, inputs.requests)
    assert not list(tmp_path.glob("*.partial*"))

    cpa_runner.write_atomic_npz(
        tmp_path / "counterfactual.npz", X=inputs.x_control, genes=genes[::-1]
    )
    with pytest.raises(InputError, match="different genes"):
        cpa_runner.load_inputs(tmp_path)


def test_runner_imports_no_cpa_at_module_level() -> None:
    text = Path(cpa_runner.__file__).read_text(encoding="utf-8")
    top = text.split("\ndef ", 1)[0]
    for name in ("import cpa", "import torch", "import scvi", "import anndata"):
        assert name not in top


@pytest.mark.parametrize(
    ("n_obs", "epochs"),
    [(9204, 400), (54, 400), (20000, 400), (40000, 200), (33333, 240), (10**9, 0)],
)
def test_default_max_epochs_is_cpas_rule_as_a_plain_int(n_obs: int, epochs: int) -> None:
    # cpa-tools 0.8.8 gives a numpy integer here, which PyTorch Lightning 1.9.5 refuses
    # (assert isinstance(self.max_epochs, int)): the real Colab run stopped on it.
    result = cpa_runner.default_max_epochs(n_obs)
    assert type(result) is int
    assert result == int(np.min([round((20000 / n_obs) * 400), 400])) == epochs
    with pytest.raises(InputError, match="no rows"):
        cpa_runner.default_max_epochs(0)


def test_trainer_numbers_are_plain_ints() -> None:
    for value in (3, np.int64(3), np.float64(3.0), 3.0):
        result = cpa_runner._plain_int(value, "max_epochs")
        assert type(result) is int
        assert result == 3
    for bad in (0, -1, 2.5, True):
        with pytest.raises(InputError, match="max_epochs must be a whole number"):
            cpa_runner._plain_int(bad, "max_epochs")


def test_runner_never_leaves_the_epoch_count_to_cpa() -> None:
    source = Path(cpa_runner.__file__).read_text(encoding="utf-8")
    assert '"max_epochs": run.get("max_epochs")' not in source
    assert '"max_epochs": default_epochs' in source
    assert '"check_val_every_n_epoch": DEFAULT_CHECK_VAL_EVERY' in source
    assert cpa_runner.DEFAULT_CHECK_VAL_EVERY == 10


# Checkpoints, resuming and the fold description (Drive rework of CYTO-01) -------------------


def test_train_arguments_are_the_old_runners() -> None:
    # The same arguments (and the same keys in cpa_settings.json) as the runner of b83ad6a,
    # which trained the folds of the first Colab run.
    run = {"seed": 0, "use_gpu": True, "max_epochs": None, "check_val_every_n_epoch": None}
    assert cpa_runner.train_arguments(run, 9204) == {
        "max_epochs": 400,
        "check_val_every_n_epoch": 10,
        "use_gpu": True,
        "enable_progress_bar": False,
    }
    run = {**run, "use_gpu": 0, "max_epochs": np.int64(3), "check_val_every_n_epoch": 1.0}
    arguments = cpa_runner.train_arguments({**run, "limit_train_batches": 2}, 40000)
    assert arguments == {
        "max_epochs": 3,
        "check_val_every_n_epoch": 1,
        "use_gpu": False,
        "enable_progress_bar": False,
        "limit_train_batches": 2,
    }
    assert all(type(arguments[k]) is int for k in ("max_epochs", "check_val_every_n_epoch"))
    patience = cpa_runner.train_arguments({**run, "early_stopping_patience": 8}, 10)
    assert patience["early_stopping_patience"] == 8
    with pytest.raises(InputError, match="early_stopping_patience"):
        cpa_runner.train_arguments({**run, "early_stopping_patience": 0}, 10)
    assert cpa_runner.train_arguments({**run, "max_epochs": None}, 40000)["max_epochs"] == 200


def test_describe_says_what_cpa_settings_will_hold() -> None:
    inputs = _inputs(run={"seed": 3, "control": "PBS", "use_gpu": False, "max_epochs": None})
    described = cpa_runner.describe(inputs)
    assert described == {
        "genes": GENES,
        "n_obs": {"train": 4, "valid": 2},
        "n_genes": 3,
        "n_requests": 3,
        "seed": 3,
        "fixed_settings": json.loads(json.dumps(dict(CPA_FIXED_SETTINGS))),
        "train_arguments": {
            "max_epochs": 400,
            "check_val_every_n_epoch": 10,
            "use_gpu": False,
            "enable_progress_bar": False,
        },
        "device": "cpu",
    }
    gpu = cpa_runner.describe(_inputs(run={"seed": 0, "use_gpu": True}))
    assert gpu["device"] == "cuda" and gpu["train_arguments"]["use_gpu"] is True


def _write_fold(folder: Path, run: dict[str, object]) -> None:
    inputs = _inputs()
    genes = np.asarray(GENES, dtype=str)
    folder.mkdir(parents=True, exist_ok=True)
    cpa_runner.write_atomic_npz(folder / "train.npz", X=inputs.x_train, genes=genes)
    cpa_runner.write_atomic_npz(folder / "counterfactual.npz", X=inputs.x_control, genes=genes)
    inputs.obs_train.to_csv(folder / "train_obs.csv", index=False)
    inputs.obs_control.to_csv(folder / "counterfactual_obs.csv", index=False)
    inputs.requests.to_csv(folder / "requests.csv", index=False)
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_checkpoint_fingerprint(tmp_path: Path) -> None:
    run: dict[str, object] = {"seed": 0, "control": "PBS", "use_gpu": False, "max_epochs": None}
    _write_fold(tmp_path, run)
    base = cpa_runner.checkpoint_fingerprint(tmp_path, run)
    # Where the checkpoint is kept does not matter; inputs, settings and the notebook's
    # fingerprint do.
    assert base == cpa_runner.checkpoint_fingerprint(tmp_path, {**run, "checkpoint_dir": "/a"})
    assert base != cpa_runner.checkpoint_fingerprint(tmp_path, {**run, "fold_fingerprint": "x"})
    assert base != cpa_runner.checkpoint_fingerprint(tmp_path, {**run, "seed": 1})
    assert base != cpa_runner.checkpoint_fingerprint(tmp_path, {**run, "max_epochs": 5})
    cpa_runner.write_atomic_npz(
        tmp_path / "train.npz", X=np.zeros((6, 3), dtype=np.float32), genes=np.asarray(GENES)
    )
    assert base != cpa_runner.checkpoint_fingerprint(tmp_path, run)


def _checkpoint(**own_changes: object) -> dict[str, object]:
    own: dict[str, object] = {key: [] for key in cpa_runner.CHECKPOINT_KEYS}
    own.update({"format": cpa_runner.CHECKPOINT_FORMAT, "fingerprint": "fp", "epoch": 19})
    own.update(own_changes)
    state: dict[str, object] = {
        key: {} for key in ("state_dict", "loops", "optimizer_states", "lr_schedulers", "callbacks")
    }
    state["perturbstats"] = own
    return state


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("not a dict", "not a checkpoint"),
        ({"state_dict": {}}, "has no 'loops'"),
        ({k: {} for k in ("state_dict", "loops", "optimizer_states", "lr_schedulers", "callbacks")},
         "not written by this runner"),
        (_checkpoint(format=0), "format 0"),
        (_checkpoint(fingerprint="other"), "fingerprint differs"),
        (_checkpoint(epoch=399), "out of range"),
        (_checkpoint(epoch=-1), "out of range"),
        (_checkpoint(epoch=True), "out of range"),
        (_checkpoint(epoch="19"), "out of range"),
    ],
)  # fmt: skip
def test_checkpoint_problem(state: object, reason: str) -> None:
    problem = cpa_runner.checkpoint_problem(state, "fp", 400)
    assert problem is not None and reason in problem


def test_checkpoint_problem_accepts_a_good_checkpoint() -> None:
    assert cpa_runner.checkpoint_problem(_checkpoint(), "fp", 400) is None
    assert cpa_runner.checkpoint_problem(_checkpoint(epoch=398), "fp", 400) is None
    state = _checkpoint()
    del state["perturbstats"]["rng"]  # type: ignore[attr-defined]
    assert "lacks rng" in str(cpa_runner.checkpoint_problem(state, "fp", 400))


@pytest.mark.parametrize(
    ("validated", "should_stop", "epoch", "expected"),
    [
        (True, False, 9, True),  # a validation check in the middle of training
        (False, False, 10, False),  # no check this epoch
        (True, True, 59, False),  # early stopping ends training here
        (True, False, 399, False),  # the last epoch
        (True, False, 398, True),
    ],
)
def test_should_checkpoint(validated: bool, should_stop: bool, epoch: int, expected: bool) -> None:
    assert cpa_runner.should_checkpoint(validated, should_stop, epoch, 400) is expected


def test_die_after_epoch_hook(tmp_path: Path) -> None:
    fold = tmp_path / "folds" / "fold_1" / "cpa_input"
    assert cpa_runner.die_after_epoch(None, fold) is None
    assert cpa_runner.die_after_epoch("", fold) is None
    assert cpa_runner.die_after_epoch("25", fold) == 25
    assert cpa_runner.die_after_epoch("25@fold_1", fold) == 25
    assert cpa_runner.die_after_epoch("25@fold_0", fold) is None
    for bad in ("x", "-1", "2.5@fold_1"):
        with pytest.raises(InputError, match="PERTURBSTATS_TEST_DIE_AFTER_EPOCH"):
            cpa_runner.die_after_epoch(bad, fold)


def test_runner_documents_checkpoints_and_the_test_hook() -> None:
    doc = cpa_runner.__doc__ or ""
    assert "checkpoint_dir" in doc
    assert "never set in Colab" in doc
    assert "PERTURBSTATS_TEST_DIE_AFTER_EPOCH" in doc
    assert "--describe" in doc
    source = Path(cpa_runner.__file__).read_text(encoding="utf-8")
    assert "os.replace(partial, checkpoint)" in source  # atomic write
    assert 'torch.load(path, map_location="cpu")' in source  # device-agnostic
    assert "torch.cuda.is_available()" in source


def _loader(states: dict[str, object]) -> object:
    """A stand-in for torch.load: a file's text names the state to return (or an error)."""

    def load(path: Path) -> object:
        key = path.read_text(encoding="utf-8")
        if key == "damaged":
            raise RuntimeError("PytorchStreamReader failed reading zip archive")
        return states[key]

    return load


def _files(folder: Path, newest: str | None, previous: str | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if newest is not None:
        (folder / cpa_runner.CHECKPOINT_NAME).write_text(newest, encoding="utf-8")
    if previous is not None:
        (folder / cpa_runner.PREVIOUS_CHECKPOINT_NAME).write_text(previous, encoding="utf-8")


_STATES: dict[str, object] = {
    "at29": _checkpoint(epoch=29),
    "at19": _checkpoint(epoch=19),
    "other": _checkpoint(fingerprint="other"),
}


@pytest.mark.parametrize(
    ("newest", "previous", "used", "epoch", "rejected", "said"),
    [
        (None, None, None, None, [], ["No checkpoint of this fold"]),
        ("at29", "at19", "checkpoint.pt", 29, [], ["continuing fold from epoch 30 (checkpoint.pt"]),
        ("at29", None, "checkpoint.pt", 29, [], ["continuing fold from epoch 30"]),
        ("damaged", "at19", "checkpoint.previous.pt", 19, ["checkpoint.pt"],
         ["cannot be read (RuntimeError", "trying checkpoint.previous.pt",
          "continuing fold from epoch 20 (checkpoint.previous.pt"]),
        (None, "at19", "checkpoint.previous.pt", 19, [],
         ["no checkpoint.pt in", "trying checkpoint.previous.pt", "continuing fold from epoch 20"]),
        ("other", "at19", "checkpoint.previous.pt", 19, ["checkpoint.pt"],
         ["is not used (it was made from other inputs", "continuing fold from epoch 20"]),
        ("damaged", "damaged", None, None, ["checkpoint.pt", "checkpoint.previous.pt"],
         ["trying checkpoint.previous.pt", "training this fold from epoch 0."]),
        ("damaged", None, None, None, ["checkpoint.pt"],
         ["trying checkpoint.previous.pt", "no checkpoint.previous.pt in",
          "training this fold from epoch 0."]),
        ("at29", "damaged", "checkpoint.pt", 29, [], ["continuing fold from epoch 30"]),
    ],
)  # fmt: skip
def test_choose_checkpoint_falls_back_to_the_previous_one(
    tmp_path: Path,
    newest: str | None,
    previous: str | None,
    used: str | None,
    epoch: int | None,
    rejected: list[str],
    said: list[str],
) -> None:
    folder = tmp_path / "checkpoint"
    _files(folder, newest, previous)
    choice = cpa_runner.choose_checkpoint(folder, _loader(_STATES), "fp", 400)  # type: ignore[arg-type]
    assert (choice.path.name if choice.path else None) == used
    if epoch is None:
        assert choice.state is None
    else:
        assert choice.state["perturbstats"]["epoch"] == epoch
    assert [path.name for path in choice.rejected] == rejected
    text = "\n".join(choice.lines)
    for part in said:
        assert part in text
    assert text.endswith(("from epoch 0.", "validation checks so far)"))


def test_choose_checkpoint_never_raises_and_reads_a_missing_folder(tmp_path: Path) -> None:
    choice = cpa_runner.choose_checkpoint(tmp_path / "absent", _loader({}), "fp", 400)  # type: ignore[arg-type]
    assert choice.state is None and choice.path is None and choice.rejected == []


def test_set_aside_checkpoints(tmp_path: Path) -> None:
    _files(tmp_path, "new", "old")
    (tmp_path / "checkpoint.pt.failed").write_text("older failure", encoding="utf-8")
    moved = cpa_runner.set_aside_checkpoints(tmp_path)
    assert [path.name for path in moved] == [
        "checkpoint.pt.failed",
        "checkpoint.previous.pt.failed",
    ]
    assert (tmp_path / "checkpoint.pt.failed").read_text(encoding="utf-8") == "new"
    assert not (tmp_path / "checkpoint.pt").exists()
    assert not (tmp_path / "checkpoint.previous.pt").exists()
    # Nothing left to resume, so a restarted runner trains from epoch 0 (no loop).
    choice = cpa_runner.choose_checkpoint(tmp_path, _loader({}), "fp", 400)  # type: ignore[arg-type]
    assert choice.state is None
    assert cpa_runner.set_aside_checkpoints(tmp_path / "absent") == []


def test_resume_failure_texts() -> None:
    text = cpa_runner.resume_failure_text(RuntimeError("CUDA error:\n  device-side assert"))
    assert text == "RuntimeError: CUDA error: device-side assert"
    line = cpa_runner.resume_failure_line(text)
    assert line.startswith("warning: continuing from the checkpoint failed (RuntimeError: CUDA")
    assert line.endswith("the checkpoint is set aside and this fold is trained from epoch 0")
    assert "\n" not in line


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        ("", []),
        ("not json", []),
        ('{"a": 1}', []),
        ('["RuntimeError: x"]', ["RuntimeError: x"]),
        ('["a", 2]', ["a", "2"]),
    ],
)
def test_inherited_resume_failures(value: str | None, expected: list[str]) -> None:
    assert cpa_runner.inherited_resume_failures(value) == expected


def test_runner_keeps_the_previous_checkpoint_and_restarts_after_a_failed_resume() -> None:
    doc = cpa_runner.__doc__ or ""
    source = Path(cpa_runner.__file__).read_text(encoding="utf-8")
    assert "checkpoint.previous.pt" in doc and "PERTURBSTATS_TEST_FAIL_RESUME" in doc
    # The newest file becomes the fallback only once the new one is complete on disk.
    fsync = source.index("os.fsync(file.fileno())")
    rotate = source.index("os.replace(checkpoint, previous)")
    assert fsync < rotate < source.index("os.replace(partial, checkpoint)")
    assert "ckpt_path" in source and "resume_path = str(choice.path)" in source
    # The way out: a fresh process with the same interpreter, flags and arguments.
    assert "os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])" in source
    assert '"resume_failures": list(keeper.resume_failures)' in source
    # The fail hook fires only where a checkpoint is being put back.
    restore = source.index("self.restore(trainer, pl_module, rng=True)")
    hook = source.index("os.environ.get(FAIL_RESUME_HOOK)")
    assert 0 < hook - restore < 200
