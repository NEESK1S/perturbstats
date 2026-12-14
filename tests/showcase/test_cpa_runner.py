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
