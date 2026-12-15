"""Tests for showcase/persist.py: saving to and restoring from Google Drive (CYTO-01).

The notebook's kernel imports persist.py; Google Drive is just a folder to it, so a temporary
folder stands in for Drive here.
"""

from __future__ import annotations

import ast
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cpa_runner
import persist
from persist import COMPLETE, Persist

GENES = ["G1", "G2", "GENE-3"]


def _files(folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "X.npy", np.arange(12, dtype=np.float32).reshape(3, 4))
    (folder / "obs.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (folder / "log.txt").write_text("log\n", encoding="utf-8")
    return {
        "prepared/X.npy": folder / "X.npy",
        "prepared/obs.csv": folder / "obs.csv",
        "logs/log.txt": folder / "log.txt",
    }


def _lines() -> tuple[list[str], Any]:
    lines: list[str] = []
    return lines, lines.append


def test_save_restore_round_trip(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    original = {name: path.read_bytes() for name, path in files.items()}
    lines, echo = _lines()
    drive = Persist(tmp_path / "drive" / "run_abc", echo=echo)
    assert drive.enabled
    assert drive.save("prepared", files, "fp1", what="The prepared data", meta={"origin": "x"})
    assert drive.saved == ["prepared"] and drive.failures == [] and lines == []
    assert drive.is_complete("prepared", "fp1")
    assert not drive.is_complete("prepared", "fp2")
    record = json.loads((drive.unit("prepared") / COMPLETE).read_text(encoding="utf-8"))
    assert record["format"] == persist.FORMAT and record["fingerprint"] == "fp1"
    assert record["files"]["prepared/obs.csv"]["bytes"] == len(original["prepared/obs.csv"])
    for path in files.values():
        path.unlink()  # a fresh runtime
    restored = drive.restore("prepared", files, "fp1")
    assert restored.ok, restored.reason
    assert restored.meta == {"origin": "x"}
    assert restored.bytes == sum(len(data) for data in original.values())
    assert {name: path.read_bytes() for name, path in files.items()} == original
    assert drive.restored == ["prepared"]
    assert not list((tmp_path / "runtime").glob("*.restoring"))


def test_restore_with_a_function_for_the_targets(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.save("unit", files, "fp", what="x")
    restored = drive.restore("unit", lambda name: tmp_path / "elsewhere" / name, "fp")
    assert restored.ok
    assert (tmp_path / "elsewhere" / "prepared" / "X.npy").read_bytes() == (
        files["prepared/X.npy"].read_bytes()
    )


def test_fingerprint_mismatch_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.save("unit", files, "old", what="x")
    targets = {name: tmp_path / "new" / name for name in files}
    restored = drive.restore("unit", targets, "new")
    assert not restored.ok
    assert "fingerprint differs" in restored.reason
    assert not (tmp_path / "new").exists()
    assert drive.restored == []


@pytest.mark.parametrize("damage", ["same size", "truncated", "deleted"])
def test_damaged_file_is_refused(tmp_path: Path, damage: str) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.save("unit", files, "fp", what="x")
    saved = drive.unit("unit") / "prepared" / "obs.csv"
    data = saved.read_bytes()
    if damage == "same size":
        saved.write_bytes(data.replace(b"1", b"9"))
    elif damage == "truncated":
        saved.write_bytes(data[:3])
    else:
        saved.unlink()
    targets = {name: tmp_path / "new" / name for name in files}
    restored = drive.restore("unit", targets, "fp")
    assert not restored.ok
    expected = {"same size": "SHA-256 differs", "truncated": "bytes", "deleted": "missing"}
    assert expected[damage] in restored.reason
    # Nothing was put in place, and no partial copies are left behind.
    leftovers = [p for p in (tmp_path / "new").rglob("*") if p.is_file()]
    assert leftovers == []


def test_unfinished_or_missing_save(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.restore("unit", files, "fp").reason == "nothing saved yet"
    assert drive.save("unit", files, "fp", what="x")
    (drive.unit("unit") / COMPLETE).unlink()
    restored = drive.restore("unit", files, "fp")
    assert not restored.ok and restored.reason == "the save was not finished"
    assert not drive.is_complete("unit", "fp")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("{not json", "JSONDecodeError"),
        ("[1, 2]", "not a JSON object"),
        (json.dumps({"format": 99, "fingerprint": "fp", "files": {}}), "format 99"),
        (json.dumps({"format": 1, "fingerprint": "fp", "files": {}}), "lists no files"),
        (
            json.dumps({"format": 1, "fingerprint": "fp", "files": {"other.txt": {}}}),
            "unexpected saved file other.txt",
        ),
    ],
)
def test_bad_complete_json_never_crashes(tmp_path: Path, text: str, reason: str) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.save("unit", files, "fp", what="x")
    (drive.unit("unit") / COMPLETE).write_text(text, encoding="utf-8")
    restored = drive.restore("unit", files, "fp")
    assert not restored.ok
    assert reason in restored.reason


def test_failed_save_is_a_warning_and_leaves_no_complete_unit(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    files["logs/missing.txt"] = tmp_path / "runtime" / "missing.txt"  # fails half-way
    lines, echo = _lines()
    drive = Persist(tmp_path / "drive", echo=echo)
    assert drive.save("unit", files, "fp", what="The prepared data") is False
    assert len(lines) == 1 and lines[0].startswith("warning: The prepared data could not be saved")
    assert "The run goes on" in lines[0]
    assert drive.failures == lines and drive.saved == []
    assert not (drive.unit("unit") / COMPLETE).exists()
    assert not drive.is_complete("unit", "fp")


def test_failed_save_when_the_folder_cannot_be_written(tmp_path: Path) -> None:
    blocker = tmp_path / "drive"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    lines, echo = _lines()
    drive = Persist(blocker / "run_abc", echo=echo)
    assert drive.save("unit", _files(tmp_path / "runtime"), "fp", what="Fold 0's results") is False
    assert len(drive.failures) == 1 and "Fold 0's results" in lines[0]


def test_a_new_save_replaces_an_old_one(tmp_path: Path) -> None:
    files = _files(tmp_path / "runtime")
    drive = Persist(tmp_path / "drive")
    assert drive.save("unit", files, "old", what="x")
    files["prepared/obs.csv"].write_text("changed\n", encoding="utf-8")
    assert drive.save("unit", files, "new", what="x")
    assert drive.is_complete("unit", "new") and not drive.is_complete("unit", "old")
    assert (drive.unit("unit") / "prepared" / "obs.csv").read_text(encoding="utf-8") == "changed\n"


def test_off(tmp_path: Path) -> None:
    drive = Persist(None)
    assert not drive.enabled
    assert drive.save("unit", _files(tmp_path), "fp", what="x") is False
    assert drive.restore("unit", {}, "fp").reason == "persistence is off"
    assert not drive.is_complete("unit", "fp")
    drive.remove("unit")
    assert drive.failures == []


def test_remove(tmp_path: Path) -> None:
    drive = Persist(tmp_path / "drive")
    assert drive.save("folds/fold_0/checkpoint", _files(tmp_path / "rt"), "fp", what="x")
    drive.remove("folds/fold_0/checkpoint")
    assert not drive.unit("folds/fold_0/checkpoint").exists()
    drive.remove("folds/fold_9/checkpoint")  # nothing there: no error


def _npz(path: Path, x: Any, genes: list[str], date: tuple[int, ...] | None = None) -> None:
    np.savez(path, X=x, genes=np.asarray(genes))
    if date is not None:  # rewrite the archive with another timestamp in its headers
        with zipfile.ZipFile(path) as archive:
            members = [(info.filename, archive.read(info)) for info in archive.infolist()]
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in members:
                archive.writestr(zipfile.ZipInfo(name, date_time=date), data)


def test_content_sha256_ignores_npz_timestamps_and_matches_the_runner(tmp_path: Path) -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    _npz(tmp_path / "a.npz", x, GENES, (2026, 1, 1, 0, 0, 0))
    _npz(tmp_path / "b.npz", x, GENES, (2026, 12, 15, 12, 0, 0))
    assert (tmp_path / "a.npz").read_bytes() != (tmp_path / "b.npz").read_bytes()
    assert persist.content_sha256(tmp_path / "a.npz") == persist.content_sha256(tmp_path / "b.npz")
    _npz(tmp_path / "c.npz", x + 1, GENES)
    assert persist.content_sha256(tmp_path / "a.npz") != persist.content_sha256(tmp_path / "c.npz")
    (tmp_path / "d.csv").write_text("x\n", encoding="utf-8")
    for name in ("a.npz", "c.npz", "d.csv"):
        assert persist.content_sha256(tmp_path / name) == cpa_runner.content_sha256(tmp_path / name)


def test_constants_match_the_runner() -> None:
    assert persist.FOLD_INPUT_FILES == cpa_runner.INPUT_FILES
    assert persist.NOT_TRAINING_SETTINGS == cpa_runner.NOT_TRAINING_SETTINGS


def _fold_inputs(folder: Path) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    _npz(folder / "train.npz", np.ones((4, 3), dtype=np.float32), GENES)
    _npz(folder / "counterfactual.npz", np.ones((2, 3), dtype=np.float32), GENES)
    for name in ("train_obs.csv", "counterfactual_obs.csv", "requests.csv"):
        (folder / name).write_text(f"{name}\n", encoding="utf-8")
    return {"seed": 0, "control": "PBS", "use_gpu": True, "max_epochs": None}


def test_fold_fingerprint(tmp_path: Path) -> None:
    run = _fold_inputs(tmp_path)
    packages = ("cpa-tools==0.8.8", "torch==2.0.0")
    base = persist.fold_fingerprint(tmp_path, run, packages, 1)
    # Where state is kept is not part of it; everything the training depends on is.
    assert base == persist.fold_fingerprint(
        tmp_path, {**run, "checkpoint_dir": "/x", "fold_fingerprint": "y"}, packages, 1
    )
    assert base != persist.fold_fingerprint(tmp_path, {**run, "seed": 1}, packages, 1)
    assert base != persist.fold_fingerprint(tmp_path, run, (*packages, "x==1"), 1)
    assert base != persist.fold_fingerprint(tmp_path, run, packages, 2)
    (tmp_path / "requests.csv").write_text("other\n", encoding="utf-8")
    assert base != persist.fold_fingerprint(tmp_path, run, packages, 1)


def test_prepared_and_cell_eval_fingerprints() -> None:
    base = persist.prepared_fingerprint("abc", "cytokine", "baselines")
    assert base == persist.prepared_fingerprint("abc", "cytokine", "baselines")
    assert base != persist.prepared_fingerprint("abd", "cytokine", "baselines")
    assert base != persist.prepared_fingerprint("abc", "cytokine!", "baselines")
    assert base != persist.prepared_fingerprint("abc", "cytokine", "baselines!")
    one = persist.cell_eval_fingerprint({"pred": "1", "real": "2"})
    assert one == persist.cell_eval_fingerprint({"real": "2", "pred": "1"})
    assert one != persist.cell_eval_fingerprint({"pred": "1", "real": "3"})


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_read_npy_numbers_and_strings(tmp_path: Path, dtype: Any) -> None:
    x = np.array([[1.5, -2.0, np.nan], [0.0, 3.25, np.inf]], dtype=dtype)
    _npz(tmp_path / "p.npz", x, GENES)
    arrays = persist.read_npz(tmp_path / "p.npz")
    assert arrays["X"].shape == (2, 3)
    assert arrays["X"].descr == np.dtype(dtype).str
    np.testing.assert_array_equal(np.asarray(arrays["X"].values, dtype=dtype).reshape(2, 3), x)
    assert list(arrays["genes"].values) == GENES


def test_read_npy_refuses_what_it_cannot_read(tmp_path: Path) -> None:
    np.save(tmp_path / "h.npy", np.ones(3, dtype=np.float16))
    with pytest.raises(ValueError, match="unsupported dtype"):
        persist.read_npy((tmp_path / "h.npy").read_bytes())
    np.save(tmp_path / "f.npy", np.asfortranarray(np.ones((2, 3), dtype=np.float32)))
    with pytest.raises(ValueError, match=r"unsupported \.npy header"):
        persist.read_npy((tmp_path / "f.npy").read_bytes())
    with pytest.raises(ValueError, match=r"not an \.npy file"):
        persist.read_npy(b"hello")
    np.save(tmp_path / "t.npy", np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="bytes of values"):
        persist.read_npy((tmp_path / "t.npy").read_bytes()[:-2])


# Folds saved by hand ----------------------------------------------------------------------


def _expected() -> dict[str, Any]:
    return {
        "genes": list(GENES),
        "n_obs": {"train": 40, "valid": 4},
        "n_genes": 3,
        "n_requests": 2,
        "seed": 0,
        "fixed_settings": json.loads(json.dumps(dict(cpa_runner.CPA_FIXED_SETTINGS))),
        "train_arguments": {
            "max_epochs": 400,
            "check_val_every_n_epoch": 10,
            "use_gpu": True,
            "enable_progress_bar": False,
        },
        "versions": {"python": "3.10.12", "cpa-tools": "0.8.8", "torch": "2.0.0"},
        "device": "cuda",
    }


def _hand_saved(folder: Path, *, optional: bool = True, **changes: Any) -> Path:
    """A fold's files as the runner of b83ad6a writes them (with extra entries, like it)."""
    folder.mkdir(parents=True, exist_ok=True)
    x = changes.pop("x", np.full((2, 3), 0.5, dtype=np.float32))
    genes = changes.pop("genes", GENES)
    _npz(folder / "predictions.npz", x, genes)
    settings = {
        k: v for k, v in _expected().items() if k != "genes"
    }  # the runner writes no gene list
    settings.update({"epochs_run": 120, "kept_model": "epoch 19 (best cpa_metric)", "gpu": "T4"})
    settings.update(changes)
    (folder / "cpa_settings.json").write_text(json.dumps(settings), encoding="utf-8")
    if optional:
        (folder / "validation_checks.csv").write_text("epoch,cpa_metric\n9,1.0\n", "utf-8")
        (folder / "cpa_fold_0.txt").write_text("log\n", encoding="utf-8")
    return folder


def test_hand_saved_fold_is_accepted(tmp_path: Path) -> None:
    folder = _hand_saved(tmp_path / "fold_0")
    checked = persist.check_hand_saved(folder, _expected(), "cpa_fold_0.txt")
    assert checked.ok, checked.reason
    assert checked.reason == "checked: genes, row counts, settings, versions"
    assert sorted(checked.files) == [
        "cpa_fold_0.txt",
        "cpa_settings.json",
        "predictions.npz",
        "validation_checks.csv",
    ]
    assert checked.missing == ["history.csv"]


def test_hand_saved_fold_without_the_optional_files(tmp_path: Path) -> None:
    folder = _hand_saved(tmp_path / "fold_0", optional=False)
    checked = persist.check_hand_saved(folder, _expected(), "cpa_fold_0.txt")
    assert checked.ok
    assert sorted(checked.files) == ["cpa_settings.json", "predictions.npz"]
    assert checked.missing == ["validation_checks.csv", "history.csv", "cpa_fold_0.txt"]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"genes": ["G2", "G1", "GENE-3"]}, "not this fold's genes"),
        ({"genes": ["G1", "G2"], "x": np.zeros((2, 2), np.float32)}, "not this fold's genes"),
        ({"x": np.zeros((3, 3), np.float32)}, "shape (3, 3), expected (2, 3)"),
        ({"x": np.zeros((2, 3), np.float64)}, "expected float32"),
        ({"x": np.array([[0, 1, np.nan], [0, 0, 0]], np.float32)}, "NaN or infinite"),
        ({"x": np.array([[0, 1, np.inf], [0, 0, 0]], np.float32)}, "NaN or infinite"),
        ({"n_obs": {"train": 41, "valid": 4}}, "n_obs"),
        ({"n_genes": 4}, "n_genes"),
        ({"n_requests": 3}, "n_requests"),
        ({"seed": 1}, "seed"),
        ({"fixed_settings": {"recon_loss": "nb"}}, "fixed_settings"),
        (
            {
                "train_arguments": {
                    "max_epochs": 1,
                    "check_val_every_n_epoch": 1,
                    "use_gpu": True,
                    "enable_progress_bar": False,
                }
            },
            "train_arguments",
        ),
        ({"versions": {"python": "3.10.12", "cpa-tools": "0.8.7", "torch": "2.0.0"}}, "versions"),
        ({"device": "cpu"}, "device"),
    ],
)
def test_hand_saved_fold_is_refused(tmp_path: Path, changes: dict[str, Any], reason: str) -> None:
    folder = _hand_saved(tmp_path / "fold_0", **changes)
    checked = persist.check_hand_saved(folder, _expected(), "cpa_fold_0.txt")
    assert not checked.ok
    assert reason in checked.reason
    assert checked.files == {}


def test_hand_saved_device_follows_the_run(tmp_path: Path) -> None:
    # A CPU run (USE_GPU False) expects device "cpu": the same files are refused, and files
    # written by a CPU run are accepted.
    expected = {**_expected(), "device": "cpu"}
    gpu_folder = _hand_saved(tmp_path / "gpu")
    assert "device" in persist.check_hand_saved(gpu_folder, expected, "log.txt").reason
    cpu_folder = _hand_saved(tmp_path / "cpu", device="cpu")
    assert persist.check_hand_saved(cpu_folder, expected, "log.txt").ok


def test_hand_saved_missing_or_damaged_files(tmp_path: Path) -> None:
    expected = _expected()
    assert "no folder" in persist.check_hand_saved(tmp_path / "none", expected, "l").reason
    folder = _hand_saved(tmp_path / "fold_0")
    (folder / "cpa_settings.json").unlink()
    assert "cpa_settings.json is missing" in persist.check_hand_saved(folder, expected, "l").reason
    folder = _hand_saved(tmp_path / "fold_1")
    (folder / "predictions.npz").write_bytes(b"not a zip")
    assert "cannot be read" in persist.check_hand_saved(folder, expected, "l").reason
    folder = _hand_saved(tmp_path / "fold_2")
    (folder / "cpa_settings.json").write_text("{", encoding="utf-8")
    assert "cpa_settings.json cannot be read" in (
        persist.check_hand_saved(folder, expected, "l").reason
    )
    folder = _hand_saved(tmp_path / "fold_3")
    settings = json.loads((folder / "cpa_settings.json").read_text(encoding="utf-8"))
    del settings["versions"]
    (folder / "cpa_settings.json").write_text(json.dumps(settings), encoding="utf-8")
    assert "has no versions" in persist.check_hand_saved(folder, expected, "l").reason


def test_hand_saved_files_of_the_real_runner_pass_with_its_describe(tmp_path: Path) -> None:
    """The expected values come from cpa_runner.describe, which uses the runner's own rules."""
    inputs = cpa_runner.FoldInputs(
        x_train=np.ones((44, 3), dtype=np.float32),
        obs_train=pd.DataFrame(
            {
                "cytokine": ["PBS", "IL-4"] * 22,
                "cell_type": ["T1"] * 44,
                "donor": ["D1"] * 44,
                "split": ["train"] * 40 + ["valid"] * 4,
            }
        ),
        x_control=np.ones((1, 3), dtype=np.float32),
        obs_control=pd.DataFrame({"donor": ["D3"], "cell_type": ["T1"], "well": ["A"]}),
        genes=list(GENES),
        requests=pd.DataFrame(
            {"donor": ["D3", "D3"], "cell_type": ["T1", "T1"], "cytokine": ["IL-4", "IL-2"]}
        ),
        run={"seed": 0, "control": "PBS", "use_gpu": True, "max_epochs": None},
    )
    described = cpa_runner.describe(inputs)
    expected = {**described, "versions": _expected()["versions"]}
    assert expected == _expected()
    folder = _hand_saved(tmp_path / "fold_0")
    assert persist.check_hand_saved(folder, expected, "cpa_fold_0.txt").ok


def test_persist_imports_the_standard_library_only() -> None:
    tree = ast.parse(Path(persist.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    names.discard("__future__")
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)
