"""Tests for showcase/run_showcase.py, the reader of the notebooks' score zips (NORM-02/03).

The zips are built here from ``perturbstats.simulate_scores`` tables (no anndata, GEARS or
cell-eval needed), in the layout the notebook writes.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import run_showcase
from perturbstats import simulate_scores
from perturbstats.cli import OUTPUT_FILES
from run_showcase import CSV_FILES, SCHEMA_VERSION, SHOWCASE_DIR, ZIP_FILES

METRICS = ("pearson_delta", "mae", "overlap_at_N")


def _tables() -> dict[str, pd.DataFrame]:
    first = simulate_scores(24, METRICS, gap=0.05, seed=1)
    second = simulate_scores(24, METRICS, gap=-0.02, seed=2)
    return {
        "gears/results.csv": first.a,
        "mean/results.csv": first.b,
        "linear/results.csv": second.b,
        "real/ceiling_results.csv": first.ceiling,
    }


def _csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8")


def _agg(table: pd.DataFrame) -> bytes:
    return _csv(table.drop(columns="perturbation").describe().reset_index())


def build_zip(
    path: Path,
    *,
    smoke: bool = False,
    rehearsal: bool = False,
    tables: dict[str, pd.DataFrame] | None = None,
    manifest_changes: dict[str, Any] | None = None,
    corrupt: str | None = None,
    leave_out: str | None = None,
    add: str | None = None,
) -> Path:
    """Write a score zip like the notebook's; optionally damage it."""
    tables = tables or _tables()
    files: dict[str, bytes] = {}
    for name, table in tables.items():
        files[name] = _csv(table)
    for model in ("gears", "mean", "linear"):
        files[f"{model}/agg_results.csv"] = _agg(tables[f"{model}/results.csv"])
    files["real/agg_ceiling_results.csv"] = _agg(tables["real/ceiling_results.csv"])
    for log in ("gears_training", "cell_eval_gears", "cell_eval_mean", "cell_eval_linear"):
        files[f"logs/{log}.txt"] = b"log line\n"
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "norman2019",
        "smoke_test": smoke,
        "rehearsal": rehearsal,
        "created": "2026-12-10T00:00:00+00:00",
        "split": {"name": "simulation", "seed": 1},
        "gears": {"epochs": 20, "hidden_size": 64, "lr": 0.001, "batch_size": 32},
        "device": "cuda",
        "gpu": "Tesla T4",
        "test_perturbations": sorted(tables["gears/results.csv"]["perturbation"]),
        "counts": {"cells": 1000, "genes": 50},
        "versions": {"cell-eval": "0.8.2", "cell-gears": "0.1.2"},
        "memory": {
            "counts_layer_loaded": False,
            "lazy_cell_graphs": True,
            "control_pairing_seed": 0,
            "train_evaluation_cells": "all",
            "gears_test_evaluation": False,
            "max_cells_per_condition": None,
            "max_train_batches_per_epoch": 20 if rehearsal else None,
            "peak_gib": {"step 4": 2.5},
        },
        "resumed_steps": [],
        "sha256": {name: hashlib.sha256(files[name]).hexdigest() for name in CSV_FILES},
    }
    manifest.update(manifest_changes or {})
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    if corrupt is not None:
        files[corrupt] = files[corrupt].replace(b"0.", b"1.", 1)
    with zipfile.ZipFile(path, "w") as archive:
        for name in ZIP_FILES:
            if name != leave_out:
                archive.writestr(name, files[name])
        if add is not None:
            archive.writestr(add, b"x")
    return path


def _error(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().err


def test_layout_constants() -> None:
    assert ZIP_FILES[0] == "manifest.json"
    assert len(set(ZIP_FILES)) == len(ZIP_FILES)
    assert set(CSV_FILES) == {
        f"{m}/{f}" for m in ("gears", "mean", "linear") for f in ("results.csv", "agg_results.csv")
    } | {"real/ceiling_results.csv", "real/agg_ceiling_results.csv"}


def test_happy_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "norman_scores.zip")
    out = tmp_path / "report"
    code = run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)])
    assert code == 0, _error(capsys)
    for baseline in ("mean", "linear"):
        for name in OUTPUT_FILES:
            assert (out / f"gears_vs_{baseline}" / name).stat().st_size > 0
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.count("A better on ") == 2
    assert readme.count("Noise comparison: ") == 2
    assert "`simulation` split, seed 1" in readme
    assert "20 epochs" in readme
    assert "Smoke test" not in readme
    assert "Rehearsal" not in readme
    assert "- GEARS cell graphs: built when needed" in readme
    assert "seed 0 (class B" in readme
    assert "- Cap on training cells per condition (class C): none" in readme
    assert "- Training batches per epoch: all" in readme
    assert "- Training metrics per epoch computed on: all cells" in readme
    assert "- Results reused from an earlier, interrupted session: none" in readme

    # The files are exactly what the perturbstats command line writes for the same input.
    cli_out = tmp_path / "cli"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tmp_path / "unzipped")
    scores = tmp_path / "unzipped"
    from perturbstats.cli import main as cli_main

    title = "GEARS (A) vs mean-response baseline (B): gap per metric"
    assert (
        cli_main(
            [
                "compare",
                str(scores / "gears/results.csv"),
                str(scores / "mean/results.csv"),
                "--ceiling",
                str(scores / "real/ceiling_results.csv"),
                "--out",
                str(cli_out),
                "--seed",
                "0",
                "--title",
                title,
            ]
        )
        == 0
    )
    for name in ("table.csv", "summary.md"):
        assert (cli_out / name).read_bytes() == (out / "gears_vs_mean" / name).read_bytes()


def test_deterministic(tmp_path: Path) -> None:
    zip_path = build_zip(tmp_path / "scores.zip")
    outputs = []
    for run in ("one", "two"):
        out = tmp_path / run
        run_showcase.run("norman", zip_path, out, allow_smoke=False)
        outputs.append(
            {
                p.relative_to(out).as_posix(): p.read_bytes()
                for p in sorted(out.rglob("*"))
                if p.suffix in {".csv", ".md"}
            }
        )
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) == 5


def test_corrupted_checksum(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", corrupt="mean/results.csv")
    out = tmp_path / "report"
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)]) == 2
    message = _error(capsys)
    assert "mean/results.csv: SHA-256" in message
    assert "does not match the manifest" in message
    assert not out.exists()


@pytest.mark.parametrize("left_out", ["linear/results.csv", "logs/gears_training.txt"])
def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str], left_out: str) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", leave_out=left_out)
    out = tmp_path / "report"
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)]) == 2
    message = _error(capsys)
    assert "unexpected layout" in message
    assert left_out in message
    assert not out.exists()


def test_extra_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", add="real/real.h5ad")
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(tmp_path)]) == 2
    assert "real/real.h5ad" in _error(capsys)


def test_mismatched_perturbations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tables = _tables()
    linear = tables["linear/results.csv"].copy()
    linear.loc[0, "perturbation"] = "OTHER+ctrl"
    tables["linear/results.csv"] = linear
    zip_path = build_zip(tmp_path / "scores.zip", tables=tables)
    out = tmp_path / "report"
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)]) == 2
    message = _error(capsys)
    assert "different perturbations" in message
    assert "OTHER+ctrl" in message
    assert not out.exists()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"schema_version": 2}, "schema_version 2, expected 1"),
        ({"dataset": "parse_pbmc"}, "dataset 'parse_pbmc', expected 'norman2019'"),
        ({"smoke_test": "yes"}, "smoke_test is missing"),
        ({"sha256": {}}, "'sha256' must list exactly the CSV files"),
        ({"rehearsal": "no"}, "rehearsal is not true/false"),
        ({"memory": ["lazy"]}, "memory is not a JSON dict"),
        ({"resumed_steps": "4"}, "resumed_steps is not a JSON list"),
    ],
)
def test_bad_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], expected: str
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", manifest_changes=changes)
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(tmp_path / "o")]) == 2
    assert expected in _error(capsys)


def test_not_a_zip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "scores.zip"
    path.write_text("not a zip", encoding="utf-8")
    assert run_showcase.main(["norman", "--zip", str(path), "--out", str(tmp_path / "o")]) == 2
    assert "not a zip file" in _error(capsys)


def test_smoke_zip_refused_without_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=True)
    out = tmp_path / "report"
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)]) == 2
    message = _error(capsys)
    assert "smoke-test run" in message
    assert "--allow-smoke" in message
    assert not out.exists()


def test_smoke_zip_allowed_with_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=True)
    out = tmp_path / "report"
    code = run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out), "--allow-smoke"])
    assert code == 0, _error(capsys)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "**Smoke test:**" in readme
    assert (out / "gears_vs_linear" / "forest.png").is_file()


@pytest.mark.parametrize("relative", ["norman", "norman/smoke_report", "."])
def test_smoke_output_never_under_showcase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], relative: str
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=True)
    out = SHOWCASE_DIR / relative
    existed = out.exists()
    before = sorted(p for p in SHOWCASE_DIR.rglob("*") if "__pycache__" not in p.parts)
    code = run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out), "--allow-smoke"])
    assert code == 2
    assert "must never be written into the repository's showcase folder" in _error(capsys)
    after = sorted(p for p in SHOWCASE_DIR.rglob("*") if "__pycache__" not in p.parts)
    assert after == before
    assert out.exists() == existed


def test_resumed_steps_and_an_old_manifest_in_the_readme(tmp_path: Path) -> None:
    resumed = ["4: training continued from the checkpoint after epoch 7"]
    zip_path = build_zip(tmp_path / "a.zip", manifest_changes={"resumed_steps": resumed})
    run_showcase.run("norman", zip_path, tmp_path / "a", allow_smoke=False)
    readme = (tmp_path / "a" / "README.md").read_text(encoding="utf-8")
    assert "interrupted session: 4: training continued from the checkpoint after epoch 7" in readme
    # A zip of the notebook before these keys existed: read, and said to be not recorded.
    old = build_zip(tmp_path / "old.zip")
    with zipfile.ZipFile(old) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files["manifest.json"])
    for key in ("rehearsal", "memory", "resumed_steps"):
        del manifest[key]
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(old, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    run_showcase.run("norman", old, tmp_path / "old", allow_smoke=False)
    readme = (tmp_path / "old" / "README.md").read_text(encoding="utf-8")
    assert "- Not recorded (a zip from a notebook version before these settings)." in readme


def test_rehearsal_zip_refused_without_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", rehearsal=True)
    out = tmp_path / "report"
    assert run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out)]) == 2
    message = _error(capsys)
    assert "rehearsal run" in message
    assert "--allow-smoke" in message
    assert not out.exists()


def test_rehearsal_zip_allowed_with_flag_never_under_showcase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", rehearsal=True)
    out = tmp_path / "report"
    code = run_showcase.main(["norman", "--zip", str(zip_path), "--out", str(out), "--allow-smoke"])
    assert code == 0, _error(capsys)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "**Rehearsal:**" in readme
    assert "- Training batches per epoch: 20 (rehearsal only)" in readme
    before = sorted(p for p in SHOWCASE_DIR.rglob("*") if "__pycache__" not in p.parts)
    inside = SHOWCASE_DIR / "norman" / "rehearsal_report"
    args = ["norman", "--zip", str(zip_path), "--out", str(inside), "--allow-smoke"]
    assert run_showcase.main(args) == 2
    assert "must never be written into the repository's showcase folder" in _error(capsys)
    after = sorted(p for p in SHOWCASE_DIR.rglob("*") if "__pycache__" not in p.parts)
    assert after == before
