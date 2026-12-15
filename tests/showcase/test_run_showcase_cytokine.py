"""Tests for the cytokine part of showcase/run_showcase.py (CYTO-02).

The zips are built here from ``perturbstats.simulate_scores`` tables turned into the layout
notebooks/parse_cpa.ipynb writes: one row per test donor and cytokine, ``perturbation`` =
``<donor>:<cytokine>`` and a ``donor`` column.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import run_showcase
from perturbstats import simulate_scores
from perturbstats.cli import OUTPUT_FILES
from run_showcase import CYTOKINE_ZIP_FILES, SCHEMA_VERSION, SHOWCASE_DIR, SHOWCASES

METRICS = ("pearson_delta", "mae", "overlap_at_N")
DONORS = tuple(f"Donor{i}" for i in range(1, 13))
CYTOKINES = ("IFN-beta", "IL-4", "IL-10", "TNF-alpha", "IL-2")
CSV_FILES = SHOWCASES["parse_cytokines_10m"].csv_files


def _donor_rows(table: pd.DataFrame) -> pd.DataFrame:
    ids = [f"{d}:{c}" for d in DONORS for c in CYTOKINES]
    out = table.copy()
    out["perturbation"] = ids[: len(out)]
    out["donor"] = [i.split(":")[0] for i in out["perturbation"]]
    return out


def _tables() -> dict[str, pd.DataFrame]:
    n = len(DONORS) * len(CYTOKINES)
    first = simulate_scores(n, METRICS, gap=0.05, seed=1)
    second = simulate_scores(n, METRICS, gap=-0.02, seed=2)
    return {
        "cpa/results.csv": _donor_rows(first.a),
        "mean/results.csv": _donor_rows(first.b),
        "linear/results.csv": _donor_rows(second.b),
        "real/ceiling_results.csv": _donor_rows(first.ceiling),
    }


def _csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8")


def _agg(table: pd.DataFrame) -> bytes:
    return _csv(table.drop(columns=["perturbation", "donor"]).describe().reset_index())


def build_zip(
    path: Path,
    *,
    smoke: bool = False,
    rehearsal: bool = False,
    tables: dict[str, pd.DataFrame] | None = None,
    manifest_changes: dict[str, Any] | None = None,
    corrupt: str | None = None,
    leave_out: str | None = None,
) -> Path:
    """Write a cytokine score zip like the notebook's; optionally damage it."""
    tables = tables or _tables()
    files: dict[str, bytes] = {name: _csv(table) for name, table in tables.items()}
    for model in ("cpa", "mean", "linear"):
        files[f"{model}/agg_results.csv"] = _agg(tables[f"{model}/results.csv"])
    files["real/agg_ceiling_results.csv"] = _agg(tables["real/ceiling_results.csv"])
    for name in CYTOKINE_ZIP_FILES:
        if name.startswith("logs/"):
            files[name] = b"log line\n"
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "parse_cytokines_10m",
        "smoke_test": smoke,
        "rehearsal": rehearsal,
        "created": "2026-12-13T00:00:00+00:00",
        "data": {"page": "https://example.org/parse"},
        "filters": {"cell_types_kept": ["CD14_Mono", "NK_CD56low"]},
        "folds": [
            {
                "index": k,
                "test": list(DONORS[3 * k : 3 * k + 3]),
                "valid": ["Donor12" if k < 3 else "Donor1"],
                "train": [f"x{i}" for i in range(8)],
                "n_genes": 2000,
            }
            for k in range(4)
        ],
        "cpa": {
            "version": "0.8.8",
            "hyperparameters": "package defaults",
            "per_fold": {
                str(k): {
                    "epochs_run": 120,
                    "kept_model": "epoch 110 (best cpa_metric)",
                    "training_seconds": 600.0,
                    "device": "cuda",
                }
                for k in range(4)
            },
        },
        "gpu": "Tesla T4",
        "counts": {"donors": 12, "cytokines": 5, "rows": 60, "cell_types": 2},
        "versions": {"cell-eval env cell-eval": "0.8.2", "cpa env cpa-tools": "0.8.8"},
        "clipped_fraction": {
            d: {"real": 0.01, "cpa": 0.02, "mean": 0.0, "linear": 0.0} for d in DONORS
        },
        "nan_values_per_metric": {"cpa": {}, "mean": {"mae": 2}, "linear": {}},
        "memory": {"runtime_gib": 12.7, "peak_gib": {"prepare": 3.5, "cpa": 2.0}},
        "resumed_steps": [],
        "sha256": {name: hashlib.sha256(files[name]).hexdigest() for name in CSV_FILES},
    }
    manifest.update(manifest_changes or {})
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    if corrupt is not None:
        files[corrupt] = files[corrupt].replace(b"0.", b"1.", 1)
    with zipfile.ZipFile(path, "w") as archive:
        for name in CYTOKINE_ZIP_FILES:
            if name != leave_out:
                archive.writestr(name, files[name])
    return path


def _error(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().err


def _main(zip_path: Path, out: Path, *extra: str) -> int:
    return run_showcase.main(["cytokine", "--zip", str(zip_path), "--out", str(out), *extra])


def test_layout_constants() -> None:
    assert CYTOKINE_ZIP_FILES[0] == "manifest.json"
    assert len(set(CYTOKINE_ZIP_FILES)) == len(CYTOKINE_ZIP_FILES)
    assert set(CSV_FILES) == {
        f"{m}/{f}" for m in ("cpa", "mean", "linear") for f in ("results.csv", "agg_results.csv")
    } | {"real/ceiling_results.csv", "real/agg_ceiling_results.csv"}
    assert run_showcase.DATASETS["cytokine"]["dataset"] == "parse_cytokines_10m"
    assert SHOWCASES["parse_cytokines_10m"].group_col == "donor"


def test_happy_path_groups_by_donor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "parse_scores.zip")
    out = tmp_path / "report"
    assert _main(zip_path, out) == 0, _error(capsys)
    for baseline in ("mean", "linear"):
        for name in OUTPUT_FILES:
            assert (out / f"cpa_vs_{baseline}" / name).stat().st_size > 0
        summary = (out / f"cpa_vs_{baseline}" / "summary.md").read_text(encoding="utf-8")
        assert "on 60 paired perturbations" in summary
        assert "resampling and flipping whole groups (12 groups)" in summary
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.count("A better on ") == 2
    assert "(`cpa_vs_mean/`)" in readme
    assert "--group-col donor" in readme
    assert "Rows: 60 (12 donors x up to 5 cytokines)" in readme
    assert "fold 0: test Donor1, Donor2, Donor3; validation Donor12; 8 training donors" in readme
    assert "kept epoch 110 (best cpa_metric), 10.0 min on cuda" in readme
    assert "mean: mae 2" in readme
    assert "CC BY-NC 4.0" in readme
    assert "10 Million Human PBMCs in a Single Experiment" in readme
    assert "Accessed 2026-12-13" in readme
    assert "Smoke test" not in readme
    assert "Rehearsal" not in readme
    assert not (out / "gears_vs_mean").exists()

    # Same bytes as the command line with --group-col donor.
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tmp_path / "unzipped")
    scores = tmp_path / "unzipped"
    from perturbstats.cli import main as cli_main

    cli_out = tmp_path / "cli"
    title = "CPA (A) vs mean-response baseline (B): gap per metric"
    args = [
        "compare",
        str(scores / "cpa/results.csv"),
        str(scores / "mean/results.csv"),
        "--ceiling",
        str(scores / "real/ceiling_results.csv"),
        "--out",
        str(cli_out),
        "--seed",
        "0",
        "--title",
        title,
        "--group-col",
        "donor",
    ]
    assert cli_main(args) == 0
    for name in ("table.csv", "summary.md"):
        assert (cli_out / name).read_bytes() == (out / "cpa_vs_mean" / name).read_bytes()


def test_grouped_ranges_differ_from_ungrouped(tmp_path: Path) -> None:
    """Grouping really reaches perturbstats: the table differs from an ungrouped run."""
    zip_path = build_zip(tmp_path / "parse_scores.zip")
    out = tmp_path / "report"
    run_showcase.run("cytokine", zip_path, out, allow_smoke=False)
    grouped = pd.read_csv(out / "cpa_vs_mean" / "table.csv")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tmp_path / "unzipped")
    from perturbstats.cli import main as cli_main

    scores = tmp_path / "unzipped"
    plain = tmp_path / "plain"
    a = pd.read_csv(scores / "cpa/results.csv").drop(columns="donor")
    b = pd.read_csv(scores / "mean/results.csv").drop(columns="donor")
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    assert (
        cli_main(
            [
                "compare",
                str(tmp_path / "a.csv"),
                str(tmp_path / "b.csv"),
                "--out",
                str(plain),
                "--seed",
                "0",
            ]
        )
        == 0
    )
    ungrouped = pd.read_csv(plain / "table.csv")
    assert (grouped["n_groups"] == 12).all()
    assert not np.allclose(grouped["gap_low"], ungrouped["gap_low"])


def test_warnings_name_files_relative_to_the_zip(tmp_path: Path) -> None:
    tables = _tables()
    ceiling = tables["real/ceiling_results.csv"].copy()
    ceiling.loc[:5, "mae"] = np.nan
    tables["real/ceiling_results.csv"] = ceiling
    zip_path = build_zip(tmp_path / "parse_scores.zip", tables=tables)
    out = tmp_path / "report"
    run_showcase.run("cytokine", zip_path, out, allow_smoke=False)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "perturbstats warning" in readme
    assert "(real/ceiling_results.csv)" in readme
    assert "/tmp" not in readme
    assert str(tmp_path) not in readme


def test_corrupted_checksum(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", corrupt="cpa/results.csv")
    out = tmp_path / "report"
    assert _main(zip_path, out) == 2
    message = _error(capsys)
    assert "cpa/results.csv: SHA-256" in message
    assert "does not match the manifest" in message
    assert not out.exists()


@pytest.mark.parametrize("left_out", ["linear/results.csv", "logs/memory_log.txt"])
def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str], left_out: str) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", leave_out=left_out)
    out = tmp_path / "report"
    assert _main(zip_path, out) == 2
    assert "unexpected layout" in _error(capsys)
    assert not out.exists()


def test_norman_zip_refused_as_cytokine(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", manifest_changes={"dataset": "norman2019"})
    assert _main(zip_path, tmp_path / "report") == 2
    assert "norman2019" in _error(capsys)


def test_donor_column_must_match_the_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tables = _tables()
    for name, table in tables.items():
        moved = table.copy()
        moved.loc[0, "donor"] = "Donor7"
        tables[name] = moved
    zip_path = build_zip(tmp_path / "scores.zip", tables=tables)
    assert _main(zip_path, tmp_path / "report") == 2
    assert "does not start with its donor 'Donor7'" in _error(capsys)


def test_missing_donor_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tables = {name: table.drop(columns="donor") for name, table in _tables().items()}
    files_ok = {name: table.assign(donor="x") for name, table in tables.items()}
    zip_path = build_zip(tmp_path / "scores.zip", tables=files_ok)
    # Rebuild with the column dropped from the CPA table only (agg made from the full one).
    with zipfile.ZipFile(zip_path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    files["cpa/results.csv"] = _csv(tables["cpa/results.csv"])
    manifest = json.loads(files["manifest.json"])
    manifest["sha256"]["cpa/results.csv"] = hashlib.sha256(files["cpa/results.csv"]).hexdigest()
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name in CYTOKINE_ZIP_FILES:
            archive.writestr(name, files[name])
    assert _main(zip_path, tmp_path / "report") == 2
    assert "no 'donor' column" in _error(capsys)


def test_smoke_zip_refused_without_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=True)
    out = tmp_path / "report"
    assert _main(zip_path, out) == 2
    message = _error(capsys)
    assert "smoke-test run" in message
    assert "--allow-smoke" in message
    assert not out.exists()


def test_smoke_zip_allowed_with_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=True)
    out = tmp_path / "report"
    assert _main(zip_path, out, "--allow-smoke") == 0, _error(capsys)
    assert "Smoke test" in (out / "README.md").read_text(encoding="utf-8")


def test_rehearsal_zip_refused_without_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", rehearsal=True)
    out = tmp_path / "report"
    assert _main(zip_path, out) == 2
    message = _error(capsys)
    assert "rehearsal run" in message
    assert "CPA" in message
    assert not out.exists()
    assert _main(zip_path, out, "--allow-smoke") == 0, _error(capsys)
    assert "Rehearsal" in (out / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("smoke", [True, False])
@pytest.mark.parametrize("relative", ["cytokine", "cytokine/smoke_report", "."])
def test_test_runs_never_written_under_showcase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], relative: str, smoke: bool
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", smoke=smoke, rehearsal=not smoke)
    out = SHOWCASE_DIR / relative
    existed = out.exists()
    assert _main(zip_path, out, "--allow-smoke") == 2
    assert "must never be written into the repository's showcase folder" in _error(capsys)
    assert out.exists() == existed


# Keys about Google Drive and resumed folds (Drive rework of CYTO-01) ------------------------


def _resume_keys() -> dict[str, Any]:
    per_fold = {
        str(k): {
            "epochs_run": 120,
            "kept_model": "epoch 110 (best cpa_metric)",
            "training_seconds": 600.0,
            "device": "cuda",
            "source": "trained in this session",
            "resumed_from_epochs": [],
        }
        for k in range(4)
    }
    per_fold["1"]["source"] = (
        "restored from files saved by hand (checked: genes, row counts, settings, versions)"
    )
    per_fold["3"]["resumed_from_epochs"] = [150]
    return {
        "cpa": {"version": "0.8.8", "hyperparameters": "package defaults", "per_fold": per_fold},
        "drive": {
            "used": True,
            "restored": ["prepared data (0.57 GB in 40 s)", "fold 0"],
            "save_failures": [],
        },
    }


def test_drive_and_resume_keys_are_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", manifest_changes=_resume_keys())
    out = tmp_path / "report"
    assert _main(zip_path, out) == 0, _error(capsys)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "fold 0: 120 epochs, kept epoch 110 (best cpa_metric), 10.0 min on cuda; trained in " \
        "this session" in readme  # fmt: skip
    assert "fold 1: 120 epochs" in readme and "restored from files saved by hand" in readme
    assert "fold 3: 120 epochs" in readme
    assert "continued after an interruption from epoch 150" in readme
    assert (
        "- Google Drive (finished work saved there so that a cut-off run can continue): used; "
        "restored from it: prepared data (0.57 GB in 40 s); fold 0" in readme
    )


def test_old_zips_without_the_drive_keys_still_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip")  # the manifest of commit f6040fd's notebook
    out = tmp_path / "report"
    assert _main(zip_path, out) == 0, _error(capsys)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "Google Drive" not in readme
    assert "continued after an interruption" not in readme
    assert "continuing from a checkpoint failed" not in readme


def test_failed_resume_is_listed_only_when_there_was_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    changes = _resume_keys()
    changes["cpa"]["per_fold"]["2"]["resume_failures"] = ["RuntimeError: CUDA error"]
    zip_path = build_zip(tmp_path / "scores.zip", manifest_changes=changes)
    out = tmp_path / "report"
    assert _main(zip_path, out) == 0, _error(capsys)
    readme = (out / "README.md").read_text(encoding="utf-8")
    line = next(row for row in readme.splitlines() if "fold 2: 120 epochs" in row)
    assert line.endswith(
        "; continuing from a checkpoint failed (RuntimeError: CUDA error), so it was trained "
        "again from epoch 0"
    )
    assert readme.count("continuing from a checkpoint failed") == 1
    changes["cpa"]["per_fold"]["2"]["resume_failures"] = []  # an empty list says nothing
    zip_path = build_zip(tmp_path / "b.zip", manifest_changes=changes)
    assert _main(zip_path, tmp_path / "b") == 0, _error(capsys)
    readme = (tmp_path / "b" / "README.md").read_text(encoding="utf-8")
    assert "continuing from a checkpoint failed" not in readme


def test_drive_not_used_and_failed_saves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    changes = _resume_keys()
    changes["drive"] = {"used": False, "restored": [], "save_failures": []}
    zip_path = build_zip(tmp_path / "a.zip", manifest_changes=changes)
    assert _main(zip_path, tmp_path / "a") == 0, _error(capsys)
    assert "can continue): not used" in (tmp_path / "a" / "README.md").read_text(encoding="utf-8")
    changes["drive"] = {"used": True, "restored": [], "save_failures": ["warning: x", "y"]}
    zip_path = build_zip(tmp_path / "b.zip", manifest_changes=changes)
    assert _main(zip_path, tmp_path / "b") == 0, _error(capsys)
    readme = (tmp_path / "b" / "README.md").read_text(encoding="utf-8")
    assert "used; restored from it: nothing; saves that failed: 2" in readme


def _per_fold_change(key: str, value: Any) -> dict[str, Any]:
    changes = _resume_keys()
    changes["cpa"]["per_fold"]["2"][key] = value
    return changes


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"drive": "yes"}, "drive is not a JSON object"),
        ({"drive": {"used": "yes"}}, "drive.used is not true/false"),
        ({"drive": {"used": True, "restored": "fold 0"}}, "drive.restored is not a list of text"),
        ({"drive": {"used": True, "save_failures": [1]}}, "drive.save_failures is not a list"),
        (_per_fold_change("source", 3), "cpa.per_fold.2.source is not text"),
        (_per_fold_change("resumed_from_epochs", 150), "resumed_from_epochs is not a list"),
        (_per_fold_change("resumed_from_epochs", ["150"]), "resumed_from_epochs is not a list"),
        (_per_fold_change("resumed_from_epochs", [True]), "resumed_from_epochs is not a list"),
        (_per_fold_change("resumed_from_epochs", [-1]), "resumed_from_epochs is not a list"),
        (_per_fold_change("resume_failures", "RuntimeError: x"), "resume_failures is not a list"),
        (_per_fold_change("resume_failures", [1]), "resume_failures is not a list of text"),
    ],
)
def test_bad_drive_and_resume_keys_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], message: str
) -> None:
    zip_path = build_zip(tmp_path / "scores.zip", manifest_changes=changes)
    out = tmp_path / "report"
    assert _main(zip_path, out) == 2
    assert message in _error(capsys)
    assert not out.exists()
