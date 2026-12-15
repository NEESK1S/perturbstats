"""Read a showcase score zip from Colab and run perturbstats on it (NORM-02/03, CYTO-01/02).

Usage::

    python showcase/run_showcase.py norman --zip showcase/norman/norman_scores.zip \\
        --out showcase/norman [--allow-smoke]
    python showcase/run_showcase.py cytokine --zip showcase/cytokine/parse_scores.zip \\
        --out showcase/cytokine [--allow-smoke]

The zips are written by ``notebooks/norman_gears.ipynb`` (GEARS on Norman 2019) and
``notebooks/parse_cpa.ipynb`` (CPA on the Parse cytokine atlas). They hold cell-eval score
tables only (no expression data), in the layout ``ZIP_FILES`` / ``CYTOKINE_ZIP_FILES`` below,
plus ``manifest.json`` with the SHA-256 of every CSV. This script:

1. checks the zip: exactly the files of its layout; the manifest's ``schema_version`` and
   ``dataset``; the SHA-256 of every CSV against the manifest; the same perturbations in the
   three models' ``results.csv`` and in the ceiling (for the cytokine zip also a ``donor``
   column that matches the ``<donor>:<cytokine>`` ids); it refuses a smoke-test or rehearsal
   zip (a developer's test run of the notebook) unless ``--allow-smoke`` is given, and never
   writes their output under the repository's ``showcase/`` folder;
2. runs ``perturbstats compare`` (the command line, so the files are exactly what it writes)
   for the model against each baseline (A = the model), with the ceiling, default settings and
   seed 0, and for the cytokine zip grouped resampling by donor (``--group-col donor``):
   ``<out>/<model>_vs_mean/`` and ``<out>/<model>_vs_linear/``, each with ``table.csv``,
   ``summary.md`` and ``forest.png``;
3. writes ``<out>/README.md``: what was compared, the facts from the manifest and both
   comparisons' verdict and noise count lines.

Exit codes: 0 on success, 2 when the zip is refused or a comparison fails (one ``error: ...``
line on stderr; nothing is written for a refused zip).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from perturbstats.cli import OUTPUT_FILES
from perturbstats.cli import main as perturbstats_main

__all__ = [
    "CYTOKINE_ZIP_FILES",
    "MODELS",
    "SCHEMA_VERSION",
    "ZIP_FILES",
    "ShowcaseError",
    "check_zip",
    "main",
    "run",
]

SCHEMA_VERSION: Final = 1
"""Version of the zip layout and manifest written by the notebooks."""

ZIP_FILES: Final[tuple[str, ...]] = (
    "manifest.json",
    "gears/results.csv",
    "gears/agg_results.csv",
    "mean/results.csv",
    "mean/agg_results.csv",
    "linear/results.csv",
    "linear/agg_results.csv",
    "real/ceiling_results.csv",
    "real/agg_ceiling_results.csv",
    "logs/gears_training.txt",
    "logs/cell_eval_gears.txt",
    "logs/cell_eval_mean.txt",
    "logs/cell_eval_linear.txt",
)
"""Every file of the zip, and nothing else. notebooks/norman_gears.ipynb writes the same list
(a test checks that the two agree)."""

CSV_FILES: Final[tuple[str, ...]] = tuple(name for name in ZIP_FILES if name.endswith(".csv"))
MODELS: Final[tuple[str, ...]] = ("gears", "mean", "linear")

CYTOKINE_ZIP_FILES: Final[tuple[str, ...]] = (
    "manifest.json",
    "cpa/results.csv",
    "cpa/agg_results.csv",
    "mean/results.csv",
    "mean/agg_results.csv",
    "linear/results.csv",
    "linear/agg_results.csv",
    "real/ceiling_results.csv",
    "real/agg_ceiling_results.csv",
    "logs/data_preparation.txt",
    "logs/cpa_training.txt",
    "logs/cell_eval_cpa.txt",
    "logs/cell_eval_mean.txt",
    "logs/cell_eval_linear.txt",
    "logs/memory_log.txt",
)
"""Every file of the cytokine zip, and nothing else (notebooks/parse_cpa.ipynb writes the same
list; a test checks that the two agree)."""

BASELINE_NAMES: Final[Mapping[str, str]] = {
    "mean": "mean-response baseline",
    "linear": "linear (additive) baseline",
}
DATASETS: Final[Mapping[str, Mapping[str, str]]] = {
    "norman": {"dataset": "norman2019", "title": "Norman et al. 2019 (K562, CRISPR activation)"},
    "cytokine": {
        "dataset": "parse_cytokines_10m",
        "title": "Parse Biosciences 10M PBMC cytokine atlas (12 donors, whole donors held out)",
    },
}


@dataclass(frozen=True)
class Showcase:
    """What differs between the showcase zips."""

    model: str  # folder of model A in the zip
    label: str  # its name in messages and titles
    notebook: str
    zip_files: tuple[str, ...]
    group_col: str | None = None

    @property
    def csv_files(self) -> tuple[str, ...]:
        return tuple(name for name in self.zip_files if name.endswith(".csv"))

    @property
    def models(self) -> tuple[str, ...]:
        return (self.model, *BASELINE_NAMES)


SHOWCASES: Final[Mapping[str, Showcase]] = {
    "norman2019": Showcase("gears", "GEARS", "notebooks/norman_gears.ipynb", ZIP_FILES),
    "parse_cytokines_10m": Showcase(
        "cpa", "CPA", "notebooks/parse_cpa.ipynb", CYTOKINE_ZIP_FILES, group_col="donor"
    ),
}
"""Manifest ``dataset`` -> its showcase."""
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SHOWCASE_DIR: Final = REPO_ROOT / "showcase"
_PERTURBATION_COLUMN: Final = "perturbation"


class ShowcaseError(Exception):
    """The zip was refused or a step failed; the message says why."""


@dataclass(frozen=True)
class CheckedZip:
    """A zip that passed ``check_zip``: its manifest and the bytes of its files."""

    manifest: dict[str, Any]
    files: dict[str, bytes]


# ---------------------------------------------------------------------------------------------
# Checking the zip


def _perturbations(name: str, data: bytes) -> list[str]:
    reader = csv.reader(io.StringIO(data.decode("utf-8")))
    header = next(reader, None)
    if not header or header[0] != _PERTURBATION_COLUMN:
        raise ShowcaseError(f"{name}: first column is not {_PERTURBATION_COLUMN!r}")
    labels = [row[0] for row in reader if row]
    if len(set(labels)) != len(labels):
        raise ShowcaseError(f"{name}: a perturbation appears more than once")
    if not labels:
        raise ShowcaseError(f"{name}: no perturbation rows")
    return labels


def _groups(name: str, data: bytes, group_col: str) -> None:
    """The cytokine tables: a ``group_col`` column whose value prefixes every id."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
    if reader.fieldnames is None or group_col not in reader.fieldnames:
        raise ShowcaseError(f"{name}: no {group_col!r} column")
    for row in reader:
        group = row[group_col]
        if not group or not row[_PERTURBATION_COLUMN].startswith(f"{group}:"):
            raise ShowcaseError(
                f"{name}: {_PERTURBATION_COLUMN} {row[_PERTURBATION_COLUMN]!r} does not start "
                f"with its {group_col} {group!r} and ':'"
            )


def check_zip(path: Path, *, dataset: str, allow_smoke: bool) -> CheckedZip:
    """Check a score zip and return its manifest and file contents.

    Raises
    ------
    ShowcaseError
        When anything is missing or inconsistent, or for a smoke-test zip without
        ``allow_smoke``.
    """
    if dataset not in SHOWCASES:
        raise ShowcaseError(f"unknown dataset {dataset!r}")
    spec = SHOWCASES[dataset]
    zip_files, csv_files = spec.zip_files, spec.csv_files
    if not path.is_file():
        raise ShowcaseError(f"{path}: no such file")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise ShowcaseError(f"{path}: not a zip file ({error})") from None
    with archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        missing = [name for name in zip_files if name not in names]
        extra = sorted(set(names) - set(zip_files))
        if missing or extra:
            raise ShowcaseError(
                f"{path}: unexpected layout: missing {missing or 'nothing'}, "
                f"unexpected {extra or 'nothing'}"
            )
        files = {name: archive.read(name) for name in zip_files}

    try:
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ShowcaseError(f"manifest.json: not valid JSON ({error})") from None
    if not isinstance(manifest, dict):
        raise ShowcaseError("manifest.json: not a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ShowcaseError(
            f"manifest.json: schema_version {manifest.get('schema_version')!r}, "
            f"expected {SCHEMA_VERSION}"
        )
    if manifest.get("dataset") != dataset:
        raise ShowcaseError(
            f"manifest.json: dataset {manifest.get('dataset')!r}, expected {dataset!r}"
        )
    smoke = manifest.get("smoke_test")
    if not isinstance(smoke, bool):
        raise ShowcaseError("manifest.json: smoke_test is missing or not true/false")
    if smoke and not allow_smoke:
        raise ShowcaseError(
            "this zip comes from a smoke-test run (tiny data, 1 epoch on CPU): its scores mean "
            "nothing. Run the notebook with SMOKE_TEST = False in Colab, or pass --allow-smoke "
            "to test this script with it (output outside showcase/ only)."
        )
    rehearsal = manifest.get("rehearsal", False)  # zips from before the key: not a rehearsal
    if not isinstance(rehearsal, bool):
        raise ShowcaseError("manifest.json: rehearsal is not true/false")
    if rehearsal and not allow_smoke:
        trained = "on a few batches only" if spec.model == "gears" else "for 1 epoch only"
        raise ShowcaseError(
            f"this zip comes from a rehearsal run (full data on CPU, {spec.label} trained "
            f"{trained}): its {spec.label} scores mean nothing. Run the notebook in Colab, or "
            "pass --allow-smoke to test this script with it (output outside showcase/ only)."
        )
    for key, kind in (("memory", dict), ("resumed_steps", list)):
        if key in manifest and not isinstance(manifest[key], kind):
            raise ShowcaseError(f"manifest.json: {key} is not a JSON {kind.__name__}")
    _check_resume_keys(manifest)

    checksums = manifest.get("sha256")
    if not isinstance(checksums, dict) or sorted(checksums) != sorted(csv_files):
        raise ShowcaseError(
            "manifest.json: 'sha256' must list exactly the CSV files of the zip: "
            + ", ".join(csv_files)
        )
    for name in csv_files:
        actual = hashlib.sha256(files[name]).hexdigest()
        if checksums[name] != actual:
            raise ShowcaseError(
                f"{name}: SHA-256 {actual} does not match the manifest ({checksums[name]}); "
                "the file was changed or damaged"
            )

    first = f"{spec.model}/results.csv"
    reference = sorted(_perturbations(first, files[first]))
    for name in ("mean/results.csv", "linear/results.csv", "real/ceiling_results.csv"):
        labels = sorted(_perturbations(name, files[name]))
        if labels != reference:
            only_here = sorted(set(labels) - set(reference))
            only_first = sorted(set(reference) - set(labels))
            raise ShowcaseError(
                f"{name} and {first} have different perturbations: "
                f"{len(only_here)} only in {name} (e.g. {only_here[:3]}), "
                f"{len(only_first)} only in {first} (e.g. {only_first[:3]})"
            )
    if spec.group_col is not None:
        for name in (first, "mean/results.csv", "linear/results.csv", "real/ceiling_results.csv"):
            _groups(name, files[name], spec.group_col)
    return CheckedZip(manifest=manifest, files=files)


def _is_text_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _check_resume_keys(manifest: Mapping[str, Any]) -> None:
    """Types of the keys about Google Drive and resumed CPA folds (zips from before: absent).

    ``drive``: ``used`` (true/false), ``restored`` and ``save_failures`` (lists of text);
    per fold in ``cpa.per_fold``: ``source`` (text), ``resumed_from_epochs`` (whole numbers) and,
    only when continuing from a checkpoint failed, ``resume_failures`` (list of text).
    """
    drive = manifest.get("drive")
    if drive is not None:
        if not isinstance(drive, dict):
            raise ShowcaseError("manifest.json: drive is not a JSON object")
        if "used" in drive and not isinstance(drive["used"], bool):
            raise ShowcaseError("manifest.json: drive.used is not true/false")
        for key in ("restored", "save_failures"):
            if key in drive and not _is_text_list(drive[key]):
                raise ShowcaseError(f"manifest.json: drive.{key} is not a list of text")
    cpa = manifest.get("cpa")
    per_fold = cpa.get("per_fold") if isinstance(cpa, dict) else None
    if not isinstance(per_fold, dict):
        return
    for fold, record in per_fold.items():
        if not isinstance(record, dict):
            continue
        if "source" in record and not isinstance(record["source"], str):
            raise ShowcaseError(f"manifest.json: cpa.per_fold.{fold}.source is not text")
        if "resume_failures" in record and not _is_text_list(record["resume_failures"]):
            raise ShowcaseError(
                f"manifest.json: cpa.per_fold.{fold}.resume_failures is not a list of text"
            )
        epochs = record.get("resumed_from_epochs", [])
        if not isinstance(epochs, list) or not all(
            isinstance(e, int) and not isinstance(e, bool) and e >= 0 for e in epochs
        ):
            raise ShowcaseError(
                f"manifest.json: cpa.per_fold.{fold}.resumed_from_epochs is not a list of "
                "whole numbers"
            )


def _is_within(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Running the comparisons


def _compare(
    scores: Path, baseline: str, out: Path, *, title: str, spec: Showcase | None = None
) -> tuple[list[str], list[str]]:
    """Run ``perturbstats compare`` for the model vs ``baseline``; return its count lines and
    warnings (file names in them relative to the zip, not to the temporary folder)."""
    spec = spec or SHOWCASES["norman2019"]
    argv = [
        "compare",
        str(scores / spec.model / "results.csv"),
        str(scores / baseline / "results.csv"),
        "--ceiling",
        str(scores / "real" / "ceiling_results.csv"),
        "--out",
        str(out),
        "--seed",
        "0",
        "--title",
        title,
    ]
    if spec.group_col is not None:
        argv += ["--group-col", spec.group_col]
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = perturbstats_main(argv)
    if code != 0:
        raise ShowcaseError(
            f"perturbstats compare ({spec.label} vs {baseline}) failed: {stderr.getvalue()}"
        )
    printed = stdout.getvalue().splitlines()
    counts = printed[: printed.index("Wrote:")] if "Wrote:" in printed else printed
    folder = str(scores)
    warnings = [
        line.replace(folder + "/", "").replace(folder, "zip")
        for line in stderr.getvalue().splitlines()
        if line.strip()
    ]
    return counts, warnings


def _fact(manifest: Mapping[str, Any], *keys: str) -> Any:
    value: Any = manifest
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return "not recorded"
        value = value[key]
    return value


def _memory_lines(manifest: Mapping[str, Any]) -> list[str]:
    """The memory-related settings and resumed steps, with the class of their effect on the
    results (notebooks/README.md: A none, B random streams only, C the training data)."""
    memory = manifest.get("memory")
    if not isinstance(memory, Mapping):
        return ["- Not recorded (a zip from a notebook version before these settings)."]
    lazy = memory.get("lazy_cell_graphs")
    batches = memory.get("max_train_batches_per_epoch", "not recorded")
    cap = memory.get("max_cells_per_condition", "not recorded")
    lines = [
        "- GEARS cell graphs: "
        + (
            "built when needed, each perturbed cell paired with a control cell drawn as GEARS "
            f"draws it, seed {_fact(memory, 'control_pairing_seed')} (class B: only the random "
            "draw differs from GEARS's own run)"
            if lazy is True
            else "GEARS's own (all built up front)"
            if lazy is False
            else "not recorded"
        ),
        f"- Training metrics per epoch computed on: {_fact(memory, 'train_evaluation_cells')} "
        "cells (a subsample would be class B)",
        f"- Cap on training cells per condition (class C): {'none' if cap is None else cap}",
        "- Training batches per epoch: "
        + ("all" if batches is None else f"{batches} (rehearsal only)"),
    ]
    resumed = manifest.get("resumed_steps")
    if isinstance(resumed, list):
        lines.append(
            "- Results reused from an earlier, interrupted session: "
            + ("; ".join(str(step) for step in resumed) if resumed else "none")
        )
    return lines


def _readme(
    name: str,
    manifest: Mapping[str, Any],
    results: Mapping[str, tuple[list[str], list[str]]],
    zip_path: Path,
) -> str:
    info = DATASETS[name]
    gears = _fact(manifest, "gears")
    versions = _fact(manifest, "versions")
    lines = [
        f"# Showcase: {info['title']}",
        "",
        f"Made by `python showcase/run_showcase.py {name}` from `{zip_path.name}` (cell-eval "
        "score tables written by `notebooks/norman_gears.ipynb`). Do not edit by hand.",
        "",
    ]
    if manifest.get("smoke_test"):
        lines += [
            "**Smoke test:** these scores come from a tiny subset of the data and one epoch on "
            "CPU. They only show that the pipeline runs; they say nothing about the models.",
            "",
        ]
    if manifest.get("rehearsal"):
        lines += [
            "**Rehearsal:** GEARS was trained on a few batches only (full data, on CPU), to test "
            "the notebook's memory use. These scores say nothing about GEARS.",
            "",
        ]
    lines += [
        "## What was compared",
        "",
        "Model A is GEARS; model B is each baseline in turn. All three models were scored by "
        "cell-eval against the same real cells of the same held-out perturbations; the noise "
        "reference is cell-eval's real-versus-real ceiling of those cells. Default "
        "perturbstats settings (10,000 bootstrap resamples, Benjamini-Hochberg, level 0.05), "
        "seed 0.",
        "",
    ]
    for baseline, (counts, warnings) in results.items():
        lines.append(f"### GEARS vs {BASELINE_NAMES[baseline]} (`gears_vs_{baseline}/`)")
        lines.append("")
        lines.extend(f"- {line}" for line in counts)
        lines.extend(f"- perturbstats {line}" for line in warnings)
        lines.append("")
    split = _fact(manifest, "split")
    lines += [
        "## Run facts (from manifest.json)",
        "",
        f"- Created: {_fact(manifest, 'created')}",
        f"- Dataset: {_fact(manifest, 'dataset')}; smoke test: {_fact(manifest, 'smoke_test')}",
        f"- Split: GEARS `{_fact(split, 'name')}` split, seed {_fact(split, 'seed')}",
        f"- Test perturbations: {len(_fact(manifest, 'test_perturbations'))}; cells: "
        f"{_fact(manifest, 'counts', 'cells')}; genes: {_fact(manifest, 'counts', 'genes')}",
        f"- GEARS: {_fact(gears, 'epochs')} epochs, hidden size {_fact(gears, 'hidden_size')}, "
        f"learning rate {_fact(gears, 'lr')}, batch size {_fact(gears, 'batch_size')}, "
        f"device {_fact(gears, 'device')}, GPU {_fact(manifest, 'gpu')}",
        "- Versions: "
        + (
            ", ".join(f"{key} {value}" for key, value in sorted(versions.items()))
            if isinstance(versions, Mapping)
            else "not recorded"
        ),
        "",
        "## How GEARS fitted into the free Colab memory (from manifest.json)",
        "",
        *_memory_lines(manifest),
        "",
    ]
    return "\n".join(lines)


def _parse_citation(manifest: Mapping[str, Any]) -> str:
    created = str(manifest.get("created", "not recorded"))[:10]
    data = manifest.get("data")
    page = data.get("page") if isinstance(data, Mapping) else None
    page = (
        page
        or "https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/"
    )
    return (
        f"10 Million Human PBMCs in a Single Experiment, {page}; Parse Biosciences; "
        f"Accessed {created}"
    )


def _readme_cytokine(
    name: str,
    manifest: Mapping[str, Any],
    results: Mapping[str, tuple[list[str], list[str]]],
    zip_path: Path,
) -> str:
    """README of the cytokine showcase (CPA vs both baselines, grouped by donor)."""
    info = DATASETS[name]
    cpa = _fact(manifest, "cpa")
    counts = _fact(manifest, "counts")
    versions = _fact(manifest, "versions")
    lines = [
        f"# Showcase: {info['title']}",
        "",
        f"Made by `python showcase/run_showcase.py {name}` from `{zip_path.name}` (cell-eval "
        "score tables written by `notebooks/parse_cpa.ipynb`). Do not edit by hand.",
        "",
    ]
    if manifest.get("smoke_test"):
        lines += [
            "**Smoke test:** these scores come from a tiny subset of the data (2 donors, 3 "
            "cytokines) and one epoch on CPU. They only show that the pipeline runs; they say "
            "nothing about the models.",
            "",
        ]
    if manifest.get("rehearsal"):
        lines += [
            "**Rehearsal:** CPA was trained for 1 epoch only (full data, on CPU), to test the "
            "notebook's time and memory use. These scores say nothing about CPA.",
            "",
        ]
    lines += [
        "## What was compared",
        "",
        "Model A is CPA; model B is each baseline in turn. Whole donors were held out: every "
        "donor was predicted once, by models fitted without any of its cytokine-treated "
        "samples. A row is one test donor and one cytokine (`perturbation` = "
        "`<donor>:<cytokine>`); cell-eval scored each donor's cytokine responses, the cells of "
        "a cytokine being that donor's cell types (notebooks/README.md explains the response "
        "form). The noise reference is cell-eval's real-versus-real ceiling of the same cells. "
        "Resampling is grouped by donor (`--group-col donor`): the 95% ranges and the tests "
        "draw and flip whole donors, because a donor's cytokines are not independent. Default "
        "perturbstats settings (10,000 bootstrap resamples, Benjamini-Hochberg, level 0.05), "
        "seed 0.",
        "",
    ]
    for baseline, (count_lines, warnings) in results.items():
        lines.append(f"### CPA vs {BASELINE_NAMES[baseline]} (`cpa_vs_{baseline}/`)")
        lines.append("")
        lines.extend(f"- {line}" for line in count_lines)
        lines.extend(f"- perturbstats {line}" for line in warnings)
        lines.append("")
    folds = manifest.get("folds")
    fold_lines = (
        [
            f"  - fold {_fact(f, 'index')}: test {', '.join(map(str, _fact(f, 'test')))}; "
            f"validation {', '.join(map(str, _fact(f, 'valid'))) or 'a share of the training rows'}"
            f"; {len(_fact(f, 'train'))} training donors; {_fact(f, 'n_genes')} genes"
            for f in folds
            if isinstance(f, Mapping)
        ]
        if isinstance(folds, list)
        else ["  - not recorded"]
    )
    per_fold = _fact(cpa, "per_fold")
    cpa_lines = (
        [
            f"  - fold {k}: {_fact(v, 'epochs_run')} epochs, kept {_fact(v, 'kept_model')}, "
            f"{float(_fact(v, 'training_seconds')) / 60:.1f} min on {_fact(v, 'device')}"
            + (f"; {v['source']}" if isinstance(v.get("source"), str) else "")
            + (
                "; continued after an interruption from epoch "
                + ", ".join(str(e) for e in v["resumed_from_epochs"])
                if v.get("resumed_from_epochs")
                else ""
            )
            + (
                "; continuing from a checkpoint failed ("
                + "; ".join(v["resume_failures"])
                + "), so it was trained again from epoch 0"
                if v.get("resume_failures")
                else ""
            )
            for k, v in per_fold.items()
            if isinstance(v, Mapping)
        ]
        if isinstance(per_fold, Mapping)
        else ["  - not recorded"]
    )
    kept_types = _fact(manifest, "filters", "cell_types_kept")
    lines += [
        "## Run facts (from manifest.json)",
        "",
        f"- Created: {_fact(manifest, 'created')}",
        f"- Dataset: {_fact(manifest, 'dataset')}; smoke test: {_fact(manifest, 'smoke_test')}; "
        f"rehearsal: {manifest.get('rehearsal', False)}",
        f"- Rows: {_fact(counts, 'rows')} ({_fact(counts, 'donors')} donors x up to "
        f"{_fact(counts, 'cytokines')} cytokines); cell types: {_fact(counts, 'cell_types')}"
        + (f" ({', '.join(map(str, kept_types))})" if isinstance(kept_types, list) else ""),
        "- Folds (whole donors held out):",
        *fold_lines,
        f"- CPA {_fact(cpa, 'version')}: {_fact(cpa, 'hyperparameters')}; GPU "
        f"{_fact(manifest, 'gpu')}",
        *cpa_lines,
        "- Versions: "
        + (
            ", ".join(f"{key} {value}" for key, value in sorted(versions.items()))
            if isinstance(versions, Mapping)
            else "not recorded"
        ),
    ]
    clipped = manifest.get("clipped_fraction")
    if isinstance(clipped, Mapping) and clipped:
        lines.append(
            "- Share of values clipped at 0 (largest over donors): "
            + ", ".join(
                f"{model} {max(float(v.get(model, 0.0)) for v in clipped.values()):.3f}"
                for model in ("real", "cpa", "mean", "linear")
                if all(isinstance(v, Mapping) for v in clipped.values())
            )
        )
    nans = manifest.get("nan_values_per_metric")
    if isinstance(nans, Mapping):
        lines.append(
            "- Missing (NaN) scores from cell-eval: "
            + "; ".join(
                f"{model}: "
                + (
                    ", ".join(f"{metric} {count}" for metric, count in sorted(found.items()))
                    if isinstance(found, Mapping) and found
                    else "none"
                )
                for model, found in sorted(nans.items())
            )
        )
    memory = manifest.get("memory")
    if isinstance(memory, Mapping):
        peaks = memory.get("peak_gib")
        if isinstance(peaks, Mapping) and peaks:
            lines.append(
                f"- Memory: largest peak {max(float(v) for v in peaks.values()):.2f} GiB of "
                f"{memory.get('runtime_gib', '?')} GiB"
            )
    resumed = manifest.get("resumed_steps")
    if isinstance(resumed, list):
        lines.append(
            "- Results reused from an earlier, interrupted session: "
            + ("; ".join(str(step) for step in resumed) if resumed else "none")
        )
    drive = manifest.get("drive")
    if isinstance(drive, Mapping):
        restored = drive.get("restored") or []
        failures = drive.get("save_failures") or []
        lines.append(
            "- Google Drive (finished work saved there so that a cut-off run can continue): "
            + ("used" if drive.get("used") else "not used")
            + (
                "; restored from it: " + ("; ".join(map(str, restored)) or "nothing")
                if drive.get("used")
                else ""
            )
            + (f"; saves that failed: {len(failures)}" if failures else "")
        )
    lines += [
        "",
        "## Data and licence",
        "",
        "Data: Parse Biosciences, CC BY-NC 4.0 (non-commercial). This folder holds only score "
        "tables derived from it, no expression data. Citation: " + _parse_citation(manifest) + ".",
        "",
    ]
    return "\n".join(lines)


def run(name: str, zip_path: Path, out: Path, *, allow_smoke: bool) -> list[Path]:
    """Check the zip and write the comparisons and README into ``out``; return the files."""
    if name not in DATASETS:
        raise ShowcaseError(f"unknown showcase {name!r}; known: {', '.join(DATASETS)}")
    spec = SHOWCASES[DATASETS[name]["dataset"]]
    checked = check_zip(zip_path, dataset=DATASETS[name]["dataset"], allow_smoke=allow_smoke)
    test_run = checked.manifest["smoke_test"] or checked.manifest.get("rehearsal", False)
    if test_run and _is_within(out, SHOWCASE_DIR):
        raise ShowcaseError(
            f"--out {out} is inside {SHOWCASE_DIR}: smoke-test and rehearsal results must never "
            "be written into the repository's showcase folder; choose a folder outside it"
        )
    if out.exists() and not out.is_dir():
        raise ShowcaseError(f"--out {out}: exists and is not a directory")

    written: list[Path] = []
    results: dict[str, tuple[list[str], list[str]]] = {}
    with tempfile.TemporaryDirectory(prefix="perturbstats_showcase_") as tmp:
        scores = Path(tmp)
        for file_name in spec.csv_files:
            target = scores / file_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(checked.files[file_name])
        for baseline in BASELINE_NAMES:
            folder = out / f"{spec.model}_vs_{baseline}"
            title = f"{spec.label} (A) vs {BASELINE_NAMES[baseline]} (B): gap per metric"
            results[baseline] = _compare(scores, baseline, folder, title=title, spec=spec)
            written.extend(folder / file_name for file_name in OUTPUT_FILES)
    readme = out / "README.md"
    make_readme = _readme_cytokine if spec.model == "cpa" else _readme
    readme.write_text(make_readme(name, checked.manifest, results, zip_path), encoding="utf-8")
    written.append(readme)
    return written


# ---------------------------------------------------------------------------------------------
# Command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_showcase.py",
        description="Check a showcase score zip from Colab and compare its model (GEARS or "
        "CPA) with both baselines.",
    )
    parser.add_argument(
        "name", choices=sorted(DATASETS), help="Which showcase (cytokine or norman)."
    )
    parser.add_argument("--zip", required=True, type=Path, help="The zip from the notebook.")
    parser.add_argument("--out", required=True, type=Path, help="Folder for the reports.")
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Accept a smoke-test zip (for testing this script; output outside showcase/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = run(args.name, args.zip, args.out, allow_smoke=args.allow_smoke)
    except ShowcaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
