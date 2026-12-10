"""Make the cell-eval fixture files under tests/fixtures/cell_eval/ (checklist item IO-01).

This script is NOT run in the perturbstats environment. It needs cell-eval 0.8.2 (and with it
anndata, polars, scanpy, pdex), which are deliberately not perturbstats dependencies. Run it with
the python of a throwaway environment that has cell-eval installed, for example:

    uv venv --python 3.12 /tmp/celleval/.venv
    uv pip install --python /tmp/celleval/.venv/bin/python cell-eval==0.8.2
    /tmp/celleval/.venv/bin/python scripts/make_cell_eval_fixtures.py \
        --workdir /tmp/celleval/work

What it does (everything is seeded, default seed 0):

1. Builds a synthetic "real" dataset: raw integer counts (negative binomial) for 24 CRISPR-style
   perturbations named after genes, plus a "non-targeting" control, 300 genes, one cell type.
   Each perturbation knocks down its own gene and shifts a random set of downstream genes, with
   an effect strength that varies by perturbation, so per-perturbation scores vary.
2. Builds two synthetic model predictions with the same cells per perturbation:
   model A uses the true log fold changes plus a little noise; model B uses shrunken true effects
   plus more noise, so it should score worse on most metrics.
3. Runs the cell-eval CLI (``cell-eval run --profile full --ceiling``) once for A and once for B,
   both against the same real data, into separate output folders under --workdir.
4. Copies the CSVs, unmodified (byte for byte), into tests/fixtures/cell_eval/:
   modelA/ and modelB/ get results.csv and agg_results.csv; real/ gets ceiling_results.csv and
   agg_ceiling_results.csv. It first checks that the ceiling files from the A run and the B run are
   byte-identical (they should depend only on the real data and the ceiling seed) and stops if not.
5. Reports any metric that cell-eval failed to compute (cell-eval logs such errors and drops the
   column instead of failing) by comparing the produced columns with the full-profile metric list
   from cell-eval's own registry, and by scanning the CLI log for "Error computing metric".
6. Optionally (on by default) runs a second, tiny evaluation with two cell types and
   ``--celltype-col`` to show which files and columns that mode writes. Nothing from that run is
   copied into the fixtures.

The .h5ad inputs and all other scratch output stay under --workdir, which must be outside this
repository. Data files are never written into the repo.
"""

from __future__ import annotations

import argparse
import filecmp
import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "cell_eval"

EXPECTED_CELL_EVAL_VERSION = "0.8.2"
PERT_COL = "target_gene"
CONTROL = "non-targeting"
N_GENES = 300
N_PERTS = 24
N_CONTROL_CELLS = 400
CELLS_PER_PERT_RANGE = (61, 100)  # inclusive low, exclusive high; odd counts occur on purpose
N_DOWNSTREAM = 25
NB_DISPERSION = 0.2  # variance = mu + DISPERSION * mu**2
CEILING_SEED = 0

# Model A: true effects plus a little noise. Model B: shrunken effects plus more noise.
MODEL_A = {"shrink": 1.0, "noise_sd": 0.15}
MODEL_B = {"shrink": 0.4, "noise_sd": 0.35}


def _nb_counts(rng: np.random.Generator, mean: np.ndarray) -> np.ndarray:
    """Negative binomial counts via a Gamma-Poisson mixture with fixed dispersion."""
    shape = 1.0 / NB_DISPERSION
    lam = rng.gamma(shape=shape, scale=mean / shape)
    return rng.poisson(lam).astype(np.float32)


def build_truth(rng: np.random.Generator) -> dict[str, Any]:
    """Gene names, baseline means, per-perturbation log fold changes and cell counts."""
    genes = np.array([f"G{i:04d}" for i in range(N_GENES)])
    base_mean = np.exp(rng.normal(loc=0.5, scale=1.0, size=N_GENES))
    perts = [str(g) for g in genes[:N_PERTS]]  # each perturbation targets one gene
    lfc = np.zeros((N_PERTS, N_GENES))
    for p in range(N_PERTS):
        strength = rng.uniform(0.3, 2.0)  # varies by perturbation on purpose
        lfc[p, p] = -2.0  # knockdown of the target gene
        others = np.setdiff1d(np.arange(N_GENES), [p])
        downstream = rng.choice(others, size=N_DOWNSTREAM, replace=False)
        lfc[p, downstream] = rng.normal(0.0, strength, size=N_DOWNSTREAM)
    n_cells = rng.integers(*CELLS_PER_PERT_RANGE, size=N_PERTS)
    return {
        "genes": genes,
        "base_mean": base_mean,
        "perts": perts,
        "lfc": lfc,
        "n_cells": n_cells,
    }


def simulate(rng: np.random.Generator, truth: dict[str, Any], lfc: np.ndarray) -> Any:
    """Simulate an AnnData of raw counts given per-perturbation log fold changes."""
    import anndata as ad
    import pandas as pd

    blocks: list[np.ndarray] = []
    labels: list[str] = []
    groups = [(CONTROL, np.zeros(N_GENES), N_CONTROL_CELLS)]
    groups += [
        (truth["perts"][p], lfc[p], int(truth["n_cells"][p])) for p in range(len(truth["perts"]))
    ]
    for name, effect, n in groups:
        size_factor = rng.lognormal(mean=0.0, sigma=0.3, size=(n, 1))
        mean = size_factor * truth["base_mean"][None, :] * np.exp(effect)[None, :]
        blocks.append(_nb_counts(rng, mean))
        labels.extend([name] * n)
    obs = pd.DataFrame(
        {PERT_COL: pd.Categorical(labels)},
        index=[f"cell{i:05d}" for i in range(len(labels))],
    )
    var = pd.DataFrame(index=truth["genes"])
    return ad.AnnData(X=np.vstack(blocks), obs=obs, var=var)


def model_lfc(rng: np.random.Generator, truth: dict[str, Any], spec: dict[str, float]) -> Any:
    lfc: np.ndarray = truth["lfc"]
    return spec["shrink"] * lfc + rng.normal(0.0, spec["noise_sd"], size=lfc.shape)


def cell_eval_bin() -> Path:
    exe = Path(sys.executable).with_name("cell-eval")
    if not exe.exists():
        raise SystemExit(f"cell-eval executable not found next to {sys.executable}")
    return exe


def run_cell_eval(real: Path, pred: Path, outdir: Path, extra: list[str]) -> str:
    """Run `cell-eval run` and return its combined log output."""
    cmd = [
        str(cell_eval_bin()),
        "run",
        "--adata-pred",
        str(pred),
        "--adata-real",
        str(real),
        "--pert-col",
        PERT_COL,
        "--control-pert",
        CONTROL,
        "--profile",
        "full",
        "--num-threads",
        "1",
        "--ceiling",
        "--ceiling-seed",
        str(CEILING_SEED),
        "--outdir",
        str(outdir),
        *extra,
    ]
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log = proc.stdout + proc.stderr
    (outdir.parent / f"{outdir.name}.log").write_text(log, encoding="utf-8")
    if proc.returncode != 0:
        print(log)
        raise SystemExit(f"cell-eval failed with exit code {proc.returncode}")
    return log


def expected_full_profile_columns() -> list[str]:
    """Metric columns the 'full' profile should produce, from cell-eval's own registry."""
    from cell_eval._types import MetricType
    from cell_eval.metrics import metrics_registry

    names = metrics_registry.list_metrics(MetricType.DE) + metrics_registry.list_metrics(
        MetricType.ANNDATA_PAIR
    )
    cols: list[str] = []
    for name in names:
        if name == "de_nsig_counts":  # returns {"real": n, "pred": n} per perturbation
            cols += ["de_nsig_counts_real", "de_nsig_counts_pred"]
        else:
            cols.append(name)
    return cols


def report_missing_metrics(results_csv: Path, log: str, label: str) -> list[str]:
    header = results_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    missing = [c for c in expected_full_profile_columns() if c not in header]
    errors = [line for line in log.splitlines() if "Error computing metric" in line]
    print(f"[{label}] {results_csv.name}: {len(header)} columns; missing metrics: {missing}")
    for line in errors:
        print(f"[{label}] cell-eval log: {line}")
    return missing


def celltype_check(rng: np.random.Generator, truth: dict[str, Any], workdir: Path) -> None:
    """Tiny two-cell-type run to see what --celltype-col writes (not copied to fixtures)."""
    import anndata as ad

    adatas_real, adatas_pred = [], []
    for ct in ("ctA", "ctB"):
        r = simulate(rng, truth, truth["lfc"])
        p = simulate(rng, truth, model_lfc(rng, truth, MODEL_A))
        for a in (r, p):
            a.obs["celltype"] = ct
            a.obs_names = [f"{ct}_{n}" for n in a.obs_names]
        adatas_real.append(r)
        adatas_pred.append(p)
    real = ad.concat(adatas_real)
    pred = ad.concat(adatas_pred)
    real_path = workdir / "ct_real.h5ad"
    pred_path = workdir / "ct_pred.h5ad"
    real.write_h5ad(real_path)
    pred.write_h5ad(pred_path)
    outdir = workdir / "out_celltype"
    run_cell_eval(real_path, pred_path, outdir, ["--celltype-col", "celltype"])
    print("[celltype] files written:")
    for f in sorted(outdir.iterdir()):
        first = f.read_text(encoding="utf-8").splitlines()[0] if f.suffix == ".csv" else ""
        print(f"  {f.name}: {first[:120]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Scratch folder for .h5ad inputs and raw cell-eval output (outside the repo). "
        "Default: a new temporary folder.",
    )
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-celltype-check", action="store_true")
    args = parser.parse_args()

    version = importlib.metadata.version("cell-eval")
    if version != EXPECTED_CELL_EVAL_VERSION:
        raise SystemExit(f"expected cell-eval {EXPECTED_CELL_EVAL_VERSION}, found {version}")

    workdir: Path = args.workdir or Path(tempfile.mkdtemp(prefix="cell_eval_fixtures_"))
    workdir = workdir.resolve()
    if workdir.is_relative_to(REPO_ROOT):
        raise SystemExit(f"--workdir must be outside the repository ({REPO_ROOT})")
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"cell-eval {version}, python {sys.version.split()[0]}, workdir {workdir}")

    rng = np.random.default_rng(args.seed)
    truth = build_truth(rng)
    real = simulate(rng, truth, truth["lfc"])
    paths = {"real": workdir / "real.h5ad"}
    real.write_h5ad(paths["real"])
    for label, spec in (("modelA", MODEL_A), ("modelB", MODEL_B)):
        pred = simulate(rng, truth, model_lfc(rng, truth, spec))
        paths[label] = workdir / f"{label}_pred.h5ad"
        pred.write_h5ad(paths[label])
    print(f"real data: {real.n_obs} cells x {real.n_vars} genes, {N_PERTS} perturbations + control")

    outdirs = {label: workdir / f"out_{label}" for label in ("modelA", "modelB")}
    for label, outdir in outdirs.items():
        if outdir.exists():
            shutil.rmtree(outdir)
        log = run_cell_eval(paths["real"], paths[label], outdir, [])
        report_missing_metrics(outdir / "results.csv", log, label)
        report_missing_metrics(outdir / "ceiling_results.csv", log, f"{label} ceiling")

    for name in ("ceiling_results.csv", "agg_ceiling_results.csv"):
        same = filecmp.cmp(outdirs["modelA"] / name, outdirs["modelB"] / name, shallow=False)
        print(f"{name}: byte-identical between the A run and the B run: {same}")
        if not same:
            raise SystemExit(f"{name} differs between runs; keep both copies and investigate")

    fixtures: Path = args.fixtures
    for label in ("modelA", "modelB"):
        (fixtures / label).mkdir(parents=True, exist_ok=True)
        for name in ("results.csv", "agg_results.csv"):
            shutil.copyfile(outdirs[label] / name, fixtures / label / name)
    (fixtures / "real").mkdir(parents=True, exist_ok=True)
    for name in ("ceiling_results.csv", "agg_ceiling_results.csv"):
        shutil.copyfile(outdirs["modelA"] / name, fixtures / "real" / name)
    print(f"copied fixtures to {fixtures}")
    print("all files cell-eval wrote (A run):", sorted(p.name for p in outdirs["modelA"].iterdir()))

    if not args.skip_celltype_check:
        celltype_check(rng, truth, workdir)


if __name__ == "__main__":
    main()
