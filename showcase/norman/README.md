# Showcase: Norman et al. 2019 (K562, CRISPR activation)

Made by `python showcase/run_showcase.py norman` from `norman_scores.zip` (cell-eval score tables written by `notebooks/norman_gears.ipynb`). Do not edit by hand.

## What was compared

Model A is GEARS; model B is each baseline in turn. All three models were scored by cell-eval against the same real cells of the same held-out perturbations; the noise reference is cell-eval's real-versus-real ceiling of those cells. Default perturbstats settings (10,000 bootstrap resamples, Benjamini-Hochberg, level 0.05), seed 0.

### GEARS vs mean-response baseline (`gears_vs_mean/`)

- A better on 9 of 23 metrics, B better on 6, no clear difference on 8.
- Noise comparison: 3 beyond data noise, 20 within data noise, 0 not available. 3 wins hold up (a win that is also beyond data noise).

### GEARS vs linear (additive) baseline (`gears_vs_linear/`)

- A better on 4 of 23 metrics, B better on 11, no clear difference on 8.
- Noise comparison: 3 beyond data noise, 20 within data noise, 0 not available. 2 wins hold up (a win that is also beyond data noise).

## Run facts (from manifest.json)

- Created: 2026-12-11T03:00:26+00:00
- Dataset: norman2019; smoke test: False
- Split: GEARS `simulation` split, seed 1
- Test perturbations: 97; cells: 89357; genes: 5045
- GEARS: 20 epochs, hidden size 64, learning rate 0.001, batch size 32, device cuda, GPU Tesla T4
- Versions: anndata 0.13.5, cell-eval 0.8.2, cell-eval env anndata 0.13.5, cell-eval env scanpy 1.12.6, cell-gears 0.1.2, numpy 2.2.6, pandas 2.3.3, pdex 0.3.0, python 3.13.18, scanpy 1.12.6, scipy 1.14.1, torch 2.14.1+cu130, torch_geometric 2.8.1

## How GEARS fitted into the free Colab memory (from manifest.json)

- GEARS cell graphs: built when needed, each perturbed cell paired with a control cell drawn as GEARS draws it, seed 0 (class B: only the random draw differs from GEARS's own run)
- Training metrics per epoch computed on: all cells (a subsample would be class B)
- Cap on training cells per condition (class C): none
- Training batches per epoch: all
- Results reused from an earlier, interrupted session: none
