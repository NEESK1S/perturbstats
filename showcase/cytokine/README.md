# Showcase: Parse Biosciences 10M PBMC cytokine atlas (12 donors, whole donors held out)

Made by `python showcase/run_showcase.py cytokine` from `parse_scores.zip` (cell-eval score tables written by `notebooks/parse_cpa.ipynb`). Do not edit by hand.

## What was compared

Model A is CPA; model B is each baseline in turn. Whole donors were held out: every donor was predicted once, by models fitted without any of its cytokine-treated samples. A row is one test donor and one cytokine (`perturbation` = `<donor>:<cytokine>`); cell-eval scored each donor's cytokine responses, the cells of a cytokine being that donor's cell types (notebooks/README.md explains the response form). The noise reference is cell-eval's real-versus-real ceiling of the same cells. Resampling is grouped by donor (`--group-col donor`): the 95% ranges and the tests draw and flip whole donors, because a donor's cytokines are not independent. Default perturbstats settings (10,000 bootstrap resamples, Benjamini-Hochberg, level 0.05), seed 0.

### CPA vs mean-response baseline (`cpa_vs_mean/`)

- A better on 5 of 23 metrics, B better on 11, no clear difference on 7.
- Noise comparison: 4 beyond data noise, 19 within data noise, 0 not available. 4 wins hold up (a win that is also beyond data noise).
- perturbstats warning: ceiling (real/ceiling_results.csv): 5 metrics have a ceiling for only some perturbations. The noise comparison is unavailable for metrics without a ceiling.

### CPA vs linear (additive) baseline (`cpa_vs_linear/`)

- A better on 0 of 23 metrics, B better on 23, no clear difference on 0.
- Noise comparison: 9 beyond data noise, 14 within data noise, 0 not available. 9 wins hold up (a win that is also beyond data noise).
- perturbstats warning: ceiling (real/ceiling_results.csv): 5 metrics have a ceiling for only some perturbations. The noise comparison is unavailable for metrics without a ceiling.

## Run facts (from manifest.json)

- Created: 2026-12-18T06:37:32+00:00
- Dataset: parse_cytokines_10m; smoke test: False; rehearsal: False
- Rows: 1044 (12 donors x up to 87 cytokines); cell types: 11 (CD14_Mono, CD4_Memory_T_cell, CD4_Naive_T_cell, CD8_Memory_T_cell, CD8_Naive_T_cell, Intermediate_B_cell, MAIT, NK_CD56hi, NK_CD56low, Naive_B_cell, Treg)
- Folds (whole donors held out):
  - fold 0: test Donor3, Donor8, Donor10; validation Donor2; 8 training donors; 2000 genes
  - fold 1: test Donor5, Donor6, Donor12; validation Donor2; 8 training donors; 2000 genes
  - fold 2: test Donor1, Donor4, Donor7; validation Donor2; 8 training donors; 2000 genes
  - fold 3: test Donor2, Donor9, Donor11; validation Donor7; 8 training donors; 2000 genes
- CPA 0.8.8: package defaults (cpa-tools 0.8.8 ships no tutorial), except fixed_settings and train_arguments; GPU Tesla T4
  - fold 0: 120 epochs, kept epoch 19 (best cpa_metric), 37.7 min on cuda; restored from Drive (fingerprint matched)
  - fold 1: 120 epochs, kept epoch 19 (best cpa_metric), 38.0 min on cuda; restored from Drive (fingerprint matched); continued after an interruption from epoch 100
  - fold 2: 140 epochs, kept epoch 39 (best cpa_metric), 42.9 min on cuda; restored from Drive (fingerprint matched)
  - fold 3: 250 epochs, kept epoch 149 (best cpa_metric), 75.2 min on cuda; trained in this session; continued after an interruption from epoch 170
- Versions: cell-eval env anndata 0.13.5, cell-eval env cell-eval 0.8.2, cell-eval env h5py 3.16.0, cell-eval env numpy 2.5.5, cell-eval env pandas 3.1.2, cell-eval env pdex 0.3.0, cell-eval env polars 2.2.0, cell-eval env scipy 1.18.1, cpa env anndata 0.9.2, cpa env cpa-tools 0.8.8, cpa env numpy 1.23.5, cpa env python 3.10.22, cpa env scvi-tools 0.20.3, cpa env torch 2.0.0, notebook python 3.13.18
- Share of values clipped at 0 (largest over donors): real 0.003, cpa 0.005, mean 0.000, linear 0.002
- Missing (NaN) scores from cell-eval: cpa: none; linear: none; mean: de_spearman_sig 957, pearson_edistance 957
- Memory: largest peak 3.09 GiB of 12.7 GiB
- Results reused from an earlier, interrupted session: 3-4: the prepared data were restored from Google Drive; 5: CPA results restored from Google Drive for fold 0, fold 1, fold 2
- Google Drive (finished work saved there so that a cut-off run can continue): used; restored from it: prepared data (0.57 GB in 18 s); fold 0; fold 1; fold 2

## Data and licence

Data: Parse Biosciences, CC BY-NC 4.0 (non-commercial). This folder holds only score tables derived from it, no expression data. Citation: 10 Million Human PBMCs in a Single Experiment, https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/; Parse Biosciences; Accessed 2026-12-18.
