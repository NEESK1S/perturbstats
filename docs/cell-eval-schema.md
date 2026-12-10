# cell-eval output schema (as actually produced)

Checklist item IO-01. Written from files cell-eval really produced (now in
`tests/fixtures/cell_eval/`) and from reading the cell-eval 0.8.2 source
(`cell_eval/_evaluator.py`, `_cli/_run.py`, `_pipeline/_runner.py`, `metrics/_impl.py`,
`metrics/_registry.py`, `metrics/_de.py`, `metrics/_anndata.py`, `_types/`, `_score.py`).
Where this page says "source", it means that code; where it says "observed", it means the fixture run.

## 1. Versions, data and commands

- Date: 2026-12-10.
- cell-eval **0.8.2** (`cell-eval run --version` prints `cell-eval run 0.8.2`).
- Python 3.12.13, in a throwaway virtualenv outside the repo. Key dependencies there:
  pdex 0.3.0, polars 2.2.0, anndata 0.13.5, scanpy 1.12.6, numpy 2.5.5, pandas 3.1.2,
  scikit-learn 1.10.0, igraph 1.0.0.
- Data (synthetic, seed 0, built by `scripts/make_cell_eval_fixtures.py`): raw integer counts
  (negative binomial), 300 genes `G0000`..`G0299`, 24 perturbations named after the gene they knock
  down (`G0000`..`G0023`) plus the control `non-targeting`; 400 control cells, 61-99 cells per
  perturbation, 2340 cells in total; one cell type. cell-eval detected integer data and applied its
  own `normalize_total` + `log1p` to real and pred. Model A = true log fold changes + N(0, 0.15)
  noise; model B = 0.4 x true log fold changes + N(0, 0.35) noise. Predictions have the same number
  of cells per perturbation as the real data, control included.
- Script command (`$ENV` = the throwaway virtualenv with cell-eval, not the project env;
  `$W` = a scratch folder outside the repo):

    ```bash
    $ENV/bin/python \
        scripts/make_cell_eval_fixtures.py \
        --workdir $W
    ```

- The script ran these two cell-eval commands (paths shortened to `$W` = the workdir):

    ```bash
    cell-eval run --adata-pred $W/modelA_pred.h5ad --adata-real $W/real.h5ad \
        --pert-col target_gene --control-pert non-targeting --profile full \
        --num-threads 1 --ceiling --ceiling-seed 0 --outdir $W/out_modelA
    cell-eval run --adata-pred $W/modelB_pred.h5ad --adata-real $W/real.h5ad \
        --pert-col target_gene --control-pert non-targeting --profile full \
        --num-threads 1 --ceiling --ceiling-seed 0 --outdir $W/out_modelB
    ```

    plus a third, throwaway run with two cell types and `--celltype-col celltype` (section 8).

- All 28 metric columns of the `full` profile were produced in both runs and in the ceiling; the
  cell-eval logs contained no "Error computing metric" line and no warnings. **No metric was
  dropped.** Note that cell-eval does not fail when a metric errors: `MetricPipeline._compute_metric`
  logs the error and the column is simply absent (unless `break_on_error=True`, which the CLI does
  not expose). A reader must therefore not assume every metric is present.

## 2. Files cell-eval writes

One `cell-eval run --ceiling` (no `--celltype-col`) writes into `--outdir`:

| File | Level | What it is |
|---|---|---|
| `results.csv` | per perturbation | One row per non-control perturbation, one column per metric (model pred vs real). |
| `agg_results.csv` | aggregate | polars `describe()` of `results.csv` over perturbations: 9 rows (`count`, `null_count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`). |
| `ceiling_results.csv` | per perturbation | Same layout as `results.csv`, but the scores are real half A ("real") vs real half B ("pred"), raw, at half depth, **no** Spearman-Brown correction. Only with `--ceiling`. |
| `agg_ceiling_results.csv` | aggregate | One row, no label column: the per-metric mean over perturbations of `ceiling_results.csv`, Spearman-Brown corrected for the metrics in `SB_METRICS`, `NaN` for all others. Only with `--ceiling`. |
| `real_de.csv` | per (perturbation, gene) | pdex DE of real perturbation vs control. Columns: `target,feature,target_mean,ref_mean,target_membership,ref_membership,log2_fold_change,percent_change,p_value,statistic,fdr`. Not written if `--de-real` is given or with profile `pds`. |
| `pred_de.csv` | per (perturbation, gene) | Same, for the prediction. |

Not copied to the fixtures: the two DE files (7,201 lines each here; 24 perturbations x 300 genes,
no control rows). The self-split DE used for the ceiling is computed in memory and never written.

Naming rules (source, `MetricsEvaluator._write_results`): the aggregate file is always
`agg_` + the per-perturbation file name. With a prefix (only set by `--celltype-col`) both become
`{prefix}_{basename}` and `{prefix}_agg_{basename}`, with `/` in the prefix replaced by `-`.
Ceiling-only mode (`--ceiling` without `--adata-pred`) writes only the two ceiling files.

## 3. results.csv

**Layout: wide.** One row per non-control perturbation, one column per metric. First column is the
perturbation id. Produced by `MetricPipeline.get_results()`: a long table
(`perturbation, metric, value`) pivoted with `index="perturbation", on="metric"`.

- The perturbation column is **always called `perturbation`**, whatever `--pert-col` is (here
  `--pert-col target_gene`; the header still says `perturbation`). It is hard-coded in
  `MetricResult.to_dict()`.
- **No control row.** Observed: 24 data rows, no `non-targeting`.
- **Row order:** observed sorted alphabetically (`G0000`..`G0023`) in every file. Source: pivot keeps
  first-appearance order, and the first metric computed (`overlap_at_N`, profile `full`) iterates
  perturbations in sorted order. With other profiles the order comes from other code paths;
  **readers should join on `perturbation`, never on row position.**
- **dtypes:** `perturbation` is a string; every metric column is float64 in the CSV, including the
  integer counts `de_nsig_counts_real` / `de_nsig_counts_pred` (written as `46.0`), because the
  pivoted `value` column is a single float column.
- 29 columns, in this order (example = modelA row `G0000`):

| # | Column | dtype | Meaning | Example (modelA, `G0000`) |
|---|---|---|---|---|
| 1 | `perturbation` | str | Perturbation id (values of `--pert-col`); control excluded | G0000 |
| 2 | `overlap_at_N` | float | Fraction of the real top-k significant DE genes (FDR < 0.05, ranked by abs log2FC) also in the predicted top-k; k = number of real significant genes | 0.4782608695652174 |
| 3 | `overlap_at_50` | float | Same with k = min(50, n real significant) | 0.4782608695652174 |
| 4 | `overlap_at_100` | float | Same with k = min(100, ...) | 0.4782608695652174 |
| 5 | `overlap_at_200` | float | Same with k = min(200, ...) | 0.4782608695652174 |
| 6 | `overlap_at_500` | float | Same with k = min(500, ...) | 0.4782608695652174 |
| 7 | `precision_at_N` | float | Overlap of top-k lists with k = number of *predicted* significant genes (precision-like) | 0.38961038961038963 |
| 8 | `precision_at_50` | float | Same with k = min(50, n predicted significant) | 0.46 |
| 9 | `precision_at_100` | float | Same with k = min(100, ...) | 0.38961038961038963 |
| 10 | `precision_at_200` | float | Same with k = min(200, ...) | 0.38961038961038963 |
| 11 | `precision_at_500` | float | Same with k = min(500, ...) | 0.38961038961038963 |
| 12 | `de_spearman_sig` | float | Spearman correlation, across perturbations, of the number of significant DE genes real vs pred. **One scalar per run, repeated on every row.** | 0.8817647508429995 |
| 13 | `de_direction_match` | float | Among real significant genes, fraction whose predicted log2FC has the same sign | 0.9130434782608695 |
| 14 | `de_spearman_lfc_sig` | float | Spearman correlation of real vs predicted log2FC over the real significant genes (missing pred LFC filled with 0) | 0.7930311440024669 |
| 15 | `de_sig_genes_recall` | float | Fraction of real significant genes that are also significant in the prediction | 0.6521739130434783 |
| 16 | `de_nsig_counts_real` | float (integer-valued) | Number of significant DE genes in the real data for this perturbation (sub-metric `real` of `de_nsig_counts`) | 46.0 |
| 17 | `de_nsig_counts_pred` | float (integer-valued) | Number of significant DE genes in the prediction (sub-metric `pred`) | 77.0 |
| 18 | `pr_auc` | float | Average precision for recovering real significant genes (label FDR < 0.05) using predicted -log10 FDR as score | 0.6318811965540991 |
| 19 | `roc_auc` | float | ROC AUC of the same task | 0.8094830537487161 |
| 20 | `pearson_delta` | float | Pearson r between predicted and real pseudobulk deltas (perturbation mean minus control mean, over genes) | 0.8722168207168579 |
| 21 | `mse` | float | MSE between predicted and real pseudobulk perturbation means (not deltas; the registry text "from control" is misleading, the code uses `pert_pred` vs `pert_real`) | 0.016402417793869972 |
| 22 | `mae` | float | MAE, same inputs as `mse` | 0.09943404048681259 |
| 23 | `mse_delta` | float | MSE between predicted and real deltas | 0.017395559698343277 |
| 24 | `mae_delta` | float | MAE between predicted and real deltas (the registry description says "Mean squared error", a cell-eval typo) | 0.10203327983617783 |
| 25 | `discrimination_score_l1` | float | 1 - (rank of the true perturbation's real delta among all real deltas, by L1 distance to this predicted delta) / n_perturbations; target gene excluded | 1.0 |
| 26 | `discrimination_score_l2` | float | Same with L2 distance | 1.0 |
| 27 | `discrimination_score_cosine` | float | Same with cosine distance | 1.0 |
| 28 | `pearson_edistance` | float | Pearson r, across perturbations, between real and predicted energy distances to control. **One scalar per run, repeated on every row.** | 0.9799258226148643 |
| 29 | `clustering_agreement` | float | Best adjusted mutual information between Leiden clusters of real and predicted perturbation centroids over several resolutions. **One scalar per run, repeated on every row.** | 0.3256938886056781 |

**Scalar metrics broadcast to every row.** `de_spearman_sig`, `pearson_edistance` and
`clustering_agreement` return one number for the whole run; `MetricPipeline._compute_metric` writes
that same number on every perturbation's row (observed: constant columns in all three files). They
are not per-perturbation scores: resampling perturbations does not change them, and a paired
per-perturbation test on them is meaningless. perturbstats must detect and handle these separately.
(Observed also: in model A and the ceiling the three `discrimination_score_*` columns are constant
1.0; that is saturation on easy synthetic data, not broadcasting.)

## 4. agg_results.csv

Wide, 9 data rows x 29 columns. First column `statistic` with values, in order: `count`,
`null_count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`; then the same 28 metric columns as
`results.csv` in the same order. It is `results.drop("perturbation").describe()` (polars). Notes:
`count` counts non-null values; `null_count` counts nulls but **not NaN**; `mean`/`std` propagate
NaN. This is the input format of `cell-eval score` (which reads the `mean` row).
Example: `mean` of `pearson_delta` is 0.8323189318180084 for model A and about 0.350 for model B.

## 5. ceiling_results.csv

**Same layout as `results.csv`:** wide, header identical column for column (observed: identical
header line), column `perturbation` first, one row per non-control perturbation, sorted, all metric
columns float64, no control row. Observed: same 24 perturbations as `results.csv`, no NaN.

| # | Column | dtype | Meaning in the ceiling file | Example (`G0000`) |
|---|---|---|---|---|
| 1 | `perturbation` | str | Perturbation id | G0000 |
| 2 | `overlap_at_N` | float | As in results.csv, half A ("real") vs half B ("pred") | 0.56 |
| 3 | `overlap_at_50` | float | idem | 0.56 |
| 4 | `overlap_at_100` | float | idem | 0.56 |
| 5 | `overlap_at_200` | float | idem | 0.56 |
| 6 | `overlap_at_500` | float | idem | 0.56 |
| 7 | `precision_at_N` | float | idem | 0.7647058823529411 |
| 8 | `precision_at_50` | float | idem | 0.7647058823529411 |
| 9 | `precision_at_100` | float | idem | 0.7647058823529411 |
| 10 | `precision_at_200` | float | idem | 0.7647058823529411 |
| 11 | `precision_at_500` | float | idem | 0.7647058823529411 |
| 12 | `de_spearman_sig` | float | idem; scalar broadcast to every row | 0.9082970298332481 |
| 13 | `de_direction_match` | float | idem | 0.96 |
| 14 | `de_spearman_lfc_sig` | float | idem | 0.94 |
| 15 | `de_sig_genes_recall` | float | idem | 0.56 |
| 16 | `de_nsig_counts_real` | float (integer-valued) | Significant genes in **half A** (half depth, so lower than in results.csv: 25 vs 46) | 25.0 |
| 17 | `de_nsig_counts_pred` | float (integer-valued) | Significant genes in half B | 17.0 |
| 18 | `pr_auc` | float | idem | 0.7738004940117258 |
| 19 | `roc_auc` | float | idem | 0.9229818181818181 |
| 20 | `pearson_delta` | float | idem | 0.8784223794937134 |
| 21 | `mse` | float | idem (half vs half pseudobulk means) | 0.014650223776698112 |
| 22 | `mae` | float | idem | 0.0961500033736229 |
| 23 | `mse_delta` | float | idem | 0.017157241702079773 |
| 24 | `mae_delta` | float | idem | 0.10394693911075592 |
| 25 | `discrimination_score_l1` | float | idem | 1.0 |
| 26 | `discrimination_score_l2` | float | idem | 1.0 |
| 27 | `discrimination_score_cosine` | float | idem | 1.0 |
| 28 | `pearson_edistance` | float | idem; scalar broadcast to every row | 0.9936027929471417 |
| 29 | `clustering_agreement` | float | idem; scalar broadcast to every row | 0.37606726280607905 |

## 6. agg_ceiling_results.csv

**One row, 28 columns, no `statistic` and no `perturbation` column** (different shape from
`agg_results.csv`!). Columns: the 28 metric columns in the same order as `results.csv`. Values:
`2r/(1+r)` where `r` is the column mean of `ceiling_results.csv`, for the 20 metrics in `SB_METRICS`
(when `r > 0`); `NaN` for the other 8. Observed: `NaN` (written as the text `NaN`) in
`de_nsig_counts_real`, `de_nsig_counts_pred`, `mse`, `mae`, `mse_delta`, `mae_delta`,
`pearson_edistance`, `clustering_agreement`. Check: mean of `overlap_at_N` in
`ceiling_results.csv` is 0.7523; 2 x 0.7523 / 1.7523 = 0.8586 = the observed 0.858632154219786.

## 7. Metric list

Profiles (source, `_pipeline/_runner.py`): `full` = all DE metrics + all AnnData metrics (the 28
columns above); `de` = DE metrics (rows 2-19); `anndata` = AnnData metrics (rows 20-29);
`minimal` = `pearson_delta`, `mse`, `mae`, `discrimination_score_l1`, `overlap_at_N`,
`precision_at_N`, `de_nsig_counts`; `vcc` = `mae`, `discrimination_score_l1`, `overlap_at_N`;
`pds` = `discrimination_score_l1` only (and DE is skipped).

Direction: cell-eval's registry gives each metric a `best_value` of type `MetricBestValue`, whose
docstring reads "How to compare this metric w.r.t the baseline ... If the metric's best value is zero,
set this to `ZERO`. If the metric's best value is one, set this to `ONE`. If the metric should not be
compared to baseline, set this to `NONE`." `cell-eval score` uses it: `ZERO` -> `1 - user/base`,
`ONE` -> `(user - base)/(1 - base)`. The column below copies that attribute; it is cell-eval's
statement, not ours. IO-03 settles the directions perturbstats uses.

| Metric column | Meaning (short) | Type | Profiles | cell-eval `best_value` | In `SB_METRICS` |
|---|---|---|---|---|---|
| `overlap_at_N` | top-k DE overlap, k = n real sig | DE | full, de, minimal, vcc | ONE | yes |
| `overlap_at_50` | top-50 DE overlap | DE | full, de | ONE | yes |
| `overlap_at_100` | top-100 DE overlap | DE | full, de | ONE | yes |
| `overlap_at_200` | top-200 DE overlap | DE | full, de | ONE | yes |
| `overlap_at_500` | top-500 DE overlap | DE | full, de | ONE | yes |
| `precision_at_N` | top-k overlap, k = n pred sig | DE | full, de, minimal | ONE | yes |
| `precision_at_50` | precision variant, k = 50 | DE | full, de | ONE | yes |
| `precision_at_100` | precision variant, k = 100 | DE | full, de | ONE | yes |
| `precision_at_200` | precision variant, k = 200 | DE | full, de | ONE | yes |
| `precision_at_500` | precision variant, k = 500 | DE | full, de | ONE | yes |
| `de_spearman_sig` | Spearman of sig-gene counts across perturbations (scalar) | DE | full, de | ONE | yes |
| `de_direction_match` | sign agreement on real sig genes | DE | full, de | ONE | yes |
| `de_spearman_lfc_sig` | Spearman of log2FC on real sig genes | DE | full, de | ONE | yes |
| `de_sig_genes_recall` | recall of real sig genes | DE | full, de | ONE | yes |
| `de_nsig_counts_real` | n sig genes, real | DE (sub-metric of `de_nsig_counts`) | full, de, minimal | NONE (on `de_nsig_counts`): not stated by cell-eval | no |
| `de_nsig_counts_pred` | n sig genes, pred | DE (sub-metric of `de_nsig_counts`) | full, de, minimal | NONE (on `de_nsig_counts`): not stated by cell-eval | no |
| `pr_auc` | average precision of sig-gene recovery | DE | full, de | ONE | yes |
| `roc_auc` | ROC AUC of sig-gene recovery | DE | full, de | ONE | yes |
| `pearson_delta` | Pearson r of pseudobulk deltas | AnnData | full, anndata, minimal | ONE | yes |
| `mse` | MSE of pseudobulk means | AnnData | full, anndata, minimal | ZERO | no |
| `mae` | MAE of pseudobulk means | AnnData | full, anndata, minimal, vcc | ZERO | no |
| `mse_delta` | MSE of deltas | AnnData | full, anndata | ZERO | no |
| `mae_delta` | MAE of deltas | AnnData | full, anndata | ZERO | no |
| `discrimination_score_l1` | normalized rank of true perturbation, L1 | AnnData | full, anndata, minimal, vcc, pds | ONE | yes |
| `discrimination_score_l2` | same, L2 | AnnData | full, anndata | ONE | yes |
| `discrimination_score_cosine` | same, cosine | AnnData | full, anndata | ONE | yes |
| `pearson_edistance` | Pearson r of energy distances across perturbations (scalar) | AnnData | full, anndata | ONE | no |
| `clustering_agreement` | AMI of centroid clusterings (scalar) | AnnData | full, anndata | ONE | no |

Notes: `de_nsig_counts_real` / `de_nsig_counts_pred` are not registry names, so `cell-eval score`
skips them (it logs "not found in registry"). `de_nsig_counts_real` does not depend on the model at
all (observed: identical in modelA and modelB). The `_N` suffix means `k=None` in the registry.
`pearson_edistance` and `clustering_agreement` have `best_value` ONE but are deliberately left out
of `SB_METRICS` (source comment: "reliability metrics where the doubling is not trustworthy").

## 8. With `--celltype-col`

Source (`_cli/_run.py`): the real and pred AnnData are split by the cell-type column and a separate
`MetricsEvaluator` runs per cell type with `prefix=<celltype>`. **No extra column is added**;
the cell type appears only in the file name. Observed (second tiny run, cell types `ctA`, `ctB`):
files `ctA_results.csv`, `ctA_agg_results.csv`, `ctA_ceiling_results.csv`,
`ctA_agg_ceiling_results.csv`, `ctA_real_de.csv`, `ctA_pred_de.csv`, and the same with `ctB_`.
`ctA_results.csv` and `ctA_ceiling_results.csv` have exactly the header of the fixture
`results.csv` (first column `perturbation`). So a reader that wants several cell types must take the
cell type from the file name prefix (which has `/` replaced by `-`).

## 9. The ceiling (read this before STAT-05)

What `MetricsEvaluator.compute_ceiling` does (0.8.2 source, docstring and code):

1. **Real data only.** The prediction is never used; the two ceiling files from the model A run and
   the model B run were **byte-identical** (checked with `filecmp.cmp(shallow=False)`), so only one
   copy is kept in `tests/fixtures/cell_eval/real/`. They depend on the real data, the ceiling seed
   (`--ceiling-seed`, default 0) and the profile/DE settings.
2. **Disjoint halves** (`_disjoint_halves`): for each perturbation **and the control**, its cells
   are shuffled with `np.random.default_rng(seed)` and split without replacement into two halves of
   `floor(n/2)` cells; when `n` is odd one cell is discarded. Perturbations with fewer than 2 cells
   are dropped from both halves (with a warning: the ceiling is then averaged over "a different set
   than the main evaluation's aggregate"); the run fails if the control has fewer than 2 cells.
3. **Which half plays which role:** the first half (`perm[:h]`) becomes `half_real` and is passed
   as `real`; the second half (`perm[h:2h]`) becomes `half_pred` and is passed as `pred`. DE is
   recomputed on both halves (in memory, same pdex settings), then the normal metric pipeline runs.
4. **`ceiling_results.csv` = raw per-perturbation half-vs-half scores.** Docstring:
   "`ceiling_results.csv` holds the raw per-perturbation self-split scores". These are at half depth
   (each side has about n/2 cells) and are **not** Spearman-Brown corrected. Every metric of the
   profile is present, including error metrics and counts.
5. **Spearman-Brown is applied only in the aggregate.** Code:
   `agg_results = _spearman_brown_correct(results.drop("perturbation").mean())`, i.e. first the mean
   over perturbations of each column, then `r' = 2r/(1+r)` on that mean. Docstring: "averaging over
   perturbations and applying the Spearman-Brown correction ... maps that per-context mean to full
   depth (`n`)".
6. **Which metrics get it:** the 20 names in `SB_METRICS` (`pearson_delta`, the three
   `discrimination_score_*`, all ten `overlap_at_*` / `precision_at_*`, `de_spearman_sig`,
   `de_spearman_lfc_sig`, `de_direction_match`, `de_sig_genes_recall`, `pr_auc`, `roc_auc`), and only
   where the mean `r > 0`; otherwise `NaN`. Every other metric (`mse`, `mae`, `mse_delta`,
   `mae_delta`, `de_nsig_counts_real`, `de_nsig_counts_pred`, `pearson_edistance`,
   `clustering_agreement`) is `NaN` in `agg_ceiling_results.csv` ("no defensible ceiling") but **does
   have values** in `ceiling_results.csv`.
7. **Same perturbations, same columns:** observed yes, same 24 perturbations and identical header.
   By source, a perturbation with < 2 cells would be missing from the ceiling but present in
   `results.csv`, and a metric that errors in one run but not the other would make the column sets
   differ. Readers must align on `perturbation` and on column names.

Ambiguities and cautions for the noise comparison:

- Per-row ceiling values are **half-depth** half-vs-half scores, while model scores in
  `results.csv` are full-depth predictions vs full real data. They are not on the same footing; for
  bounded metrics the half-depth value is expected to be lower than a full-depth ceiling (that is
  why cell-eval applies the doubling, but only to the mean). cell-eval offers no per-perturbation
  corrected ceiling.
- The ceiling is **one** random split (one seed). The spread of `ceiling_results.csv` across rows is
  between-perturbation variation of a half-vs-half score, not the sampling noise of a mean gap.
  Repeating with several `--ceiling-seed` values is the only way cell-eval gives split-to-split
  variation, and each repeat costs a full DE rerun.
- For error metrics (`mse`, `mae`, ...) cell-eval gives no aggregate ceiling at all; the per-row raw
  values exist but cell-eval itself declines to interpret them.
- The `r > 0` gate is applied to the **mean**, not per row, so individual negative per-row values
  (possible for `pearson_delta`, `de_spearman_*`) still enter the mean.
- NaN vs null in the mean: polars `mean()` skips nulls but propagates NaN, so one NaN row (for example
  `pr_auc` when a perturbation has no or only significant genes) makes that metric's aggregate
  ceiling NaN, while a null row (for example `de_direction_match` for a perturbation with no real
  significant genes) is silently skipped. Also in polars `NaN > 0` is true, so a NaN mean goes
  through the formula and stays NaN.
- In the ceiling, `de_nsig_counts_real` is the half-A count, not the full-data count from
  `results.csv` (observed 25 vs 46 for `G0000`).

## 10. Observed quirks and missing values

- Observed in the fixtures: no NaN, no null, no infinite value in `results.csv` or
  `ceiling_results.csv`; NaN only in the 8 non-SB columns of `agg_ceiling_results.csv`.
- Possible by source, not observed here: polars writes **null as an empty field** and float NaN as
  the text **`NaN`**; pandas reads both as NaN. Nulls arise when a per-perturbation metric has no
  entry for a perturbation (e.g. `de_direction_match`, `de_spearman_lfc_sig` and
  `de_sig_genes_recall` only cover perturbations with at least one real significant gene, so the
  pivot fills the rest with null). NaN arises from `pr_auc` / `roc_auc` (perturbation with no real
  significant genes, or all genes significant) and from correlations of constant vectors. Overlap and
  precision metrics give 0.0, not NaN, when there is nothing to compare. Infinite values: the
  Spearman-Brown code explicitly avoids the `r = -1` pole; none seen.
- **Reproducibility:** rerunning the script with the same seed reproduced `results.csv`,
  `ceiling_results.csv` and `agg_ceiling_results.csv` byte for byte, but `agg_results.csv`
  differed in the last floating-point digit of some `mean`/`std` values (e.g. 0.40457205988455985
  vs 0.4045720598845599), presumably polars summation order. The aggregate files are therefore not
  bit-stable; perturbstats should recompute aggregates from the per-perturbation files and compare
  floats with a tolerance. For the same reason the byte-identity of `agg_ceiling_results.csv`
  between the A and B runs is real but could fail at the last digit on another run.
- No row for the control in any per-perturbation file.
- Rows sorted by perturbation name (observed); join on `perturbation` anyway.
- All metric columns are floats, even counts.
- A metric that raises is silently missing as a column (logged only), so columns can differ between
  runs.
- The perturbation column is `perturbation` regardless of `--pert-col`.
- Three columns (`de_spearman_sig`, `pearson_edistance`, `clustering_agreement`) are per-run
  scalars repeated on every row.
- Registry descriptions have small errors: `mae_delta` is described as "Mean squared error";
  `mse` / `mae` say "from control" but compare perturbation means, not deltas.

## 11. Directions perturbstats uses (IO-03)

Registry: `perturbstats.METRICS` in `src/perturbstats/metrics.py`. Direction follows cell-eval's
`best_value` (section 7): best 1 -> `higher` is better, best 0 -> `lower` is better, no best ->
`none`. `tests/test_metrics_registry.py` checks this table against the registry row for row.

| Metric column | Direction | Best | Run-level | Spearman-Brown |
|---|---|---|---|---|
| `overlap_at_N` | higher | 1 | no | yes |
| `overlap_at_50` | higher | 1 | no | yes |
| `overlap_at_100` | higher | 1 | no | yes |
| `overlap_at_200` | higher | 1 | no | yes |
| `overlap_at_500` | higher | 1 | no | yes |
| `precision_at_N` | higher | 1 | no | yes |
| `precision_at_50` | higher | 1 | no | yes |
| `precision_at_100` | higher | 1 | no | yes |
| `precision_at_200` | higher | 1 | no | yes |
| `precision_at_500` | higher | 1 | no | yes |
| `de_spearman_sig` | higher | 1 | yes | yes |
| `de_direction_match` | higher | 1 | no | yes |
| `de_spearman_lfc_sig` | higher | 1 | no | yes |
| `de_sig_genes_recall` | higher | 1 | no | yes |
| `de_nsig_counts_real` | none | none | no | no |
| `de_nsig_counts_pred` | none | none | no | no |
| `pr_auc` | higher | 1 | no | yes |
| `roc_auc` | higher | 1 | no | yes |
| `pearson_delta` | higher | 1 | no | yes |
| `mse` | lower | 0 | no | no |
| `mae` | lower | 0 | no | no |
| `mse_delta` | lower | 0 | no | no |
| `mae_delta` | lower | 0 | no | no |
| `discrimination_score_l1` | higher | 1 | no | yes |
| `discrimination_score_l2` | higher | 1 | no | yes |
| `discrimination_score_cosine` | higher | 1 | no | yes |
| `pearson_edistance` | higher | 1 | yes | no |
| `clustering_agreement` | higher | 1 | yes | no |

`de_nsig_counts_real` and `de_nsig_counts_pred` get direction `none`: they are counts of
significant genes, not scores (cell-eval gives `de_nsig_counts` best value NONE), and the real
count is identical for both models; they have an explicit entry so that no column is silently
unregistered, and perturbstats never compares them. Run-level marks the three metrics that
cell-eval computes once per run and repeats on every row (section 3); they cannot be resampled
over perturbations. Other k values of `overlap_at_<k>` / `precision_at_<k>` resolve like
`overlap_at_N` / `precision_at_N`; any other metric, or a different direction for a listed one,
needs the override argument, e.g. `resolve_directions(columns, overrides={"my_score": "lower"})`.

## 12. What cell-eval needs as input

Checklist item NORM-01 (the showcase baselines in `showcase/baselines.py` must produce AnnData
files cell-eval accepts). Read from the cell-eval 0.8.2 source; file names are relative to the
installed `cell_eval/` package.

- **Same genes, same order** (`_types/_anndata.py`, `PerturbationAnndataPair.__post_init__`):
  real and predicted AnnData must have the same number of genes and identical `var_names` in the
  same order; otherwise it raises "Gene names order mismatch".
- **Same perturbation labels** (same place): the `--pert-col` column must exist in both `obs`;
  the sets of labels (compared as strings with `np.unique`) must be **identical**, or it raises
  "Perturbation mismatch". So the prediction must contain exactly the perturbations of the real
  file (for a held-out evaluation: the held-out perturbations) plus the control, and the real
  file must contain nothing else. The control label (`--control-pert`) must be present in both.
- **Cells, not vectors** (`_types/_anndata.py`, `_bulk_anndata`; `_evaluator.py`,
  `_load_or_build_de`): the AnnData metrics use per-label means of `X` (a sparse `X` is densified
  for that), and the DE metrics run pdex (a rank test over cells) on real and on pred, each
  perturbation against that file's own control cells. So a prediction needs several cells per
  perturbation and its own control cells.
- **Log-normalised or counts, decided per file** (`_evaluator.py`, `_build_anndata_pair` and
  `_convert_to_normlog`; `utils.py`, `guess_is_lognorm`): real and pred are checked
  **separately**. If any value of `X` has a fractional part above `1e-3` (for a sparse `X`: any
  stored value), the matrix is taken as already log-normalised and left alone; it must then have
  no negative value (always an error) and a maximum below 15 (an error unless
  `--allow-discrete`). Only when every value is a whole number is the matrix taken as raw counts
  and normalised by cell-eval itself (`scanpy.pp.normalize_total`, then `log1p`). Float
  log-normalised input is therefore **not** normalised a second time. Real and pred must be read
  the same way, or they are compared on different scales. A float16 `X` is cast to float32
  (`utils.py`, `_cast_float16_to_float32`).
- **log1p values** (`_evaluator.py`, `_build_pdex_kwargs`): pdex is called with
  `is_log1p=True` (unless `--allow-discrete`), so it back-transforms with `expm1`; `X` must
  really be `log1p` of (normalised) counts.
- **Ceiling** (`_evaluator.py`, `_disjoint_halves`): with `--ceiling` the real control needs at
  least 2 cells; a perturbation with fewer than 2 real cells is dropped from the ceiling only.
- **Not checked by cell-eval up front:** NaN passes the log-normalised guess and infinity fails
  its range check; both break the metrics. Obs names and other `obs` columns are not used
  (except `--celltype-col`, section 8).

`showcase/baselines.py` turns a model's predicted deltas into cells by adding them to real
control cells (`predictions_to_anndata`, the same for every model) and checks all of the above
with `validate_for_cell_eval` before a file is handed to cell-eval. Observed (test
`tests/showcase/test_baselines.py`, run with `PERTURBSTATS_CELL_EVAL` set): float
log-normalised real and baseline predictions went through `cell-eval run --profile full
--ceiling` with all 28 metric columns and no "Error computing metric".
