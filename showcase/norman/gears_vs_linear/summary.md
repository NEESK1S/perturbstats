# Model A vs model B: perturbstats comparison

Compared model A with model B on 97 paired perturbations and 23 metrics: 95% ranges from a paired bootstrap with 10,000 resamples, sign-flip tests with up to 10,000 sign patterns, p-values adjusted across the compared metrics by Benjamini-Hochberg, verdicts at level 0.05, seed 0, perturbations resampled one by one (no grouping), gaps compared with the real-versus-real ceiling.

| Metric | Gap (A − B, positive = A better) | 95% range | Adjusted p | Verdict | Noise comparison |
|---|---:|---|---:|---|---|
| `overlap_at_N` | -0.00904 | [-0.014, -0.00484] | <0.001 | B better | within data noise (noise 0.327) |
| `overlap_at_50` | -0.00474 | [-0.0105, 0.000825] | 0.151 | no clear difference | within data noise (noise 0.811) |
| `overlap_at_100` | -0.00288 | [-0.00711, 0.00124] | 0.217 | no clear difference | within data noise (noise 0.643) |
| `overlap_at_200` | -0.00246 | [-0.00511, 0.000234] | 0.108 | no clear difference | within data noise (noise 0.478) |
| `overlap_at_500` | -0.00378 | [-0.00545, -0.0021] | <0.001 | B better | within data noise (noise 0.34) |
| `precision_at_N` | -0.0248 | [-0.0289, -0.021] | <0.001 | B better | within data noise (noise 0.329) |
| `precision_at_50` | -0.00474 | [-0.0105, 0.000825] | 0.151 | no clear difference | within data noise (noise 0.811) |
| `precision_at_100` | -0.00278 | [-0.00701, 0.00134] | 0.222 | no clear difference | within data noise (noise 0.644) |
| `precision_at_200` | -0.00196 | [-0.00464, 0.000773] | 0.201 | no clear difference | within data noise (noise 0.479) |
| `precision_at_500` | -0.00344 | [-0.00511, -0.00177] | <0.001 | B better | within data noise (noise 0.342) |
| `de_direction_match` | +0.0592 | [0.0429, 0.0752] | <0.001 | A better | within data noise (noise 0.128) |
| `de_spearman_lfc_sig` | +0.291 | [0.257, 0.326] | <0.001 | A better | within data noise (noise 0.602) |
| `de_sig_genes_recall` | +0.101 | [0.0852, 0.117] | <0.001 | A better | within data noise (noise 0.307) |
| `pr_auc` | -0.0213 | [-0.0247, -0.018] | <0.001 | B better | within data noise (noise 0.325) |
| `roc_auc` | -0.106 | [-0.116, -0.0956] | <0.001 | B better | within data noise (noise 0.104) |
| `pearson_delta` | -0.0858 | [-0.117, -0.0549] | <0.001 | B better | beyond data noise (noise 0.049) |
| `mse` | -0.000798 | [-0.0012, -0.000404] | <0.001 | B better | within data noise (noise 0.00111) |
| `mae` | -0.0103 | [-0.0118, -0.00888] | <0.001 | B better | within data noise (noise 0.0121) |
| `mse_delta` | -0.000798 | [-0.0012, -0.000404] | <0.001 | B better | within data noise (noise 0.00112) |
| `mae_delta` | -0.0103 | [-0.0118, -0.00888] | <0.001 | B better | within data noise (noise 0.0123) |
| `discrimination_score_l1` | +0.0902 | [0.0356, 0.147] | 0.00383 | A better | beyond data noise (noise 0.00261) |
| `discrimination_score_l2` | +0.0504 | [0.00382, 0.0978] | 0.064 | no clear difference | beyond data noise (noise 0.00122) |
| `discrimination_score_cosine` | -0.0339 | [-0.0829, 0.0137] | 0.201 | no clear difference | within data noise (noise 0.00112) |

A better on 4 of 23 metrics, B better on 11, no clear difference on 8.
Noise comparison: 3 beyond data noise, 20 within data noise, 0 not available. 2 wins hold up (a win that is also beyond data noise).

## Not compared

- `de_spearman_sig`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `de_nsig_counts_real`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `de_nsig_counts_pred`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `pearson_edistance`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `clustering_agreement`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.

## How to read this

The gap is the mean over perturbations of model A's score minus model B's, signed by each metric's direction so that a positive gap always means A is better (for error metrics such as `mae`, lower scores are better). The 95% range comes from resampling the same perturbations for both models; it shows how much the gap would vary over similar sets of perturbations. The verdict is "A better" or "B better" when the adjusted p-value is at or below 0.05, and "no clear difference" otherwise. "Within data noise" means the gap is not clearly larger than the disagreement between two halves of the real data (cell-eval's ceiling run); a win that is also "beyond data noise" holds up. Definitions: `docs/methods.md`.
