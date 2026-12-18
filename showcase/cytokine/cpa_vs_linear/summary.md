# Model A vs model B: perturbstats comparison

Compared model A with model B on 1,044 paired perturbations and 23 metrics: 95% ranges from a paired bootstrap with 10,000 resamples, sign-flip tests with up to 10,000 sign patterns, p-values adjusted across the compared metrics by Benjamini-Hochberg, verdicts at level 0.05, seed 0, resampling and flipping whole groups (12 groups), gaps compared with the real-versus-real ceiling.

| Metric | Gap (A − B, positive = A better) | 95% range | Adjusted p | Verdict | Noise comparison |
|---|---:|---|---:|---|---|
| `overlap_at_N` | -0.204 | [-0.255, -0.144] | 0.00102 | B better | within data noise (noise 0.634) |
| `overlap_at_50` | -0.342 | [-0.381, -0.3] | <0.001 | B better | within data noise (noise 0.614) |
| `overlap_at_100` | -0.334 | [-0.38, -0.285] | <0.001 | B better | within data noise (noise 0.602) |
| `overlap_at_200` | -0.299 | [-0.351, -0.242] | <0.001 | B better | within data noise (noise 0.615) |
| `overlap_at_500` | -0.22 | [-0.266, -0.167] | <0.001 | B better | within data noise (noise 0.631) |
| `precision_at_N` | -0.176 | [-0.212, -0.139] | <0.001 | B better | within data noise (noise 0.645) |
| `precision_at_50` | -0.341 | [-0.381, -0.3] | <0.001 | B better | within data noise (noise 0.614) |
| `precision_at_100` | -0.332 | [-0.379, -0.282] | <0.001 | B better | within data noise (noise 0.603) |
| `precision_at_200` | -0.292 | [-0.345, -0.237] | <0.001 | B better | within data noise (noise 0.619) |
| `precision_at_500` | -0.204 | [-0.243, -0.164] | <0.001 | B better | within data noise (noise 0.641) |
| `de_direction_match` | -0.292 | [-0.324, -0.249] | <0.001 | B better | beyond data noise (noise 0.0134) |
| `de_spearman_lfc_sig` | -0.559 | [-0.625, -0.471] | <0.001 | B better | beyond data noise (noise 0.0557) |
| `de_sig_genes_recall` | -0.2 | [-0.288, -0.0963] | 0.00586 | B better | within data noise (noise 0.31) |
| `pr_auc` | -0.24 | [-0.278, -0.195] | <0.001 | B better | within data noise (noise 0.293) |
| `roc_auc` | -0.209 | [-0.242, -0.173] | <0.001 | B better | beyond data noise (noise 0.0889) |
| `pearson_delta` | -0.523 | [-0.578, -0.452] | <0.001 | B better | beyond data noise (noise 0.182) |
| `mse` | -0.0102 | [-0.0126, -0.0086] | <0.001 | B better | beyond data noise (noise 0.00394) |
| `mae` | -0.0381 | [-0.0439, -0.0338] | <0.001 | B better | within data noise (noise 0.0457) |
| `mse_delta` | -0.0102 | [-0.0126, -0.0086] | <0.001 | B better | beyond data noise (noise 0.00448) |
| `mae_delta` | -0.0381 | [-0.0439, -0.0338] | <0.001 | B better | within data noise (noise 0.0494) |
| `discrimination_score_l1` | -0.336 | [-0.375, -0.291] | <0.001 | B better | beyond data noise (noise 0.00682) |
| `discrimination_score_l2` | -0.337 | [-0.375, -0.289] | <0.001 | B better | beyond data noise (noise 0.00349) |
| `discrimination_score_cosine` | -0.423 | [-0.436, -0.408] | <0.001 | B better | beyond data noise (noise 0.00232) |

A better on 0 of 23 metrics, B better on 23, no clear difference on 0.
Noise comparison: 9 beyond data noise, 14 within data noise, 0 not available. 9 wins hold up (a win that is also beyond data noise).

## Not compared

- `de_spearman_sig`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `de_nsig_counts_real`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `de_nsig_counts_pred`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `pearson_edistance`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `clustering_agreement`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.

## How to read this

The gap is the mean over perturbations of model A's score minus model B's, signed by each metric's direction so that a positive gap always means A is better (for error metrics such as `mae`, lower scores are better). The 95% range comes from resampling the same perturbations for both models; it shows how much the gap would vary over similar sets of perturbations. The verdict is "A better" or "B better" when the adjusted p-value is at or below 0.05, and "no clear difference" otherwise. "Within data noise" means the gap is not clearly larger than the disagreement between two halves of the real data (cell-eval's ceiling run); a win that is also "beyond data noise" holds up. Definitions: `docs/methods.md`.
