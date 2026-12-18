# Model A vs model B: perturbstats comparison

Compared model A with model B on 1,044 paired perturbations and 23 metrics: 95% ranges from a paired bootstrap with 10,000 resamples, sign-flip tests with up to 10,000 sign patterns, p-values adjusted across the compared metrics by Benjamini-Hochberg, verdicts at level 0.05, seed 0, resampling and flipping whole groups (12 groups), gaps compared with the real-versus-real ceiling.

| Metric | Gap (A − B, positive = A better) | 95% range | Adjusted p | Verdict | Noise comparison |
|---|---:|---|---:|---|---|
| `overlap_at_N` | +0.11 | [0.0377, 0.192] | 0.0225 | A better | within data noise (noise 0.634) |
| `overlap_at_50` | -0.067 | [-0.11, -0.0195] | 0.0316 | B better | within data noise (noise 0.614) |
| `overlap_at_100` | -0.0645 | [-0.13, 0.00826] | 0.129 | no clear difference | within data noise (noise 0.602) |
| `overlap_at_200` | -0.014 | [-0.0897, 0.0723] | 0.751 | no clear difference | within data noise (noise 0.615) |
| `overlap_at_500` | +0.0827 | [0.0137, 0.16] | 0.0749 | no clear difference | within data noise (noise 0.631) |
| `precision_at_N` | +0.0523 | [-0.0119, 0.127] | 0.252 | no clear difference | within data noise (noise 0.645) |
| `precision_at_50` | -0.0731 | [-0.111, -0.0314] | 0.0168 | B better | within data noise (noise 0.614) |
| `precision_at_100` | -0.0736 | [-0.134, -0.00669] | 0.0749 | no clear difference | within data noise (noise 0.603) |
| `precision_at_200` | -0.0321 | [-0.101, 0.048] | 0.45 | no clear difference | within data noise (noise 0.619) |
| `precision_at_500` | +0.0377 | [-0.0251, 0.11] | 0.354 | no clear difference | within data noise (noise 0.641) |
| `de_direction_match` | -0.0805 | [-0.112, -0.0517] | 0.0016 | B better | beyond data noise (noise 0.0134) |
| `de_spearman_lfc_sig` | -0.166 | [-0.24, -0.103] | 0.0016 | B better | beyond data noise (noise 0.0557) |
| `de_sig_genes_recall` | +0.229 | [0.143, 0.329] | 0.0025 | A better | within data noise (noise 0.31) |
| `pr_auc` | -0.066 | [-0.0919, -0.0391] | 0.00449 | B better | within data noise (noise 0.293) |
| `roc_auc` | -0.0704 | [-0.0908, -0.049] | 0.0025 | B better | within data noise (noise 0.0889) |
| `pearson_delta` | -0.146 | [-0.205, -0.0914] | 0.0016 | B better | within data noise (noise 0.182) |
| `mse` | -0.00609 | [-0.00824, -0.00465] | 0.0016 | B better | beyond data noise (noise 0.00394) |
| `mae` | -0.0249 | [-0.0306, -0.0205] | 0.0016 | B better | within data noise (noise 0.0457) |
| `mse_delta` | -0.00609 | [-0.00824, -0.00465] | 0.0016 | B better | within data noise (noise 0.00448) |
| `mae_delta` | -0.0249 | [-0.0306, -0.0205] | 0.0016 | B better | within data noise (noise 0.0494) |
| `discrimination_score_l1` | +0.0037 | [0.00132, 0.00642] | 0.0168 | A better | within data noise (noise 0.00682) |
| `discrimination_score_l2` | +0.00307 | [0.000969, 0.0055] | 0.0255 | A better | within data noise (noise 0.00349) |
| `discrimination_score_cosine` | +0.0108 | [0.00353, 0.0192] | 0.0225 | A better | beyond data noise (noise 0.00232) |

A better on 5 of 23 metrics, B better on 11, no clear difference on 7.
Noise comparison: 4 beyond data noise, 19 within data noise, 0 not available. 4 wins hold up (a win that is also beyond data noise).

## Not compared

- `de_spearman_sig`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `de_nsig_counts_real`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `de_nsig_counts_pred`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `pearson_edistance`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `clustering_agreement`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.

## How to read this

The gap is the mean over perturbations of model A's score minus model B's, signed by each metric's direction so that a positive gap always means A is better (for error metrics such as `mae`, lower scores are better). The 95% range comes from resampling the same perturbations for both models; it shows how much the gap would vary over similar sets of perturbations. The verdict is "A better" or "B better" when the adjusted p-value is at or below 0.05, and "no clear difference" otherwise. "Within data noise" means the gap is not clearly larger than the disagreement between two halves of the real data (cell-eval's ceiling run); a win that is also "beyond data noise" holds up. Definitions: `docs/methods.md`.
