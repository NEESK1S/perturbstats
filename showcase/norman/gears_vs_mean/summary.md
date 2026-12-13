# Model A vs model B: perturbstats comparison

Compared model A with model B on 97 paired perturbations and 23 metrics: 95% ranges from a paired bootstrap with 10,000 resamples, sign-flip tests with up to 10,000 sign patterns, p-values adjusted across the compared metrics by Benjamini-Hochberg, verdicts at level 0.05, seed 0, perturbations resampled one by one (no grouping), gaps compared with the real-versus-real ceiling.

| Metric | Gap (A − B, positive = A better) | 95% range | Adjusted p | Verdict | Noise comparison |
|---|---:|---|---:|---|---|
| `overlap_at_N` | -0.000546 | [-0.00177, 0.000617] | 0.451 | no clear difference | within data noise (noise 0.327) |
| `overlap_at_50` | -0.0033 | [-0.00763, 0.00103] | 0.22 | no clear difference | within data noise (noise 0.811) |
| `overlap_at_100` | +0.000825 | [-0.00278, 0.00423] | 0.694 | no clear difference | within data noise (noise 0.643) |
| `overlap_at_200` | +0.000702 | [-0.00167, 0.003] | 0.634 | no clear difference | within data noise (noise 0.478) |
| `overlap_at_500` | -0.00145 | [-0.00279, -0.000123] | 0.0542 | no clear difference | within data noise (noise 0.34) |
| `precision_at_N` | -0.00778 | [-0.00889, -0.00672] | <0.001 | B better | within data noise (noise 0.329) |
| `precision_at_50` | -0.0033 | [-0.00763, 0.00103] | 0.22 | no clear difference | within data noise (noise 0.811) |
| `precision_at_100` | +0.000928 | [-0.00268, 0.00433] | 0.681 | no clear difference | within data noise (noise 0.644) |
| `precision_at_200` | +0.000928 | [-0.00149, 0.00335] | 0.555 | no clear difference | within data noise (noise 0.479) |
| `precision_at_500` | -0.00148 | [-0.00276, -0.000186] | 0.0411 | B better | within data noise (noise 0.342) |
| `de_direction_match` | +0.0759 | [0.0607, 0.0904] | <0.001 | A better | within data noise (noise 0.128) |
| `de_spearman_lfc_sig` | +0.254 | [0.222, 0.284] | <0.001 | A better | within data noise (noise 0.602) |
| `de_sig_genes_recall` | +0.0373 | [0.0225, 0.0511] | <0.001 | A better | within data noise (noise 0.307) |
| `pr_auc` | -0.00588 | [-0.00687, -0.00496] | <0.001 | B better | within data noise (noise 0.325) |
| `roc_auc` | -0.0393 | [-0.0438, -0.0347] | <0.001 | B better | within data noise (noise 0.104) |
| `pearson_delta` | +0.0401 | [0.005, 0.0766] | 0.0411 | A better | within data noise (noise 0.049) |
| `mse` | +0.000897 | [0.000217, 0.00165] | 0.0209 | A better | within data noise (noise 0.00111) |
| `mae` | -0.00758 | [-0.00876, -0.00646] | <0.001 | B better | within data noise (noise 0.0121) |
| `mse_delta` | +0.000897 | [0.000217, 0.00165] | 0.0209 | A better | within data noise (noise 0.00112) |
| `mae_delta` | -0.00758 | [-0.00876, -0.00646] | <0.001 | B better | within data noise (noise 0.0123) |
| `discrimination_score_l1` | +0.236 | [0.173, 0.301] | <0.001 | A better | beyond data noise (noise 0.00261) |
| `discrimination_score_l2` | +0.224 | [0.165, 0.286] | <0.001 | A better | beyond data noise (noise 0.00122) |
| `discrimination_score_cosine` | +0.219 | [0.168, 0.272] | <0.001 | A better | beyond data noise (noise 0.00112) |

A better on 9 of 23 metrics, B better on 6, no clear difference on 8.
Noise comparison: 3 beyond data noise, 20 within data noise, 0 not available. 3 wins hold up (a win that is also beyond data noise).

## Not compared

- `de_spearman_sig`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `de_nsig_counts_real`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `de_nsig_counts_pred`: not a score: neither a higher nor a lower value is better (for example a count of significant genes).
- `pearson_edistance`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.
- `clustering_agreement`: run-level: cell-eval computes one value for the whole run and writes it on every row, so there is nothing per perturbation to resample or test.

## How to read this

The gap is the mean over perturbations of model A's score minus model B's, signed by each metric's direction so that a positive gap always means A is better (for error metrics such as `mae`, lower scores are better). The 95% range comes from resampling the same perturbations for both models; it shows how much the gap would vary over similar sets of perturbations. The verdict is "A better" or "B better" when the adjusted p-value is at or below 0.05, and "no clear difference" otherwise. "Within data noise" means the gap is not clearly larger than the disagreement between two halves of the real data (cell-eval's ceiling run); a win that is also "beyond data noise" holds up. Definitions: `docs/methods.md`.
