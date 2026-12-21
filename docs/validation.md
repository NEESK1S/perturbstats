# How the statistics are checked

SPEC section 5 asks for simulation tests with a known truth. This page describes the simulation
harness that produces such data and lists the simulation checks in the test suite.

## 1. Simulation harness

`perturbstats.simulate_scores` (module `src/perturbstats/simulate.py`) makes the three tables
cell-eval would write for one dataset: the per-perturbation scores of model A and model B
(`results.csv`) and the real data's half-versus-half ceiling (`ceiling_results.csv`), in
cell-eval's wide layout (`perturbation` column first, then one column per metric). The difference
from real output is that the true gap between the models and the true noise in the data are
chosen by the caller, so a test can check whether the statistics recover them. The tables go
through the same readers as real files (`read_pair`, `read_ceiling`).

**What is planted** (per metric, or one number for all metrics):

- `gap`: the true mean signed gap in the metric's own units. Positive always means A is better,
  whatever the metric's direction (docs/methods.md, section 2); for `mae` a positive gap means
  A's error is lower.
- `noise`: the true data noise `N` exactly as defined in docs/methods.md, section 5.
- `gap_sd`: how much the gap varies from perturbation to perturbation.
- `n_groups` and `group_sd`: optional groups (for example donors) and how much the gap varies
  from group to group.
- `missing_rate`: the chance that any one model score is missing.

**What is random.** For one metric, with `s = +1` when higher is better and `-1` when lower is
better, perturbation `i` gets:

```text
q_i  shared level, the same for A and B (some perturbations are harder than others)
     best value 1: Normal(mean 0.5, sd 0.1)
     best value 0: Gamma with mean 0.2 and sd 0.03 (always positive)
e_i  Normal(0, gap_sd)                       perturbation-to-perturbation spread of the gap
g_k  Normal(0, group_sd), one per group k    group effect, shared by the group's perturbations

d_i = gap + g_group(i) + e_i                 planted per-perturbation gap
b_i = q_i
a_i = q_i + s * d_i                          so s * (a_i - b_i) = d_i exactly
```

Because both models share `q_i`, the comparison is paired, as in real data. Scores are not
clipped to a metric's natural range (a Pearson r may exceed 1 and an error may be negative when
the gap is large); clipping would shift the mean gap away from the planted value.

**The ceiling.** Each perturbation gets a half-versus-half score `c_i`, drawn so that the noise
of the whole population equals the planted `noise`:

```text
Spearman-Brown metrics (best value 1):
  N = (1 - c) / (1 + c), so the mean ceiling must be c = (1 - N) / (1 + N)
  1 - c_i ~ Beta with mean 1 - c (concentration 20), so every c_i lies between 0 and 1
Error metrics (best value 0):
  N = mean(c_i)
  c_i ~ Gamma with mean N (shape 8), so every c_i is >= 0
noise = 0 gives a perfect ceiling: every c_i equals the best value
```

A Spearman-Brown metric therefore needs `0 <= noise < 1`; an error metric needs `noise >= 0`.
The ceiling is never missing. With many perturbations, the noise that `noise_comparison`
measures from the simulated ceiling is within 2% of the planted value (checked with 20,000
perturbations in `tests/test_simulate.py`).

**Groups and ids.** Perturbation `i` (counting from 0) is in group `i mod n_groups`, so groups
are balanced; labels are `g01`, `g02`, ... and perturbation ids `p0001`, `p0002`, ..., padded
to equal width. Only metrics with a direction and one value per perturbation can be simulated
(not `de_nsig_counts_*`, not the run-level `de_spearman_sig`, `pearson_edistance` and
`clustering_agreement`). Each metric has its own random stream, and the same `seed` gives the
same tables.

**What is returned.** A `SimulatedScores` with the tables `a`, `b` and `ceiling`, `group_col`
(the group column's name, or None), `gaps` (the planted `d_i`, same layout) and `truth`: one
row per metric with `metric, direction, gap, noise, gap_sd, group_sd, best, spearman_brown`.
`write(directory)` saves `modelA/results.csv`, `modelB/results.csv` and
`real/ceiling_results.csv`.

```python
import perturbstats as ps

sim = ps.simulate_scores(200, ["pearson_delta", "mae"], gap=0.05, noise=0.02, n_groups=8, seed=1)
pair = ps.read_pair(sim.a, sim.b, group_col=sim.group_col)
ceiling = ps.read_ceiling(sim.ceiling, pair, group_col=sim.group_col)
print(sim.truth)  # what the statistics should find
sim.write("sim_output")  # the same tables as cell-eval-style CSV files
```

## 2. Checks

Simulation checks already in the test suite. Figures are those measured with the tests' fixed
seeds; the test asserts the band in brackets.

| Check | Test | Measured |
|---|---|---|
| 95% range covers the true mean (300 datasets, 60 rows) | `tests/stats/test_bootstrap.py::test_coverage_of_95_percent_range` | 92.3% coverage [0.90 to 0.985] |
| Grouped range is wider when rows of a group are correlated (12 groups x 40 rows) | `tests/stats/test_bootstrap_grouped.py::test_grouped_range_wider_when_rows_within_group_correlated` | 5.2 to 5.9 times wider over 5 seeds, theory about 5.6 [at least 2] |
| Grouped range is calibrated, ungrouped is not (300 datasets, 20 groups x 15 rows) | `tests/stats/test_bootstrap_grouped.py::test_grouped_range_is_calibrated_and_ungrouped_is_not` | 94.0% grouped [0.88 to 0.99], 52.7% ungrouped [below 0.75] |
| Grouped range needs enough groups (200 datasets each at 6, 12, 24 and 48 groups x 10 rows) | `tests/stats/test_bootstrap_grouped.py::test_grouped_coverage_falls_with_fewer_groups` | 88.0%, 91.0%, 93.5%, 94.0% coverage [bands in the test] |
| Sign-flip p-values are uniform with no true gap (2,000 datasets each) | `tests/stats/test_permutation.py::test_p_value_uniform_under_null` | normal gaps: KS p 0.60, rejection rate 0.058; skewed gaps: KS p 0.52, rate 0.056 [KS p > 0.01, rate 0.035 to 0.065] |
| Grouped sign-flip test is calibrated with group effects (500 datasets) | `tests/stats/test_permutation.py::test_grouped_null_calibrated_where_ungrouped_is_not` | rejection at 0.05: grouped 0.052 [0.02 to 0.09], ungrouped 0.552 [above 0.30] |
| Benjamini-Hochberg keeps the false discovery rate (2,000 families of 20 metrics, 14 without a gap) | `tests/stats/test_multitest.py::test_bh_controls_false_discovery_rate_and_holm_family_wise_error` | BH 0.033 [at most 0.045], unadjusted 0.105; Holm any false win 0.041 [at most 0.062] |
| Noise comparison: gap at 0.9 x noise is "within data noise" (1,000 datasets each) | `tests/stats/test_noise.py::test_simulation_*_gap_below_noise_is_within` | 99.6% Spearman-Brown, 99.9% error metric [at least 95%] |
| Noise comparison: gap equal to the noise is rarely "beyond" | `tests/stats/test_noise.py::test_simulation_gap_equal_to_noise_is_rarely_beyond` | 2.3% Spearman-Brown, 3.5% error metric [at most 6%] |
| Noise comparison: gap at 3 x noise is "beyond data noise" | `tests/stats/test_noise.py::test_simulation_power_gap_three_times_noise` | 100% for both [at least 90%] |
| Harness plants the gap and the noise it promises | `tests/test_simulate.py` | mean gap within 4 standard errors; measured noise within 2% (20,000 perturbations) |

### Power

`tests/validation/test_power.py` runs the whole comparison chain (`read_pair`, signed gap,
sign-flip test with 1,000 patterns, adjustment, verdict; helper `tests/validation/_pipeline.py`)
on 500 simulated datasets per scenario. A dataset counts as a detection when the verdict names the
truly better model ("A better" for a positive planted gap, "B better" for a negative one). The
expected rate is the power of the two-sided level-0.05 paired t-test: with `n` perturbations, gap
`g` and spread `sd`, the t statistic is noncentral t with `n - 1` degrees of freedom and
noncentrality `g * sqrt(n) / sd`. Spread `sd = 0.1` throughout; metric `pearson_delta` unless
stated.

| Scenario | Measured | Expected (paired t) | Asserted |
|---|---|---|---|
| Large gap: n = 50, gap 0.06 | 0.986 detected, 0 wrong winner | 0.986 | at least 0.9, never the wrong winner |
| n = 50, gap 0.04 | 0.768 | 0.792 | within 0.06 of expected |
| n = 100, gap 0.025 | 0.712 | 0.697 | within 0.06 of expected |
| n = 30, gap 0.05 | 0.752 | 0.754 | within 0.06 of expected |
| n = 50, gap 0.01 / 0.02 / 0.04 / 0.08 | 0.100 / 0.290 / 0.768 / 1.000 | 0.107 / 0.284 / 0.792 / 1.000 | non-decreasing, first below 0.3, last above 0.95 |
| Negative gap -0.06, n = 50 | 0.990 "B better", 0 "A better" | 0.986 | at least 0.9, never "A better" |
| `mae` (lower is better), gap 0.06, n = 50 | 0.992 "A better" | 0.986 | at least 0.9 |
| 6 metrics, n = 60, gap 0.06 in `pearson_delta`, `roc_auc`, `mae`, none in `pr_auc`, `discrimination_score_l1`, `mse` | BH: 0.990, 0.996, 0.992 detected; 0.046, 0.040, 0.038 wins without a gap. Holm: 0.982, 0.986, 0.988; 0.012, 0.020, 0.018 | | gap metrics at least 0.9, others below 0.08, each under BH and Holm |
| 12 groups x 10 perturbations, group sd 0.03, gap 0.12, grouped test | 1.000 | | at least 0.9 |
| Large gap with 20% of scores missing (about 32 of 50 perturbations usable) | 0.898 | 0.908 (n = 32) | at least 0.85 |

### Calibration

`tests/validation/test_calibration.py` runs the same chain (sign-flip test with 1,000 patterns)
on simulated datasets with no true gap (planted gap 0, spread `sd = 0.1`) and counts the false
wins. The verdict comes from a two-sided test at level 0.05, so with no true gap the nominal rate
of any false win ("A better" or "B better") is 0.05; that is the false-positive rate bounded by
[0.03, 0.07]. A false "A better" alone has nominal rate 0.025 (half of it) and is checked
separately, as is "B better", with the band [0.012, 0.040]. Seeds are fixed and differ between
scenarios, so no two scenarios share a dataset. The Monte Carlo standard error of a 0.05 rate is
0.007 with 1,000 datasets and 0.005 with 2,000. Metric `pearson_delta` unless stated.

| Scenario | Datasets | Measured | Asserted |
|---|---|---|---|
| n = 50 (the item's verify step) | 2,000 | any win 0.0475; "A better" 0.0240, "B better" 0.0235 | any win 0.03 to 0.07; each side 0.012 to 0.040 |
| `mae` (lower is better), n = 50 | 1,000 | any win 0.045 ("A better" 0.021, "B better" 0.024) | 0.03 to 0.07 |
| Small sample, n = 12 (1,000 of 4,096 sign patterns sampled) | 1,000 | any win 0.059 ("A better" 0.034, "B better" 0.025) | 0.03 to 0.07 |
| 12 groups x 8 perturbations, group sd 0.05, grouped test | 1,000 | any win 0.056 | 0.025 to 0.075 (only 12 units, so more slack) |
| Same datasets, groups ignored | 1,000 | any win 0.222 | above 0.15 (ignoring donors produces false wins) |
| 6 metrics (as in the power check), n = 60, none with a gap | 1,000 | any win on any metric: BH 0.048, Holm 0.047; per metric 0.004 to 0.013 under both | family at most 0.07 under each; each metric below 0.03 |
| n = 50 with 20% of scores missing | 1,000 | any win 0.050 ("A better" 0.028, "B better" 0.022) | 0.03 to 0.07 |

With independent metrics and nothing real, BH and Holm both keep the chance of at least one false
win across the family at 0.05, which is what the several-metrics row checks.

### Property-based checks

`tests/validation/test_properties.py` checks rules that must hold for every dataset, not only on
average. hypothesis generates the datasets: model A and B scores for 1 to 30 perturbations and 1
to 4 metrics, rounded to 3 decimals so that exact ties occur, with B drawn independently of A or
close to it, an optional offset that gives A a real advantage, and optional missing values, group
labels (1 to 6 groups) and ceiling. Each property runs on 200 generated datasets (a meta-test
enforces at least 200; generation is derandomized, so every run uses the same datasets). Any
failure is shrunk to a minimal dataset. The chain is the public functions on raw arrays:
`signed_gap`, `bootstrap_mean` and `sign_flip_test` with the same seed, `adjust_pvalues`,
`verdicts`, and `noise_comparison` when there is a ceiling (300 resamples and 300 sign patterns).

| Property | What must hold |
|---|---|
| Swap A and B: gap and range | The gap changes sign exactly; the range is mirrored (new low = -old high, new high = -old low); `n` is unchanged. |
| Swap A and B: test and verdict | Raw and adjusted p-values are unchanged; "A better" and "B better" trade places, "no clear difference" stays. |
| Swap A and B: noise comparison | Noise, excess, its lower end and the noise label are unchanged; only the gap changes sign. |
| All ties in a metric | A = B on every perturbation gives gap 0, range [0, 0] (with 2 or more perturbations), p = 1, "no clear difference", and never "beyond data noise". |
| Some ties | Rows with A = B never produce NaN, an error or a warning. |
| Extra tied rows | Adding k perturbations with A = B leaves the exact p-value unchanged (a zero gap flips to itself) and shrinks the gap by n / (n + k). |
| One perturbation | With one perturbation, or one non-missing row in a metric, the gap is that row's gap, there is no range, p = 1, "no clear difference", and the noise label is "not available" with the reason stated. |
| Missing values stay in their metric | NaN in one metric leaves the other metrics' gap, range, `n` and raw p-value bit-identical. |
| Missing rows = deleted rows | For a metric, NaN rows give the same gap, `n` and exact p-value as deleting those rows. |
| Metric with no data | An all-missing metric has NaN gap, range and p, "no clear difference", and is left out of the multiple-testing family (the others' adjusted p-values are those computed without it). |
| Row order | Shuffling the perturbations (with their ceiling and group) leaves the gap, the exact p-value, the verdicts and the point noise quantities unchanged. A separate test shows that shuffled input tables give identical arrays from `read_pair`, hence identical results for the same seed. |
| Scale | Multiplying a metric's scores by k > 0 multiplies gap and range by k and leaves p and the verdict unchanged. |
| Shift | Adding the same constant to A and B of a metric leaves gap, range, p and verdict unchanged. |
| Direction | Flipping a metric between higher-is-better and lower-is-better gives exactly the result of swapping A and B for that metric: gap negated, p unchanged, verdict mirrored. |
| Sanity ranges | low <= gap <= high; 0 < p <= 1 (at least 2 / 2^U exact, 1 / (n_perm + 1) Monte Carlo); raw p <= adjusted p <= 1; a win only when adjusted p <= alpha, on the side of the gap; every label is one of the allowed ones, and "beyond data noise" exactly when the lower end of the excess is above 0. |
| One group per row | Grouped results with every row its own group (labels sorting in row order) are identical to the ungrouped ones. |
| All rows in one group | No range, p = 1, "no clear difference", and the noise label "not available". |
