# Methods

This page says exactly what perturbstats computes when it compares model A with model B on
cell-eval scores. Sections 2 to 4 describe the code in `src/perturbstats/stats/`; section 5
defines the noise comparison (checklist item STAT-05), which is written down here before it is
coded. Formulas are plain text: `mean(x)` is the arithmetic mean, `|x|` the absolute value and
`sign(x)` is +1, 0 or -1.

## 1. What is compared

**Inputs.** Two cell-eval `results.csv` tables, one for model A and one for model B, both
scored against the same real data. Each has one row per perturbation (column `perturbation`)
and one column per metric. perturbstats pairs the two tables by perturbation id, never by row
position (`perturbstats.io.read_pair`). A perturbation that appears in only one table is
dropped, with one warning that gives the counts. Optional inputs:

- cell-eval's ceiling table `ceiling_results.csv` (section 5), aligned to the pair by
  perturbation id and metric name; a missing row or column stays missing and is reported in one
  warning (`perturbstats.io.read_ceiling`);
- a group label per perturbation, for example the donor (section 3).

**Which metrics.** Every metric column has an entry in the registry `perturbstats.METRICS`
(see `docs/cell-eval-schema.md`, section 11) with a direction: `higher` (higher is better,
best value 1), `lower` (lower is better, best value 0) or `none`. A metric is compared when its
direction is `higher` or `lower` and it is not run-level. For cell-eval's `full` profile that
is 23 of the 28 columns. Not compared:

- `de_nsig_counts_real` and `de_nsig_counts_pred` (direction `none`). They count significant
  genes; they are not scores, cell-eval gives them no best value, and the real count is the
  same for both models.
- The three run-level metrics `de_spearman_sig`, `pearson_edistance` and
  `clustering_agreement`. cell-eval computes one number for the whole run and writes it on every
  row. They are not per-perturbation scores: resampling perturbations cannot change them, and a
  per-perturbation paired test on them has no meaning.

Everything below is done for one metric at a time.

## 2. Gap

Symbols, for one metric:

- `a_i`, `b_i`: score of model A and model B on perturbation `i`;
- `s`: the direction sign, `+1` if higher is better, `-1` if lower is better;
- `n`: the number of perturbations where both `a_i` and `b_i` are present (not missing).

```text
d_i = s * (a_i - b_i)          per-perturbation signed gap
D   = mean(d_i)                over the n perturbations with both scores
```

A positive `d_i` or `D` always means A is better, whatever the metric's direction. For example,
for `mae` (lower is better) A = 0.10 and B = 0.12 give `d_i = -1 * (0.10 - 0.12) = +0.02`.
A perturbation with a missing score in either table is left out of this metric only; other
metrics keep it (`perturbstats.stats.signed_gap` returns NaN there and later steps skip NaN).

## 3. 95% range

The range for `D` comes from a **paired bootstrap over perturbations**
(`perturbstats.stats.bootstrap_mean`).

- *What is resampled.* The gap is taken per perturbation first, so each resample uses the same
  perturbations for A and B. A resample draws `n_rows` perturbations with replacement, where
  `n_rows` is the number of paired perturbations (all metrics share the same draws). Its value is
  the mean of the `d_i` it contains, counting a perturbation as often as it was drawn.
- *Missing values.* A resample's mean uses only the drawn rows that have a gap for this metric
  (a weighted mean: `sum(w_i * d_i) / sum(w_i)` over present rows, `w_i` = times drawn). A
  resample that drew no such row has no mean for the metric and is left out of its quantiles.
- *Percentile range.* With `B` resamples (default `n_boot = 10_000`) and level `level` (default
  0.95), the range is

    ```text
    low  = quantile of the B resampled means at (1 - level) / 2      (0.025)
    high = quantile of the B resampled means at 1 - (1 - level) / 2  (0.975)
    ```

    computed by `numpy.nanquantile` with linear interpolation. The same seed (default 0) gives
    bit-identical results.

- *Edge cases.* With fewer than two perturbations with a gap, `low` and `high` are NaN (one
  perturbation cannot show how much the mean varies); the estimate is that single value, or NaN
  if there is none. If every `d_i` is the same number, `low = high = D` exactly.

**Grouped version.** Use it when perturbations are not independent, for example when each row is
one donor-and-cytokine pair and rows of the same donor share that donor's quirks. With `G`
distinct group labels, each resample draws `G` groups with replacement and keeps every row of each
group drawn, so the correlation inside a group stays inside the resample; resampling single rows
would make the range too narrow. The estimate is still the plain mean over rows, so larger groups
weigh more. A metric needs gap values in at least two groups for a range, otherwise the range is
NaN. With fewer than about 10 groups the percentile range is only approximate and tends to be too
narrow.

## 4. Test and verdict

**Sign-flip test** (`perturbstats.stats.sign_flip_test`).

- *Null hypothesis:* the gap of each unit (a perturbation, or a whole group) is symmetrically
  distributed around zero, independently across units. In words: A and B are equally good, so
  swapping their labels for one unit, which flips the sign of its gap, gives an equally likely
  dataset. No normal distribution is assumed.
- *Statistic:* `T = D`, the mean gap. With `U` units, let `S_u` be the sum of the gaps of unit
  `u` (0 if it has none) and `t` a pattern of `U` signs (+1 or -1). Then
  `T* = sum(t_u * S_u) / n`. The same sign patterns are used for every metric.
- *Exact enumeration:* when `2^U <= n_perm` (default `n_perm = 10_000`, so `U <= 13`), all
  `2^U` patterns are used and

    ```text
    p = #{patterns with |T*| >= |T|} / 2^U
    ```

    The observed pattern and its mirror image both count, so the smallest possible p is
    `2 / 2^U`. At least 6 units are needed to get below 0.05 (`2 / 64 = 0.031`); 5 units give at
    best `2 / 32 = 0.0625`.

- *Monte Carlo:* otherwise `n_perm` random patterns are drawn and

    ```text
    p = (1 + #{random patterns with |T*| >= |T|}) / (n_perm + 1)
    ```

    This add-one rule counts the observed data as one of the patterns, so p is never 0 (smallest
    value `1 / (n_perm + 1)`, about 0.0001 by default) and is a valid p-value. Ties `|T*| = |T|`
    count as at least as extreme, with a tiny tolerance for rounding.

- *Groups:* with group labels, a unit is a whole group and all its rows flip sign together (for
  the same reason the grouped bootstrap draws whole groups). Then `U` is the number of groups, so
  few groups mean coarse p-values: 4 groups give at best `2 / 16 = 0.125`.
- *Edge cases:* no gap value gives p = NaN; data in a single unit give p = 1; all gaps zero give
  p = 1.

**Adjustment across metrics** (`perturbstats.stats.adjust_pvalues`). Testing many metrics makes
some come out small by chance, so p-values are adjusted. Let `m` be the number of metrics with a
p-value (NaN p-values are left out of the family) and `p_(1) <= ... <= p_(m)` the sorted
p-values with rank `j`.

```text
Benjamini-Hochberg (default):  adjusted p_(i) = min over j >= i of (m / j) * p_(j)
Holm (option):                 adjusted p_(i) = max over j <= i of (m - j + 1) * p_(j)
both capped at 1
```

Benjamini-Hochberg controls the false discovery rate (among reported wins, at most a share
`alpha` is expected to be false); Holm controls the chance of even one false win and suits a
decision that rests on a single metric. Results match statsmodels' `fdr_bh` and `holm`.

**Verdict** (`perturbstats.stats.verdicts`), with level `alpha` (default 0.05):

```text
"A better"             if adjusted p <= alpha and D > 0
"B better"             if adjusted p <= alpha and D < 0
"no clear difference"  otherwise (also for a NaN p-value, a NaN gap or D = 0)
```

The comparison is `<=`, as in statsmodels. Because of the smallest possible p above, a metric
with 5 or fewer units can never be a win at 0.05, however large its gap.

## 5. Noise comparison

**Why.** SPEC section 1 warns that a model can win by a gap "smaller than the difference between
two halves of the same real experiment". cell-eval's ceiling run measures exactly that
difference. It splits each perturbation's real cells (and the control's) into two disjoint
halves and scores one half against the other with the same metrics. `ceiling_results.csv` holds
one raw half-versus-half score per perturbation and metric (`docs/cell-eval-schema.md`, sections
5, 6 and 9). If the two halves agreed perfectly, the score would be the metric's best value: 1
for the higher-is-better metrics, 0 for the error metrics. How far the half-versus-half score
falls short of the best value is the data noise in that metric's own units. It is the yardstick
the gap is compared with.

**Symbols**, for one metric:

- `n`: number of perturbations; `d_i` and `D` as in section 2;
- `best`: the metric's best value from the registry (1 or 0);
- `c_i`: ceiling score of perturbation `i` (from `ceiling_results.csv`);
- `c`: the mean of the `c_i`; `u_i`, `u`, `C`, `N`, `E`, `L` are defined below.

**Definition.**

1. Self-disagreement per perturbation: `u_i = |best - c_i|`.
2. Mean self-disagreement at half depth: `u = mean(u_i)` over the perturbations that have a
   ceiling value.
3. Noise `N`, in two cases:
    - *Metrics cell-eval corrects with the Spearman-Brown formula* (registry flag
      `spearman_brown`; 20 metrics, all with best = 1, of which 19 are compared because
      `de_spearman_sig` is run-level). cell-eval's own aggregate ceiling is `C = 2*c / (1 + c)`,
      which estimates the agreement two replicates of the experiment would show if each had the
      full number of cells (the halves have only half). The noise is the shortfall of that ceiling: `N = 1 - C = (1 - c) / (1 + c)`. When every `c_i <= 1` this
      equals `u / (2 - u)`. As in cell-eval, this needs `c > 0`; otherwise the metric has no
      noise estimate. Column `noise_basis` = "full depth (Spearman-Brown)".
    - *Other compared metrics that have a best value* (the error metrics `mse`, `mae`,
      `mse_delta`, `mae_delta`, best = 0). cell-eval gives no depth correction, so `N = u`, the
      raw half-versus-half error. Each half has only half the cells, so this overstates the noise
      at full depth; the comparison is therefore conservative for these metrics (it calls more
      gaps "within data noise"). Column `noise_basis` = "half depth (uncorrected)".
4. Excess: `E = |D| - N`.
5. Decision rule, described after the formula block.

```text
u_i = |best - c_i|
u   = mean(u_i)                       over perturbations with a ceiling value
c   = mean(c_i)                       over the same perturbations

Spearman-Brown metrics (best = 1), needs c > 0:
  C = 2*c / (1 + c)
  N = 1 - C = (1 - c) / (1 + c)       (= u / (2 - u) when every c_i <= 1)
Error metrics (best = 0):
  N = u

E   = |D| - N
E_r = sign(D) * D_r - N_r             one value per bootstrap resample r
L   = quantile of the E_r at (1 - level) / 2      (0.025 for level 0.95)

label = "beyond data noise"   if L > 0
        "within data noise"   otherwise
```

*Decision rule in detail.* The uncertainty of `E` is assessed with the same paired bootstrap as
the range (section 3): resampling perturbations (or whole groups) and recomputing **both** the
gap and the noise from the same resampled perturbations. In resample `r`:

- `D_r` = mean of the resampled `d_i`;
- `N_r` = the noise from steps 1 to 3 on the resampled `c_i`;
- `E_r = sign(D) * D_r - N_r`. Here `sign(D)` is the sign of the **observed** gap, so a resample
  in which the gap changes side counts against it.

A resample in which the noise cannot be computed (a Spearman-Brown metric with resampled
`c <= 0`, or a resample that drew no perturbation with a ceiling value), or in which the gap
cannot be computed (it drew no perturbation with both model scores), counts as
`E_r = minus infinity`: whatever cannot be assessed counts against "beyond data noise". `L` is the `(1 - level) / 2` quantile of the `E_r` (2.5% at the default
level 0.95), with the same linear interpolation as the range; if either value it interpolates
between is minus infinity, `L` is minus infinity. The metric is labelled **"beyond data noise"**
if `L > 0`, and **"within data noise"** otherwise. In words: "beyond data noise" means we are
confident, at the same level as the 95% range, that the gap is larger than the disagreement
between two halves of the real data. (If `D` is exactly 0, then `sign(D) = 0`, `E_r = -N_r`,
and the label is "within data noise" whenever the noise is not negative.)

6. **No usable ceiling.** The label is "not available", with the reason stated, when: there is
   no ceiling file; the metric is missing from it or all its ceiling values are NaN; step 3 gives
   no noise estimate (Spearman-Brown metric with `c <= 0`); or fewer than 2 perturbations (or,
   with groups, fewer than 2 groups) have a ceiling value; or fewer than 2 perturbations (or
   groups) have a gap, in which case the gap has no range either (section 3). Nothing is guessed
   (SPEC section 9).
7. **Perturbations used.** `D` uses the perturbations with both model scores; the noise uses the
   perturbations with a ceiling value. Resamples are drawn over all paired perturbations, and each
   quantity uses the rows it has, by the same weighted-mean rule as section 3. The report states
   how many perturbations entered the gap and how many entered the noise.
8. **Forest plot.** The shaded noise band is the interval from `-N` to `+N` around zero.

**Consistency with cell-eval.** For a Spearman-Brown metric, `1 - N` equals cell-eval's own value
in `agg_ceiling_results.csv`. Checked on the test fixtures (`tests/fixtures/cell_eval/real/`,
24 perturbations):

| Metric | `c` = mean of `ceiling_results.csv` | `C = 2c / (1 + c)` | `N = 1 - C` | `agg_ceiling_results.csv` |
|---|---|---|---|---|
| `overlap_at_N` | 0.7523 | 0.8586 | 0.1414 | 0.8586 |
| `pearson_delta` | 0.8275 | 0.9056 | 0.0944 | 0.9056 |
| `pr_auc` | 0.8431 | 0.9149 | 0.0851 | 0.9149 |

(The unrounded `1 - N` and the file value agree to within 2.3e-16.) For the error metrics
cell-eval writes NaN in `agg_ceiling_results.csv`, so there is nothing to match.

### Worked example 1: `pearson_delta`, beyond data noise

`pearson_delta` is higher-is-better (`s = +1`), best = 1, Spearman-Brown: yes. Four
perturbations P1 to P4:

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| A `a_i` | 0.80 | 0.70 | 0.90 | 0.60 |
| B `b_i` | 0.45 | 0.38 | 0.52 | 0.25 |
| ceiling `c_i` | 0.80 | 0.90 | 0.70 | 0.80 |

```text
d_i = +1 * (a_i - b_i)       = 0.35, 0.32, 0.38, 0.35
D   = (0.35 + 0.32 + 0.38 + 0.35) / 4 = 1.40 / 4 = 0.35          (A better)
u_i = |1 - c_i|              = 0.2, 0.1, 0.3, 0.2      so u = 0.2
c   = (0.80 + 0.90 + 0.70 + 0.80) / 4 = 0.8
C   = 2 * 0.8 / (1 + 0.8) = 1.6 / 1.8 = 0.8889
N   = 1 - C = 0.2 / 1.8 = 0.1111         (check: u / (2 - u) = 0.2 / 1.8)
E   = |D| - N = 0.35 - 0.1111 = 0.2389
```

The label does not depend on the random seed. In any resample, `D_r` is a mean of drawn `d_i`,
so `D_r >= 0.32` (the smallest `d_i`). The noise is largest when the resampled `c` is smallest,
which happens if only P3 is drawn: `c = 0.7`, `N_r = 0.3 / 1.7 = 0.1765`. So `N_r <= 0.1765` and

```text
E_r = sign(D) * D_r - N_r >= 0.32 - 0.1765 = 0.1435 > 0      in every resample
```

Every `E_r` is positive, so `L > 0`: **"beyond data noise"**. (Going through all
`4^4 = 256` equally likely resamples gives a smallest `E_r` of 0.2035; the bound above is
looser but already enough.)

### Worked example 2: `mae`, within data noise

`mae` is lower-is-better (`s = -1`), best = 0, Spearman-Brown: no. Same four perturbations:

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| A `a_i` | 0.10 | 0.12 | 0.09 | 0.11 |
| B `b_i` | 0.12 | 0.13 | 0.11 | 0.12 |
| ceiling `c_i` | 0.05 | 0.04 | 0.06 | 0.05 |

```text
a_i - b_i                    = -0.02, -0.01, -0.02, -0.01
d_i = -1 * (a_i - b_i)       =  0.02,  0.01,  0.02,  0.01
D   = (0.02 + 0.01 + 0.02 + 0.01) / 4 = 0.06 / 4 = 0.015          (A better)
u_i = |0 - c_i| = c_i        = 0.05, 0.04, 0.06, 0.05
N   = u = 0.20 / 4 = 0.05                (half depth, uncorrected)
E   = |D| - N = 0.015 - 0.05 = -0.035
```

In any resample `D_r <= 0.02` (the largest `d_i`) and `N_r >= 0.04` (the smallest `c_i`), so

```text
E_r = sign(D) * D_r - N_r <= 0.02 - 0.04 = -0.02 < 0         in every resample
```

so `L < 0`: **"within data noise"**. In words: A's error is lower than B's by 0.015, but two halves
of the real data differ by 0.05 on the same scale.

**These numbers are a specification.** The implementation must reproduce `D`, `N` and `E` of
both examples exactly (to rounding: D = 0.35, N = 0.1111, E = 0.2389 and D = 0.015, N = 0.05,
E = -0.035), and the labels "beyond data noise" and "within data noise", for any seed. The next
checklist item tests this.

## 6. Reading the results together

The verdict (section 4) asks whether the gap is real and repeatable; the noise comparison
(section 5) asks whether it is large compared with the real data's own disagreement.

| | beyond data noise | within data noise |
|---|---|---|
| **Verdict is a win** ("A better" or "B better") | The win **holds up**: it is repeatable and larger than the disagreement between two halves of the real data. | The win is repeatable, but smaller than the disagreement between two halves of the real data; treat it as a small difference. |
| **"no clear difference"** | The gap looks large next to the data noise, but the test cannot rule out chance (often too few perturbations or groups); collect more before claiming a win. | No evidence of a difference, and any gap is small next to the data noise. |

"Holds up" means exactly: a win that is also "beyond data noise". When the noise label is
"not available", only the verdict can be read.

## 7. Limitations

- **The noise comparison is a yardstick of size, not a second significance test.** Much of the
  real-data noise affects both models' scores alike and cancels in the paired gap. So a gap
  "within data noise" can still be a real, repeatable difference (that is what the verdict
  assesses); it is just smaller than the disagreement between two halves of the real data.
- **One split.** The ceiling comes from one random split (one seed) of the real data. Another
  seed gives somewhat different `c_i`; cell-eval offers no average over splits.
- **Error metrics are measured at half depth.** For `mse`, `mae`, `mse_delta` and `mae_delta`
  the noise is the raw half-versus-half error. Each half has half the cells, so the noise is
  overstated and more gaps are called "within data noise" than at full depth.
- **The depth correction is cell-eval's and works on the mean.** The Spearman-Brown correction
  is applied to the mean ceiling `c`, not to each perturbation, exactly as cell-eval does it.
  cell-eval gives no corrected per-perturbation ceiling.
- **Units of resampling.** The bootstrap and the test treat perturbations (or groups) as the
  independent units. Noise shared by all perturbations is not captured by resampling; for
  example, all perturbations are compared with the same control cells.
- **Few units.** With few perturbations or few groups, percentile ranges are approximate (and
  tend to be too narrow), and the smallest achievable p-value is limited (`2 / 2^U` with `U`
  units), so a win may be impossible.
- **Not compared:** the three run-level metrics (`de_spearman_sig`, `pearson_edistance`,
  `clustering_agreement`) and the count columns `de_nsig_counts_real` and `de_nsig_counts_pred`.
- **cell-eval output only.** v0.1 reads cell-eval's tables; it does not see cells or genes, so
  it inherits every choice cell-eval made (normalisation, DE test, thresholds).

## 8. What compare() does

`perturbstats.compare(a, b, ceiling=..., ...)` runs sections 1 to 5 for every metric and returns
a result with `.table`, `.skipped`, `.settings`, `.to_markdown()` and `.plot()`.

- **Which metrics.** A metric is compared when its direction is `higher` or `lower` and it is not
  run-level (section 1). The others go to `result.skipped` with the reason in plain words. A
  direction override (`directions={...}`) can make an unknown column comparable; such a metric
  has no best value, so its noise comparison is "not available".
- **Order of steps, per metric:** signed gap (section 2), bootstrap range (section 3), sign-flip
  p-value (section 4), noise comparison when a ceiling file is given (section 5). Then the
  p-values of all compared metrics are adjusted together (a metric without a p-value stays out of
  the family) and turned into verdicts.
- **One seed for every metric.** Each metric is computed on its own with the same `seed`. So a
  metric's gap, range, p-value and noise label do not depend on which other metrics the file has
  or in what order; only the adjusted p-value and the verdict do, because they depend on the
  family of metrics. The range and the noise comparison also use the same resamples.
- **Table columns**, one row per compared metric in file order: `metric`, `direction`, `n`,
  `mean_a`, `mean_b` (raw means in the metric's units), `gap`, `gap_low`, `gap_high`, `p_value`,
  `p_adjusted`, `verdict`, `noise`, `noise_basis`, `excess`, `excess_low`, `noise_label`,
  `noise_reason` (empty when a label was produced), `n_ceiling`, `n_groups` (empty when not
  grouped).

## 9. Reading the forest plot

`result.plot()` (and `forest.png` from the command line) draws one row per compared metric, in
table order, each on its own x scale because the metrics' units differ.

- **Point and line:** the gap (positive = A better) and its range at the chosen level. The
  legend names the level, for example "95% range".
- **Dashed line at 0:** no difference. A range that crosses it is not a clear win.
- **Gray band from -noise to +noise:** the data noise `N` of section 5. A gap whose range lies
  inside the band is no larger than the disagreement between two halves of the real data. The
  x scale always includes the whole band, so a gap far inside the noise looks small. There is no
  band when the noise is "not available" or 0. The band is the estimated noise only. The label
  at the right also counts how uncertain that estimate is (section 5 resamples the gap and the
  noise together), so a range that sits just outside the band can still be labelled
  "within data noise" when the ceiling scores vary a lot from one perturbation to the next.
- **Marker:** "A better" is a filled blue circle, "B better" a filled orange square, "no clear
  difference" a hollow gray circle. Shape and fill differ, not only colour, so the plot also
  reads in grayscale.
- **Text at the right:** the verdict, and below it the noise label ("beyond data noise",
  "within data noise", or that the noise is not available).
