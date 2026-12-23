# perturbstats

[![CI](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml/badge.svg)](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/perturbstats.svg)](https://pypi.org/project/perturbstats/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25548393.svg)](https://doi.org/10.5281/zenodo.25548393)

<!-- --8<-- [start:intro] -->
**What it is.** perturbstats is a small Python library and command-line tool for people who
build models that predict how cells respond to a treatment, such as a drug, a CRISPR edit or a
cytokine. Give it the scores two of those models got on the same experiment and it tells you
whether the better-looking model is really better, or only ahead by an amount that could be
chance.

**The problem.** These models are compared by a table of average scores, and the higher average
is called the winner. That table never says how sure you can be. A model can lead by 0.01 and
lose that lead if the same test had used a different set of treatments. The lead can also be
smaller than the disagreement between two halves of the same real experiment, which no model can
be expected to beat. perturbstats answers one question: **does model A really beat model B on
this dataset, and is the gap bigger than the noise in the data itself?**

**What you need.** The `results.csv` files that cell-eval, Arc Institute's scoring tool for these
models, writes for each model, scored against the same real data. perturbstats reads them
directly, so there is nothing to reformat.

**What you get.** For each metric: the gap between the two models, a range showing how far that
gap could be off, a verdict of "A better", "B better" or "no clear difference" that allows for
the many metrics being compared at once, and a flag for whether the gap is bigger than the noise
in the data itself.

**Not for.** Ranking a leaderboard, tuning a model, or explaining why one model wins.
<!-- --8<-- [end:intro] -->

<!-- --8<-- [start:overview] -->
## What it reports

For each metric:

- **Gap:** the mean over perturbations of A's score minus B's, signed so that positive means A
  is better (also for error metrics, where lower is better).
- **95% range:** from a paired bootstrap over perturbations (the same perturbations are
  resampled for A and B). When you give a group such as donor, whole groups are resampled.
- **Verdict:** "A better", "B better" or "no clear difference", from a sign-flip test, with
  p-values adjusted across metrics (Benjamini-Hochberg by default, Holm as an option).
- **Noise comparison:** "beyond data noise" or "within data noise", against cell-eval's
  real-versus-real ceiling (one half of the real data scored against the other half).

Outputs: a table (CSV, one row per metric), a Markdown summary and a forest plot.

## Install

```bash
pip install perturbstats
```

It needs Python 3.10 or newer and depends on numpy, pandas and matplotlib.

To work on the library itself, install it from a clone instead:

```bash
git clone https://github.com/NEESK1S/perturbstats.git
cd perturbstats
pip install -e .
```

## Quickstart

This needs no data download. The first line writes a small simulated set of score tables in
cell-eval's layout; replace them with your own cell-eval output.

<!-- quickstart:python -->
```python
import perturbstats as ps

ps.simulate_scores(100, gap=0.05, seed=1).write("demo")  # stand-in for your cell-eval output
res = ps.compare(
    "demo/modelA/results.csv", "demo/modelB/results.csv", ceiling="demo/real/ceiling_results.csv"
)
print(res.to_markdown())
res.plot().savefig("forest.png")
```

The same from the command line:

<!-- quickstart:bash -->
```bash
perturbstats compare demo/modelA/results.csv demo/modelB/results.csv \
  --ceiling demo/real/ceiling_results.csv --out report/
```

This writes `report/table.csv`, `report/summary.md` and `report/forest.png`.

An excerpt of the summary it prints:

<!-- quickstart:output -->
```text
| Metric | Gap (A − B, positive = A better) | 95% range | Adjusted p | Verdict | Noise comparison |
|---|---:|---|---:|---|---|
| `pearson_delta` | +0.0474 | [0.0307, 0.0641] | <0.001 | A better | within data noise (noise 0.1) |
| `mae` | +0.0403 | [0.0198, 0.0607] | <0.001 | A better | within data noise (noise 0.1) |
```

Here A wins on both metrics, but both gaps are smaller than the disagreement between two halves
of the (simulated) real data.
<!-- --8<-- [end:overview] -->

## With your own cell-eval output

You need:

- `results.csv` from `cell-eval run`, one for each model. Both must be scored against the same
  real data and the same perturbations. Rows are paired by perturbation id, not by position.
- `ceiling_results.csv` from running cell-eval with `--ceiling`. It is optional, but without it
  there is no noise comparison.
- Optionally, a group for each perturbation, for example the donor: a column in the score
  tables, or a separate CSV file.

The file layout was checked against cell-eval 0.8.2; see
[docs/cell-eval-schema.md](https://github.com/NEESK1S/perturbstats/blob/main/docs/cell-eval-schema.md). Metrics that are one number for the whole
run, or that are not scores (such as counts of significant genes), are listed as not compared.

Cells or perturbations from the same donor are not independent, so with `--group-col donor`
(or `group_col="donor"` in Python; `--groups FILE` / `groups=` for a separate file) whole
donors are resampled together.

## How to read the result

- The verdict says whether the gap is repeatable, after adjusting for testing many metrics.
- The noise comparison says whether the gap is large next to the real data's own disagreement.
- A win "holds up" when the verdict is a win and the gap is also "beyond data noise".
- A win "within data noise" is repeatable but small; treat it as a small difference.
- "no clear difference" means chance cannot be ruled out; it is not proof that the models are equal.
- Definitions and limitations: [docs/methods.md](https://github.com/NEESK1S/perturbstats/blob/main/docs/methods.md).
- How the statistics were checked on simulated data with a known answer:
  [docs/validation.md](https://github.com/NEESK1S/perturbstats/blob/main/docs/validation.md).

## Showcase results

perturbstats was run on two real datasets: a development set (Norman et al. 2019, with GEARS)
and a headline set (the Parse cytokine atlas, with CPA). All training ran in the Colab notebooks
in [notebooks/](https://github.com/NEESK1S/perturbstats/blob/main/notebooks/README.md). Each set's folder under [showcase/](https://github.com/NEESK1S/perturbstats/blob/main/showcase/) holds the
score-table zip written by the notebook, a README with the run's facts, and for each comparison
`table.csv`, `summary.md` and `forest.png`. Model A is always the model (GEARS or CPA) and model
B the baseline, so a positive gap means the model is better. To make the tables and plots again
from the zips:

```bash
python showcase/run_showcase.py norman --zip showcase/norman/norman_scores.zip --out showcase/norman
python showcase/run_showcase.py cytokine --zip showcase/cytokine/parse_scores.zip --out showcase/cytokine
```

### Development set: Norman et al. 2019

GEARS against the mean-response baseline and the linear (additive) baseline on Norman et al.
2019 (K562, CRISPR activation): 97 held-out perturbations (GEARS's `simulation` split, seed 1),
GEARS trained for 20 epochs on a Colab T4, 23 metrics compared. Run facts:
[showcase/norman/README.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/README.md).

![Forest plot: GEARS minus the linear baseline on 23 cell-eval metrics, Norman et al. 2019](https://raw.githubusercontent.com/NEESK1S/perturbstats/main/showcase/norman/gears_vs_linear/forest.png)

<details>
<summary>GEARS vs the mean-response baseline (forest plot)</summary>

![Forest plot: GEARS minus the mean-response baseline on 23 cell-eval metrics, Norman et al. 2019](https://raw.githubusercontent.com/NEESK1S/perturbstats/main/showcase/norman/gears_vs_mean/forest.png)

</details>

Tables and summaries: vs the linear baseline
[table.csv](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/gears_vs_linear/table.csv) and
[summary.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/gears_vs_linear/summary.md); vs the mean-response baseline
[table.csv](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/gears_vs_mean/table.csv) and
[summary.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/gears_vs_mean/summary.md).

Against the mean-response baseline, GEARS is better on 9 of 23 metrics, the baseline on 6, and
there is no clear difference on 8. 3 wins hold up (3 for GEARS, 0 for the baseline): the three
discrimination scores (`discrimination_score_l1`, `discrimination_score_l2`,
`discrimination_score_cosine`), where GEARS scores 0.722 to 0.743 and the baseline 0.503 to
0.507, gaps +0.219 to +0.236. GEARS's other six wins (`de_direction_match`,
`de_spearman_lfc_sig`, `de_sig_genes_recall`, `pearson_delta`, `mse`, `mse_delta`) and all six
of the baseline's wins are within data noise. For example, GEARS is better on `pearson_delta` by
+0.0401 (95% range 0.005 to 0.0766), but the noise on that metric is 0.049. Against the linear
baseline, GEARS is better on 4 of 23 metrics, the baseline on 11, and there is no clear
difference on 8. 2 wins hold up (1 for GEARS, 1 for the baseline): `discrimination_score_l1` for
GEARS (gap +0.0902, 95% range 0.0356 to 0.147, noise 0.00261) and `pearson_delta` for the
linear baseline (gap -0.0858, 95% range -0.117 to -0.0549, noise 0.049). The gap on
`discrimination_score_l2` is beyond data noise in size, but its verdict is no clear difference,
so it is not a win. GEARS's other three wins (the differential-expression scores) and the
baseline's other ten wins are within data noise.

### Headline set: Parse 10M PBMC cytokine atlas

CPA against the same two baselines on the Parse Biosciences 10M PBMC cytokine atlas. Whole
donors were held out: 4 folds of 3 test donors, so each of the 12 donors was predicted once, by
models fitted without any of its cytokine-treated samples. A row is one test donor and one
cytokine: 1,044 rows (12 donors and 87 cytokines), each scored on the pseudobulk profiles of 11
cell types. Resampling is grouped by donor (`--group-col donor`, 12 groups); 23 metrics
compared. Run facts: [showcase/cytokine/README.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/cytokine/README.md).

![Forest plot: CPA minus the linear baseline on 23 cell-eval metrics, Parse cytokine atlas](https://raw.githubusercontent.com/NEESK1S/perturbstats/main/showcase/cytokine/cpa_vs_linear/forest.png)

<details>
<summary>CPA vs the mean-response baseline (forest plot)</summary>

![Forest plot: CPA minus the mean-response baseline on 23 cell-eval metrics, Parse cytokine atlas](https://raw.githubusercontent.com/NEESK1S/perturbstats/main/showcase/cytokine/cpa_vs_mean/forest.png)

</details>

Tables and summaries: vs the linear baseline
[table.csv](https://github.com/NEESK1S/perturbstats/blob/main/showcase/cytokine/cpa_vs_linear/table.csv) and
[summary.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/cytokine/cpa_vs_linear/summary.md); vs the mean-response baseline
[table.csv](https://github.com/NEESK1S/perturbstats/blob/main/showcase/cytokine/cpa_vs_mean/table.csv) and
[summary.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/cytokine/cpa_vs_mean/summary.md).

The additive linear baseline is strong on this set, and CPA ran untuned at package defaults, so
what follows measures that comparison and not CPA's ceiling. Against the linear baseline, CPA is
better on 0 of 23 metrics, the baseline on 23, and there is
no clear difference on 0. 9 wins hold up (0 for CPA, 9 for the baseline): `de_direction_match`,
`de_spearman_lfc_sig`, `roc_auc`, `pearson_delta`, `mse`, `mse_delta` and the three
discrimination scores (`discrimination_score_l1`, `discrimination_score_l2`,
`discrimination_score_cosine`). On `pearson_delta`, for example, CPA averages 0.121 and the
linear baseline 0.644: gap -0.523 (95% range -0.578 to -0.452, noise 0.182). The other 14 wins
(the ten overlap and precision metrics, `de_sig_genes_recall`, `pr_auc`, `mae`, `mae_delta`) are
within data noise: repeatable, but smaller than the disagreement between two halves of the real
data on those metrics. Against the mean-response baseline, CPA is better on 5 of 23 metrics, the
baseline on 11, and there is no clear difference on 7. 4 wins hold up (1 for CPA, 3 for the
baseline): CPA's `discrimination_score_cosine`, by a small gap of +0.0108 (95% range 0.00353 to
0.0192, noise 0.00232), and the baseline's `de_direction_match`, `de_spearman_lfc_sig` and
`mse`. All other wins, on either side, are within data noise.

### Limitations

- One split and one training run per model. The 95% ranges cover which perturbations (and, for
  the cytokine set, which donors) were tested, not the randomness of training or of the split.
- No tuning. GEARS ran its 20 epochs with fixed settings, and CPA ran with the cpa-tools 0.8.8
  package defaults. CPA's own early stopping kept the models of epochs 19, 19, 39 and 149 in
  the 4 folds, and its discrimination scores (0.509, 0.509 and 0.517) are close to those of the
  mean-response baseline (0.506), which predicts the same response for every cytokine: CPA's
  predictions barely tell the cytokines apart. A tuned or longer-trained CPA may do better. The
  showcase shows how perturbstats reads a comparison; it is not a verdict on GEARS or CPA.
- The cytokine set is scored on pseudobulk profiles, not single cells: cell-eval's "cells" of a
  cytokine are a donor's 11 cell-type pseudobulks. Parse describes the atlas as 90 cytokines;
  the pseudobulk files the notebook reads hold 87 plus the PBS control, and the notebook's
  filters removed none of them, but they kept only the 11 cell types that have enough cells in
  nearly every sample. Each fold uses 2,000 genes chosen from the non-test donors only. Scores
  are on responses: from each real profile the mean of the same donor's control (PBS) wells of
  that cell type is subtracted and a common per-donor base added back, and a model's prediction
  is that base plus its predicted response (for CPA, the donor's own PBS wells passed through
  CPA with the cytokine's label, minus the same control mean), with values below 0 set to 0.
  Details: [notebooks/README.md](https://github.com/NEESK1S/perturbstats/blob/main/notebooks/README.md).
- With 12 donors as groups there are 4,096 sign patterns, so the smallest possible two-sided
  p-value is about 0.0005.
- With few donor groups the grouped 95% range is approximate and tends to be a little narrow,
  because the bootstrap sees little of the donor-to-donor spread. In simulation its coverage
  climbs with the number of groups and still falls short of 95% at a dozen, the cytokine set's
  own count; the measured figures are in
  [docs/validation.md](https://github.com/NEESK1S/perturbstats/blob/main/docs/validation.md).
- To fit the free Colab memory, GEARS built its cell graphs when needed, each perturbed cell
  paired with a control cell drawn as GEARS draws it; only that random draw differs from GEARS's
  own run, and no training cells or batches were left out
  ([showcase/norman/README.md](https://github.com/NEESK1S/perturbstats/blob/main/showcase/norman/README.md)).
- The noise comparison rests on cell-eval's real-versus-real ceiling. For the cytokine set
  perturbstats warns that 5 metrics (`de_direction_match`, `de_spearman_lfc_sig`,
  `de_sig_genes_recall`, `pr_auc`, `roc_auc`) have a ceiling for only some rows (511 of 1,044).
  5 cell-eval columns are not compared, because they are one number for the whole run or not
  scores; each summary lists them under "Not compared".

### Data and credits

- Norman et al. 2019 (K562, CRISPR activation); the full reference is under
  [Citing](#citing).
- Parse Biosciences, "10 Million Human PBMCs in a Single Experiment",
  https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/ ,
  licensed CC BY-NC 4.0 (non-commercial). This repository holds no Parse expression data, only
  the download-and-train notebook and the derived score tables. Anyone using the data must
  follow Parse's licence.
- cell-eval, GEARS and CPA: see [Citing](#citing).

## Citing

**perturbstats itself.** Lee P-K. *perturbstats*. Zenodo (2026).
https://doi.org/10.5281/zenodo.25548393 . That DOI always resolves to the newest version;
version 0.1.0 alone is https://doi.org/10.5281/zenodo.25548394 . `CITATION.cff` in the
repository holds the same details in machine-readable form, and GitHub's "Cite this
repository" button reads it.

Please also cite the tools and data it builds on.

**cell-eval.** Its README asks users to cite the State paper:
Adduri AK, Gautam D, Bevilacqua B, et al. "Predicting cellular responses to perturbation across
diverse contexts with State." Cell 189(19):5914-5931.e20 (2026).
https://doi.org/10.1016/j.cell.2026.07.052 . Code: https://github.com/ArcInstitute/cell-eval
(MIT licence).

**Norman et al. 2019 dataset.** Norman TM, Horlbeck MA, Replogle JM, et al. "Exploring genetic
interaction manifolds constructed from rich single-cell phenotypes." Science 365(6455):786-793
(2019). https://doi.org/10.1126/science.aax4438

**Parse cytokine dataset.** Parse Biosciences, "10 Million Human PBMCs in a Single Experiment"
(PBMCs from 12 donors treated with 90 cytokines).
https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/ .
Licensed CC BY-NC 4.0 (non-commercial). This repository does not contain or redistribute the
Parse data, only download scripts and derived score tables. Anyone using the data must follow
Parse's licence.

**Models in the showcase.**

- GEARS: Roohani Y, Huang K, Leskovec J. "Predicting transcriptional outcomes of novel
  multigene perturbations with GEARS." Nat Biotechnol 42(6):927-935 (2024).
  https://doi.org/10.1038/s41587-023-01905-6
- CPA: Lotfollahi M, Klimovskaia Susmelj A, De Donno C, et al. "Predicting cellular responses
  to complex perturbations in high-throughput screens." Mol Syst Biol 19(6):e11517 (2023).
  https://doi.org/10.15252/msb.202211517

**perturbstats.** Po-Kuan Lee. perturbstats (version 0.1.0).
https://github.com/NEESK1S/perturbstats

## Status

v0.1.0 is the first release; [CHANGELOG.md](https://github.com/NEESK1S/perturbstats/blob/main/CHANGELOG.md) says what it holds. Showcase
results on Norman et al. 2019 and on the Parse cytokine atlas are under
[Showcase results](#showcase-results).

## Development

```bash
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy src              # type check (strict)
uv run pytest -q             # tests
uv run pre-commit install    # run the same checks on every commit
```

The documentation site (with the API reference) is built with `uv run mkdocs build --strict`
into `site/`; `uv run mkdocs serve` previews it at http://127.0.0.1:8000 while you edit.

Licence: MIT (see [LICENSE](LICENSE)).
