# perturbstats

[![CI](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml/badge.svg)](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml)

<!-- --8<-- [start:intro] -->
**What it is.** perturbstats is a small Python library and command-line tool. It reads the score
tables that cell-eval writes for two models and tells you whether model A really beats model B,
metric by metric.

**Why.** Models that predict how cells respond to a perturbation are ranked by average cell-eval
scores. Those rankings rarely say how sure we can be. A model can "win" by 0.01, and the gap can
be smaller than the difference between two halves of the same real experiment. perturbstats
answers one question: **does model A really beat model B on this dataset, and is the gap bigger
than the noise in the data itself?**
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

v0.1 is not released yet, and the package is not on PyPI. Install it from a clone:

```bash
git clone https://github.com/NEESK1S/perturbstats.git
cd perturbstats
pip install -e .
```

It needs Python 3.10 or newer and depends on numpy, pandas and matplotlib.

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
[docs/cell-eval-schema.md](docs/cell-eval-schema.md). Metrics that are one number for the whole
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
- Definitions and limitations: [docs/methods.md](docs/methods.md).
- How the statistics were checked on simulated data with a known answer:
  [docs/validation.md](docs/validation.md).

## Citing

If you use perturbstats, please also cite the tools and data it builds on.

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

**Models in the planned showcase.**

- GEARS: Roohani Y, Huang K, Leskovec J. "Predicting transcriptional outcomes of novel
  multigene perturbations with GEARS." Nat Biotechnol 42(6):927-935 (2024).
  https://doi.org/10.1038/s41587-023-01905-6
- CPA: Lotfollahi M, Klimovskaia Susmelj A, De Donno C, et al. "Predicting cellular responses
  to complex perturbations in high-throughput screens." Mol Syst Biol 19(6):e11517 (2023).
  https://doi.org/10.15252/msb.202211517

**perturbstats.** Po-Kuan Lee. perturbstats (version 0.1, under development).
https://github.com/NEESK1S/perturbstats

## Status

Under development; v0.1 is not released. Showcase results on Norman et al. 2019 and on the Parse
cytokine atlas will be added here.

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
