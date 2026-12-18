# Changelog

All notable changes to perturbstats are listed here. The layout follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-18

First release. It is prepared but not yet published on PyPI; install it from a clone (see
README.md, "Install").

### Added

- Comparison of two models' cell-eval score tables, metric by metric:
  - the gap: the mean over perturbations of A's score minus B's, signed so that positive means A
    is better, also for error metrics where lower is better;
  - a 95% range from a paired bootstrap over perturbations (the same perturbations are resampled
    for A and B), seeded;
  - grouped resampling: with a group such as donor, whole groups are resampled together, in the
    bootstrap and in the test;
  - a paired sign-flip test with a two-sided p-value;
  - p-values adjusted across metrics, Benjamini-Hochberg by default and Holm as an option;
  - a verdict per metric: "A better", "B better" or "no clear difference".
- Noise comparison: each gap is compared with cell-eval's real-versus-real ceiling (one half of
  the real data scored against the other half) and labelled "beyond data noise" or "within data
  noise". The definition and decision rule are in docs/methods.md.
- cell-eval input handling: readers for the per-perturbation `results.csv` of each model (rows
  paired by perturbation id, not by position), for the ceiling's `ceiling_results.csv`, and for
  an optional group per perturbation (a column in the score tables or a separate CSV file). The
  layout was checked against cell-eval 0.8.2 (docs/cell-eval-schema.md).
- A direction (higher or lower is better) for every cell-eval metric, with an override per
  metric. Run-level metrics and count columns are listed as not compared.
- Outputs: a table (`table.csv`, one row per metric), a Markdown summary (`summary.md`) and a
  forest plot (`forest.png`: gap with 95% range per metric, noise band shaded, verdict marked).
- Python API: `perturbstats.compare(...)` returns a result with `.table`, `.to_markdown()` and
  `.plot()`.
- Command line: `perturbstats compare A B --out DIR` with `--ceiling`, `--group-col`, `--groups`,
  `--direction`, `--method` and more (docs/cli.md); `perturbstats --version`;
  `python -m perturbstats` works the same.
- Simulation and validation: `perturbstats.simulate_scores` writes score tables with a planted
  gap, planted noise and optional groups. The test suite uses it for coverage, power and
  calibration checks of the ranges, the test, the adjustment and the noise comparison, and for
  property-based checks with hypothesis (for example, swapping A and B flips the gap and mirrors
  the verdict). Results are in docs/validation.md.
- Documentation: README with a quickstart that needs no data download, and an mkdocs site with
  methods, validation, the cell-eval file layout, the command line and an API reference.
- Showcase results (README, "Showcase results"; files under `showcase/`, not part of the
  package):
  - Norman et al. 2019 with GEARS, 97 held-out perturbations, 23 metrics. Against the
    mean-response baseline GEARS is better on 9 metrics, the baseline on 6, no clear difference
    on 8; 3 wins hold up (3 for GEARS, 0 for the baseline). Against the linear baseline GEARS is
    better on 4, the baseline on 11, no clear difference on 8; 2 wins hold up (1 for GEARS, 1
    for the baseline).
  - Parse 10M PBMC cytokine atlas with CPA, whole donors held out, resampling grouped by donor
    (12 groups), 23 metrics. Against the linear baseline CPA is better on 0 metrics, the baseline
    on 23, no clear difference on 0; 9 wins hold up (0 for CPA, 9 for the baseline). Against the
    mean-response baseline CPA is better on 5, the baseline on 11, no clear difference on 7; 4
    wins hold up (1 for CPA, 3 for the baseline).
- Colab notebooks (`notebooks/norman_gears.ipynb`, `notebooks/parse_cpa.ipynb`) that download
  the data, train the model, fit both baselines, score them with cell-eval (with the ceiling) and
  return one zip of score tables. Each has a smoke-test mode that runs on CPU on tiny data.

### Notes

- Known limitations are listed in README.md ("Limitations", under "Showcase results") and in
  docs/methods.md (section 7).
- The Parse cytokine data is licensed CC BY-NC 4.0 (non-commercial). It is not part of the
  repository or the package.
