# perturbstats: specification

Owner: Jimmy (Po-Kuan Lee). Licence: MIT. Language: Python (3.10+). Status: v0.1 spec, agreed Dec 9, 2026.

## 1. Why this exists

There are now dozens of public models that predict how cells respond to a perturbation (a gene knockout or activation, a drug, a cytokine). Papers and leaderboards rank them by average scores from tools such as Arc Institute's cell-eval. Those rankings rarely say how sure we can be. A model can "win" by 0.01 on one dataset and the gap can be smaller than the difference between two halves of the same real experiment.

perturbstats answers one question for a model builder: **does model A really beat model B on this dataset, and is the gap bigger than the noise in the data itself?**

## 2. Who it is for (v0.1)

Model builders who already run cell-eval and want to compare their model against a baseline or a rival model. Benchmark organisers and biologists choosing a model are later audiences, not v0.1.

## 3. Inputs

v0.1 reads cell-eval output files, not raw predictions:

- Per-perturbation score tables for model A and model B (cell-eval `results.csv`), computed against the same real data and the same perturbations.
- Optional: cell-eval's real-versus-real ceiling output (`ceiling_results.csv`), which scores one half of the real data against the other half. This is the "data noise" reference.
- Optional: a grouping column or file (for example donor) for grouped resampling.

The exact column layout of these files must be confirmed by running cell-eval on its own example data first (checklist item IO-01) and written to `docs/cell-eval-schema.md`. Nothing in this spec should be taken as the true schema until then.

A later version (v0.2, out of scope here) will also accept raw predictions as AnnData and call cell-eval itself.

## 4. What it reports, per metric

1. **Gap:** mean over perturbations of (score A minus score B), signed so that positive means A is better, using each metric's direction (higher-is-better or lower-is-better).
2. **95% range:** paired bootstrap over perturbations (resampling the same perturbations for A and B together). Grouped bootstrap when a group column is given.
3. **Verdict:** a paired test (sign-flip permutation) per metric, with p-values adjusted across metrics by Benjamini-Hochberg (Holm as an option). Verdict is "A better", "B better" or "no clear difference" at a user-set level (default 0.05).
4. **Noise comparison:** whether the gap is larger than the spread of the real-versus-real ceiling. The exact definition is written up in `docs/methods.md` (checklist item STAT-05) and reviewed by the lead before any code is written for it. Reported as "beyond data noise" or "within data noise".

Outputs: a tidy CSV (one row per metric), a short Markdown summary, and a forest plot (gap with range per metric, noise band shaded).

Interfaces:

```python
import perturbstats as ps
res = ps.compare("modelA/results.csv", "modelB/results.csv",
                 ceiling="real/ceiling_results.csv", n_boot=10_000, seed=0)
res.table          # pandas DataFrame
res.to_markdown()  # summary text
res.plot()         # matplotlib figure
```

```bash
perturbstats compare modelA/results.csv modelB/results.csv \
  --ceiling real/ceiling_results.csv --out report/
```

## 5. How we know the statistics are right

Simulation tests with known truth, run in CI:

- A planted gap of known size is detected at the expected rate (power check).
- With no true gap, false "A better" verdicts happen at about the nominal rate (calibration check over many simulated datasets, tolerance stated in the test).
- Benjamini-Hochberg keeps the false discovery rate at or below the target across many metrics.
- Results are identical for the same seed.
- Property-based tests (hypothesis) for edge cases: one perturbation, ties, missing values, swapped A and B (gap flips sign, verdict mirrors).

## 6. Showcase results (README headline)

All model training happens in Colab notebooks that the session writes and Jimmy runs. The cloud session never trains GEARS or CPA itself.

**Development set: Norman et al. 2019 (K562, CRISPR activation).** Compare GEARS against a mean-response baseline and a linear baseline. Held-out perturbations as GEARS defines its split.

**Headline set: Parse Biosciences 10M PBMC cytokine atlas (90 cytokines, 12 donors; CC BY-NC 4.0).** Compare CPA against the same two baselines, using the pseudobulk files (6 GB) rather than the 41 GB cell-level file, with whole donors held out. Use grouped resampling by donor.

For each set the README shows the forest plot and one paragraph: which wins hold up, which are within data noise.

Licence note: the Parse data is non-commercial. The repo must not redistribute the data, only download scripts and derived score tables, and the README must cite and credit Parse.

## 7. Engineering standards

- `src/` layout, `pyproject.toml`, installable with `pip install -e .`, dependency management with uv.
- Type hints throughout; ruff (lint and format) and mypy clean.
- pytest with coverage of at least 90% for `src/perturbstats/stats/`.
- GitHub Actions CI on Python 3.10, 3.11 and 3.12.
- Docs: README quickstart, `docs/methods.md`, API reference (mkdocs).
- Every commit goes straight to `main`, and only after the full test suite passes locally.

## 8. Out of scope for v0.1

Raw-prediction input, leaderboard-wide ranking analysis, a web interface, Rust code, PyPI publishing, and making the repo public. The last two are Jimmy's own steps.

## 9. Open risks

- cell-eval's file layout may differ from what this spec assumes (handled by IO-01).
- GEARS or CPA may not install or fit on a Colab GPU; the notebook must fail early with a clear message, and the session records it as a blocker for Jimmy.
- The noise comparison needs ceiling output on the same perturbations; if cell-eval's ceiling mode cannot produce it for a dataset, the report says so instead of guessing.
- CellGemma is deliberately excluded because it may have seen the Parse cytokine data in training (unchecked).
