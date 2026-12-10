# showcase

Material for the README's showcase results (SPEC.md section 6). Not part of the `perturbstats`
package.

- `baselines.py`: the mean-response and linear (additive) baselines, and the function that turns
  any model's predicted mean responses into cells that cell-eval reads (checklist item NORM-01).
  One self-contained file (numpy, pandas, scipy, anndata only) because the Colab notebooks embed
  its source. Tests: `tests/showcase/test_baselines.py`.
- `run_showcase.py`: reads the score zip a Colab notebook returns (`notebooks/`), checks it
  (layout, manifest, SHA-256 of every CSV, same perturbations everywhere; smoke-test zips are
  refused unless `--allow-smoke`, and their output may never go under `showcase/`) and runs
  `perturbstats compare` for GEARS against each baseline:
  `python showcase/run_showcase.py norman --zip showcase/norman/norman_scores.zip --out showcase/norman`.
  Tests: `tests/showcase/test_run_showcase.py`.
- Later: `norman/` with the returned zip and the perturbstats reports made from it.

No raw data and no `.h5ad` files live here (or anywhere in the repository): the notebooks
download the data themselves, and only derived score tables are committed.
