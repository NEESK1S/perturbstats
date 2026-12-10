# showcase

Material for the README's showcase results (SPEC.md section 6). Not part of the `perturbstats`
package.

- `baselines.py`: the mean-response and linear (additive) baselines, and the function that turns
  any model's predicted mean responses into cells that cell-eval reads (checklist item NORM-01).
  One self-contained file (numpy, pandas, scipy, anndata only) because the Colab notebooks embed
  its source. Tests: `tests/showcase/test_baselines.py`.
- Later: the cell-eval score tables returned from the Colab runs, and the perturbstats reports
  made from them.

No raw data and no `.h5ad` files live here (or anywhere in the repository): the notebooks
download the data themselves, and only derived score tables are committed.
