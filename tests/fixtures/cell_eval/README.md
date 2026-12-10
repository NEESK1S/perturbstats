# cell-eval fixtures (synthetic)

Real output of cell-eval 0.8.2 (Python 3.12.13) on **synthetic** data, copied byte for byte.
Made by `scripts/make_cell_eval_fixtures.py` (seed 0), run with a throwaway cell-eval environment;
the exact commands are in the script docstring and in `docs/cell-eval-schema.md`.
Real data: 24 gene-knockdown perturbations (`G0000`..`G0023`) plus `non-targeting`, 300 genes,
2340 cells, one cell type. Model A = true effects plus small noise; model B = shrunken effects plus more noise.
`modelA/` and `modelB/`: `results.csv`, `agg_results.csv` from `cell-eval run --profile full --ceiling`.
`real/`: `ceiling_results.csv`, `agg_ceiling_results.csv` (byte-identical in the A and B runs, so one copy kept).
No real biological data is included; no .h5ad files are stored here.
