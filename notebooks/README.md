# Colab notebooks

The showcase models are trained in Google Colab, not in the development session
(SPEC.md, section 6). Each notebook downloads its data, trains, scores every model with
cell-eval and returns **one zip of score tables** (no expression data), which
`showcase/run_showcase.py` then reads.

| Notebook | What it does | Zip | Put the zip at |
|---|---|---|---|
| `norman_gears.ipynb` | Norman et al. 2019: GEARS vs mean and linear baselines | `norman_scores.zip` | `showcase/norman/norman_scores.zip` |

## Running `norman_gears.ipynb`

1. **Open it in Colab.** The repository is private, so either
   - Colab: *File > Open notebook > GitHub*, tick *Include private repos*, allow Colab to read
     your GitHub account, choose this repository, branch `main`, then `notebooks/norman_gears.ipynb`; or
   - download `notebooks/norman_gears.ipynb` from GitHub and use *File > Upload notebook*.
2. *Runtime > Change runtime type >* **T4 GPU** (any GPU works), *Save*.
3. *Runtime > Run all*, and keep the browser tab open.
4. At the end the browser downloads `norman_scores.zip` (if not: folder icon on the left,
   `norman_gears/norman_scores.zip`, right-click > *Download*). Put it in the repository at
   `showcase/norman/norman_scores.zip`.

The notebook needs no password or key. Do not change `SMOKE_TEST` (it must stay `False`).

### Time, disk and memory

Not measured on Colab (the development session has no GPU); the estimates below are scaled
from the CPU smoke test and should be read as rough.

| Step | What | Estimate on a T4 runtime |
|---|---|---|
| 1 | GPU, disk and memory checks; installs (GEARS in the notebook's Python, cell-eval 0.8.2 in its own environment) | 3-5 min |
| 3 | Download Norman 2019 (170 MB zip, 2.2 GB file); GEARS builds one graph per cell; split | 15-30 min |
| 4 | Train GEARS, 20 epochs | 2-4 h (the big unknown) |
| 5 | Predictions and cell files for the three models | a few min |
| 6 | cell-eval, three runs with the ceiling | 15-45 min each |
| 7-8 | Zip and download | seconds |

Disk: about 10-15 GB are used; the notebook asks for 25 GiB free (Colab has far more).
Memory: the notebook asks for 12 GiB (a standard Colab runtime has 12.7 GiB). GEARS keeps a
graph per cell in memory in steps 3-4; if the session crashes there for lack of memory, use a
High-RAM runtime (*Runtime > Change runtime type*, Colab Pro).

### What the zip contains

```
manifest.json
gears/results.csv      gears/agg_results.csv
mean/results.csv       mean/agg_results.csv
linear/results.csv     linear/agg_results.csv
real/ceiling_results.csv   real/agg_ceiling_results.csv
logs/gears_training.txt    logs/cell_eval_gears.txt  logs/cell_eval_mean.txt  logs/cell_eval_linear.txt
```

The CSVs are cell-eval's own output files, unchanged (`docs/cell-eval-schema.md`). The ceiling
(real versus real) is the same in all three runs; the notebook checks that and keeps one copy.
`manifest.json` records: the schema version, dataset (`norman2019`), whether it was a smoke
test, the date (UTC), GEARS's split (`simulation`, seed 1), the GEARS settings (hidden size 64,
20 epochs, learning rate 0.001, weight decay 0.0005, batch size 32) and training time, the test
perturbations (also by GEARS subgroup) and their cell counts, the numbers of cells, genes and
perturbations, the label column and control label, package versions, the GPU, and the SHA-256
of every CSV (checked by `showcase/run_showcase.py`).

### What can go wrong

The notebook stops at the failing step with one line starting `STOPPED:`; nothing after it runs.

| Message (start) | Cause | What to do |
|---|---|---|
| `STOPPED: No GPU: Runtime > Change runtime type > T4 GPU, then Run all again.` | CPU runtime | Do exactly that. |
| `STOPPED: PyTorch is not installed ...` | Not a Colab runtime | Open the notebook in Colab with a GPU runtime. |
| `STOPPED: Only ... GiB of free disk / of memory ...` | Too small a runtime | *Runtime > Disconnect and delete runtime* (disk), or a High-RAM runtime (memory). |
| `STOPPED: Installing GEARS failed (exit code ...)` / `Installing cell-eval failed` / `Creating the cell-eval environment failed` | pip/uv or the network failed; the end of the installer's output is printed above the message | *Runtime > Disconnect and delete runtime*, then *Run all*. If it fails again, save the printed output and report it. |
| `STOPPED: The installs replaced packages that this session had already loaded (...)` | Colab had already loaded, for example, pandas or scipy, and GEARS needs other versions | *Runtime > Restart session*, then *Run all* (the installs are kept, so the second run passes). |
| `STOPPED: Importing the installed packages failed (...)` | A broken install | *Runtime > Restart session*, then *Run all*. |
| `STOPPED: cell-eval failed for ...` / `could not compute ... metric(s)` / `wrote no ...` | A cell-eval problem; its log is printed above | Save the output and report it. |
| Colab: "Your session crashed after using all available RAM" | Not enough memory in steps 3-4 | High-RAM runtime, then *Run all*. |
| Colab disconnects ("Runtime disconnected", or the 12-hour limit) | Idle tab, or the free tier's limits | Everything in the runtime is lost: reconnect and *Run all* again. Keep the tab in front; Colab Pro is safer for a run of several hours. |

If a later step fails after training has finished, the trained model is still in the session
(and saved in `norman_gears/gears_model/`): fix the cause and use *Runtime > Run after* from the
failed step rather than *Run all*.

### Why some versions are pinned

GEARS 0.1.2 (the current release) fails with pandas 3 (it reads Series items by position) and
with scipy 1.15 or newer (it indexes a sparse matrix with a pandas Series), so the notebook
installs pandas 2.3.3 and scipy 1.14.1 next to it. cell-eval is pinned to 0.8.2, the version
`docs/cell-eval-schema.md` was written from, and gets its own environment because its
dependencies clash with GEARS's. Colab's own PyTorch (built for its GPU driver) is kept.

## For developers: the smoke test

Every notebook has a smoke-test mode: the same code on a tiny part of the data, one epoch, on
CPU. Run it before handing a notebook over (outside the repository, so that no data lands in
it), then test the reader on its zip:

```bash
mkdir -p /some/scratch/run && cp notebooks/norman_gears.ipynb /some/scratch/run/ && cd /some/scratch/run
PERTURBSTATS_SMOKE_TEST=1 jupyter nbconvert --to notebook --execute norman_gears.ipynb \
    --output norman_gears.executed.ipynb --ExecutePreprocessor.timeout=3600
cd - && uv run python showcase/run_showcase.py norman \
    --zip /some/scratch/run/norman_gears/norman_scores.zip --out /some/scratch/report --allow-smoke
```

`jupyter` must come from an environment where the notebook's step 1 can `pip install` (for
example a fresh virtual environment with `torch`, `nbconvert` and `ipykernel`).
`PERTURBSTATS_CELL_EVAL=/path/to/cell-eval` reuses an existing cell-eval 0.8.2 instead of
creating its environment. After editing `showcase/baselines.py`, run
`python scripts/build_notebooks.py` to update the copy embedded in the notebook (a test fails
until then).
