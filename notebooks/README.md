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
2. *Runtime > Change runtime type >* **T4 GPU** (any GPU works), *Save*. The free T4 runtime
   (12.7 GB of memory, 2 CPUs) is what the notebook is built for; nothing more is needed.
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
| 3 | Download Norman 2019 (170 MB zip, 2.2 GB file) and GEARS's gene graphs; read the data; split | 5-15 min (mostly the download; on the development machine the rest took under a minute) |
| 4 | Train GEARS, 20 epochs | 2-4 h (the big unknown) |
| 5 | Predictions and cell files for the three models | a few min |
| 6 | cell-eval, three runs with the ceiling | about 5 min each (measured with the full data and 2 threads on the development machine) |
| 7-8 | Zip and download | seconds |

Disk: about 5-10 GB are used; the notebook asks for 25 GiB free (Colab has far more).
Memory: the notebook asks for a runtime with at least 12 GiB (the free T4 runtime has 12.7 GiB)
and, before each heavy step, checks that enough is still free (see below). Every step writes
its memory use to the output and to `norman_gears/memory_log.txt`.

### After a crash, a disconnect or a restart: Run all again

Everything a run writes goes to `norman_gears/run_<key>/`, where the key is made from the
settings (smoke test or not, seeds, split, GEARS settings, package versions), so files made with
other settings are never reused. *Runtime > Run all* then skips what is finished:

| Step | Kept on disk and skipped next time |
|---|---|
| 3 | GEARS's downloads (each marked complete only after it finished; a half-finished one is deleted and fetched again) and its split |
| 4 | The trained model; if training was interrupted, it continues after the last finished epoch (a checkpoint is saved after every epoch) |
| 5 | Each of the four cell files (written under a temporary name, renamed when complete) |
| 6 | Each finished cell-eval run (rerun if its input files changed) |

Step 3 always reloads the data (about a minute). The zip's `manifest.json` lists the steps
that were taken from an earlier session (`resumed_steps`).

**Is a continued training the same as an uninterrupted one?** The checkpoint holds everything
the next epoch depends on: the model, the best model so far, the optimizer (Adam), the learning
rate schedule, the best validation score and the random-number states of Python, numpy and
torch (CPU and GPU), so the remaining epochs see the same batches in the same order.
Checked on the smoke data on CPU (one thread, torch's deterministic mode): three epochs in one
go and three epochs stopped after the first and continued in a new process gave bitwise
identical models. On a GPU two uninterrupted runs already differ in the last digits (GEARS's
GPU operations are not deterministic); a continued run differs from an uninterrupted one by
no more than that.

This only works while the runtime still exists. *Runtime > Disconnect and delete runtime*, or
Colab recycling an idle runtime, deletes the files; then the next *Run all* starts from scratch.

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
| `STOPPED: Only ... GiB of free disk ...` | Too little disk | *Runtime > Disconnect and delete runtime*, then *Run all*. |
| `STOPPED: Only ... GiB of memory; 12 GiB are needed ...` | A runtime with less than 12 GiB | *Runtime > Change runtime type > T4 GPU*, then *Run all*. |
| `STOPPED: Only ... GiB of memory is free before ..., which needs about ... GiB ...` | Something else holds memory (for example a cell run twice by hand) | *Runtime > Restart session*, then *Run all*: finished steps are skipped. If it stops at the same place again, send `norman_gears/memory_log.txt` (folder icon on the left; right-click > *Download*). |
| `STOPPED: Installing GEARS failed (exit code ...)` / `Installing cell-eval failed` / `Creating the cell-eval environment failed` | pip/uv or the network failed; the end of the installer's output is printed above the message | *Runtime > Disconnect and delete runtime*, then *Run all*. If it fails again, save the printed output and report it. |
| `STOPPED: The installs replaced packages that this session had already loaded (...)` | Colab had already loaded, for example, pandas or scipy, and GEARS needs other versions | *Runtime > Restart session*, then *Run all* (the installs are kept, so the second run passes). |
| `STOPPED: Importing the installed packages failed (...)` | A broken install | *Runtime > Restart session*, then *Run all*. |
| `STOPPED: cell-eval failed for ...` / `could not compute ... metric(s)` / `wrote no ...` | A cell-eval problem; its log is printed above | Save the output and report it. |
| Colab: "Your session crashed after using all available RAM" | Should not happen any more (see the memory numbers below) | *Run all* again (finished steps are skipped). If it crashes again, send `norman_gears/memory_log.txt` and say at which step it crashed. |
| Colab disconnects ("Runtime disconnected"), or the session is restarted | Idle tab, or the free tier's limits | Reconnect and *Run all*: if the runtime still exists, finished steps are skipped and training continues after its last finished epoch. If Colab gave you a new runtime, it starts from scratch. Keep the tab in front. |

If a later step fails after training has finished, fix the cause and *Run all* again: the
trained model is in `norman_gears/run_<key>/gears_model/` and is not trained again.

### Why some versions are pinned

GEARS 0.1.2 (the current release) fails with pandas 3 (it reads Series items by position) and
with scipy 1.15 or newer (it indexes a sparse matrix with a pandas Series), so the notebook
installs pandas 2.3.3 and scipy 1.14.1 next to it. cell-eval is pinned to 0.8.2, the version
`docs/cell-eval-schema.md` was written from, and gets its own environment because its
dependencies clash with GEARS's. Colab's own PyTorch (built for its GPU driver) is kept.

### What changed for the free Colab runtime and how it may affect results

The first full run (free T4 runtime, 12.7 GiB of memory) crashed at the start of step 4 with
"your session crashed after using all available RAM". Measured on CPU with the full Norman data
(peak resident memory of the notebook's process, per stage; Colab itself and, on the GPU, CUDA
add to this; not measured, estimated at 1-3 GiB):

| Stage | Before | After |
|---|---|---|
| Read the data, build GEARS's cell graphs, split | peak 10.5 GiB, then holds 10.4 | peak 2.4 GiB, then holds 1.8 |
| GEARS's co-expression graph and model setup | 11.9 | 4.7 |
| Training batches, then scoring all 49,849 training and 10,754 validation cells after the epoch | over 13.5: killed on a 15 GB machine while scoring the training cells | at most 4.7 (the step's peak); holds 2.0 after the epoch |
| Scoring the test cells after training | 13.3 | not done (see below) |
| Predictions and the four cell files (step 5) | 12.8 | 4.7 |
| Held by the notebook while cell-eval runs | 10.3 | 1.4 |
| cell-eval, its own process (each of three runs, 2 threads: about 5 min) | 3.0 | 3.0 |
| Notebook and cell-eval together at step 6 (sum of the two rows above) | 13.3 | 4.4 |

"Before" is the notebook of commit debbfa9 (its training-cell scoring was killed by the
system, so the numbers after it come from a second run that skipped it); "after" is the
rehearsal described below (`manifest.json`, `memory.peak_gib`). The whole machine never used
more than 6.5 GiB during the rehearsal. Before every heavy step the notebook checks that enough
memory is free (2.5 GiB for the data, 4 GiB for training, predictions and each cell-eval run)
and otherwise stops with a plain message instead of crashing.

Every change is in one of three classes:

- **A**: no effect on the results.
- **B**: the same model inputs in distribution; only a random draw or a logged number can differ.
- **C**: changes the training data. **None was needed.**

| Change | Class | Why it is safe |
|---|---|---|
| The h5ad file is read without its `counts` layer (a dense 1.8 GB copy of the raw counts). | A | Neither GEARS nor this notebook reads it; `X`, `obs`, `var` and `uns` are copied byte for byte (checked: identical after reading). |
| GEARS's cell graphs are built when a batch needs them, from the sparse matrix, instead of all 89,357 up front and pickled (about 3.6 GB, plus a copy while pickling). | B | Each perturbed cell is paired with one control cell drawn exactly as GEARS draws it (`np.random.randint(0, n_control, 1)` per cell, conditions and cells in GEARS's order), from a generator seeded with 0. With the same draws the graphs are identical (checked graph by graph on the smoke data against GEARS's own `create_dataset_file`, and every batch). The only difference from the earlier notebook: there the draw used numpy's unseeded global state, so its pairing was random and not reproducible; now it is seeded. |
| The per-epoch train and validation scores use running sums per perturbation instead of keeping every cell's prediction (about 2 GB for the training set, twice while stacking). | A | GEARS's `compute_metrics` only uses each perturbation's mean prediction and mean truth; the sums add the cells in the same order as numpy's mean, so the means are bitwise equal and the scores, including the validation score that picks the kept epoch, are the same (checked). All training cells are still evaluated, every epoch. |
| No test loader and no GEARS test evaluation at the end of training. | A | GEARS only prints those scores after the model is chosen; it uses no random numbers (the test loader is not shuffled). The test set is scored by cell-eval in step 6, as before. Its lines are missing from `logs/gears_training.txt`. |
| A checkpoint after every epoch; *Run all* continues from it. | A | Continuing is the same as not stopping: checked on the smoke data on CPU (3 epochs; stopped after epoch 1 and continued in a new process): best and last model bitwise identical. |
| Step 5 makes the cell files one model at a time; the GEARS model is loaded from its saved files; `predictions_to_anndata` fills one array instead of stacking blocks; the cell-eval input check reads the values in blocks. | A | Same values (the repository tests compare the results); only fewer copies in memory. |
| Before step 6 the notebook frees the data and GEARS, so that cell-eval has the memory. | A | Step 6 only needs the files written in step 5. |
| Downloads and GEARS's own cache files (split, co-expression graph) are marked complete only when finished; unfinished ones are deleted and made again. | A | GEARS would otherwise read a half-written file after a crash. |

GEARS's hyperparameters (hidden size 64, 20 epochs, learning rate 0.001, weight decay 0.0005,
batch size 32), the split (simulation, seed 1), the test perturbations, the baselines and the
cell-eval call are unchanged. The training loop is GEARS's `GEARS.train` (cell-gears 0.1.2),
copied line for line into the notebook except for the points above; checked on the smoke data:
for the same seeds it gives a best model bitwise identical to GEARS's own `train` (2 epochs).

**What was and was not tested.** Full training was never run in the development session (no
GPU, and training is for Colab). What was run: the smoke test (tiny data, 1 epoch, CPU); the
equivalence checks above on the smoke data (CPU, single thread, torch's deterministic mode:
GEARS's forward pass on CPU is otherwise not bitwise repeatable, by up to 2e-7, and neither is it
on a GPU); and a **rehearsal**: the whole notebook on the full data on CPU, with training cut to
20 batches of one epoch but every memory-heavy stage done in full (data, co-expression graph,
evaluation of all training and validation cells, the predictions, the four cell files and the
three full cell-eval runs). Not tested: the GPU, CUDA's own memory use on the host (estimated
above, not measured), the training time, and the actual scores.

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
creating its environment. Run the notebook a second time in the same folder to test resuming:
every step after step 3 should report that it used the earlier run's files.

**Rehearsal (memory test at full scale).** `PERTURBSTATS_REHEARSAL=1` instead of the smoke-test
variable runs the notebook on the full Norman data on CPU with every memory-heavy stage done in
full, but GEARS trained on only 20 batches of one epoch (`MAX_TRAIN_BATCHES`). On 4 CPUs it took
72 minutes (52 of them GEARS scoring all training and validation cells on CPU) and the machine
used at most 6.5 GiB. Delete its `gears_model/` and `training_checkpoint.pt` afterwards. Its zip is marked `"rehearsal": true`; `showcase/run_showcase.py` refuses it like a
smoke-test zip. Each step's peak memory is in the manifest (`memory.peak_gib`) and in
`norman_gears/memory_log.txt`. After editing `showcase/baselines.py`, run
`python scripts/build_notebooks.py` to update the copy embedded in the notebook (a test fails
until then).
