# Colab notebooks

The showcase models are trained in Google Colab, not in the development session
(SPEC.md, section 6). Each notebook downloads its data, trains, scores every model with
cell-eval and returns **one zip of score tables** (no expression data), which
`showcase/run_showcase.py` then reads.

| Notebook | What it does | Zip | Put the zip at |
|---|---|---|---|
| `norman_gears.ipynb` | Norman et al. 2019: GEARS vs mean and linear baselines | `norman_scores.zip` | `showcase/norman/norman_scores.zip` |
| `parse_cpa.ipynb` | Parse 10M PBMC cytokine atlas: CPA vs mean and linear baselines, whole donors held out | `parse_scores.zip` | `showcase/cytokine/parse_scores.zip` |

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

## Running `parse_cpa.ipynb`

1. **Open it in Colab** the same way as above (`notebooks/parse_cpa.ipynb`, branch `main`).
2. *Runtime > Change runtime type >* **T4 GPU**, *Save*. The free T4 runtime (12.7 GB of
   memory, 2 CPUs, about 110 GB of disk) is what the notebook is built for.
3. *Runtime > Run all*. Within the first minute Colab asks for **access to your Google Drive**:
   allow it. Keep the browser tab open.
4. **When Colab cuts the run off** (its free runtime stops after about 2 h 50 min, sometimes
   sooner; "runtime disconnected"; or the runtime was deleted): open the notebook from `main`
   again, *Runtime > Change runtime type >* **T4 GPU**, *Runtime > Run all*, allow Google
   Drive again. It continues where it stopped (below). Repeat until it finishes: expect two to
   four sessions.
5. At the end the browser downloads `parse_scores.zip` (if not: folder icon on the left,
   `parse_cpa/parse_scores.zip`, right-click > *Download*; a copy is also in your Drive in
   `MyDrive/perturbstats_parse_cpa/run_<key>/final/`). Put it in the repository at
   `showcase/cytokine/parse_scores.zip`, then run
   `uv run python showcase/run_showcase.py cytokine --zip showcase/cytokine/parse_scores.zip --out showcase/cytokine`.
6. **Delete the folder `MyDrive/perturbstats_parse_cpa`** from your Google Drive (and empty
   Drive's bin): it is only needed until you have the zip.

The notebook needs no password or key; the only prompt is Colab's request for access to your
Google Drive. Do not change `SMOKE_TEST` (it must stay `False`). `SAVE_TO_DRIVE = False` in the
first code cell runs without Drive (nothing is saved; a run that is cut off starts again from
the beginning).

### Google Drive: what is saved, and continuing after a cut-off

The first full Colab run (notebook commit f6040fd, 2026-12-15) trained folds 0-2 and was cut
off by Colab's time limit in fold 3, and everything on the runtime was lost. So the notebook now
saves each finished piece of work to `MyDrive/perturbstats_parse_cpa/run_<key>/` (the key is
made from the settings, as for the runtime's own folder) and, on a fresh runtime, restores what
matches instead of computing it again:

| What | Saved when | Size | On a fresh runtime |
|---|---|---|---|
| Prepared data (`prepared/`: `X.npy`, `obs.csv`, `folds.json`, `genes.txt`, `report.json`; `prepare.json`, `download.json`, the two logs) | after step 4 | about 0.6 GB | steps 3 and 4 are skipped: no download, no preparation |
| A fold's checkpoints (`folds/fold_<k>/checkpoint/checkpoint.pt` and the one before it, `checkpoint.previous.pt`) | while the fold trains, after every validation check (every 10 epochs, about 3 minutes) | two checkpoints, tens of MB each (about 30 MB each, estimated from the model's size on the full data: 1.9 million weights; 9.7 MB measured on the smoke test's tiny fold) | the fold continues from its last checkpoint (at most 10 epochs are redone; 20 if the newest did not reach Drive whole and the one before it is used); deleted once the fold is finished and saved |
| A fold's CPA results (`folds/fold_<k>/result/`: predictions, settings, validation checks, history, log) | when the fold is finished | a few MB | the fold is not trained again |
| Each cell-eval run (`cell_eval/<donor>/<model>/`: 4 score tables, `finished.json`, log) | after the run | small | the run is not repeated if its input files are byte-identical |
| The zip (`final/parse_scores.zip`) | after step 8 | 0.5 MB | |

Every saved piece has a `complete.json`, written last, with a fingerprint (a SHA-256 of what it
was made from: the run's settings key and the data scripts for the prepared data; for a fold its
input files, training settings, the CPA package pins and a pipeline number; for a cell-eval
run its two input files) and the size and SHA-256 of every file. A restore copies the files,
checks every size and SHA-256, and is used only if the fingerprint matches; anything else (no
`complete.json`, another fingerprint, a damaged file) is ignored with one line saying why, and
that piece is computed again. Saving is best-effort: after the first check that the folder can
be written (step 1), a save that fails (full Drive, an I/O error) prints one warning line, is
listed in the manifest (`drive.save_failures`), and the run goes on.

**The Drive folder holds about 0.6 GB of prepared expression values derived from Parse's data
(CC BY-NC 4.0), in your own Drive only.** Do not share the folder, and delete it once you have
the zip. The zip itself still holds only score tables and logs, no expression data.

**A checkpoint gives the same result as an uninterrupted fold.** It holds everything the
training depends on (weights, the three optimizers and learning-rate schedulers, the epoch and
step counters, early stopping's and the best-model keeper's state, the epoch history, the random
number generators' states). Interrupted-then-resumed folds were checked to be bitwise identical
to uninterrupted ones on CPU (see "What was and was not tested"). On the GPU, CUDA's own
non-determinism means two runs of the same fold, interrupted or not, may differ in the last
digits.

**Two checkpoints, and a way out.** Google Drive uploads files in the background, so a runtime
killed during or just after a checkpoint is written can leave the newest one missing or cut
short on Drive. The runner therefore keeps the checkpoint before it (`checkpoint.previous.pt`,
a complete state from one validation check earlier): if `checkpoint.pt` is missing, unreadable
or does not match, a warning line says so and the previous one is used; only if both fail does
the fold train from epoch 0. If continuing from a checkpoint itself fails (an error while
PyTorch Lightning puts the state back, or in the first epoch after it; resuming on a GPU could
not be tested here), the runner prints the error and `warning: continuing from the checkpoint
failed (...); the checkpoint is set aside and this fold is trained from epoch 0`, renames both
checkpoints to `*.failed` and starts itself again in a fresh process, so the fold is trained as
if never interrupted and the next *Run all* does not hit the same error. The manifest then lists
the error under `cpa.per_fold.<k>.resume_failures`, and the reader's README mentions it.

**Folds saved by hand.** If you downloaded the files of finished folds from a cut-off run
(folder icon: `parse_cpa/run_<key>/folds/fold_<k>/cpa_input/predictions.npz` and
`cpa_settings.json`; if you have them, `validation_checks.csv` and
`parse_cpa/run_<key>/logs/cpa_fold_<k>.txt`), upload them, names unchanged, to
`MyDrive/perturbstats_parse_cpa/saved_by_hand/fold_<k>/` (one folder per fold number) before
*Run all*. Such a fold is used instead of training it again only if all of these hold: the
genes in `predictions.npz` are the fold's genes in the same order; its shape is (requests,
genes) and every value is finite; and in `cpa_settings.json` the row counts (training and
validation), number of genes and requests, the seed, CPA's fixed settings, the training
arguments (epochs, validation interval, GPU), the package versions of the CPA environment and
the device (`cuda`) equal what the notebook would use now. Otherwise a line names the check
that failed and the fold is trained. A fold without `validation_checks.csv` or its log is fine:
the zip's `logs/cpa_training.txt` then says "not saved" for that part. The manifest names each
fold's source (`cpa.per_fold.<k>.source`): trained in this session, restored from Drive
(fingerprint matched), or restored from files saved by hand (checked: genes, row counts,
settings, versions); `resumed_from_epochs` lists the epoch a fold continued from after each
interruption; `resume_failures` (only when there were any) the errors of failed attempts to
continue.

**Data and credit.** "10 Million Human PBMCs in a Single Experiment", Parse Biosciences,
https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/,
CC BY-NC 4.0 (non-commercial). The notebook downloads the pseudobulk files into the Colab
runtime only; the repository keeps only the derived score tables, with this credit.

### What it does, and why

| Step | What | Why |
|---|---|---|
| 1 | GPU check (`nvidia-smi`) before anything is installed or downloaded; then Google Drive is mounted (Colab asks for access) and its folder checked (written, read back, deleted; free space shown, a warning below 2 GB); disk and memory checks; two `uv` environments: cell-eval 0.8.2 + pdex 0.3.0 on Python 3.12 (also runs the data steps and baselines) and CPA on Python 3.10 with all 257 packages pinned (`showcase/cpa_requirements.txt`); CPA's own PyTorch must see the GPU | cpa-tools 0.8.8 needs Python < 3.11, numpy < 1.24, anndata < 0.10 and an old PyTorch; it cannot share an environment with cell-eval. `pyarrow` is pinned below 15 because ray 2.9.3 (a CPA dependency) fails to import with newer versions. |
| 3 | Fetch only the needed members of the 6.2 GB Parse "Pseudobulks" zip by HTTP range requests: the cytokine file and the `PBS_by_well` file of every fine cell type except Platelet (about 1,670 files, 4.6 GB) | The merged types (B_cell, CD4_T_cell, CD8_T_cell, Mono, NK) are sums of the fine ones (checked: their cell counts are the fine types' sums within 0-20%), so using both would count cells twice. Every fine type is fetched because the filters need the cell counts inside the files. Each file: CRC-32 checked, written under a temporary name, renamed when complete. |
| 4 | **D4 filters**, **D3** normalisation, **D5** folds, **D6** genes | see below |
| 5 | Train CPA, one model per fold, in its own process, with a checkpoint on Drive after every validation check | Colab's free runtime ends after about 2 h 50 min; one fold can take over 2 hours |
| 6 | Mean and linear baselines; CPA's deltas; the files cell-eval scores (**D2**) | |
| 7 | cell-eval once per test donor and model (12 x 3 = 36 runs), with the ceiling (**D8**) | |
| 8 | Combine into one table per model with a `donor` column; zip | |

**D1, rows and groups.** One row is one test donor and one cytokine (`perturbation` =
`Donor3:IFN-beta`), and `showcase/run_showcase.py` resamples whole donors
(`--group-col donor`): a donor's cytokines share that donor's biology and its held-out model, so
they are not independent. cell-eval runs once per test donor with `--pert-col cytokine
--control-pert PBS`; the "cells" of a cytokine are that donor's cell-type pseudobulks.

**D2, the response form.** For donor d and cell type t, `ctrl(d,t)` is the mean of the
log-normalised PBS wells, and `base(d)` the mean of `ctrl(d,t)` over the donor's cell types.
cell-eval gets PBS cells `base + well - ctrl(d,t)`, real cells `base + x(d,t,c) - ctrl(d,t)` and
predicted cells `base + predicted delta`, clipped at 0 (the share clipped is in the manifest).
Why: with plain profiles the differences between cell types (one cytokine's "cells" are
different cell types) are far larger than any cytokine effect, and every model scores the same
on them. Taking each cell type's own PBS mean out leaves the responses; adding a common base
keeps the values in the range cell-eval expects (log-normalised, non-negative). The predicted
files hold the same PBS cells and the same (cell type, cytokine) cells as the real file.

**D3, normalisation.** Counts / total x 10,000, then log(1 + x), per pseudobulk (scanpy's
convention; cell-eval expects log-normalised data).

**D4, filters.** Pseudobulks of fewer than 10 cells are dropped. A cell type is kept only if at
least 95% of its cytokine pseudobulks (donors x cytokines; a missing one counts as too small)
have 20 cells or more. A (donor, cell type) needs 2 or more PBS wells (the control mean and
cell-eval's ceiling need two). A cytokine with fewer than 4 cell types for a donor is dropped
for that donor (cell-eval's ceiling splits the cells in two halves), in training data too.

**D5, folds.** The 12 donors, sorted by number and shuffled once with seed 0, make 4 folds of 3
test donors. Of the other 9 donors the last in shuffled order validates CPA (early stopping and
model choice) and 8 train it; the baselines are fitted on all 9. Every donor is tested once.

**D6, genes, per fold, from the 9 non-test donors only.** Genes detected (count > 0) in at
least 90% of their kept pseudobulks, then the 2,000 with the largest variance of their training
deltas (`x - ctrl(d,t)`). No test-donor value is used to choose genes.

**D7, models.** Mean baseline: `fit_mean_baseline` on the table of `"<cytokine>+<cell type>"`
deltas averaged over the 9 fitting donors (one response for everything). Linear baseline:
`fit_linear_baseline` on the same table (cytokine effect + cell-type effect, ridge 1). CPA
(cpa-tools 0.8.8): perturbation = cytokine, control PBS, dose 1, covariate = cell type only
(the test donors are unseen), Gaussian likelihood (log-normalised data; the default `nb` is for
counts), one cytokine at a time, everything else the package defaults (`cpa-tools` ships no
tutorial settings), seed 0. Prediction for a test donor: its PBS wells of a cell type with the
label set to the cytokine, encoded and decoded by CPA, averaged over wells, minus `ctrl(d,t)`.
All settings, defaults included, are in `manifest.json` (`cpa`).

**D8, cell-eval.** `cell-eval run --pert-col cytokine --control-pert PBS --profile full
--num-threads <cpus> --ceiling --ceiling-seed 0`. Each run is checked: exit code, no "Error
computing metric", the four result files, the same cytokines as the real file; the ceiling must
be identical for the three models of a donor.

**Limitations.** Pseudobulks, not single cells: cell-eval's "cells" here are cell types, so
the per-cytokine metrics compare profiles over about a dozen cell types. 12 donors make 12
groups: the 95% ranges are wide and the tests have little power. CPA runs with package
defaults (no tuning on this data). Clipping at 0 changes a few predicted values (the share is
in the manifest and the reader's README).

### Time, disk and memory

**Measured on Colab** (Jimmy's first full run, notebook commit f6040fd, free T4, 2 CPUs):
steps 1-4 together about 50 minutes (installs, 4.3 GB download, preparation). CPA about 0.32
minutes per epoch (an epoch of 64 batches takes about 19 s): fold 0, 120 epochs in 36.5 min
(kept epoch 19); fold 1, 120 epochs in 36.1 min (kept epoch 19); fold 2, 140 epochs in 44.5 min
(kept epoch 39); fold 3 was still improving at epoch 149 when the runtime ended, after about
2 h 50 min. CPA runs at most 400 epochs and stops 100 epochs (10 checks) after its best
validation check, so one fold takes 30 minutes to about 2 h 10 min. In all, expect 3-7 hours of
running over two to four Colab sessions; each new session repeats the installs (step 1) and
restores the rest from Drive (time measured in the CPU rehearsal below).

Measured in the development session (4 CPUs, 15 GB, no GPU), in the full-data CPU rehearsal
(CPA trained for 1 epoch) unless said otherwise; the Colab column of the table is the
estimate made before the Colab run.

| Step | Measured (rehearsal, CPU) | Estimate on a free T4 runtime |
|---|---|---|
| 1 | About 12 s when the environments exist; the whole smoke test, creating both environments, took 3 minutes (warm package cache) | 5-10 min (CPA's environment is 5.9 GB) |
| 3 | 1,672 files, 4.46 GB fetched, 7.6 GB on disk: 6.2 min | 5-15 min |
| 4 | 3.3 min; peak 1.1 GiB | 3-8 min |
| 5 | 1 epoch per fold: about 6 s of training and 15 s in all per fold; peak 1.6 GiB | 10-40 min per fold (up to 400 epochs, early stopping; not measured: one epoch took about 6 s on 4 CPUs without a GPU, so 400 epochs would take at most about 40 min at that speed) |
| 6 | 10 s for the 4 folds; peak 1.3 GiB | under a minute |
| 7 | 36 cell-eval runs, 0.23-0.26 min each with 4 threads (9 min in all); peak 1.6 GiB | 15-25 min with 2 CPUs |
| 8 | 1 s; the zip is 0.5 MB | seconds |
| all | 20 min | about 2-4 h (measured since: 3-7 h, above) |

What the rehearsal kept: 11 of 19 fine cell types (CD14_Mono, CD4_Memory_T_cell,
CD4_Naive_T_cell, CD8_Memory_T_cell, CD8_Naive_T_cell, Intermediate_B_cell, MAIT, NK_CD56hi,
NK_CD56low, Naive_B_cell, Treg; dropped: CD16_Mono 0.913, cDC 0.892, NKT 0.843 and the rare
types, by the 95% rule), 12 donors, 87 cytokines, 1,044 donor-cytokine rows (11,481 cytokine
pseudobulks and 792 PBS wells; 3 small pseudobulks dropped), 11,490 genes detected in some
fold, 2,000 per fold. Folds (test; validation): Donor3, Donor8, Donor10 (Donor2); Donor5,
Donor6, Donor12 (Donor2); Donor1, Donor4, Donor7 (Donor2); Donor2, Donor9, Donor11 (Donor7).
Missing scores: none for CPA or the linear baseline; for the mean baseline cell-eval gives no
`de_spearman_sig` and `pearson_edistance` on 957 of 1,044 rows (it predicts the same response
for every cytokine, so there is nothing to rank or separate). Clipped at 0: at most 0.3% of the
real values and 0.2% of the baselines' (the untrained 1-epoch CPA: up to 44%).

Disk: about 17 GB (7.1 GB of files, 2.8 GB of prepared data and cell files, 7 GB of
environments); the notebook asks for 30 GiB free. Memory: no program used more than 1.64 GiB
and the machine never had less than 14.5 GiB available; before each heavy step the notebook
checks that 2.5-3 GiB are free. CPA on a GPU (CUDA's host memory) was not measured.

### What can go wrong

| Message (start) | Cause | What to do |
|---|---|---|
| `STOPPED: No GPU: Runtime > Change runtime type > T4 GPU, then Run all again.` | CPU runtime | Do exactly that. |
| `STOPPED: CPA's PyTorch (2.0.0, built for CUDA 11.7) does not see the GPU ...` / `... sees the GPU but cannot compute on it ...` | Colab's GPU driver no longer runs CUDA 11.7 programs (step 1 computes a small matrix product on the GPU to find out before anything is downloaded) | Report it (the CPA pins need updating). |
| `STOPPED: Only ... GiB of free disk ...` / `Only ... GiB of memory ...` | Too little disk or memory | *Runtime > Disconnect and delete runtime*, *Change runtime type > T4 GPU*, *Run all*. |
| `STOPPED: Only ... GiB of memory is free before ...` | Something else holds memory | *Runtime > Restart session*, *Run all* (finished steps are skipped); if it repeats, send `parse_cpa/memory_log.txt`. |
| `STOPPED: Creating the ... environment failed` / `Installing ... failed` | uv or the network failed | *Disconnect and delete runtime*, *Run all*; if it fails again, save the output and report it. |
| `STOPPED: The CPA environment has other versions than pinned ...` / `cpa-tools ... found, 0.8.8 needed.` | A broken install | As above. |
| `STOPPED: The download failed (exit code ...)` / `Preparing the data failed` / `CPA for fold ... failed` / `The predictions of fold ... failed` | The step's own `error: ...` line is printed above it (for example `the Parse zip has ... bytes, expected ...` when Parse replaced the file, or a failed range request) | *Run all* again (finished files are kept); if it fails at the same place, save the output and report it. |
| `STOPPED: cell-eval failed for ...` / `cell-eval could not compute ... metric(s)` / `cell-eval wrote no ...` / `cell-eval scored other cytokines ...` / `... differs between the cpa and ... runs` | A cell-eval problem; its log is printed above | Save the output and report it. |
| `STOPPED: Google Drive was not mounted (...)` | Drive access was declined, or the mount failed | *Run all* again and allow access to Google Drive, or set `SAVE_TO_DRIVE = False` in the first code cell (nothing is saved; a cut-off run starts from the beginning). |
| `STOPPED: The folder ... cannot be written (...)` | Drive is full or not writable | Free space in Google Drive, then *Run all*; or `SAVE_TO_DRIVE = False`. |
| `WARNING: only ... GiB free on Google Drive` | Less than 2 GB free there | Free some space if you can; the run goes on, and a save that does not fit only means that part is computed again after a cut-off. |
| `warning: ... could not be saved to ...` | A save to Drive failed (full Drive, I/O error) | Nothing; the run goes on (listed in the manifest's `drive.save_failures`). |
| `... on Google Drive: not used (...)` / `Fold <k>: the files saved by hand are not used (...)` | A saved piece does not match this run (other settings, damaged file) or a hand-saved fold failed a check | Nothing; that part is computed again. |
| `warning: the checkpoint ... is not used (...)` / `... cannot be read ...` | The fold's newest checkpoint is damaged, missing or from other inputs | Nothing; the one before it (`checkpoint.previous.pt`) is tried, and if that fails too the fold trains from epoch 0. |
| `warning: continuing from the checkpoint failed (...)` with an error above it | Putting the checkpoint back failed (for example on the GPU) | Nothing; the checkpoints are renamed to `*.failed` and the fold trains again from epoch 0 in the same step. If it happens, tell the developers (the zip's log has the error). |
| Colab cuts the run off (time limit, "runtime disconnected", runtime deleted) | Free-tier limits | Open the notebook again, T4 GPU, *Run all*, allow Drive: it continues where it stopped (see "Google Drive" above). |
| Colab disconnects or restarts, the runtime is still there | Idle tab | *Run all* again: downloaded files, the prepared data, each fold's CPA model and predictions and each cell-eval run are kept and skipped (`parse_cpa/run_<key>/`, keyed on the settings). |

### What was and was not tested

Run in the development session (no GPU): the smoke test from an empty folder, letting the
notebook create both environments (2 donors, 3 cytokines, 6 cell types, 300 genes, CPA 1 epoch
on CPU; exit 0 in 3 minutes); a second *Run all* in the same folder (every step reused, the
CSVs byte-identical); the notebook without the smoke flag on this GPU-less machine (stops with
the No GPU message, nothing downloaded or created); and the full-data **rehearsal** below.
Checked separately: CPA's counterfactual path (a fresh AnnData of PBS wells relabelled) gives
the same predictions as CPA's own `predict` on registered rows (max difference 7e-8); and, by
the lead, `cpa_runner.py` with 3 epochs on the smoke test's tiny fold (44 training rows, CPU, under
a second), to exercise what a 1-epoch run cannot: CPA keeping the weights of its best validation
check and loading them back at the end (exit 0, kept epoch 2 of 0-2, as the validation log says).
Two fresh runs with the same settings (smoke test and rehearsal, run by the coder and again by the
lead on the final notebook) gave byte-identical per-row tables (`results.csv`,
`ceiling_results.csv`: the ones `run_showcase.py` reads); cell-eval's `agg_results.csv` summaries
differed in the last decimal places only (the order in which cell-eval adds numbers up).
**The first Colab run (2026-12-14) stopped in step 5**, before the first epoch: with the real
run's settings the epoch count was left to CPA, which works it out with numpy, and PyTorch
Lightning refuses a numpy integer (`assert isinstance(self.max_epochs, int)`). The CPU test runs
had always passed `max_epochs=1`, so CPA's default was never used here. Fixed in
`showcase/cpa_runner.py`: the runner applies CPA's rule itself and always passes plain integers
(epochs and the validation interval). Tested with exactly the settings the real run writes
(epochs and validation interval left to the defaults: 400 epochs, a check every 10) on the smoke
test's two tiny folds (44 training rows each, CPU, about 9 s per fold): the old runner fails with
that assertion, the fixed one finishes, and its outputs pass through steps 6-8 and the reader.

**Google Drive and checkpoints (2026-12-15, CPU, a local folder standing in for Drive with
`PERTURBSTATS_PERSIST_DIR`).** Smoke test with a persist folder, then a fresh runtime (new work
folder, same persist folder): nothing downloaded, prepared, trained or evaluated (prepared
data, both folds and all 6 cell-eval runs restored; 18 s instead of 2 min), `results.csv` and
`ceiling_results.csv` byte-identical to a run without Drive, the manifest and the reader's
README list what was restored. The inputs of cell-eval (`.h5ad` files) and every other file
made before it are byte-identical across two fresh runs, so cell-eval runs are restored by the
hashes of their inputs. With CPA's real settings on the tiny folds
(`PERTURBSTATS_SMOKE_CPA_DEFAULTS=1`), fold 1 killed after epoch 150 (the notebook stops with
one line), then a fresh runtime: fold 0 restored, fold 1 continued from epoch 150, and both
folds' `predictions.npz` and validation checks byte-identical to a run never interrupted.
Folds saved by hand: accepted with all files and with only the two essential ones (the zip's
log then says "not saved" for the missing ones); refused, and trained, with the genes in
another order and with another seed in `cpa_settings.json`. The **rehearsal** with a persist
folder (41 min here, CPU shared with other tests; the prepared data, 0.57 GB, saved in 1 s),
then a fresh runtime: everything restored in 35 s (prepared data in 1 s on a local disk;
Google Drive will be slower), all 8 score tables byte-identical, 15 files in the zip. On
Drive the rehearsal left 0.63 GB (prepared data 0.54 GB, 4 folds 89 MB, cell-eval 4 MB). The
fresh-runtime rehearsal needed the notebook's free-disk minimum lowered from 30 to 20 GiB in
the test copy (this machine had 26 GiB free; a Colab runtime has far more).
`cpa_runner.py` on the toy folds (CPA's real settings, 400 epochs, a check every 10, 4 CPU
threads; equivalence script kept by the developers), compared bitwise with the runner of the
first Colab run (predictions, validation checks, epoch history), for each of the two folds:
checkpoints off and on; interrupted after epoch 5, 19, 25, 203, 389, 395 and 399; killed with
`kill -9` at random moments three times in a row; interrupted four times in one fold; the
newest checkpoint truncated, garbage, empty or deleted (continued from `checkpoint.previous.pt`,
epoch 10); both checkpoints truncated or deleted, or made from other settings (trained from
epoch 0); continuing made to fail with `PERTURBSTATS_TEST_FAIL_RESUME=1` (one warning, both
checkpoints renamed to `*.failed`, the runner restarted itself and trained from epoch 0,
`resume_failures` has one entry). Every case gave identical outputs. Early stopping across an
interruption (a check every epoch, patience 8: stops at epoch 8; interrupted after epoch 5
with early stopping's counter at 5) gave the identical run, and a negative control (the counter
reset to 0 in the checkpoint) did not, which shows the restored state is used. A checkpoint of
the tiny fold is 9.7 MB; for the full data about 30 MB is expected (1.9 million weights).
Not tested: the GPU, CUDA, CPA's training time and its real training (the rehearsal trains 1
epoch, which keeps CPA's untrained initial weights), the actual scores, a real Google Drive
(`drive.mount`, its speed and its background upload) and continuing from a checkpoint on the
GPU (bitwise equality is only claimed for CPU).

### For developers: smoke test and rehearsal

As for the Norman notebook (`PERTURBSTATS_SMOKE_TEST=1`, run outside the repository; then
`showcase/run_showcase.py cytokine ... --allow-smoke` with an `--out` outside `showcase/`).
`PERTURBSTATS_CELL_EVAL=/path/to/cell-eval` and `PERTURBSTATS_CPA_PYTHON=/path/to/python` reuse
existing environments. `PERTURBSTATS_PERSIST_DIR=/some/folder` stands in for Google Drive in any
mode (without it the smoke test and the rehearsal save nothing and never import `google.colab`);
to test a fresh runtime, delete `parse_cpa/run_*` and `parse_cpa/data` in the work folder, keep
the persist folder, and run again. `PERTURBSTATS_SMOKE_CPA_DEFAULTS=1` (smoke test only) trains
CPA with the real settings (400 epochs on the tiny folds, a check every 10; about 10 s per fold)
instead of 1 epoch. `PERTURBSTATS_TEST_DIE_AFTER_EPOCH=N` (or `N@fold_1`: that fold only) makes
`cpa_runner.py` exit at the end of epoch N, after that epoch's checkpoint, to test
interruptions; `PERTURBSTATS_TEST_FAIL_RESUME=1` makes continuing from an accepted checkpoint
fail (a RuntimeError at the start of the first resumed epoch), to test the way out; neither is
ever set in Colab. After a change to what `cpa_runner.py` computes, raise `CPA_PIPELINE` in the
notebook, so that folds saved on Drive by the older runner are trained again (the runner's text
itself is deliberately not part of a fold's fingerprint). `PERTURBSTATS_REHEARSAL=1` runs the
full data on CPU with CPA trained for 1 epoch; its zip is refused by the reader without
`--allow-smoke`. Delete the rehearsal's `cpa_model/` folders afterwards. After editing
`showcase/cytokine.py`, `showcase/cpa_runner.py`, `showcase/persist.py`, `showcase/baselines.py`
or `showcase/cpa_requirements.txt`, run `python scripts/build_notebooks.py` (a test fails until
then).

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
