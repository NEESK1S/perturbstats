# Command line

Installing perturbstats adds one command, `perturbstats`, with one subcommand, `compare`. It does
the same as [`perturbstats.compare`](api/comparison.md) and writes three files into the `--out`
directory:

- `table.csv`: one row per metric (the columns of
  [`ComparisonResult.table`](api/comparison.md#perturbstats.comparison.ComparisonResult)).
- `summary.md`: a short Markdown summary.
- `forest.png`: the forest plot, one row per metric (see
  [Methods, section 9](methods.md#9-reading-the-forest-plot)).

Files of those names are overwritten. `python -m perturbstats` works the same as
`perturbstats`.

## Usage

```text
perturbstats compare A B --out DIR [--ceiling FILE] [--group-col COL] [--groups FILE]
                         [--direction METRIC=DIRECTION] [--n-boot N] [--n-perm N]
                         [--level LEVEL] [--alpha ALPHA] [--method {bh,holm}] [--seed SEED]
                         [--title TEXT] [--dpi DPI]
```

Example, from a folder holding both models' cell-eval output and the ceiling run:

```bash
perturbstats compare modelA/results.csv modelB/results.csv \
  --ceiling real/ceiling_results.csv --out report/
```

## Arguments

| Argument | What it is |
|---|---|
| `A` | cell-eval per-perturbation `results.csv` of model A. |
| `B` | cell-eval per-perturbation `results.csv` of model B, paired with A by perturbation id (not by row position). |

## Options

The test `tests/test_docs_site.py` checks this table against the real argument parser: every
option is listed, no option is listed that does not exist, and every default shown is the
parser's default.

| Option | Default | What it does |
|---|---|---|
| `-h`, `--help` | | Print the help and exit. |
| `--out DIR` | required | Directory to write `table.csv`, `summary.md` and `forest.png` into; created (with its parents) if needed. |
| `--ceiling FILE` | none | cell-eval real-versus-real `ceiling_results.csv`, for the comparison with the noise in the real data. Without it there is no noise comparison. |
| `--group-col COL` | none | Name of a group column (for example donor), for resampling whole groups. Without `--groups`, A and/or B carry it as an extra text column; with `--groups`, it names the label column of that file. Without it, perturbations are resampled one by one. |
| `--groups FILE` | none | CSV mapping each perturbation to a group: a `perturbation` column and one label column (or the column named by `--group-col`). Group labels in A and B are then ignored. |
| `--direction METRIC=DIRECTION` | built-in directions | Override whether a higher or lower score is better for one metric; `DIRECTION` is `higher`, `lower` or `none` (`none` leaves the metric out). Repeat for several metrics. Needed for a metric perturbstats does not know. |
| `--n-boot N` | `10000` | Bootstrap resamples for the ranges and the noise comparison. |
| `--n-perm N` | `10000` | Most random sign patterns of the sign-flip test; all patterns are used when there are few perturbations. |
| `--level LEVEL` | `0.95` | Width of the ranges, strictly between 0 and 1. |
| `--alpha ALPHA` | `0.05` | Adjusted p-value at or below which a gap is a win, strictly between 0 and 1. |
| `--method {bh,holm}` | `bh` | Adjustment of the p-values across metrics: `bh` (Benjamini-Hochberg) or `holm`. |
| `--seed SEED` | `0` | Random seed, a whole number of at least 0; the same seed gives the same results. |
| `--title TEXT` | `Model A vs model B: gap per metric` | Title above the forest plot; give an empty string (`--title ""`) for no title. |
| `--dpi DPI` | `150` | Resolution of `forest.png` in dots per inch. |

`perturbstats --version` prints the version; `perturbstats --help` prints the help of the
command and of `compare`.

## Output and exit codes

On success the command prints the count lines of the summary (how many metrics are "A better",
"B better" and "no clear difference" and, with `--ceiling`, how many are beyond or within the
data noise), then the paths of the three files it wrote, and exits with 0.

On a usage or input error (a missing or malformed file, an unknown metric, an invalid setting,
an `--out` path that is a file) it prints one `error: ...` line, writes nothing and exits with 2.
Warnings from the readers (for example perturbations present in only one model, or a ceiling
with missing values) are printed as one `warning: ...` line each and do not change the exit
code.
