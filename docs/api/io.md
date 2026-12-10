# Reading files

Readers for cell-eval's per-perturbation `results.csv` and the real-versus-real
`ceiling_results.csv`. The file layout they expect is described in
[cell-eval file layout](../cell-eval-schema.md). `compare` calls them for you; use them directly
to inspect or reuse the paired scores.

::: perturbstats.io.read_scores

::: perturbstats.io.read_pair

::: perturbstats.io.read_ceiling

::: perturbstats.io.PairedScores

::: perturbstats.io.CeilingScores

## Warnings and errors

::: perturbstats.io.PairingWarning
    options:
      heading_level: 3

::: perturbstats.io.CeilingWarning
    options:
      heading_level: 3

::: perturbstats.io.SchemaError
    options:
      heading_level: 3
