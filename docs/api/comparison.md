# Comparing two models

`compare` is the main entry point: it reads both models' cell-eval score tables (and,
optionally, the real-versus-real ceiling), compares them metric by metric and returns a
`ComparisonResult` with the table, a Markdown summary and the forest plot. How each number is
defined: [Methods](../methods.md).

::: perturbstats.comparison.compare

::: perturbstats.comparison.ComparisonResult

::: perturbstats.comparison.ComparisonSettings

::: perturbstats.comparison.TABLE_COLUMNS
