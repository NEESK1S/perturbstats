# Statistics

`perturbstats.stats` holds the statistics `compare` is built from. Each function works on plain
NumPy arrays, so it can be used on its own. Everything on this page can be imported from
`perturbstats.stats`. Definitions and worked examples: [Methods](../methods.md).

## Paired bootstrap

Module `perturbstats.stats.bootstrap`: the per-perturbation signed gap and its 95% range from a
paired bootstrap over perturbations (or whole groups).

::: perturbstats.stats.bootstrap.signed_gap
    options:
      heading_level: 3

::: perturbstats.stats.bootstrap.bootstrap_mean
    options:
      heading_level: 3

::: perturbstats.stats.bootstrap.BootstrapResult
    options:
      heading_level: 3

::: perturbstats.stats.bootstrap.resample_weights
    options:
      heading_level: 3

::: perturbstats.stats.bootstrap.weighted_means
    options:
      heading_level: 3

## Sign-flip test

Module `perturbstats.stats.permutation`.

::: perturbstats.stats.permutation.sign_flip_test
    options:
      heading_level: 3

::: perturbstats.stats.permutation.PermutationResult
    options:
      heading_level: 3

## Adjusted verdicts

Module `perturbstats.stats.multitest`.

::: perturbstats.stats.multitest.adjust_pvalues
    options:
      heading_level: 3

::: perturbstats.stats.multitest.verdicts
    options:
      heading_level: 3

::: perturbstats.stats.multitest.Verdict
    options:
      heading_level: 3

::: perturbstats.stats.multitest.VERDICTS
    options:
      heading_level: 3

::: perturbstats.stats.multitest.A_BETTER
    options:
      heading_level: 3

::: perturbstats.stats.multitest.B_BETTER
    options:
      heading_level: 3

::: perturbstats.stats.multitest.NO_CLEAR_DIFFERENCE
    options:
      heading_level: 3

::: perturbstats.stats.multitest.Method
    options:
      heading_level: 3

## Noise comparison

Module `perturbstats.stats.noise`.

::: perturbstats.stats.noise.noise_comparison
    options:
      heading_level: 3

::: perturbstats.stats.noise.NoiseResult
    options:
      heading_level: 3

::: perturbstats.stats.noise.NoiseLabel
    options:
      heading_level: 3

::: perturbstats.stats.noise.NOISE_LABELS
    options:
      heading_level: 3

::: perturbstats.stats.noise.BEYOND_NOISE
    options:
      heading_level: 3

::: perturbstats.stats.noise.WITHIN_NOISE
    options:
      heading_level: 3

::: perturbstats.stats.noise.NOISE_NOT_AVAILABLE
    options:
      heading_level: 3

::: perturbstats.stats.noise.FULL_DEPTH
    options:
      heading_level: 3

::: perturbstats.stats.noise.HALF_DEPTH
    options:
      heading_level: 3
