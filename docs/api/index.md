# API reference

Everything a user needs is available from the top-level package:

```python
import perturbstats as ps

result = ps.compare("modelA/results.csv", "modelB/results.csv", ceiling="real/ceiling_results.csv")
```

The statistics behind it are in `perturbstats.stats` (`from perturbstats import stats`) and the
forest plot in `perturbstats.plotting`. These pages are generated from the docstrings.

| Page | What is on it |
|---|---|
| [Comparing two models](comparison.md) | `compare`, its result `ComparisonResult` and the settings `ComparisonSettings`. |
| [Reading files](io.md) | `read_scores`, `read_pair`, `read_ceiling`, `PairedScores`, `CeilingScores`, and the warnings and errors of the readers. |
| [Metrics](metrics.md) | The direction registry: `METRICS`, `MetricInfo`, `metric_info`, `resolve_directions`, `Direction`, `UnknownMetricError`. |
| [Statistics](stats.md) | `perturbstats.stats`: paired bootstrap, sign-flip test, adjusted verdicts and the noise comparison. |
| [Simulation](simulate.md) | `simulate_scores` and `SimulatedScores`: score tables with a known answer. |
| [Plotting](plotting.md) | `forest_plot` and `draw_metric_row`. |

## Version

::: perturbstats.__version__
    options:
      heading_level: 3
      show_root_full_path: true
