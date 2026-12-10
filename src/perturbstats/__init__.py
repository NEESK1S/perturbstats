"""perturbstats: does model A really beat model B on cell-eval scores?

Paired comparisons of perturbation-response models with 95% ranges,
multiple-testing-adjusted verdicts and a comparison to the noise in the real data.
"""

from importlib.metadata import version

from perturbstats.io import PairedScores, PairingWarning, SchemaError, read_pair, read_scores
from perturbstats.metrics import (
    METRICS,
    Direction,
    MetricInfo,
    UnknownMetricError,
    metric_info,
    resolve_directions,
)

__version__: str = version("perturbstats")

__all__ = [
    "METRICS",
    "Direction",
    "MetricInfo",
    "PairedScores",
    "PairingWarning",
    "SchemaError",
    "UnknownMetricError",
    "__version__",
    "metric_info",
    "read_pair",
    "read_scores",
    "resolve_directions",
]
