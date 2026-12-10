"""perturbstats: does model A really beat model B on cell-eval scores?

Paired comparisons of perturbation-response models with 95% ranges,
multiple-testing-adjusted verdicts and a comparison to the noise in the real data.
"""

from importlib.metadata import version

from perturbstats.comparison import ComparisonResult, ComparisonSettings, compare
from perturbstats.io import (
    CeilingScores,
    CeilingWarning,
    PairedScores,
    PairingWarning,
    SchemaError,
    read_ceiling,
    read_pair,
    read_scores,
)
from perturbstats.metrics import (
    METRICS,
    Direction,
    MetricInfo,
    UnknownMetricError,
    metric_info,
    resolve_directions,
)
from perturbstats.simulate import SimulatedScores, simulate_scores

__version__: str = version("perturbstats")
"""The installed version of perturbstats, for example ``"0.1.0"``."""

__all__ = [
    "METRICS",
    "CeilingScores",
    "CeilingWarning",
    "ComparisonResult",
    "ComparisonSettings",
    "Direction",
    "MetricInfo",
    "PairedScores",
    "PairingWarning",
    "SchemaError",
    "SimulatedScores",
    "UnknownMetricError",
    "__version__",
    "compare",
    "metric_info",
    "read_ceiling",
    "read_pair",
    "read_scores",
    "resolve_directions",
    "simulate_scores",
]
