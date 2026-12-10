"""perturbstats: does model A really beat model B on cell-eval scores?

Paired comparisons of perturbation-response models with 95% ranges,
multiple-testing-adjusted verdicts and a comparison to the noise in the real data.
"""

from importlib.metadata import version

from perturbstats.io import PairedScores, PairingWarning, SchemaError, read_pair, read_scores

__version__: str = version("perturbstats")

__all__ = [
    "PairedScores",
    "PairingWarning",
    "SchemaError",
    "__version__",
    "read_pair",
    "read_scores",
]
