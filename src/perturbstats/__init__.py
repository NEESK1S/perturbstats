"""perturbstats: does model A really beat model B on cell-eval scores?

Paired comparisons of perturbation-response models with 95% ranges,
multiple-testing-adjusted verdicts and a comparison to the noise in the real data.
"""

from importlib.metadata import version

__version__: str = version("perturbstats")

__all__ = ["__version__"]
