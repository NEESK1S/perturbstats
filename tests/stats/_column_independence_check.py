"""Check that each column's results do not depend on the other columns. Run as a script.

Used by ``test_column_independence.py``, which runs this file in subprocesses with different
``OPENBLAS_CORETYPE`` values (the kernel is chosen when NumPy loads OpenBLAS, so it cannot be
changed inside the test process). It compares, with exact equality, every output array of
``weighted_means``, ``bootstrap_mean``, ``sign_flip_test`` and ``noise_comparison`` called on
all columns at once with the same function called on each column alone and on a reordered
subset of columns. Prints the OpenBLAS kernel in use (or "unknown") on the first line, then
"OK", or the mismatches and exit status 1.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from perturbstats.stats import bootstrap_mean, noise_comparison, sign_flip_test
from perturbstats.stats.bootstrap import resample_weights, weighted_means

Arrays = dict[str, npt.NDArray[Any]]

_CORENAME_SYMBOLS = (
    "scipy_openblas_get_corename64_",
    "scipy_openblas_get_corename",
    "openblas_get_corename64_",
    "openblas_get_corename",
)


def openblas_corename() -> str:
    """Name of the OpenBLAS kernel NumPy is using, or "unknown" if it cannot be read."""
    folder = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs")
    for path in glob.glob(os.path.join(folder, "*openblas*")):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for symbol in _CORENAME_SYMBOLS:
            function = getattr(lib, symbol, None)
            if function is not None:
                function.restype = ctypes.c_char_p
                name = function()
                return name.decode() if name else "unknown"
    return "unknown"


def _data(seed: int, n_rows: int, n_cols: int) -> tuple[npt.NDArray[np.float64], ...]:
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.01, 100.0, size=n_cols)  # very different magnitudes per column
    gap = rng.normal(size=(n_rows, n_cols)) * scale + rng.normal(size=n_cols)
    gap[rng.random(gap.shape) < 0.15] = np.nan
    gap[:, 2] = np.where(np.arange(n_rows) % 3 == 0, np.nan, gap[:, 2])
    ceiling = rng.uniform(0.2, 0.95, size=(n_rows, n_cols))
    ceiling[rng.random(ceiling.shape) < 0.1] = np.nan
    groups = rng.integers(0, 15, size=n_rows)
    return gap, ceiling, groups


def _bootstrap(values: npt.NDArray[np.float64], cols: Sequence[int], groups: Any) -> Arrays:
    r = bootstrap_mean(values[:, cols], n_boot=1_500, seed=3, groups=groups, keep_samples=True)
    assert r.samples is not None
    return {"estimate": r.estimate, "low": r.low, "high": r.high, "samples": r.samples.T}


def _sign_flip(values: npt.NDArray[np.float64], cols: Sequence[int], groups: Any) -> Arrays:
    r = sign_flip_test(values[:, cols], n_perm=3_000, seed=3, groups=groups)
    return {"statistic": r.statistic, "p_value": r.p_value}


def _sign_flip_exact(values: npt.NDArray[np.float64], cols: Sequence[int], groups: Any) -> Arrays:
    r = sign_flip_test(values[:, cols], seed=3, groups=groups, exact=True)
    return {"statistic": r.statistic, "p_value": r.p_value}


def _noise(
    gap: npt.NDArray[np.float64], ceiling: npt.NDArray[np.float64]
) -> Callable[[npt.NDArray[np.float64], Sequence[int], Any], Arrays]:
    best = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    spearman_brown = np.array([True, False, False, True, False, False])

    def run(_: npt.NDArray[np.float64], cols: Sequence[int], groups: Any) -> Arrays:
        r = noise_comparison(
            gap[:, cols],
            ceiling[:, cols],
            best[list(cols)],
            spearman_brown[list(cols)],
            n_boot=1_500,
            seed=3,
            groups=groups,
            keep_samples=True,
        )
        assert r.samples is not None
        return {
            "gap": r.gap,
            "noise": r.noise,
            "excess": r.excess,
            "excess_low": r.excess_low,
            "samples": r.samples.T,
        }

    return run


def _weighted(values: npt.NDArray[np.float64], cols: Sequence[int], groups: Any) -> Arrays:
    rng = np.random.default_rng(3)
    weights = next(resample_weights(values.shape[0], 700, rng, groups=groups, chunk_size=700))
    return {"means": weighted_means(weights, values[:, cols]).T}


def check() -> list[str]:
    """Return a description of every mismatch (empty if each column is independent)."""
    problems: list[str] = []
    for n_rows, n_cols in ((300, 6), (17, 6)):
        gap, ceiling, groups = _data(n_rows, n_rows, n_cols)
        everything = list(range(n_cols))
        subsets = [[j] for j in everything] + [[4, 0, 2]]
        functions: dict[str, Callable[[npt.NDArray[np.float64], Sequence[int], Any], Arrays]] = {
            "weighted_means": _weighted,
            "bootstrap_mean": _bootstrap,
            "sign_flip_test": _sign_flip,
            "noise_comparison": _noise(gap, ceiling),
        }
        if n_rows <= 20:
            functions["sign_flip_test(exact)"] = _sign_flip_exact
        for name, function in functions.items():
            for grouping in (None, groups):
                full = function(gap, everything, grouping)
                for cols in subsets:
                    part = function(gap, cols, grouping)
                    for key, value in full.items():
                        if not np.array_equal(value[cols], part[key], equal_nan=True):
                            problems.append(
                                f"{name} {key} (n={n_rows}, groups={grouping is not None}): "
                                f"columns {cols} alone differ from the same columns in a "
                                f"call with all {n_cols} columns"
                            )
    return problems


if __name__ == "__main__":
    print(openblas_corename())
    found = check()
    for problem in found:
        print(problem)
    if found:
        sys.exit(1)
    print("OK")
