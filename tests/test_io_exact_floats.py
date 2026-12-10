"""The numbers perturbstats reads from a CSV are exactly the numbers written in it.

Regression test for the CI failure on Python 3.10 / pandas 2: pandas 2's default C float
parser is not correctly rounded (``0.9082970298332481`` came back as ``0.908297029833248``),
pandas 3's is. perturbstats must not depend on that: every reader parses the text exactly, on
every supported pandas. The hard cases below were all read one unit in the last place off by
pandas 2.3.3's default parser; the random values add many more such cases.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from perturbstats import read_ceiling, read_pair, read_scores

HARD_CASES = [
    0.9082970298332481,
    0.38961038961038963,
    0.4782608695652174,
    0.1,
    1.0 / 3.0,
    2.0 / 3.0,
    0.7 + 0.1,
    np.nextafter(1.0, 0.0),
    np.nextafter(0.5, 1.0),
    1.7976931348623157e308,
    2.2250738585072014e-308,
    5e-324,
    -0.30000000000000004,
    123456.78901234567,
    9.999999999999999e-05,
]


def _values(n_rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    random = np.concatenate(
        [rng.random(n_rows * 3), rng.normal(scale=1e3, size=n_rows), rng.random(n_rows) * 1e-7]
    )
    values = np.concatenate([np.asarray(HARD_CASES), random])
    return values[: n_rows * 4].reshape(n_rows, 4)


def _write(path: Path, values: np.ndarray, extra: str | None = None) -> list[str]:
    """Write ``values`` with repr() precision (shortest exact text); return the ids."""
    ids = [f"P{i:04d}" for i in range(values.shape[0])]
    header = "perturbation,m0,m1,m2,m3" + (f",{extra}" if extra else "")
    lines = [header]
    for i, row in enumerate(values):
        fields = [ids[i], *(repr(float(v)) for v in row)]
        if extra:
            fields.append(f"D{i % 3}")
        lines.append(",".join(fields))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ids


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = _values(200, 1), _values(200, 2), _values(200, 3)
    _write(tmp_path / "a.csv", a)
    _write(tmp_path / "b.csv", b)
    _write(tmp_path / "c.csv", c)
    return tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv", a, b, c


def test_hard_cases_are_in_the_written_files(
    files: tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    a_path, *_ = files
    text = a_path.read_text(encoding="utf-8")
    for value in HARD_CASES:
        assert repr(float(value)) in text


def test_read_scores_is_exact(
    files: tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    a_path, _, _, a, _, _ = files
    scores = read_scores(a_path)
    np.testing.assert_array_equal(scores.to_numpy(), a, strict=True)


def test_read_pair_and_ceiling_are_exact(
    files: tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    a_path, b_path, c_path, a, b, c = files
    pair = read_pair(a_path, b_path)
    order = np.argsort(pair.perturbations)  # ids were written in sorted order
    np.testing.assert_array_equal(pair.a[order], a, strict=True)
    np.testing.assert_array_equal(pair.b[order], b, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ceiling = read_ceiling(c_path, pair)
    np.testing.assert_array_equal(ceiling.values[order], c, strict=True)


def test_read_with_group_column_is_exact(tmp_path: Path) -> None:
    a, b = _values(60, 4), _values(60, 5)
    _write(tmp_path / "a.csv", a, extra="donor")
    _write(tmp_path / "b.csv", b, extra="donor")
    pair = read_pair(tmp_path / "a.csv", tmp_path / "b.csv", group_col="donor")
    order = np.argsort(pair.perturbations)
    np.testing.assert_array_equal(pair.a[order], a, strict=True)
    np.testing.assert_array_equal(pair.b[order], b, strict=True)
