"""Smoke test: the package imports and exposes a version string."""

import perturbstats


def test_version_is_non_empty_string() -> None:
    assert isinstance(perturbstats.__version__, str)
    assert perturbstats.__version__ != ""
