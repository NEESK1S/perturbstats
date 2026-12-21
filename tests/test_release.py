"""Release preparation for v0.1.0 (checklist item REL-02).

Fast checks on the files only; nothing is built here (`uv build` is run by hand).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import perturbstats

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 (tomli is a dependency of pytest there)
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
RELEASE_VERSION = "0.1.0"

# What the source distribution may hold (besides the PKG-INFO the build backend adds).
SDIST_ALLOWED = {"src/perturbstats", "README.md", "LICENSE", "CHANGELOG.md", "pyproject.toml"}
SDIST_FORBIDDEN = (
    "showcase",
    "notebooks",
    ".claude",
    "CLAUDE.md",
    "SPEC.md",
    "KICKOFF.md",
    "claude-progress.txt",
    "feature_list.json",
    "init.sh",
)


def _pyproject() -> dict[str, Any]:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


def test_version_is_release_version() -> None:
    assert _pyproject()["project"]["version"] == RELEASE_VERSION


def test_installed_version_matches_pyproject() -> None:
    assert perturbstats.__version__ == _pyproject()["project"]["version"]


def test_changelog_first_entry_is_release_version() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## [")]
    assert headings, "CHANGELOG.md has no '## [' version heading"
    match = re.fullmatch(r"## \[(?P<version>[^\]]+)\] - (?P<date>\d{4}-\d{2}-\d{2})", headings[0])
    assert match is not None, headings[0]
    assert match["version"] == RELEASE_VERSION


def test_sdist_holds_only_package_files() -> None:
    sdist = _pyproject()["tool"]["hatch"]["build"]["targets"]["sdist"]
    paths = sdist.get("only-include", sdist.get("include"))
    assert paths, "no sdist include rule in pyproject.toml"
    normalised = {str(p).strip("/") for p in paths}
    assert normalised <= SDIST_ALLOWED, normalised - SDIST_ALLOWED
    assert "src/perturbstats" in normalised
    for path in normalised:
        for forbidden in SDIST_FORBIDDEN:
            assert forbidden not in path, (path, forbidden)


def test_citation_file_matches_the_release() -> None:
    lines = (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    for required in (
        "cff-version: 1.2.0",
        "title: perturbstats",
        f"version: {RELEASE_VERSION}",
        "license: MIT",
        'repository-code: "https://github.com/NEESK1S/perturbstats"',
    ):
        assert required in lines, required


def test_wheel_rule_unchanged() -> None:
    wheel = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/perturbstats"]


def test_readme_no_longer_says_unreleased() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "not released" not in text
    assert "under development" not in text.lower()
    assert "CHANGELOG.md" in text
