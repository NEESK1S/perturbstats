"""Checks on the documentation site (checklist item DOC-02).

- Every public name (``perturbstats.__all__`` and ``perturbstats.stats.__all__``) is rendered by
  a ``::: identifier`` directive on some page under docs/api/. This reads the Markdown only, so
  it also runs where mkdocs is not installed (the CI job "lowest dependencies").
- docs/cli.md lists exactly the options of ``perturbstats compare``, with the parser's defaults.
- ``python -m mkdocs build --strict`` succeeds and writes the expected pages (skipped when mkdocs
  is not installed).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

import perturbstats
import perturbstats.stats
from perturbstats.cli import build_parser
from perturbstats.plotting import DEFAULT_TITLE

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
API_DIR = DOCS / "api"
CLI_DOC = DOCS / "cli.md"

DIRECTIVE = re.compile(r"^:::\s+(\S+)\s*$", flags=re.MULTILINE)
EXPECTED_PAGES = (
    "index.html",
    "methods/index.html",
    "validation/index.html",
    "cell-eval-schema/index.html",
    "cli/index.html",
    "api/index.html",
    "api/comparison/index.html",
    "api/io/index.html",
    "api/metrics/index.html",
    "api/stats/index.html",
    "api/simulate/index.html",
    "api/plotting/index.html",
)


# ---------------------------------------------------------------------------------------------
# API reference covers every public name


def _directives() -> list[str]:
    """Identifiers of all ``::: identifier`` lines in docs/api/**/*.md."""
    pages = sorted(API_DIR.rglob("*.md"))
    assert pages, f"no Markdown pages under {API_DIR}"
    found: list[str] = []
    for page in pages:
        found.extend(DIRECTIVE.findall(page.read_text(encoding="utf-8")))
    return found


def _resolve(identifier: str) -> object:
    """Import the longest module prefix of ``identifier`` and get the remaining attributes."""
    parts = identifier.split(".")
    for split in range(len(parts), 0, -1):
        module_name = ".".join(parts[:split])
        try:
            obj: object = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        for attr in parts[split:]:
            obj = getattr(obj, attr)
        return obj
    raise AssertionError(f"cannot import any prefix of {identifier!r}")


def _covered(package: ModuleType, directives: dict[str, object]) -> set[str]:
    """Names of ``package.__all__`` that some directive renders.

    A directive renders a name if it resolves to the very object the package exports under that
    name, or if it names a module whose ``__all__`` contains it.
    """
    covered: set[str] = set()
    for name in package.__all__:
        exported = getattr(package, name)
        for obj in directives.values():
            if obj is exported or (
                isinstance(obj, ModuleType) and name in getattr(obj, "__all__", ())
            ):
                covered.add(name)
                break
    return covered


def test_every_directive_resolves() -> None:
    for identifier in _directives():
        assert identifier.startswith("perturbstats"), identifier
        _resolve(identifier)


@pytest.mark.parametrize("package", [perturbstats, perturbstats.stats], ids=lambda m: m.__name__)
def test_api_reference_documents_every_public_name(package: ModuleType) -> None:
    directives = {identifier: _resolve(identifier) for identifier in _directives()}
    missing = sorted(set(package.__all__) - _covered(package, directives))
    assert not missing, f"{package.__name__}: not on any docs/api page: {missing}"


def test_api_reference_documents_the_plotting_functions() -> None:
    identifiers = set(_directives())
    for name in ("forest_plot", "draw_metric_row"):
        assert f"perturbstats.plotting.{name}" in identifiers, name


# ---------------------------------------------------------------------------------------------
# docs/cli.md matches the parser


def _compare_parser() -> argparse.ArgumentParser:
    parser = build_parser().compare_parser
    assert parser is not None
    return parser


def _optional_actions() -> list[argparse.Action]:
    return [action for action in _compare_parser()._actions if action.option_strings]


def _cli_doc() -> str:
    return CLI_DOC.read_text(encoding="utf-8")


def _option_row(option: str) -> str:
    """The row of the options table that starts with this option."""
    pattern = re.compile(rf"^\|\s*`{re.escape(option)}[ `].*$", flags=re.MULTILINE)
    match = pattern.search(_cli_doc())
    assert match is not None, f"docs/cli.md has no options-table row for {option}"
    return match.group(0)


def test_cli_doc_lists_every_option() -> None:
    text = _cli_doc()
    for action in _optional_actions():
        for option in action.option_strings:
            assert re.search(rf"`{re.escape(option)}[ `]", text), f"{option} not in docs/cli.md"
    for action in _compare_parser()._actions:
        if not action.option_strings:
            assert f"| `{action.metavar}` |" in text, f"argument {action.metavar} not documented"


def test_cli_doc_lists_no_unknown_option() -> None:
    parser = build_parser()
    known = {
        option
        for p in (parser, _compare_parser())
        for action in p._actions
        for option in action.option_strings
    }
    # Long options only: short ones would also match prose such as "python -m".
    documented = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", _cli_doc()))
    unknown = sorted(documented - known)
    assert not unknown, f"docs/cli.md names options the parser does not have: {unknown}"


def test_cli_doc_shows_the_parser_defaults() -> None:
    for action in _optional_actions():
        option = action.option_strings[-1]
        row = _option_row(action.option_strings[0])
        if action.required:
            assert "| required |" in row, f"{option} is required, the table does not say so"
        elif option == "--title":
            assert f"`{DEFAULT_TITLE}`" in row, "--title default differs from DEFAULT_TITLE"
        elif action.default is not None and action.default != argparse.SUPPRESS:
            assert f"| `{action.default}` |" in row, (
                f"{option}: default {action.default!r} not shown in its row: {row}"
            )


def test_cli_doc_shows_the_method_choices() -> None:
    (method,) = [a for a in _optional_actions() if "--method" in a.option_strings]
    assert method.choices is not None
    assert f"`--method {{{','.join(method.choices)}}}`" in _cli_doc()


# ---------------------------------------------------------------------------------------------
# The site builds in strict mode


@pytest.mark.skipif(
    importlib.util.find_spec("mkdocs") is None, reason="mkdocs is not installed (docs group)"
)
def test_mkdocs_build_strict(tmp_path: Path) -> None:
    site = tmp_path / "site"
    env = dict(os.environ, NO_MKDOCS_2_WARNING="1")
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(site)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    seconds = time.perf_counter() - start
    assert proc.returncode == 0, f"mkdocs build --strict failed:\n{proc.stdout}\n{proc.stderr}"
    for page in EXPECTED_PAGES:
        assert (site / page).is_file(), f"{page} was not built"

    methods = (site / "methods" / "index.html").read_text(encoding="utf-8")
    for label in ("beyond data noise", "within data noise"):
        assert label in methods, f"the methods page lacks the label {label!r}"

    home = (site / "index.html").read_text(encoding="utf-8")
    assert "does model A really beat model B" in home  # included from README.md
    assert "--8&lt;--" not in home
    assert "--8<--" not in home
    for page in EXPECTED_PAGES:
        text = (site / page).read_text(encoding="utf-8")
        assert "<p>:::" not in text, f"{page} has an unrendered ::: directive"
    assert seconds < 120, f"the docs build took {seconds:.0f} s"
