"""Keep the Colab notebooks in sync with the repository (checklist items NORM-02, CYTO-01).

The notebooks cannot clone the private repository, so they carry copies of repository files in
``%%writefile`` cells (``showcase/baselines.py``, and for the cytokine notebook also
``showcase/cytokine.py``, ``showcase/cpa_runner.py`` and ``showcase/persist.py``), and the
cytokine notebook carries the pinned package list of its CPA environment
(``showcase/cpa_requirements.txt``) as the tuple ``CPA_PACKAGES`` in its first code cell. This
script

- rewrites those cells from the current repository files (byte for byte),
- rewrites the ``CPA_PACKAGES = (...)`` block from the requirements file (one quoted pin per
  line, comments and blank lines left out), and
- clears every code cell's outputs and execution count,

and writes the notebook as nbformat does (JSON, indent 1, sorted keys, final newline).
Standard library only.

Usage::

    python scripts/build_notebooks.py          # update the notebooks in place
    python scripts/build_notebooks.py --check  # exit 1 if a notebook is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final = Path(__file__).resolve().parents[1]

EMBEDS: Final[dict[str, dict[str, tuple[str, str]]]] = {
    "notebooks/norman_gears.ipynb": {
        # cell id -> (file written by the cell, repository file it copies)
        "embedded-baselines": ("baselines.py", "showcase/baselines.py"),
    },
    "notebooks/parse_cpa.ipynb": {
        "embedded-baselines": ("baselines.py", "showcase/baselines.py"),
        "embedded-cytokine": ("cytokine.py", "showcase/cytokine.py"),
        "embedded-cpa-runner": ("cpa_runner.py", "showcase/cpa_runner.py"),
        "embedded-persist": ("persist.py", "showcase/persist.py"),
    },
}
"""Notebook -> its embedded-file cells."""

PINNED_LISTS: Final[dict[str, dict[str, tuple[str, str]]]] = {
    "notebooks/parse_cpa.ipynb": {
        # cell id -> (tuple name in that cell, requirements file it copies)
        "settings-and-checks": ("CPA_PACKAGES", "showcase/cpa_requirements.txt"),
    },
}
"""Notebook -> cells holding a pinned package tuple copied from a requirements file."""


def requirement_lines(text: str) -> list[str]:
    """The pins of a requirements file: every line except blank lines and comments."""
    pins = [line.strip() for line in text.splitlines()]
    return [pin for pin in pins if pin and not pin.startswith("#")]


def with_pinned_tuple(source: str, name: str, pins: list[str]) -> str:
    """``source`` with the block ``NAME = (`` ... ``)`` replaced by one quoted pin per line."""
    lines = source.splitlines(keepends=True)
    start = [i for i, line in enumerate(lines) if line == f"{name} = (\n"]
    if len(start) != 1:
        raise SystemExit(f"expected one line '{name} = (' in the cell")
    end = next(i for i in range(start[0] + 1, len(lines)) if lines[i] == ")\n")
    block = [f"{name} = (\n", *(f'    "{pin}",\n' for pin in pins), ")\n"]
    return "".join(lines[: start[0]] + block + lines[end + 1 :])


def writefile_source(target: str, text: str) -> str:
    """The source of a cell that writes ``text`` to ``target`` (an IPython cell magic)."""
    return f"%%writefile {target}\n{text}"


def render(notebook: dict[str, Any]) -> str:
    """The notebook as nbformat writes it."""
    return json.dumps(notebook, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def build(path: str, root: Path = REPO_ROOT) -> str:
    """Return the up-to-date text of the notebook at ``root / path``."""
    notebook = json.loads((root / path).read_text(encoding="utf-8"))
    embeds = EMBEDS.get(path, {})
    pinned = PINNED_LISTS.get(path, {})
    found: set[str] = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell_id = cell.get("id")
        if cell_id in embeds:
            target, source = embeds[cell_id]
            text = (root / source).read_text(encoding="utf-8")
            cell["source"] = writefile_source(target, text).splitlines(keepends=True)
            found.add(cell_id)
        if cell_id in pinned:
            name, source = pinned[cell_id]
            pins = requirement_lines((root / source).read_text(encoding="utf-8"))
            text = "".join(cell["source"])
            cell["source"] = with_pinned_tuple(text, name, pins).splitlines(keepends=True)
            found.add(cell_id)
    missing = sorted((set(embeds) | set(pinned)) - found)
    if missing:
        raise SystemExit(f"{path}: no cell with id {', '.join(missing)}")
    return render(notebook)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="Only check; change nothing.")
    args = parser.parse_args(argv)
    stale: list[str] = []
    for path in EMBEDS:
        current = (REPO_ROOT / path).read_text(encoding="utf-8")
        wanted = build(path)
        if current == wanted:
            continue
        stale.append(path)
        if not args.check:
            (REPO_ROOT / path).write_text(wanted, encoding="utf-8")
            print(f"updated {path}")
    if args.check and stale:
        print("out of date (run python scripts/build_notebooks.py): " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
