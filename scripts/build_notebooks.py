"""Keep the Colab notebooks in sync with the repository (checklist item NORM-02).

The notebooks cannot clone the private repository, so they carry a copy of
``showcase/baselines.py`` in a ``%%writefile baselines.py`` cell. This script

- rewrites that cell from the current ``showcase/baselines.py`` (byte for byte), and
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
}
"""Notebook -> its embedded-file cells."""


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
    missing = sorted(set(embeds) - found)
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
