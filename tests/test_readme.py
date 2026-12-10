"""The README's quickstart runs as written (checklist item DOC-01).

The Python and bash blocks that follow the ``<!-- quickstart:python -->`` and
``<!-- quickstart:bash -->`` markers are executed exactly as written, in a fresh directory, so
the README cannot drift from what the library really does. The output excerpt shown in the
README must appear verbatim in the real output.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SUMMARY_TITLE = "# Model A vs model B: perturbstats comparison"

REQUIRED_REFERENCES = (
    "https://doi.org/10.1016/j.cell.2026.07.052",
    "https://github.com/ArcInstitute/cell-eval",
    "https://doi.org/10.1126/science.aax4438",
    "https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/",
    "https://doi.org/10.1038/s41587-023-01905-6",
    "https://doi.org/10.15252/msb.202211517",
    "CC BY-NC 4.0",
)


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _block_after(marker: str, language: str) -> str:
    """Return the body of the first fenced block that follows ``marker``."""
    text = _readme()
    tag = f"<!-- {marker} -->"
    start = text.find(tag)
    assert start >= 0, f"README.md has no {tag!r} marker"
    pattern = re.compile(r"\s*```" + re.escape(language) + r"\n(.*?)\n```", re.DOTALL)
    match = pattern.match(text, start + len(tag))
    assert match is not None, f"no ```{language} block directly after {tag!r} in README.md"
    return match.group(1) + "\n"


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "DISPLAY")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def _run_python_quickstart(workdir: Path) -> subprocess.CompletedProcess[str]:
    script = workdir / "quickstart.py"
    script.write_text(_block_after("quickstart:python", "python"), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=workdir,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Run the Python quickstart once; return the working directory and its stdout."""
    workdir = tmp_path_factory.mktemp("readme_quickstart")
    proc = _run_python_quickstart(workdir)
    assert proc.returncode == 0, f"Python quickstart failed:\n{proc.stdout}\n{proc.stderr}"
    return workdir, proc.stdout


def test_python_quickstart_runs(quickstart: tuple[Path, str]) -> None:
    workdir, stdout = quickstart
    assert SUMMARY_TITLE in stdout
    forest = workdir / "forest.png"
    assert forest.is_file()
    assert forest.read_bytes()[:8] == PNG_SIGNATURE


def test_bash_quickstart_runs(quickstart: tuple[Path, str]) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available on this machine")
    workdir, _ = quickstart
    script = workdir / "quickstart.sh"
    script.write_text(_block_after("quickstart:bash", "bash"), encoding="utf-8")
    proc = subprocess.run(
        [bash, "-e", str(script)],
        cwd=workdir,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"bash quickstart failed:\n{proc.stdout}\n{proc.stderr}"
    for name in ("table.csv", "summary.md", "forest.png"):
        assert (workdir / "report" / name).is_file(), f"report/{name} was not written"
    assert (workdir / "report" / "forest.png").read_bytes()[:8] == PNG_SIGNATURE


def test_python_quickstart_has_at_most_five_statements() -> None:
    tree = ast.parse(_block_after("quickstart:python", "python"))
    assert len(tree.body) <= 5, f"the quickstart has {len(tree.body)} statements, not at most 5"


def test_output_excerpt_matches_real_output(quickstart: tuple[Path, str]) -> None:
    _, stdout = quickstart
    rows = [line for line in _block_after("quickstart:output", "text").splitlines() if line]
    table_rows = [line for line in rows if line.startswith("|")]
    assert len(table_rows) >= 3, "the README's output excerpt shows no table rows"
    output_lines = set(stdout.splitlines())
    for line in rows:
        assert line in output_lines, f"README excerpt line not in the real output: {line!r}"


def test_readme_cites_sources_and_has_no_email() -> None:
    text = _readme()
    for reference in REQUIRED_REFERENCES:
        assert reference in text, f"README.md does not contain {reference!r}"
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    assert emails == [], f"README.md contains an email address: {emails}"


def test_readme_relative_links_exist() -> None:
    links = re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", _readme())
    relative = [link for link in links if not re.match(r"[a-z][a-z0-9+.-]*:|#", link)]
    assert relative, "README.md has no relative links (expected docs/ and LICENSE links)"
    for link in relative:
        target = (REPO / link.split("#", 1)[0]).resolve()
        assert target.exists(), f"README.md links to {link!r}, which does not exist"
