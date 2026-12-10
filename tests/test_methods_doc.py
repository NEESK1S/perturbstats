"""Light checks on docs/methods.md (checklist item STAT-05).

The document defines the noise comparison before it is coded. These tests make sure it cannot
silently lose what the checklist requires: the section, its formulas, its labels and the key
numbers of both worked examples.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from perturbstats.stats import VERDICTS

DOC = Path(__file__).resolve().parents[1] / "docs" / "methods.md"

NOISE_LABELS = {"beyond data noise", "within data noise"}
SECTIONS = (
    "1. What is compared",
    "2. Gap",
    "3. 95% range",
    "4. Test and verdict",
    "5. Noise comparison",
    "6. Reading the results together",
    "7. Limitations",
)


@pytest.fixture(scope="module")
def text() -> str:
    assert DOC.is_file(), f"{DOC} is missing"
    return DOC.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def noise_section(text: str) -> str:
    """Text from the 'Noise comparison' heading up to the next heading of the same level."""
    match = re.search(r"^(#+) [^\n]*Noise comparison[^\n]*$", text, flags=re.MULTILINE)
    assert match is not None, "no heading line containing 'Noise comparison'"
    level = match.group(1)
    rest = text[match.end() :]
    end = re.search(rf"^{level} ", rest, flags=re.MULTILINE)
    return rest if end is None else rest[: end.start()]


def _code_blocks(markdown: str) -> list[str]:
    return re.findall(r"^\s*```[^\n]*\n(.*?)^\s*```", markdown, flags=re.MULTILINE | re.DOTALL)


def test_title_and_sections_in_order(text: str) -> None:
    assert text.startswith("# Methods\n")
    positions = []
    for title in SECTIONS:
        match = re.search(rf"^## {re.escape(title)}\s*$", text, flags=re.MULTILINE)
        assert match is not None, f"missing section heading '## {title}'"
        positions.append(match.start())
    assert positions == sorted(positions)


def test_noise_section_has_formulas_in_a_code_block(noise_section: str) -> None:
    blocks = "\n".join(_code_blocks(noise_section))
    assert blocks, "the Noise comparison section has no code block"
    squashed = re.sub(r"\s+", "", blocks)
    for formula in (
        "u_i=|best-c_i|",
        "N=1-C=(1-c)/(1+c)",
        "N=u",
        "E=|D|-N",
        "E_r=sign(D)*D_r-N_r",
    ):
        assert formula in squashed, f"formula {formula!r} not in a code block of the section"


def test_noise_section_has_labels(noise_section: str) -> None:
    for label in ("beyond data noise", "within data noise", "not available"):
        assert f'"{label}"' in noise_section, f'label "{label}" missing from the section'
    assert "L > 0" in noise_section


@pytest.mark.parametrize("number", ["0.1111", "0.2389", "0.05", "-0.035"])
def test_noise_section_has_worked_example_numbers(noise_section: str, number: str) -> None:
    assert re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", noise_section), number


def test_noise_labels_are_spelled_exactly(text: str) -> None:
    quoted = re.findall(r'"([^"\n]*noise[^"\n]*)"', text)
    assert quoted, "no quoted noise label found"
    wrong = sorted({q for q in quoted if "data noise" in q and q not in NOISE_LABELS})
    assert not wrong, f"misspelled noise labels: {wrong}"


def test_verdict_labels_match_the_code(text: str) -> None:
    for label in VERDICTS:
        assert f'"{label}"' in text, f'verdict label "{label}" missing'
