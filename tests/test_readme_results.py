"""The README's showcase results match the files in showcase/ (checklist item REL-01).

The "## Showcase results" section of README.md describes the two showcase comparisons in free
text. These tests keep that text tied to the files it describes:

- the subsections, forest plots, table and summary links and the Parse credit are present;
- every number in the section can be traced to a showcase file: a value of one of the four
  ``table.csv`` files formatted as ``summary.md`` formats it (3 significant digits, optional
  sign), a count derived from those tables, a count from a summary's "Not compared" list or a
  fact from one of the two ``manifest.json`` files inside the score zips, or one of a short list
  of explicit exceptions;
- each comparison's verdict counts and "hold up" counts are the ones computed from its table.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
SHOWCASE = REPO / "showcase"

SECTION_TITLE = "## Showcase results"
NORMAN_TITLE = "### Development set: Norman et al. 2019"
PARSE_TITLE = "### Headline set: Parse 10M PBMC cytokine atlas"
PARSE_LINK = (
    "https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/"
)

# Numbers allowed in the section although no showcase file holds them: the confidence level,
# the test level, the number of sign patterns of 12 donors and the smallest two-sided p-value
# it allows (2 / 4096, rounded), the year in "Norman et al. 2019", "10" of "10M" / "10 Million",
# the licence version "4.0" of "CC BY-NC 4.0", and 90, the number of cytokines in Parse's own
# description of the atlas (the run scores the 87 that the pseudobulk files hold).
EXCEPTION_INTEGERS = frozenset({95, 4096, 2019, 10, 90})
EXCEPTION_DECIMALS = frozenset({"0.05", "0.0005", "4.0"})
# Version strings (three dotted parts) allowed in the section.
EXCEPTION_VERSIONS = frozenset({"0.8.8", "0.8.2"})

DECIMAL_COLUMNS = ("gap", "gap_low", "gap_high", "mean_a", "mean_b", "noise", "p_adjusted")


@dataclass(frozen=True)
class Comparison:
    """One showcase comparison: its folder, model name and baseline label in the README."""

    folder: str
    model: str
    baseline: str  # as written in "Against the <baseline> baseline, ..."
    subsection: str


COMPARISONS = (
    Comparison("norman/gears_vs_mean", "GEARS", "mean-response", NORMAN_TITLE),
    Comparison("norman/gears_vs_linear", "GEARS", "linear", NORMAN_TITLE),
    Comparison("cytokine/cpa_vs_mean", "CPA", "mean-response", PARSE_TITLE),
    Comparison("cytokine/cpa_vs_linear", "CPA", "linear", PARSE_TITLE),
)


# ---------------------------------------------------------------------------------------------
# Reading the README
# ---------------------------------------------------------------------------------------------


def _section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.find("\n" + SECTION_TITLE + "\n")
    assert start >= 0, f"README.md has no {SECTION_TITLE!r} section"
    end = text.find("\n## ", start + 1)
    assert end >= 0, f"no '## ' heading after {SECTION_TITLE!r}"
    return text[start + 1 : end]


def _subsection(title: str) -> str:
    section = _section()
    start = section.find("\n" + title + "\n")
    assert start >= 0, f"the showcase section has no {title!r} subsection"
    end = section.find("\n### ", start + 1)
    return section[start + 1 :] if end < 0 else section[start + 1 : end]


def _comparison_text(comp: Comparison) -> str:
    """The text from "Against the <baseline> baseline, <model> ..." to the next "Against the"."""
    sub = " ".join(_subsection(comp.subsection).split())  # line breaks as spaces
    opener = f"Against the {comp.baseline} baseline, {comp.model} "
    start = sub.find(opener)
    assert start >= 0, f"{comp.subsection!r} has no sentence starting {opener!r}"
    end = sub.find("Against the ", start + len(opener))
    return sub[start:] if end < 0 else sub[start:end]


def _prose(section: str) -> str:
    """The section without the parts whose digits are not numbers of the results.

    Removed: fenced code blocks (commands), HTML comments and tags, link and image targets,
    bare URLs, and inline code spans that contain a letter (metric names, paths, command-line
    options).
    """
    text = re.sub(r"```.*?```", " ", section, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\]\([^)]*\)", "] ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"`[^`]*[A-Za-z][^`]*`", " ", text)
    return text


VERSION_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w.])")
NUMBER_RE = re.compile(r"(?<![\w.\-+\u2212])([+\-\u2212]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\w)")


def _numbers(text: str) -> Iterator[str]:
    """Yield every numeric token in ``text`` (with its sign), version strings excluded."""
    for version in VERSION_RE.findall(text):
        assert version in EXCEPTION_VERSIONS, (
            f"version string {version!r} in the README's showcase section is not in the "
            f"allowed list {sorted(EXCEPTION_VERSIONS)}"
        )
    text = VERSION_RE.sub(" ", text)
    for match in NUMBER_RE.finditer(text):
        sign, whole, frac = match.groups()
        yield (sign.replace("\u2212", "-")) + whole + (frac or "")


# ---------------------------------------------------------------------------------------------
# Reading the showcase files
# ---------------------------------------------------------------------------------------------


def _table(folder: str) -> list[dict[str, str]]:
    with (SHOWCASE / folder / "table.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fmt(value: float) -> set[str]:
    """``value`` as summary.md writes it (3 significant digits), with and without a sign."""
    return {f"{value:.3g}", f"{value:+.3g}"}


@dataclass(frozen=True)
class Counts:
    a_better: int
    b_better: int
    no_clear: int
    hold_up_a: int
    hold_up_b: int
    beyond: int
    within: int
    wins_within: int
    partial_ceiling: int


def _counts(rows: list[dict[str, str]]) -> Counts:
    def hold(verdict: str) -> int:
        return sum(
            r["verdict"] == verdict and r["noise_label"] == "beyond data noise" for r in rows
        )

    wins = [r for r in rows if r["verdict"] != "no clear difference"]
    return Counts(
        a_better=sum(r["verdict"] == "A better" for r in rows),
        b_better=sum(r["verdict"] == "B better" for r in rows),
        no_clear=sum(r["verdict"] == "no clear difference" for r in rows),
        hold_up_a=hold("A better"),
        hold_up_b=hold("B better"),
        beyond=sum(r["noise_label"] == "beyond data noise" for r in rows),
        within=sum(r["noise_label"] == "within data noise" for r in rows),
        wins_within=sum(r["noise_label"] == "within data noise" for r in wins),
        partial_ceiling=sum(int(r["n_ceiling"]) < int(r["n"]) for r in rows),
    )


def _not_compared(folder: str) -> int:
    summary = (SHOWCASE / folder / "summary.md").read_text(encoding="utf-8")
    part = summary.split("## Not compared", 1)[1].split("\n## ", 1)[0]
    return sum(line.startswith("- ") for line in part.splitlines())


def _manifest(zip_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        manifest: dict[str, Any] = json.loads(zf.read("manifest.json"))
    return manifest


def _manifest_integers() -> set[int]:
    norman = _manifest(SHOWCASE / "norman" / "norman_scores.zip")
    parse = _manifest(SHOWCASE / "cytokine" / "parse_scores.zip")
    ints = {
        norman["split"]["seed"],
        norman["gears"]["epochs"],
        norman["gears"]["seed"],
        norman["counts"]["perturbations"]["test"],
        len(norman["test_perturbations"]),
        parse["seed"],
        parse["counts"]["donors"],
        parse["counts"]["cytokines"],
        parse["counts"]["rows"],
        parse["counts"]["cell_types"],
        parse["genes"]["per_fold"],
        len(parse["folds"]),
    }
    for fold in parse["folds"]:
        ints |= {len(fold["test"]), len(fold["train"]), fold["n_genes"]}
    for fold in parse["cpa"]["per_fold"].values():
        ints |= {fold["epochs_run"], fold["best_validation_epoch"]}
    return ints


def _allowed() -> tuple[set[int], set[str]]:
    """Integers and formatted decimals that can be traced to a showcase file."""
    ints = set(_manifest_integers()) | set(EXCEPTION_INTEGERS)
    decimals = set(EXCEPTION_DECIMALS)
    for comp in COMPARISONS:
        rows = _table(comp.folder)
        c = _counts(rows)
        ints |= {len(rows), *vars(c).values(), c.hold_up_a + c.hold_up_b}
        ints |= {_not_compared(comp.folder)}
        for row in rows:
            ints |= {int(row["n"]), int(row["n_ceiling"])}
            if row["n_groups"]:
                ints.add(int(row["n_groups"]))
            for col in DECIMAL_COLUMNS:
                decimals |= _fmt(float(row[col]))
    return ints, decimals


def _traceable(token: str, ints: set[int], decimals: set[str]) -> bool:
    if "." in token:
        return token in decimals
    value = token.lstrip("+-")
    if "," in value:
        if not re.fullmatch(r"\d{1,3}(,\d{3})+", value):
            return False
    elif len(value) > 4:  # five digits or more must use a thousands comma, as the summaries do
        return False
    return not token.startswith("+") and int(value.replace(",", "")) in ints


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------


def test_section_is_between_how_to_read_and_citing() -> None:
    text = README.read_text(encoding="utf-8")
    positions = [text.find(h) for h in ("## How to read the result", SECTION_TITLE, "## Citing")]
    assert -1 not in positions and positions == sorted(positions), positions


def test_subsections_exist() -> None:
    for title in (NORMAN_TITLE, PARSE_TITLE, "### Limitations", "### Data and credits"):
        _subsection(title)


@pytest.mark.parametrize("comp", COMPARISONS, ids=lambda c: c.folder)
def test_forest_plot_and_links_point_to_existing_files(comp: Comparison) -> None:
    # The links carry a GitHub prefix so that they also work on the PyPI project page, which
    # cannot resolve relative paths. Only the tail is pinned here; the file must still exist.
    sub = _subsection(comp.subsection)
    for name in ("forest.png", "table.csv", "summary.md"):
        path = f"showcase/{comp.folder}/{name}"
        assert (REPO / path).is_file(), path
        assert f"{path})" in sub, f"{comp.subsection!r} does not link {path}"
    assert "![Forest plot" in sub and f"showcase/{comp.folder}/forest.png)" in sub


def test_linear_plot_shown_and_mean_plot_collapsed() -> None:
    for title, model in ((NORMAN_TITLE, "gears"), (PARSE_TITLE, "cpa")):
        sub = _subsection(title)
        details = re.search(r"<details>.*?</details>", sub, flags=re.DOTALL)
        assert details is not None, f"{title!r} has no <details> block"
        assert f"{model}_vs_mean/forest.png" in details.group(0)
        assert f"{model}_vs_linear/forest.png" not in details.group(0)
        assert f"{model}_vs_linear/forest.png" in sub


def test_parse_licence_and_credit() -> None:
    section = _section()
    assert "CC BY-NC 4.0" in section
    assert PARSE_LINK in section
    assert "Parse Biosciences" in section


def test_every_number_is_traceable_to_a_showcase_file() -> None:
    ints, decimals = _allowed()
    untraced = [tok for tok in _numbers(_prose(_section())) if not _traceable(tok, ints, decimals)]
    assert not untraced, (
        "numbers in the README's showcase section that match no showcase file (table.csv "
        f"values to 3 significant digits, derived counts, manifest facts): {untraced}"
    )


@pytest.mark.parametrize("comp", COMPARISONS, ids=lambda c: c.folder)
def test_verdict_and_hold_up_counts_match_the_table(comp: Comparison) -> None:
    rows = _table(comp.folder)
    c = _counts(rows)
    text = _comparison_text(comp)
    triple = (
        f"Against the {comp.baseline} baseline, {comp.model} is better on {c.a_better} of "
        f"{len(rows)} metrics, the baseline on {c.b_better}, and there is no clear difference "
        f"on {c.no_clear}."
    )
    assert text.startswith(triple), f"expected {triple!r}, README has {text[:160]!r}"
    total = c.hold_up_a + c.hold_up_b
    hold = (
        f"{total} {'win holds' if total == 1 else 'wins hold'} up ({c.hold_up_a} for "
        f"{comp.model}, {c.hold_up_b} for the baseline)"
    )
    assert hold in text, f"expected {hold!r} in the {comp.folder} paragraph: {text!r}"
    for row in rows:
        if row["verdict"] != "no clear difference" and row["noise_label"] == "beyond data noise":
            assert f"`{row['metric']}`" in text or (
                row["metric"].startswith("discrimination_score_")
                and "three discrimination scores" in text
            ), f"{row['metric']} holds up but is not named in the {comp.folder} paragraph"


def test_number_check_catches_an_untraceable_number() -> None:
    ints, decimals = _allowed()
    tokens = list(_numbers(_prose("gap +0.0859 and 9 of 24 metrics; `overlap_at_50`; 1,044")))
    assert tokens == ["+0.0859", "9", "24", "1,044"]
    bad = [t for t in tokens if not _traceable(t, ints, decimals)]
    assert bad == ["+0.0859", "24"]
