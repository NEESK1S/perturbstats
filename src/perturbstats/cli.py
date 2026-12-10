"""Command line: ``perturbstats compare A B [--ceiling C] [--group-col COL] --out DIR``.

Runs :func:`perturbstats.compare` and writes the three outputs of SPEC.md section 4 into ``DIR``:
``table.csv`` (one row per metric), ``summary.md`` (the Markdown summary) and ``forest.png``
(the forest plot). Checklist item API-02.

Exit codes: 0 on success, 2 on a usage or input error (a missing or malformed file, an unknown
metric, an invalid setting, an ``--out`` path that is a file). Errors are printed as one
``error: ...`` line and nothing is written; warnings from the readers are printed as one
``warning: ...`` line each and do not change the exit code.

Importing this module does not import matplotlib; only writing the plot does.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TextIO, get_args

from perturbstats import __version__
from perturbstats.comparison import ComparisonResult, compare, count_lines
from perturbstats.metrics import UnknownMetricError
from perturbstats.stats.multitest import Method

__all__ = ["OUTPUT_FILES", "build_parser", "main"]

PROG: Final = "perturbstats"
TABLE_FILE: Final = "table.csv"
SUMMARY_FILE: Final = "summary.md"
PLOT_FILE: Final = "forest.png"
OUTPUT_FILES: Final[tuple[str, ...]] = (TABLE_FILE, SUMMARY_FILE, PLOT_FILE)
"""Files written into the ``--out`` directory, in order."""

USAGE_ERROR: Final = 2
_WIDTH: Final = 79  # description paragraphs (argparse keeps them as written)
_DIRECTIONS: Final = ("higher", "lower", "none")
_METHODS: Final[tuple[str, ...]] = get_args(Method)

_DESCRIPTION: Final = (
    "Does model A really beat model B? perturbstats compares two models' cell-eval score "
    "tables metric by metric: the mean gap with a 95% range (paired bootstrap), a verdict "
    "from a sign-flip test adjusted across metrics, and whether the gap is larger than the "
    "noise in the real data (cell-eval's real-versus-real ceiling)."
)
_COMPARE_DESCRIPTION: Final = (
    "Compare model A with model B and write table.csv (one row per metric), summary.md (a "
    "short Markdown summary) and forest.png (the gap and its range per metric) into the --out "
    "directory. Files of those names are overwritten."
)
_EPILOG: Final = (
    "example, from a folder holding both models' cell-eval output and the ceiling run:\n"
    "  perturbstats compare modelA/results.csv modelB/results.csv \\\n"
    "    --ceiling real/ceiling_results.csv --out report/"
)


class _TopLevelParser(argparse.ArgumentParser):
    """The ``perturbstats`` parser; its help also prints the full help of ``compare``."""

    compare_parser: argparse.ArgumentParser | None = None

    def format_help(self) -> str:
        text = super().format_help()
        if self.compare_parser is None:
            return text
        return (
            f"{text}\n"
            "command 'compare' (perturbstats compare --help):\n\n"
            f"{self.compare_parser.format_help()}"
        )


def _direction(value: str) -> tuple[str, str]:
    """Parse ``METRIC=DIRECTION`` (argparse type of ``--direction``)."""
    metric, sep, direction = value.partition("=")
    if not sep or not metric or metric != metric.strip() or direction not in _DIRECTIONS:
        raise argparse.ArgumentTypeError(
            f"expected METRIC=DIRECTION with DIRECTION one of {', '.join(_DIRECTIONS)} "
            f"(for example mae=lower), got {value!r}"
        )
    return metric, direction


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid whole number: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def build_parser() -> _TopLevelParser:
    """Return the argument parser of the ``perturbstats`` command.

    The ``compare`` subcommand's parser is available as ``parser.compare_parser``.
    """
    parser = _TopLevelParser(
        prog=PROG,
        description=textwrap.fill(_DESCRIPTION, _WIDTH, break_on_hyphens=False),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{PROG} {__version__}",
        help="Print the perturbstats version and exit.",
    )
    commands = parser.add_subparsers(dest="command", title="commands", metavar="COMMAND")
    sub = commands.add_parser(
        "compare",
        help="Compare model A with model B; write table.csv, summary.md and forest.png.",
        description=textwrap.fill(_COMPARE_DESCRIPTION, _WIDTH, break_on_hyphens=False),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub.add_argument(
        "a",
        metavar="A",
        help="cell-eval per-perturbation results.csv of model A.",
    )
    sub.add_argument(
        "b",
        metavar="B",
        help="cell-eval per-perturbation results.csv of model B (paired with A by "
        "perturbation id).",
    )
    sub.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Directory to write table.csv, summary.md and forest.png into; created (with "
        "its parents) if needed. Required.",
    )
    sub.add_argument(
        "--ceiling",
        metavar="FILE",
        help="cell-eval real-versus-real ceiling_results.csv, for the comparison with the "
        "noise in the real data (default: none, no noise comparison).",
    )
    sub.add_argument(
        "--group-col",
        metavar="COL",
        help="Name of a group column (for example donor) for resampling whole groups. Without "
        "--groups, A and/or B carry it as an extra text column; with --groups, it names the "
        "label column of that file (default: none, perturbations resampled one by one).",
    )
    sub.add_argument(
        "--groups",
        metavar="FILE",
        help="CSV mapping each perturbation to a group: a 'perturbation' column and one label "
        "column (or the column named by --group-col). Group labels in A and B are then "
        "ignored (default: none).",
    )
    sub.add_argument(
        "--direction",
        action="append",
        type=_direction,
        metavar="METRIC=DIRECTION",
        help="Override whether a higher or lower score is better for one metric; DIRECTION is "
        "higher, lower or none (none leaves the metric out). Repeat for several metrics. "
        "Needed for a metric perturbstats does not know (default: built-in directions).",
    )
    sub.add_argument(
        "--n-boot",
        type=int,
        default=10_000,
        metavar="N",
        help="Bootstrap resamples for the ranges and the noise comparison (default: %(default)s).",
    )
    sub.add_argument(
        "--n-perm",
        type=int,
        default=10_000,
        metavar="N",
        help="Most random sign patterns of the sign-flip test; all patterns are used when "
        "there are few perturbations (default: %(default)s).",
    )
    sub.add_argument(
        "--level",
        type=float,
        default=0.95,
        metavar="LEVEL",
        help="Width of the ranges, strictly between 0 and 1 (default: %(default)s).",
    )
    sub.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        metavar="ALPHA",
        help="Adjusted p-value at or below which a gap is a win, strictly between 0 and 1 "
        "(default: %(default)s).",
    )
    sub.add_argument(
        "--method",
        choices=_METHODS,
        default="bh",
        help="Adjustment of the p-values across metrics: bh (Benjamini-Hochberg) or holm "
        "(default: %(default)s).",
    )
    sub.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="SEED",
        help="Random seed, a whole number of at least 0; the same seed gives the same "
        "results (default: %(default)s).",
    )
    sub.add_argument(
        "--title",
        metavar="TEXT",
        help="Title above the forest plot (default: 'Model A vs model B: gap per metric'; "
        "give an empty string for no title).",
    )
    sub.add_argument(
        "--dpi",
        type=_positive_int,
        default=150,
        metavar="DPI",
        help="Resolution of forest.png in dots per inch (default: %(default)s).",
    )
    parser.compare_parser = sub
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``perturbstats`` command with ``argv`` (default: ``sys.argv[1:]``).

    Returns the exit code: 0 on success, 2 on a usage or input error.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # --help, --version or a usage error
        return stop.code if isinstance(stop.code, int) else USAGE_ERROR
    if args.command is None:
        parser.print_help(sys.stderr)
        return USAGE_ERROR
    return _compare(args)


def _compare(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    if out_dir.exists() and not out_dir.is_dir():
        return _error(f"--out {args.out}: exists and is not a directory")

    directions = dict(args.direction) if args.direction else None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compare(
                args.a,
                args.b,
                ceiling=args.ceiling,
                group_col=args.group_col,
                groups=args.groups,
                directions=directions,
                n_boot=args.n_boot,
                n_perm=args.n_perm,
                level=args.level,
                alpha=args.alpha,
                method=args.method,
                seed=args.seed,
            )
    except UnknownMetricError as error:
        _print_warnings(caught)
        return _error(
            f"{error} Hint: tell perturbstats the direction with "
            "--direction METRIC=higher|lower|none."
        )
    except OSError as error:
        _print_warnings(caught)
        return _error(_os_message(error))
    except ValueError as error:
        _print_warnings(caught)
        return _error(str(error))
    _print_warnings(caught)

    try:
        paths = _write_outputs(result, out_dir, title=args.title, dpi=args.dpi)
    except OSError as error:
        return _error(_os_message(error))

    for line in count_lines(result):
        print(line)
    print("Wrote:")
    for path in paths:
        print(f"  {path}")
    return 0


def _write_outputs(
    result: ComparisonResult, out_dir: Path, *, title: str | None, dpi: int
) -> list[Path]:
    """Write the three files into ``out_dir`` (created if needed); return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / TABLE_FILE
    summary_path = out_dir / SUMMARY_FILE
    plot_path = out_dir / PLOT_FILE
    result.table.to_csv(table_path, index=False)
    summary_path.write_text(result.to_markdown(), encoding="utf-8")
    figure = result.plot(title=title)
    figure.savefig(plot_path, dpi=dpi)
    return [table_path, summary_path, plot_path]


def _print_warnings(caught: list[warnings.WarningMessage]) -> None:
    """Print each UserWarning (PairingWarning, CeilingWarning, ...) as one ``warning:`` line.

    Other categories (e.g. a DeprecationWarning from a dependency) are passed back to Python's
    warning machinery unchanged, so the usual filters apply to them.
    """
    for item in caught:
        if issubclass(item.category, UserWarning):
            _print_line("warning", str(item.message), sys.stderr)
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)


def _error(message: str) -> int:
    _print_line("error", message, sys.stderr)
    return USAGE_ERROR


def _print_line(kind: str, message: str, stream: TextIO) -> None:
    print(f"{kind}: {' '.join(message.split())}", file=stream)


def _os_message(error: OSError) -> str:
    if error.filename is not None and error.strerror:
        return f"{error.filename}: {error.strerror}"
    return str(error)
