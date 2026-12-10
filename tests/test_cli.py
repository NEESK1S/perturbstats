"""Tests for the command line ``perturbstats compare`` (checklist item API-02).

Verify steps: the CLI writes table.csv, summary.md and forest.png from the cell-eval fixtures,
and ``perturbstats --help`` documents every option. Most tests call :func:`perturbstats.cli.main`
in-process (fast, counted by coverage); two run the installed entry points end to end.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import perturbstats as ps
from perturbstats import cli
from perturbstats.comparison import TABLE_COLUMNS

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cell_eval"
A_CSV = FIXTURES / "modelA" / "results.csv"
B_CSV = FIXTURES / "modelB" / "results.csv"
CEILING_CSV = FIXTURES / "real" / "ceiling_results.csv"
N_METRICS = 23  # compared metrics of the fixtures
OUTPUTS = ("table.csv", "summary.md", "forest.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FAST = ["--n-boot", "200", "--n-perm", "200"]
N_DONORS = 4


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _assert_outputs(out_dir: Path) -> None:
    for name in OUTPUTS:
        path = out_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name


def _assert_user_error(code: int, err: str, out_dir: Path) -> None:
    assert code == 2
    assert "error:" in err
    assert "Traceback" not in err
    assert not out_dir.exists()


def _raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"perturbation": str})


def _donor_of(perturbation: str) -> str:
    return f"D{int(perturbation[1:]) % N_DONORS:02d}"


def _write(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------------------------
# the SPEC invocation and the outputs
# --------------------------------------------------------------------------------------------


def test_spec_invocation_writes_all_three_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """SPEC.md section 4, as written, from tests/fixtures/cell_eval (default settings)."""
    monkeypatch.chdir(FIXTURES)
    out_dir = tmp_path / "report"
    code, out, err = _run(
        [
            "compare",
            "modelA/results.csv",
            "modelB/results.csv",
            "--ceiling",
            "real/ceiling_results.csv",
            "--out",
            f"{out_dir}/",
        ],
        capsys,
    )
    assert code == 0, err
    assert err == ""
    _assert_outputs(out_dir)

    table = pd.read_csv(out_dir / "table.csv")
    assert len(table) == N_METRICS
    assert tuple(table.columns) == TABLE_COLUMNS

    expected = ps.compare(
        "modelA/results.csv", "modelB/results.csv", ceiling="real/ceiling_results.csv"
    )
    assert (out_dir / "summary.md").read_text(encoding="utf-8") == expected.to_markdown()
    assert (out_dir / "forest.png").read_bytes().startswith(PNG_SIGNATURE)

    # the short report: the count lines of the summary and the three paths
    for line in ps.comparison.count_lines(expected):
        assert line in out
    for name in OUTPUTS:
        assert str(out_dir / name) in out


def test_table_csv_round_trips(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "report"
    args = [str(A_CSV), str(B_CSV), "--ceiling", str(CEILING_CSV), *FAST]
    code, _, err = _run(["compare", *args, "--out", str(out_dir)], capsys)
    assert code == 0, err
    expected = ps.compare(A_CSV, B_CSV, ceiling=CEILING_CSV, n_boot=200, n_perm=200).table
    back = pd.read_csv(out_dir / "table.csv")
    assert list(back.columns) == list(expected.columns)

    numeric = [
        "n",
        "mean_a",
        "mean_b",
        "gap",
        "gap_low",
        "gap_high",
        "p_value",
        "p_adjusted",
        "noise",
        "excess",
        "excess_low",
        "n_ceiling",
    ]
    pd.testing.assert_frame_equal(
        back[numeric],
        expected[numeric],
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=0.0,
    )
    # n_groups is all NA without grouping
    assert back["n_groups"].isna().all()
    assert expected["n_groups"].isna().all()
    # text labels; empty strings come back as NaN
    text = ["metric", "direction", "verdict", "noise_basis", "noise_label", "noise_reason"]
    read_text = back[text].astype(object)
    read_text = read_text.where(read_text.notna(), "")
    pd.testing.assert_frame_equal(read_text, expected[text].astype(object))


def test_existing_outputs_are_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "report"
    out_dir.mkdir()
    for name in OUTPUTS:
        (out_dir / name).write_text("old")
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV), *FAST, "--out", str(out_dir)], capsys)
    assert code == 0, err
    assert (out_dir / "table.csv").read_text().startswith("metric,direction,")
    assert (out_dir / "forest.png").read_bytes().startswith(PNG_SIGNATURE)


def test_nested_out_dir_is_created(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "a" / "b" / "c"
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV), *FAST, "--out", str(out_dir)], capsys)
    assert code == 0, err
    _assert_outputs(out_dir)


def test_without_ceiling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "report"
    code, out, err = _run(["compare", str(A_CSV), str(B_CSV), *FAST, "--out", str(out_dir)], capsys)
    assert code == 0, err
    _assert_outputs(out_dir)
    table = pd.read_csv(out_dir / "table.csv")
    assert (table["noise_label"] == "not available").all()
    assert "Noise comparison" not in out
    summary = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "no ceiling file given" in summary


def test_options_reach_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--method, --level, --alpha, --seed, --title and --dpi are passed through."""
    out_dir = tmp_path / "report"
    code, _, err = _run(
        [
            "compare",
            str(A_CSV),
            str(B_CSV),
            "--n-boot",
            "300",
            "--n-perm",
            "250",
            "--level",
            "0.9",
            "--alpha",
            "0.01",
            "--method",
            "holm",
            "--seed",
            "7",
            "--title",
            "My title",
            "--dpi",
            "60",
            "--out",
            str(out_dir),
        ],
        capsys,
    )
    assert code == 0, err
    expected = ps.compare(
        A_CSV, B_CSV, n_boot=300, n_perm=250, level=0.9, alpha=0.01, method="holm", seed=7
    )
    assert (out_dir / "summary.md").read_text(encoding="utf-8") == expected.to_markdown()
    assert "Holm" in expected.to_markdown()
    back = pd.read_csv(out_dir / "table.csv")
    pd.testing.assert_series_equal(
        back["p_adjusted"], expected.table["p_adjusted"], check_exact=False, rtol=1e-12
    )


def test_seed_reproducibility(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tables = []
    for run in ("one", "two"):
        out_dir = tmp_path / run
        code, _, err = _run(
            [
                "compare",
                str(A_CSV),
                str(B_CSV),
                "--ceiling",
                str(CEILING_CSV),
                *FAST,
                "--seed",
                "3",
                "--out",
                str(out_dir),
            ],
            capsys,
        )
        assert code == 0, err
        tables.append((out_dir / "table.csv").read_bytes())
    assert tables[0] == tables[1]


# --------------------------------------------------------------------------------------------
# grouping and directions
# --------------------------------------------------------------------------------------------


def test_group_col(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frames = {}
    for name, path in (("a", A_CSV), ("b", B_CSV)):
        frame = _raw(path)
        frame["donor"] = [_donor_of(p) for p in frame["perturbation"]]
        frames[name] = _write(frame, tmp_path / f"{name}.csv")
    out_dir = tmp_path / "report"
    code, _, err = _run(
        [
            "compare",
            str(frames["a"]),
            str(frames["b"]),
            "--ceiling",
            str(CEILING_CSV),
            "--group-col",
            "donor",
            *FAST,
            "--out",
            str(out_dir),
        ],
        capsys,
    )
    assert code == 0, err
    table = pd.read_csv(out_dir / "table.csv")
    assert (table["n_groups"] == N_DONORS).all()
    assert "donor" not in set(table["metric"])
    summary = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert f"whole groups ({N_DONORS} groups)" in summary
    expected = ps.compare(
        frames["a"],
        frames["b"],
        ceiling=CEILING_CSV,
        group_col="donor",
        n_boot=200,
        n_perm=200,
    )
    assert summary == expected.to_markdown()


def test_groups_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ids = _raw(A_CSV)["perturbation"]
    mapping = pd.DataFrame({"perturbation": ids, "donor": [_donor_of(p) for p in ids]})
    groups = _write(mapping, tmp_path / "groups.csv")
    out_dir = tmp_path / "report"
    code, _, err = _run(
        ["compare", str(A_CSV), str(B_CSV), "--groups", str(groups), *FAST, "--out", str(out_dir)],
        capsys,
    )
    assert code == 0, err
    table = pd.read_csv(out_dir / "table.csv")
    assert (table["n_groups"] == N_DONORS).all()
    expected = ps.compare(A_CSV, B_CSV, groups=groups, n_boot=200, n_perm=200)
    assert (out_dir / "summary.md").read_text(encoding="utf-8") == expected.to_markdown()


def test_direction_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "report"
    code, _, err = _run(
        [
            "compare",
            str(A_CSV),
            str(B_CSV),
            "--direction",
            "mae=none",
            "--direction",
            "pearson_delta=lower",
            *FAST,
            "--out",
            str(out_dir),
        ],
        capsys,
    )
    assert code == 0, err
    table = pd.read_csv(out_dir / "table.csv")
    assert "mae" not in set(table["metric"])
    assert table.set_index("metric").loc["pearson_delta", "direction"] == "lower"
    summary = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "`mae`: direction set to 'none'" in summary


@pytest.mark.parametrize(
    "value", ["mae", "mae=", "=higher", "mae=up", "mae=higher=lower", "mae = higher"]
)
def test_malformed_direction_is_a_usage_error(
    value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "report"
    code, _, err = _run(
        ["compare", str(A_CSV), str(B_CSV), "--direction", value, "--out", str(out_dir)], capsys
    )
    _assert_user_error(code, err, out_dir)
    assert "--direction" in err


def test_unknown_metric_then_direction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = {}
    for name, path in (("a", A_CSV), ("b", B_CSV)):
        frame = _raw(path)
        frame["my_score"] = range(len(frame))
        files[name] = _write(frame, tmp_path / f"{name}.csv")
    out_dir = tmp_path / "report"
    base = ["compare", str(files["a"]), str(files["b"]), *FAST, "--out", str(out_dir)]

    code, _, err = _run(base, capsys)
    _assert_user_error(code, err, out_dir)
    assert "my_score" in err
    assert "--direction METRIC=higher|lower|none" in err

    code, _, err = _run([*base, "--direction", "my_score=higher"], capsys)
    assert code == 0, err
    table = pd.read_csv(out_dir / "table.csv")
    assert "my_score" in set(table["metric"])


# --------------------------------------------------------------------------------------------
# warnings and errors
# --------------------------------------------------------------------------------------------


def test_pairing_warning_is_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b = _write(_raw(B_CSV).iloc[1:], tmp_path / "b.csv")
    out_dir = tmp_path / "report"
    code, _, err = _run(
        [
            "compare",
            str(A_CSV),
            str(b),
            "--ceiling",
            str(CEILING_CSV),
            *FAST,
            "--out",
            str(out_dir),
        ],
        capsys,
    )
    assert code == 0, err
    _assert_outputs(out_dir)
    lines = err.splitlines()
    assert lines, "expected a warning on stderr"
    assert all(line.startswith("warning: ") for line in lines), err
    assert any("Dropped 1 perturbation" in line for line in lines)
    assert "PairingWarning" not in err  # not Python's default warning format
    assert "warnings.warn" not in err


def test_other_warnings_keep_python_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only UserWarnings (the readers') become ``warning:`` lines; others pass through."""
    real_compare = cli.compare

    def noisy_compare(*args: Any, **kwargs: Any) -> ps.ComparisonResult:
        warnings.warn("from a dependency", RuntimeWarning, stacklevel=1)
        return real_compare(*args, **kwargs)

    monkeypatch.setattr(cli, "compare", noisy_compare)
    out_dir = tmp_path / "report"
    with pytest.warns(RuntimeWarning, match="from a dependency"):
        code, _, err = _run(
            ["compare", str(A_CSV), str(B_CSV), *FAST, "--out", str(out_dir)], capsys
        )
    assert code == 0
    assert "warning: from a dependency" not in err
    _assert_outputs(out_dir)


def test_os_error_without_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_compare(*args: Any, **kwargs: Any) -> ps.ComparisonResult:
        raise OSError("device not ready")

    monkeypatch.setattr(cli, "compare", failing_compare)
    out_dir = tmp_path / "report"
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV), "--out", str(out_dir)], capsys)
    _assert_user_error(code, err, out_dir)
    assert err == "error: device not ready\n"


def test_missing_input_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "report"
    missing = tmp_path / "nope" / "results.csv"
    code, _, err = _run(["compare", str(missing), str(B_CSV), "--out", str(out_dir)], capsys)
    _assert_user_error(code, err, out_dir)
    assert str(missing) in err


def test_missing_ceiling_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "report"
    missing = tmp_path / "ceiling.csv"
    code, _, err = _run(
        ["compare", str(A_CSV), str(B_CSV), "--ceiling", str(missing), "--out", str(out_dir)],
        capsys,
    )
    _assert_user_error(code, err, out_dir)
    assert str(missing) in err


def test_schema_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("")
    out_dir = tmp_path / "report"
    code, _, err = _run(["compare", str(bad), str(B_CSV), "--out", str(out_dir)], capsys)
    _assert_user_error(code, err, out_dir)
    assert "empty" in err


def test_out_is_an_existing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "report"
    out_file.write_text("keep me")
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV), "--out", str(out_file)], capsys)
    assert code == 2
    assert err.startswith("error: ")
    assert "Traceback" not in err
    assert out_file.read_text() == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report"]


def test_out_parent_is_a_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    out_dir = blocker / "report"
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV), *FAST, "--out", str(out_dir)], capsys)
    assert code == 2
    assert err.startswith("error: ")
    assert "Traceback" not in err
    assert blocker.read_text() == "x"


def test_missing_out_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    code, _, err = _run(["compare", str(A_CSV), str(B_CSV)], capsys)
    assert code == 2
    assert "error:" in err
    assert "--out" in err
    assert "Traceback" not in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("option", "value"),
    [("--level", "1.5"), ("--alpha", "0"), ("--n-boot", "0"), ("--seed", "-1")],
)
def test_invalid_setting(
    option: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "report"
    code, _, err = _run(
        ["compare", str(A_CSV), str(B_CSV), option, value, "--out", str(out_dir)], capsys
    )
    _assert_user_error(code, err, out_dir)
    assert err.startswith("error: ")
    assert option.lstrip("-").replace("-", "_") in err


@pytest.mark.parametrize(
    ("option", "value"),
    [("--dpi", "0"), ("--dpi", "abc"), ("--n-boot", "1.5"), ("--method", "bonferroni")],
)
def test_bad_option_value_is_a_usage_error(
    option: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "report"
    code, _, err = _run(
        ["compare", str(A_CSV), str(B_CSV), option, value, "--out", str(out_dir)], capsys
    )
    _assert_user_error(code, err, out_dir)
    assert option in err


# --------------------------------------------------------------------------------------------
# top level, help and version
# --------------------------------------------------------------------------------------------


def test_no_subcommand_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run([], capsys)
    assert code == 2
    assert "usage: perturbstats" in out + err
    assert "compare" in out + err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(["--version"], capsys)
    assert code == 0
    assert out.strip() == f"perturbstats {ps.__version__}"


def _normalised(text: str) -> str:
    return " ".join(text.split())


def _compare_actions() -> list[argparse.Action]:
    sub = cli.build_parser().compare_parser
    assert sub is not None
    return [a for a in sub._actions if not isinstance(a, argparse._HelpAction)]


def test_every_compare_option_has_help() -> None:
    actions = _compare_actions()
    assert actions
    for action in actions:
        assert action.help, f"{action.option_strings or action.dest} has no help text"
        assert action.help != argparse.SUPPRESS


def test_top_level_help_documents_every_option(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify step 2: ``perturbstats --help`` documents every option of ``compare``."""
    code, out, _ = _run(["--help"], capsys)
    assert code == 0
    text = _normalised(out)
    assert "usage: perturbstats" in text
    assert "--version" in text
    for action in _compare_actions():
        if action.option_strings:
            for option in action.option_strings:
                assert re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", text), option
        else:
            assert action.metavar is not None
            assert str(action.metavar) in text
        assert action.help is not None
        first_words = " ".join(action.help.split()[:4])
        assert "%(" not in first_words
        assert first_words in text, first_words
    # the defaults are shown
    for default in ("10000", "0.95", "0.05", "bh", "150"):
        assert f"default: {default}" in text, default
    assert "perturbation" in text  # the --groups file format is described


def test_compare_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(["compare", "--help"], capsys)
    assert code == 0
    text = _normalised(out)
    assert "usage: perturbstats compare" in text
    for action in _compare_actions():
        for option in action.option_strings:
            assert option in text


def test_importing_cli_does_not_import_matplotlib() -> None:
    code = "import sys, perturbstats.cli; print('matplotlib' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False"


# --------------------------------------------------------------------------------------------
# end to end through the installed entry points
# --------------------------------------------------------------------------------------------


def _headless_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "DISPLAY")}
    return env


def _end_to_end(command: list[str], tmp_path: Path) -> None:
    out_dir = tmp_path / "report"
    result = subprocess.run(
        [
            *command,
            "compare",
            "modelA/results.csv",
            "modelB/results.csv",
            "--ceiling",
            "real/ceiling_results.csv",
            *FAST,
            "--out",
            str(out_dir),
        ],
        cwd=FIXTURES,
        env=_headless_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    _assert_outputs(out_dir)
    assert (out_dir / "forest.png").read_bytes().startswith(PNG_SIGNATURE)
    assert "table.csv" in result.stdout


def test_python_dash_m(tmp_path: Path) -> None:
    _end_to_end([sys.executable, "-m", "perturbstats"], tmp_path)


def test_console_script(tmp_path: Path) -> None:
    script = Path(sys.executable).parent / (
        "perturbstats.exe" if os.name == "nt" else "perturbstats"
    )
    if not script.exists():
        pytest.skip(f"console script not installed at {script} (run `uv sync`)")
    _end_to_end([str(script)], tmp_path)


def test_console_script_help(tmp_path: Path) -> None:
    script = Path(sys.executable).parent / (
        "perturbstats.exe" if os.name == "nt" else "perturbstats"
    )
    command = [str(script)] if script.exists() else [sys.executable, "-m", "perturbstats"]
    result = subprocess.run(
        [*command, "--help"], capture_output=True, text=True, check=False, env=_headless_env()
    )
    assert result.returncode == 0, result.stderr
    assert "--ceiling" in result.stdout
    assert "--group-col" in result.stdout
