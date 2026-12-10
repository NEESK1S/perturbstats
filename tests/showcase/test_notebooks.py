"""Static checks of the Colab notebooks (checklist item NORM-02).

Standard library only (json, ast, re), so they run in every CI job; nothing is executed. The
notebook itself was run end to end in smoke-test mode before the handoff (see
notebooks/README.md).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import run_showcase

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "norman_gears.ipynb"
BASELINES = REPO / "showcase" / "baselines.py"


def _load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_notebooks", REPO / "scripts" / "build_notebooks.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def notebook() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return data


def _source(cell: dict[str, Any]) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else str(source)


def _code_cells(notebook: dict[str, Any]) -> list[dict[str, Any]]:
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _cell(notebook: dict[str, Any], cell_id: str) -> dict[str, Any]:
    matches = [cell for cell in notebook["cells"] if cell.get("id") == cell_id]
    assert len(matches) == 1, f"expected one cell with id {cell_id!r}"
    return matches[0]


def _first_code_tree(notebook: dict[str, Any]) -> ast.Module:
    return ast.parse(_source(_code_cells(notebook)[0]))


def _literal(tree: ast.Module, name: str) -> Any:
    """Value of the module-level ``name = <literal>`` (exactly one such assignment)."""
    values = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]
    assert len(values) == 1, f"expected one top-level assignment to {name}"
    return values[0]


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    """Calls of ``name`` (a plain or dotted name such as ``torch.cuda.is_available``)."""
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == name
    ]


def _stop_messages(node: ast.AST) -> list[str]:
    """The text of every ``stop(...)`` call under ``node`` (f-strings with their holes)."""
    return [ast.unparse(call.args[0]) for call in _calls(node, "stop")]


# ---------------------------------------------------------------------------------------------
# Format


def test_valid_nbformat_4_without_outputs(notebook: dict[str, Any]) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    ids = [cell.get("id") for cell in notebook["cells"]]
    assert len(set(ids)) == len(ids)
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"code", "markdown"}
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], cell["id"]
            assert cell["execution_count"] is None, cell["id"]
        else:
            assert "outputs" not in cell


def test_code_cells_are_valid_python(notebook: dict[str, Any]) -> None:
    for cell in _code_cells(notebook):
        text = _source(cell)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text)  # raises SyntaxError if not
        assert not re.search(r"^\s*[!%]", text, flags=re.MULTILINE), cell["id"]


def test_notebook_is_built_from_the_repository() -> None:
    """scripts/build_notebooks.py would change nothing (embedded file current, no outputs)."""
    builder = _load_builder()
    for path in builder.EMBEDS:
        assert builder.build(path) == (REPO / path).read_text(encoding="utf-8"), path
    assert builder.main(["--check"]) == 0


# ---------------------------------------------------------------------------------------------
# The first code cell: smoke flag, GPU check, installs, stop with a message


def test_first_code_cell_smoke_flag_defaults_to_false(notebook: dict[str, Any]) -> None:
    tree = _first_code_tree(notebook)
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SMOKE_TEST" for t in node.targets)
    ]
    first = assignments[0]
    assert first in tree.body, "the default must be a top-level statement"
    assert isinstance(first.value, ast.Constant) and first.value.value is False
    # The only other assignment sets it to True, and only when the environment variable says so.
    switches = [
        node for node in tree.body if isinstance(node, ast.If) and assignments[1] in node.body
    ]
    assert len(assignments) == 2 and len(switches) == 1
    assert isinstance(assignments[1].value, ast.Constant) and assignments[1].value.value is True
    assert ast.unparse(switches[0].test) == "os.environ.get('PERTURBSTATS_SMOKE_TEST') == '1'"
    # The default comes before the switch, and nothing else touches the flag.
    assert first.lineno < switches[0].lineno


def test_first_code_cell_stops_with_systemexit(notebook: dict[str, Any]) -> None:
    tree = _first_code_tree(notebook)
    stops = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "stop"
    ]
    assert len(stops) == 1
    raises = [node for node in ast.walk(stops[0]) if isinstance(node, ast.Raise)]
    assert len(raises) == 1 and raises[0].exc is not None
    assert ast.unparse(raises[0].exc).startswith("SystemExit(")


def test_first_code_cell_checks_the_gpu_before_installing(notebook: dict[str, Any]) -> None:
    tree = _first_code_tree(notebook)
    guarded = [
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "not SMOKE_TEST"
    ]
    gpu_checks = [
        node
        for block in guarded
        for node in ast.walk(block)
        if isinstance(node, ast.If)
        and _calls(node.test, "torch.cuda.is_available")
        and _calls(node.test, "shutil.which")
    ]
    assert len(gpu_checks) == 1
    assert "nvidia-smi" in ast.unparse(gpu_checks[0].test)
    (message,) = _stop_messages(gpu_checks[0])
    assert "No GPU" in message
    assert "Runtime > Change runtime type > T4 GPU" in message
    assert "Run all again" in message
    installs = [
        call for call in _calls(tree, "run_command") if "Install" in ast.unparse(call.args[1])
    ]
    assert installs, "no install command found"
    assert gpu_checks[0].lineno < min(call.lineno for call in installs)


def test_first_code_cell_installs_pinned_versions_and_checks_them(
    notebook: dict[str, Any],
) -> None:
    tree = _first_code_tree(notebook)
    gears = _literal(tree, "GEARS_PACKAGES")
    cell_eval = _literal(tree, "CELL_EVAL_PACKAGES")
    assert "cell-gears==0.1.2" in gears
    assert any(p.startswith("torch_geometric==") for p in gears)
    assert all("==" in p for p in (*gears, *cell_eval))
    assert not any(p.startswith("cell-eval") for p in gears), "cell-eval needs its own env"
    calls = [ast.unparse(call) for call in _calls(tree, "run_command")]
    assert any("*GEARS_PACKAGES" in c and "pip" in c for c in calls)
    assert any("*CELL_EVAL_PACKAGES" in c and "uv" in c for c in calls)
    assert any("venv" in c and "CELL_EVAL_PYTHON" in c for c in calls)
    # run_command checks the exit code and stops with a message.
    (helper,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_command"
    ]
    text = ast.unparse(helper)
    assert "check=False" in text and "returncode != 0" in text
    assert any("failed" in m for m in _stop_messages(helper))
    # Failed imports stop too.
    tries = [node for node in tree.body if isinstance(node, ast.Try)]
    assert any("from gears import" in ast.unparse(t) and _stop_messages(t) for t in tries)


def test_cell_eval_pinned_to_the_documented_version(notebook: dict[str, Any]) -> None:
    tree = _first_code_tree(notebook)
    schema = (REPO / "docs" / "cell-eval-schema.md").read_text(encoding="utf-8")
    documented = re.search(r"cell-eval \*\*(\d+\.\d+\.\d+)\*\*", schema)
    assert documented is not None
    assert f"cell-eval=={documented.group(1)}" in _literal(tree, "CELL_EVAL_PACKAGES")
    assert _literal(tree, "CELL_EVAL_VERSION") == documented.group(1) == "0.8.2"


# ---------------------------------------------------------------------------------------------
# Agreement with the repository


def test_embedded_baselines_equal_the_repository_file(notebook: dict[str, Any]) -> None:
    cell = _cell(notebook, "embedded-baselines")
    expected = "%%writefile baselines.py\n" + BASELINES.read_text(encoding="utf-8")
    assert _source(cell) == expected


def test_zip_layout_matches_the_reader(notebook: dict[str, Any]) -> None:
    tree = _first_code_tree(notebook)
    assert tuple(_literal(tree, "ZIP_FILES")) == run_showcase.ZIP_FILES
    assert _literal(tree, "SCHEMA_VERSION") == run_showcase.SCHEMA_VERSION
    assert tuple(_literal(tree, "MODELS")) == run_showcase.MODELS


def test_manifest_keys_the_reader_uses(notebook: dict[str, Any]) -> None:
    (zip_cell,) = [c for c in _code_cells(notebook) if c.get("id") == "zip"]
    text = _source(zip_cell)
    for key in ("schema_version", "dataset", "smoke_test", "sha256", "created", "split"):
        assert f'"{key}":' in text
    assert '"dataset": "norman2019"' in text
    assert run_showcase.DATASETS["norman"]["dataset"] == "norman2019"


def test_cell_eval_runs_with_the_ceiling_and_checks_errors(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "cell-eval"))
    for flag in ('"--profile"', '"full"', '"--ceiling"', '"--ceiling-seed"', '"--num-threads"'):
        assert flag in text
    assert "Error computing metric" in text
    assert "returncode != 0" in text
    assert "filecmp.cmp" in text


# ---------------------------------------------------------------------------------------------
# Nothing private in the notebook


def test_no_local_paths_tokens_or_email_addresses() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    for forbidden in ("/tmp/claude", "scratchpad", "/home/", "/root/"):
        assert forbidden not in text
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", text)
    for pattern in (
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_",
        r"hf_[A-Za-z0-9]{20,}",
        r"sk-[A-Za-z0-9]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"(?i)(api[_-]?key|secret|password|token)\s*=\s*['\"]",
    ):
        assert not re.search(pattern, text), pattern


# ---------------------------------------------------------------------------------------------
# Memory (the free Colab runtime), resuming after a crash, the developers' rehearsal


def test_rehearsal_switch_is_off_by_default_and_cpu_only(notebook: dict[str, Any]) -> None:
    text = _source(_code_cells(notebook)[0])
    assert 'REHEARSAL = os.environ.get("PERTURBSTATS_REHEARSAL") == "1" and not SMOKE_TEST' in text
    assert "MIN_RAM_GB = 4 if SMOKE_TEST else 12" in text  # accepts the free 12.7 GiB runtime
    assert 'DEVICE = "cpu" if CPU_RUN else "cuda"' in text
    assert "MAX_TRAIN_BATCHES = 20 if REHEARSAL else None" in text
    assert "EPOCHS = 1 if CPU_RUN else 20" in text


def test_no_high_ram_advice() -> None:
    for path in (NOTEBOOK, REPO / "notebooks" / "README.md"):
        text = path.read_text(encoding="utf-8")
        assert "High-RAM" not in text and "high-RAM" not in text, path


def test_heavy_steps_check_memory_first(notebook: dict[str, Any]) -> None:
    needs = {
        "data-and-split": 'NEEDED_GIB["data"]',
        "train-gears": 'NEEDED_GIB["train"]',
        "predictions": 'NEEDED_GIB["predictions"]',
        "cell-eval": 'NEEDED_GIB["cell-eval"]',
    }
    for cell_id, key in needs.items():
        text = _source(_cell(notebook, cell_id))
        assert f"need_memory({key}" in text, cell_id
        assert "step_begins(" in text and "step_ends(" in text, cell_id
    first = _source(_code_cells(notebook)[0])
    assert "MemAvailable" in first and "memory_log.txt" in first
    assert "Run all again: finished steps are kept on disk and skipped" in first


def test_run_files_are_keyed_on_the_settings_and_written_atomically(
    notebook: dict[str, Any],
) -> None:
    first = _source(_code_cells(notebook)[0])
    assert 'RUN_DIR = WORK / f"run_{RUN_KEY}"' in first
    for name in ("H5AD_DIR", "CELL_EVAL_DIR", "LOG_DIR"):
        assert f"{name} = RUN_DIR / " in first
    for key in ('"smoke_test": SMOKE_TEST', '"rehearsal": REHEARSAL', '"seed": SEED'):
        assert key in first
    for cell_id in ("gears-lean", "train-gears", "predictions", "cell-eval", "zip"):
        assert "os.replace(" in _source(_cell(notebook, cell_id)), cell_id
    assert "RESUMED_STEPS.append(" in _source(_cell(notebook, "train-gears"))
    assert "RESUMED_STEPS.append(" in _source(_cell(notebook, "predictions"))
    assert "RESUMED_STEPS.append(" in _source(_cell(notebook, "cell-eval"))


def test_training_loop_is_gears_own_with_a_checkpoint(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "train-gears"))
    assert "``GEARS.train`` of cell-gears 0.1.2 (gears/gears.py), line for line" in text
    for state in ('"model"', '"best_model"', '"optimizer"', '"scheduler"', '"min_val"', '"rng"'):
        assert state in text
    assert 'if val_metrics["mse_de"] < min_val:' in text  # GEARS's choice of the kept model
    assert "StepLR(optimizer, step_size=1, gamma=0.5)" in text
    assert "clip_grad_value_(self.model.parameters(), clip_value=1.0)" in text
    lean = _source(_cell(notebook, "gears-lean"))
    assert "class LeanPertData(PertData):" in lean
    assert "rng.randint(0, len(ctrl_rows), 1)" in lean  # GEARS's draw, one per cell
    assert "drop_last=True" in lean


def test_manifest_records_memory_settings_and_resumed_steps(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "zip"))
    for key in (
        '"rehearsal": REHEARSAL',
        '"memory": {',
        '"lazy_cell_graphs": True',
        '"control_pairing_seed": SEED',
        '"train_evaluation_cells": "all"',
        '"max_cells_per_condition": None',
        '"max_train_batches_per_epoch": MAX_TRAIN_BATCHES',
        '"resumed_steps": RESUMED_STEPS',
    ):
        assert key in text, key
