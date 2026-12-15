"""Static checks of notebooks/parse_cpa.ipynb (checklist item CYTO-01).

Standard library only (json, ast, re) plus the reader module, so they run in every CI job;
nothing is executed. The notebook itself was run end to end in smoke-test mode and as a
full-data CPU rehearsal before the handoff (see notebooks/README.md).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

import run_showcase

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "parse_cpa.ipynb"
EMBEDDED = {
    "embedded-baselines": ("baselines.py", REPO / "showcase" / "baselines.py"),
    "embedded-cytokine": ("cytokine.py", REPO / "showcase" / "cytokine.py"),
    "embedded-cpa-runner": ("cpa_runner.py", REPO / "showcase" / "cpa_runner.py"),
}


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


def _first(notebook: dict[str, Any]) -> ast.Module:
    return ast.parse(_source(_code_cells(notebook)[0]))


def _literal(tree: ast.Module, name: str) -> Any:
    values = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]
    assert len(values) == 1, f"expected one top-level assignment to {name}"
    return values[0]


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == name
    ]


def _stop_messages(node: ast.AST) -> list[str]:
    return [ast.unparse(call.args[0]) for call in _calls(node, "stop")]


def test_valid_nbformat_4_without_outputs(notebook: dict[str, Any]) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    ids = [cell.get("id") for cell in notebook["cells"]]
    assert len(set(ids)) == len(ids)
    for cell in notebook["cells"]:
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], cell["id"]
            assert cell["execution_count"] is None, cell["id"]


def test_code_cells_are_valid_python_without_magics(notebook: dict[str, Any]) -> None:
    for cell in _code_cells(notebook):
        text = _source(cell)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text)
        assert not re.search(r"^\s*[!%]", text, flags=re.MULTILINE), cell["id"]


def test_kernel_cells_import_the_standard_library_only(notebook: dict[str, Any]) -> None:
    """The Colab kernel only orchestrates; numpy, anndata, CPA run in the two uv environments."""
    allowed = {
        "ast", "csv", "datetime", "filecmp", "gc", "hashlib", "json", "os", "platform", "resource",
        "shutil", "subprocess", "sys", "time", "zipfile", "pathlib", "typing", "google",
        "persist",  # showcase/persist.py, embedded; test_persist.py: standard library only
    }  # fmt: skip
    for cell in _code_cells(notebook):
        text = _source(cell)
        if text.startswith("%%writefile "):
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [str(node.module).split(".")[0]]
            else:
                continue
            assert set(names) <= allowed, (cell["id"], names)


def test_embedded_files_equal_the_repository(notebook: dict[str, Any]) -> None:
    for cell_id, (name, path) in EMBEDDED.items():
        expected = f"%%writefile {name}\n" + path.read_text(encoding="utf-8")
        assert _source(_cell(notebook, cell_id)) == expected, cell_id


def test_cpa_packages_are_the_pinned_requirements(notebook: dict[str, Any]) -> None:
    pins = [
        line.strip()
        for line in (REPO / "showcase" / "cpa_requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    packages = _literal(_first(notebook), "CPA_PACKAGES")
    assert list(packages) == pins
    assert all("==" in p for p in packages)
    assert "cpa-tools==0.8.8" in packages
    assert "torch==2.0.0" in packages
    cell_eval = _literal(_first(notebook), "CELL_EVAL_PACKAGES")
    assert cell_eval == ("cell-eval==0.8.2", "pdex==0.3.0")
    assert _literal(_first(notebook), "CELL_EVAL_PYTHON") == "3.12"
    assert _literal(_first(notebook), "CPA_PYTHON") == "3.10"


def test_flags_default_to_the_real_run(notebook: dict[str, Any]) -> None:
    text = _source(_code_cells(notebook)[0])
    tree = _first(notebook)
    assert _literal(tree, "SMOKE_TEST") is False
    assert text.index("SMOKE_TEST = False") < text.index(
        'if os.environ.get("PERTURBSTATS_SMOKE_TEST") == "1":'
    )
    assert 'REHEARSAL = os.environ.get("PERTURBSTATS_REHEARSAL") == "1" and not SMOKE_TEST' in text
    assert "CPU_RUN = SMOKE_TEST or REHEARSAL" in text
    assert "CPA_MAX_EPOCHS = 1 if CPU_RUN else None" in text  # None: CPA's own default
    assert "N_FOLDS = 2 if SMOKE_TEST else 4" in text
    assert "N_GENES = 300 if SMOKE_TEST else 2000" in text
    assert "MIN_RAM_GB = 4 if SMOKE_TEST else 12" in text
    assert _literal(tree, "SMOKE_CYTOKINES") == ["IFN-beta", "IL-10", "IL-4"]
    assert len(_literal(tree, "SMOKE_DONORS")) == 2


def test_gpu_is_checked_before_anything_is_installed_or_downloaded(
    notebook: dict[str, Any],
) -> None:
    tree = _first(notebook)
    guarded = [
        n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not CPU_RUN"
    ]
    gpu = [g for g in guarded if "nvidia-smi" in ast.unparse(g)]
    assert len(gpu) == 1
    (message,) = _stop_messages(gpu[0])
    assert "No GPU: Runtime > Change runtime type > T4 GPU, then Run all again." in message
    first_command = min(call.lineno for call in _calls(tree, "run_command"))
    first_mkdir = min(
        call.lineno
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and ast.unparse(call.func).endswith(".mkdir")
    )
    assert gpu[0].lineno < first_command and gpu[0].lineno < first_mkdir
    # CPA's own torch must see the GPU too.
    text = _source(_code_cells(notebook)[0])
    assert "torch.cuda.is_available()" in text
    assert 'if not CPU_RUN and not cpa_check["cuda"]:' in text


def test_every_stop_is_one_stopped_line(notebook: dict[str, Any]) -> None:
    tree = _first(notebook)
    (stop,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stop"]
    assert "raise SystemExit(f'STOPPED: {message}')" in ast.unparse(stop)


def test_zip_layout_and_manifest_match_the_reader(notebook: dict[str, Any]) -> None:
    tree = _first(notebook)
    assert tuple(_literal(tree, "ZIP_FILES")) == run_showcase.CYTOKINE_ZIP_FILES
    assert _literal(tree, "SCHEMA_VERSION") == run_showcase.SCHEMA_VERSION
    assert tuple(_literal(tree, "MODELS")) == run_showcase.SHOWCASES["parse_cytokines_10m"].models
    text = _source(_cell(notebook, "zip"))
    for key in (
        '"schema_version": SCHEMA_VERSION',
        '"dataset": "parse_cytokines_10m"',
        '"smoke_test": SMOKE_TEST',
        '"rehearsal": REHEARSAL',
        '"created":',
        '"licence_note": "derived score tables only; Parse data CC BY-NC 4.0"',
        '"group_col": "donor"',
        '"run_key": RUN_KEY',
        '"resumed_steps": RESUMED_STEPS',
        '"gpu": GPU_NAME',
        '"sha256": {',
    ):
        assert key in text, key
    assert run_showcase.DATASETS["cytokine"]["dataset"] == "parse_cytokines_10m"


def test_cell_eval_settings_and_checks(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "cell-eval"))
    tree = _first(notebook)
    assert _literal(tree, "PERT_COL") == "cytokine"
    assert _literal(tree, "CONTROL") == "PBS"
    assert _literal(tree, "CEILING_SEED") == 0
    for flag in (
        '"--pert-col",\n                    PERT_COL,',
        '"--control-pert",\n                    CONTROL,',
        '"--profile",\n                    "full",',
        '"--ceiling",\n                    "--ceiling-seed",\n'
        "                    str(CEILING_SEED),",
        '"--num-threads"',
    ):
        assert flag in text, flag
    assert "Error computing metric" in text
    assert "returncode != 0" in text
    assert "filecmp.cmp" in text  # the ceiling is the same for the three models
    assert "scored other cytokines" in text


def test_heavy_steps_check_memory_and_resume(notebook: dict[str, Any]) -> None:
    for cell_id, key in (
        ("prepare", "prepare"),
        ("train-cpa", "cpa"),
        ("predictions", "predictions"),
        ("cell-eval", "cell-eval"),
    ):
        text = _source(_cell(notebook, cell_id))
        assert f'need_memory(NEEDED_GIB["{key}"]' in text, cell_id
        assert "RESUMED_STEPS.append(" in text, cell_id
    assert "RESUMED_STEPS.append(" in _source(_cell(notebook, "download"))
    first = _source(_code_cells(notebook)[0])
    assert 'RUN_DIR = WORK / f"run_{RUN_KEY}"' in first
    assert "Run all again: finished steps are kept on disk and skipped" in first
    assert "os.replace(" in _source(_cell(notebook, "zip"))


def test_cpa_runs_isolated_in_its_own_environment(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "train-cpa"))
    assert '[str(cpa_python), "-I", str(SCRIPT_DIR / "cpa_runner.py"), str(cpa_dir)]' in text


def test_markdown_credits_parse_and_states_the_licence(notebook: dict[str, Any]) -> None:
    text = "".join(_source(c) for c in notebook["cells"] if c["cell_type"] == "markdown")
    assert "Parse Biosciences" in text
    assert "CC BY-NC 4.0" in text
    assert "10 Million Human PBMCs in a Single Experiment" in text
    assert "Runtime > Change runtime type >" in text and "T4 GPU" in text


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


# Google Drive, checkpoints and resuming (Drive rework of CYTO-01) ---------------------------


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _only_when_not_cpu_run(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether ``node`` runs only when CPU_RUN is false (never in the smoke test or rehearsal)."""
    child = node
    while child in parents:
        parent = parents[child]
        if isinstance(parent, ast.If):
            test = ast.unparse(parent.test)
            if child in parent.body and "not CPU_RUN" in test and " or " not in test:
                return True
            if child in parent.orelse and test == "CPU_RUN":
                return True
        child = parent
    return False


def test_persist_is_embedded_byte_for_byte(notebook: dict[str, Any]) -> None:
    expected = "%%writefile persist.py\n" + (REPO / "showcase" / "persist.py").read_text(
        encoding="utf-8"
    )
    assert _source(_cell(notebook, "embedded-persist")) == expected
    ids = [cell.get("id") for cell in notebook["cells"]]
    assert ids.index("embedded-persist") < ids.index("steps-setup")
    setup = _source(_cell(notebook, "steps-setup"))
    assert "import persist" in setup
    assert '"persist.py"' in setup


def test_drive_is_mounted_after_the_gpu_check_and_before_installs(
    notebook: dict[str, Any],
) -> None:
    tree = _first(notebook)
    assert _literal(tree, "SAVE_TO_DRIVE") is True
    assert _literal(tree, "DRIVE_MOUNT") == "/content/drive"
    assert _literal(tree, "DRIVE_FOLDER") == "MyDrive/perturbstats_parse_cpa"
    (mount,) = _calls(tree, "drive.mount")
    gpu = [
        n
        for n in tree.body
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "not CPU_RUN"
        and "nvidia-smi" in ast.unparse(n)
    ]
    assert len(gpu) == 1
    first_command = min(call.lineno for call in _calls(tree, "run_command"))
    first_environment = min(call.lineno for call in _calls(tree, "make_environment"))
    assert gpu[0].end_lineno is not None
    assert gpu[0].end_lineno < mount.lineno < first_command < first_environment
    first_work_dir = min(call.lineno for call in _calls(tree, "WORK.mkdir"))
    assert mount.lineno < first_work_dir
    parents = _parents(tree)
    assert _only_when_not_cpu_run(mount, parents)
    # Declined or failed: one STOPPED line that says what to do.
    handler = parents[parents[mount]]
    while not isinstance(handler, ast.Try):
        handler = parents[handler]
    messages = _stop_messages(handler)
    assert len(messages) == 1
    assert "allow access to Google Drive" in messages[0]
    assert "SAVE_TO_DRIVE = False" in messages[0]
    text = _source(_code_cells(notebook)[0])
    assert 'os.environ.get("PERTURBSTATS_PERSIST_DIR")' in text
    assert "MIN_DRIVE_FREE_GB = 2" in text
    assert "probe_file.write_text" in text and "probe_file.unlink()" in text


def test_google_colab_is_never_imported_in_cpu_runs(notebook: dict[str, Any]) -> None:
    found = 0
    for cell in _code_cells(notebook):
        text = _source(cell)
        if text.startswith("%%writefile "):
            assert "google.colab" not in text, cell["id"]
            continue
        tree = ast.parse(text)
        parents = _parents(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and str(node.module).startswith("google"):
                found += 1
                assert _only_when_not_cpu_run(node, parents), (cell["id"], node.lineno)
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("google") for a in node.names), cell["id"]
    assert found == 2  # drive (step 1) and files (step 9)


def test_every_stop_message_is_one_line(notebook: dict[str, Any]) -> None:
    for cell in _code_cells(notebook):
        text = _source(cell)
        if text.startswith("%%writefile "):
            continue
        for call in _calls(ast.parse(text), "stop"):
            assert len(call.args) == 1
            for node in ast.walk(call.args[0]):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert "\n" not in node.value, (cell["id"], node.value)


def test_steps_save_and_restore_their_work(notebook: dict[str, Any]) -> None:
    download = _source(_cell(notebook, "download"))
    assert 'PERSIST.restore("prepared", PREPARED_UNIT, PREPARED_FINGERPRINT)' in download
    assert download.index("PERSIST.restore(") < download.index('"download",')
    for name in ("X.npy", "obs.csv", "folds.json", "genes.txt", "report.json"):
        assert f'"{name}"' in download
    for name in ('"prepare.json"', '"download.json"', '"logs/download.txt"', '"logs/prepare.txt"'):
        assert name in download
    prepare = _source(_cell(notebook, "prepare"))
    assert 'PERSIST.save("prepared", PREPARED_UNIT, PREPARED_FINGERPRINT' in prepare
    setup = _source(_cell(notebook, "steps-setup"))
    assert "persist.prepared_fingerprint(" in setup
    train = _source(_cell(notebook, "train-cpa"))
    assert "persist.fold_fingerprint(cpa_dir, run_settings, CPA_PACKAGES, CPA_PIPELINE)" in train
    assert train.index("persist.fold_fingerprint(") < train.index("PERSIST.restore(")
    assert train.index('"fold-inputs",') < train.index("PERSIST.restore(")
    assert 'run_settings["checkpoint_dir"]' in train
    assert 'run_settings["fold_fingerprint"] = fold_fp' in train
    assert "persist.check_hand_saved(" in train
    assert '"--describe"' in train
    assert 'PERSIST.remove(f"folds/fold_{index}/checkpoint")' in train
    for source in (
        '"trained in this session"',
        '"restored from Drive (fingerprint matched)"',
        'f"restored from files saved by hand (checked: {persist.HAND_CHECKED})"',
    ):
        assert source in train
    assert persist_checked() == "genes, row counts, settings, versions"
    cell_eval = _source(_cell(notebook, "cell-eval"))
    assert "persist.cell_eval_fingerprint(inputs)" in cell_eval
    assert "PERSIST.restore(unit, unit_files, unit_fingerprint)" in cell_eval
    assert "PERSIST.save(" in cell_eval
    zip_cell = _source(_cell(notebook, "zip"))
    for key in (
        '"drive": {',
        '"used": PERSIST.enabled',
        '"restored": DRIVE_RESTORED',
        '"save_failures": PERSIST.failures',
        '"source": CPA_SOURCES[index]',
        '"resumed_from_epochs": list(record.get("resumed_from_epochs", []))',
    ):
        assert key in zip_cell, key
    assert "text_or_note(" in zip_cell  # a fold saved by hand may lack its log
    assert 'PERSIST.save(\n    "final"' in zip_cell


def persist_checked() -> str:
    import persist

    return persist.HAND_CHECKED


def test_smoke_flags_and_pipeline(notebook: dict[str, Any]) -> None:
    text = _source(_code_cells(notebook)[0])
    assert (
        'SMOKE_CPA_DEFAULTS = SMOKE_TEST and os.environ.get("PERTURBSTATS_SMOKE_CPA_DEFAULTS") '
        '== "1"' in text
    )
    assert "if SMOKE_CPA_DEFAULTS:\n    CPA_MAX_EPOCHS = CPA_CHECK_VAL_EVERY = None" in text
    assert 'if SMOKE_CPA_DEFAULTS:\n    RUN_SETTINGS["smoke_cpa_defaults"] = True' in text
    assert _literal(_first(notebook), "CPA_PIPELINE") == 1
    # The developers' interruption hook is never set by the notebook (only the embedded runner
    # mentions it).
    for cell in notebook["cells"]:
        if not _source(cell).startswith("%%writefile cpa_runner.py"):
            assert "PERTURBSTATS_TEST_DIE" not in _source(cell), cell["id"]
            assert "PERTURBSTATS_TEST_FAIL_RESUME" not in _source(cell), cell["id"]


def test_markdown_explains_drive_and_cut_offs(notebook: dict[str, Any]) -> None:
    text = "".join(_source(c) for c in notebook["cells"] if c["cell_type"] == "markdown")
    assert "No expression data leaves Colab" not in text
    assert "The zip holds only score tables and logs, no expression data." in text
    assert "MyDrive/perturbstats_parse_cpa/saved_by_hand/fold_<k>/" in text
    assert "about 0.6 GB of" in text and "do not share it" in text
    assert "delete the folder `MyDrive/perturbstats_parse_cpa`" in text
    assert "notebook commit f6040fd" in text
    assert "0.32" in text and "36.5 min" in text


def test_failed_resumes_reach_the_manifest_only_when_there_were_any(
    notebook: dict[str, Any],
) -> None:
    zip_cell = _source(_cell(notebook, "zip"))
    assert '{"resume_failures": list(record["resume_failures"])}' in zip_cell
    assert 'if record.get("resume_failures")\n                else {}' in zip_cell
    assert 'record.get("resume_failures")' in _source(_cell(notebook, "train-cpa"))


def test_step_5_does_not_promise_identical_gpu_results(notebook: dict[str, Any]) -> None:
    text = _source(_cell(notebook, "step-5"))
    assert "the result is the same as without the interruption" not in text
    assert "On CPU a continued fold was checked to give bitwise the same result" in text
    assert "on the GPU two runs of the same fold can differ in the last digits anyway" in text
