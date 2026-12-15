"""Save finished work of the cytokine notebook to a persist folder and restore it (CYTO-01).

Colab's free runtime stops after a few hours and deletes everything on it. The notebook
``notebooks/parse_cpa.ipynb`` therefore saves each finished piece of work to a folder that
outlives the runtime (Google Drive, mounted at ``/content/drive``) and, on a fresh runtime,
restores what matches instead of computing it again. This file holds that logic; the notebook
embeds its text (like ``showcase/cytokine.py``) and its kernel imports it. Standard library
only: the kernel installs nothing.

A saved **unit** is a folder holding copies of some files and, written last, ``complete.json``:
the format, a **fingerprint** (a SHA-256 of everything the files were made from) and the size
and SHA-256 of every file. A unit without ``complete.json`` is unfinished and never used.
Restoring copies the files to the runtime, checks each copy's size and SHA-256, and only then
puts them in place; it is used only if the fingerprint matches. Anything else (no unit, another
fingerprint, a damaged or missing file) is reported as a reason and ignored: the notebook then
computes that piece again. Saving is best-effort: after the notebook's first check that the
folder is writable, a failed save (full Drive, I/O error) gives one warning line, is recorded
for the manifest, and the run goes on.

Folds saved by hand (``check_hand_saved``): files of a fold that someone downloaded from an
earlier, cut-off run (``predictions.npz`` and ``cpa_settings.json``, maybe
``validation_checks.csv`` and the fold's log) carry no fingerprint; they are used only if the
genes, the number of rows, the settings, the package versions and the device all equal what the
runner would use for this fold now (``cpa_runner.py --describe``).
"""

from __future__ import annotations

import array
import ast
import contextlib
import datetime
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "COMPLETE",
    "FORMAT",
    "HandSaved",
    "Persist",
    "Restored",
    "cell_eval_fingerprint",
    "check_hand_saved",
    "content_sha256",
    "fingerprint",
    "fold_fingerprint",
    "prepared_fingerprint",
    "read_npy",
    "read_npz",
]

FORMAT: Final = 1
"""Raise when the layout of a saved unit changes; older units are then not used."""
COMPLETE: Final = "complete.json"
FOLD_INPUT_FILES: Final = (
    "train.npz",
    "train_obs.csv",
    "counterfactual.npz",
    "counterfactual_obs.csv",
    "requests.csv",
)
"""The CPA runner's input files (``cpa_runner.INPUT_FILES``)."""
NOT_TRAINING_SETTINGS: Final = ("checkpoint_dir", "fold_fingerprint")
"""run.json keys that say where to keep state, not how to train (``cpa_runner``'s)."""
HAND_ESSENTIAL: Final = ("predictions.npz", "cpa_settings.json")
HAND_SETTINGS: Final = (
    "n_obs",
    "n_genes",
    "n_requests",
    "seed",
    "fixed_settings",
    "train_arguments",
    "versions",
    "device",
)
"""The entries of a hand-saved ``cpa_settings.json`` that must equal this fold's."""
BLOCK: Final = 2**24


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(BLOCK), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _copy_and_hash(source: Path, target: Path) -> tuple[str, int]:
    """Copy ``source`` to ``target``; return the SHA-256 and size of the bytes written."""
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, target.open("wb") as writer:
        for block in iter(lambda: reader.read(BLOCK), b""):
            writer.write(block)
            digest.update(block)
            size += len(block)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest(), size


def content_sha256(path: Path) -> str:
    """SHA-256 of a file's content; for an ``.npz`` file, of its members' names and bytes.

    The same as ``cpa_runner.content_sha256``: an ``.npz`` file is a zip archive whose headers
    can hold the time it was written, so its members are compared instead.
    """
    if path.suffix != ".npz":
        return _hash_file(path)[0]
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            data = archive.read(name)
            digest.update(f"{name}\0{len(data)}\0".encode())
            digest.update(data)
    return digest.hexdigest()


def fingerprint(parts: Any) -> str:
    """SHA-256 of ``parts`` as canonical JSON."""
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prepared_fingerprint(run_key: str, cytokine_text: str, baselines_text: str) -> str:
    """The prepared data's fingerprint: the run's settings key and the data scripts' texts."""
    return fingerprint(
        {
            "unit": "prepared",
            "run_key": run_key,
            "cytokine.py": _text_sha256(cytokine_text),
            "baselines.py": _text_sha256(baselines_text),
        }
    )


def fold_fingerprint(
    input_dir: Path, run: Mapping[str, Any], cpa_packages: Sequence[str], pipeline: int
) -> str:
    """A CPA fold's fingerprint: its input files, training settings, packages and pipeline.

    ``run`` is the fold's run.json (the keys in ``NOT_TRAINING_SETTINGS`` are left out);
    ``pipeline`` is the notebook's ``CPA_PIPELINE``, raised when the runner's computation
    changes. The runner's own source text is deliberately not part of it.
    """
    return fingerprint(
        {
            "unit": "cpa fold",
            "inputs": {name: content_sha256(input_dir / name) for name in FOLD_INPUT_FILES},
            "settings": {k: v for k, v in run.items() if k not in NOT_TRAINING_SETTINGS},
            "cpa_packages": _text_sha256("\n".join(cpa_packages)),
            "pipeline": pipeline,
        }
    )


def cell_eval_fingerprint(inputs: Mapping[str, str]) -> str:
    """A cell-eval run's fingerprint: the hashes of its input files (``pred``, ``real``)."""
    return fingerprint({"unit": "cell-eval", "inputs": dict(inputs)})


@dataclass
class Restored:
    """The outcome of ``Persist.restore``: ``ok``, or ``reason`` why not."""

    ok: bool
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    bytes: int = 0


class Persist:
    """Saved units under ``root`` (None: persistence is off and every call does nothing)."""

    def __init__(self, root: Path | None, *, echo: Callable[[str], None] = print) -> None:
        self.root = root
        self.echo = echo
        self.saved: list[str] = []
        self.restored: list[str] = []
        self.failures: list[str] = []

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def unit(self, name: str) -> Path:
        if self.root is None:
            raise RuntimeError("persistence is off")
        return self.root / name

    def _record(self, name: str) -> dict[str, Any]:
        record = json.loads((self.unit(name) / COMPLETE).read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"{COMPLETE} is not a JSON object")
        return record

    def is_complete(self, name: str, fingerprint: str) -> bool:
        """Whether ``name`` is saved, complete and made from the same things."""
        if self.root is None:
            return False
        try:
            record = self._record(name)
        except (OSError, ValueError):
            return False
        return record.get("format") == FORMAT and record.get("fingerprint") == fingerprint

    def save(
        self,
        name: str,
        files: Mapping[str, Path],
        fingerprint: str,
        *,
        what: str,
        meta: Mapping[str, Any] | None = None,
    ) -> bool:
        """Copy ``files`` (saved name -> file on the runtime) into unit ``name``; best-effort.

        ``complete.json`` is removed first and written last, so an interrupted save leaves
        an unfinished unit, which is never used. On failure: one warning line, recorded in
        ``failures``, and False.
        """
        if self.root is None:
            return False
        unit = self.unit(name)
        try:
            unit.mkdir(parents=True, exist_ok=True)
            (unit / COMPLETE).unlink(missing_ok=True)
            entries: dict[str, dict[str, Any]] = {}
            for saved_name, source in files.items():
                target = unit / saved_name
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                digest, size = _copy_and_hash(Path(source), partial)
                os.replace(partial, target)
                entries[saved_name] = {"sha256": digest, "bytes": size}
            record = {
                "format": FORMAT,
                "fingerprint": fingerprint,
                "files": entries,
                "meta": dict(meta or {}),
                "saved": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            _write_json_atomic(unit / COMPLETE, record)
        except Exception as error:  # best-effort: never stop the run
            line = (
                f"warning: {what} could not be saved to {unit} ({type(error).__name__}: "
                f"{str(error)[:200]}). The run goes on; if it is cut off, this part is "
                "computed again."
            )
            self.echo(line)
            self.failures.append(line)
            return False
        self.saved.append(name)
        return True

    def restore(
        self, name: str, targets: Mapping[str, Path] | Callable[[str], Path], fingerprint: str
    ) -> Restored:
        """Copy unit ``name`` back to the runtime if it is complete, intact and matching.

        ``targets`` maps each saved name to where it goes (a mapping must cover every saved
        file; a function is asked for each). Every copy is checked (size, SHA-256) before any
        is put in place. Never raises: a problem gives ``Restored(False, reason)``.
        """
        if self.root is None:
            return Restored(False, "persistence is off")
        unit = self.unit(name)
        if not (unit / COMPLETE).is_file():
            reason = "nothing saved yet" if not unit.exists() else "the save was not finished"
            return Restored(False, reason)
        partials: list[Path] = []
        started = time.time()
        try:
            record = self._record(name)
            if record.get("format") != FORMAT:
                return Restored(False, f"saved in format {record.get('format')!r}, not {FORMAT}")
            if record.get("fingerprint") != fingerprint:
                return Restored(False, "saved from other inputs or settings (fingerprint differs)")
            entries = record.get("files")
            if not isinstance(entries, dict) or not entries:
                return Restored(False, f"{COMPLETE} lists no files")
            moves: list[tuple[Path, Path]] = []
            total = 0
            for saved_name, entry in entries.items():
                if callable(targets):
                    target = Path(targets(saved_name))
                elif saved_name in targets:
                    target = Path(targets[saved_name])
                else:
                    return Restored(False, f"unexpected saved file {saved_name}")
                source = unit / saved_name
                if not source.is_file():
                    return Restored(False, f"saved file {saved_name} is missing")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".restoring")
                partials.append(partial)
                digest, size = _copy_and_hash(source, partial)
                if size != entry.get("bytes"):
                    return Restored(
                        False,
                        f"saved file {saved_name} is damaged ({size} bytes, expected "
                        f"{entry.get('bytes')})",
                    )
                if digest != entry.get("sha256"):
                    return Restored(False, f"saved file {saved_name} is damaged (SHA-256 differs)")
                moves.append((partial, target))
                total += size
            for partial, target in moves:
                os.replace(partial, target)
            partials.clear()
        except Exception as error:  # never crash on a bad save: compute it again instead
            return Restored(False, f"{type(error).__name__}: {str(error)[:200]}")
        finally:
            for partial in partials:
                with contextlib.suppress(OSError):
                    partial.unlink(missing_ok=True)
        self.restored.append(name)
        meta = record.get("meta")
        return Restored(
            True,
            meta=dict(meta) if isinstance(meta, dict) else {},
            seconds=round(time.time() - started, 1),
            bytes=total,
        )

    def remove(self, name: str) -> None:
        """Delete unit or folder ``name`` (best-effort, e.g. a fold's checkpoint)."""
        if self.root is None:
            return
        shutil.rmtree(self.unit(name), ignore_errors=True)


def _write_json_atomic(path: Path, record: Mapping[str, Any]) -> None:
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


# Reading .npy/.npz files without numpy (the notebook's kernel has none) ------------------------


@dataclass(frozen=True)
class Array:
    """A 1-D or 2-D array read from an ``.npy`` file: its dtype, shape and values (flat)."""

    descr: str
    shape: tuple[int, ...]
    values: Sequence[Any]


def read_npy(data: bytes) -> Array:
    """Read an ``.npy`` file of little-endian float32/float64 numbers or unicode strings.

    Raises
    ------
    ValueError
        For anything else (other dtypes, Fortran order, a damaged file).
    """
    if data[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy file")
    major = data[6]
    if major == 1:
        (length,) = struct.unpack("<H", data[8:10])
        start = 10
    elif major in (2, 3):
        (length,) = struct.unpack("<I", data[8:12])
        start = 12
    else:
        raise ValueError(f".npy format version {major} is not supported")
    header = ast.literal_eval(data[start : start + length].decode("latin1"))
    if not isinstance(header, dict) or header.get("fortran_order"):
        raise ValueError("unsupported .npy header")
    descr, shape = str(header["descr"]), tuple(int(n) for n in header["shape"])
    body = data[start + length :]
    count = math.prod(shape)
    if descr in ("<f4", "<f8"):
        width = 4 if descr == "<f4" else 8
        if len(body) != count * width:
            raise ValueError(f"expected {count * width} bytes of values, found {len(body)}")
        numbers = array.array("f" if width == 4 else "d")  # compact: millions of values
        numbers.frombytes(body)
        if sys.byteorder != "little":  # pragma: no cover - every machine this runs on
            numbers.byteswap()
        values: Sequence[Any] = numbers
    elif descr.startswith("<U"):
        width = int(descr[2:]) * 4
        if len(body) != count * width:
            raise ValueError(f"expected {count * width} bytes of strings, found {len(body)}")
        values = [
            body[i * width : (i + 1) * width].decode("utf-32-le").rstrip("\0") for i in range(count)
        ]
    else:
        raise ValueError(f"unsupported dtype {descr}")
    return Array(descr=descr, shape=shape, values=values)


def read_npz(path: Path) -> dict[str, Array]:
    """The arrays of an ``.npz`` file (member ``X.npy`` -> key ``X``)."""
    with zipfile.ZipFile(path) as archive:
        return {
            name[: -len(".npy")]: read_npy(archive.read(name))
            for name in archive.namelist()
            if name.endswith(".npy")
        }


# Folds saved by hand ---------------------------------------------------------------------------


@dataclass
class HandSaved:
    """The outcome of ``check_hand_saved``: accepted or not, why, and the files to use."""

    ok: bool
    reason: str
    files: dict[str, Path] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


HAND_CHECKED: Final = "genes, row counts, settings, versions"


def check_hand_saved(folder: Path, expected: Mapping[str, Any], log_name: str) -> HandSaved:
    """Whether a fold's files saved by hand may be used instead of training it again.

    ``expected`` is what ``cpa_runner.py --describe`` prints for this fold now (``genes``,
    ``n_obs``, ``n_genes``, ``n_requests``, ``seed``, ``fixed_settings``, ``train_arguments``,
    ``versions``, ``device``). Accepted only if all hold: ``predictions.npz`` has the fold's
    genes in order and a finite float32 ``X`` of shape (requests, genes), and every entry of
    ``HAND_SETTINGS`` in ``cpa_settings.json`` equals the expected one. ``reason`` names the
    first check that failed. ``validation_checks.csv``, ``history.csv`` and ``log_name`` (the
    fold's log) are optional; the missing ones are listed in ``missing``.
    """
    if not folder.is_dir():
        return HandSaved(False, f"no folder {folder}")
    for name in HAND_ESSENTIAL:
        if not (folder / name).is_file():
            return HandSaved(False, f"{name} is missing")
    try:
        arrays = read_npz(folder / "predictions.npz")
    except (OSError, ValueError, KeyError, SyntaxError, zipfile.BadZipFile, struct.error) as error:
        return HandSaved(False, f"predictions.npz cannot be read ({error})")
    if "X" not in arrays or "genes" not in arrays:
        return HandSaved(False, "predictions.npz has no X or no genes")
    genes = list(expected["genes"])
    if list(arrays["genes"].values) != genes:
        return HandSaved(False, "the genes in predictions.npz are not this fold's genes (in order)")
    x = arrays["X"]
    wanted = (int(expected["n_requests"]), len(genes))
    if x.shape != wanted:
        return HandSaved(False, f"predictions.npz: X has shape {x.shape}, expected {wanted}")
    if x.descr != "<f4":
        return HandSaved(False, f"predictions.npz: X has dtype {x.descr}, expected float32")
    if not all(math.isfinite(v) for v in x.values):
        return HandSaved(False, "predictions.npz: X has NaN or infinite values")
    try:
        settings = json.loads((folder / "cpa_settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return HandSaved(False, f"cpa_settings.json cannot be read ({error})")
    if not isinstance(settings, dict):
        return HandSaved(False, "cpa_settings.json is not a JSON object")
    for key in HAND_SETTINGS:
        if key not in settings:
            return HandSaved(False, f"cpa_settings.json has no {key}")
        if settings[key] != expected[key]:
            return HandSaved(
                False,
                f"cpa_settings.json: {key} is {json.dumps(settings[key])[:300]}, this fold "
                f"needs {json.dumps(expected[key])[:300]}",
            )
    files = {name: folder / name for name in HAND_ESSENTIAL}
    missing = []
    for name in ("validation_checks.csv", "history.csv", log_name):
        if (folder / name).is_file():
            files[name] = folder / name
        else:
            missing.append(name)
    return HandSaved(True, f"checked: {HAND_CHECKED}", files=files, missing=missing)
