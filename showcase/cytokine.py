"""Parse cytokine showcase: data, folds, genes, baselines and cell-eval files (CYTO-01).

The Colab notebook ``notebooks/parse_cpa.ipynb`` embeds this file (it cannot clone the private
repository) and runs it in its cell-eval environment (Python 3.12, cell-eval 0.8.2) as
``python cytokine.py <step> CONFIG``; every step reads the notebook's settings from the JSON
file ``CONFIG``. It imports numpy, pandas, scipy, anndata and ``baselines.py`` (next to it), and
nothing from perturbstats.

Data
----
Parse Biosciences, "10 Million Human PBMCs in a Single Experiment" (CC BY-NC 4.0), file
"Pseudobulks" (``DATA_URL``, a 6.2 GB zip). Inside, ``pseudobulks/pbulk_<cell type>_<cytokine>
.h5ad`` holds one row per donor (12 donors) and ``pseudobulks/PBS_by_well/pbulk_<cell
type>_PBS_sum.h5ad`` one row per donor and PBS well (6 wells per donor); ``X`` holds summed raw
counts. File names are only used to choose files: donor, cytokine and cell type are read from
``obs`` (with stray underscores and spaces removed). Only the chosen members are fetched, by
HTTP range requests (``download``), so the whole zip is never downloaded.

Design (the lead's decisions D1-D8, notebooks/README.md has the reasons)
------------------------------------------------------------------------
- Normalisation (D3): per pseudobulk, counts / total counts x 1e4, then ``log1p``.
- Filters (D4, ``apply_filters``): merged cell types and Platelet dropped; pseudobulks with
  fewer than 10 cells dropped; a cell type kept only if at least 95% of its cytokine
  pseudobulks (donors x cytokines, a missing one counting as too small) have 20 cells or more;
  a donor's cell type needs at least 2 PBS wells left; a cytokine needs at least 4 cell types
  left for a donor (cell-eval's ceiling needs 2 per half), otherwise it is dropped for that
  donor.
- Folds (D5, ``make_folds``): donors sorted by number, shuffled once with
  ``numpy.random.default_rng(seed)``, cut into folds of test donors; of the other donors the
  last one in the shuffled order validates CPA, the rest train it. Every donor is tested once.
- Genes (D6, ``select_genes``): per fold, from the non-test donors only: detected (count > 0)
  in at least 90% of their kept pseudobulks, then the 2,000 with the largest variance of the
  training deltas ``x(d,t,c) - ctrl(d,t)``.
- Deltas (D7): ``ctrl(d,t)`` is the mean of the log-normalised PBS wells of donor d and cell
  type t; a model predicts ``delta(d,t,c)``. Mean baseline: the average of the training delta
  table; linear baseline: intercept + cytokine effect + cell-type effect (ridge), both fitted on
  the table of training deltas labelled ``"<cytokine>+<cell type>"`` (``baselines.py``).
- Response form (D2, ``response_anndata``): for test donor d, ``base(d)`` is the mean of
  ``ctrl(d,t)`` over its kept cell types; a PBS well w is the cell ``base + x(d,t,w) -
  ctrl(d,t)``; a real cytokine cell is ``base + x(d,t,c) - ctrl(d,t)``; a predicted one
  ``base + delta_m(d,t,c)``; values below 0 are set to 0 (the fraction is reported). The
  prediction files carry the same PBS cells as the real file, and the same (cell type,
  cytokine) cells.
- Results (D8, ``combine_results``): cell-eval runs per test donor and model; the per-donor
  tables are stacked with ``perturbation = "<donor>:<cytokine>"`` and a ``donor`` column (the
  only extra column perturbstats accepts, as its ``group_col``).

Steps (``main``): ``download``, ``prepare``, ``fold-inputs``, ``predictions``, ``combine``.
Every step writes its files under temporary names and renames them when complete, and a
finished step is skipped when the notebook runs again.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import importlib
import json
import os
import re
import resource
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.typing import NDArray

try:  # anndata >= 0.11
    _ANNDATA_IO: Any = importlib.import_module("anndata.io")
except ImportError:  # pragma: no cover - older anndata
    _ANNDATA_IO = importlib.import_module("anndata.experimental")
read_elem: Callable[[Any], Any] = _ANNDATA_IO.read_elem

__all__ = [
    "CONTROL",
    "DATA_SIZE",
    "DATA_URL",
    "EXCLUDED_CELL_TYPES",
    "FINE_CELL_TYPES",
    "MERGED_CELL_TYPES",
    "Fold",
    "Member",
    "RangeReader",
    "Settings",
    "apply_filters",
    "check_labels",
    "choose_members",
    "combine_results",
    "control_means",
    "donor_sort_key",
    "download_members",
    "log_normalise",
    "main",
    "make_folds",
    "parse_member",
    "read_obs",
    "response_anndata",
    "select_genes",
    "training_delta_table",
]

DATA_URL: Final = "https://parse-wget.s3.us-west-2.amazonaws.com/10m/pseudobulks_20260203.zip"
DATA_SIZE: Final = 6_219_160_912
"""Size of the zip in bytes (HTTP Content-Length, checked before anything is fetched)."""

CONTROL: Final = "PBS"
PERT_COL: Final = "cytokine"
MERGED_CELL_TYPES: Final = ("B_cell", "CD4_T_cell", "CD8_T_cell", "Mono", "NK")
"""Coarse cell types whose pseudobulks overlap the fine ones (dropped)."""
FINE_CELL_TYPES: Final = (
    "CD14_Mono",
    "CD16_Mono",
    "CD4_Memory_T_cell",
    "CD4_Naive_T_cell",
    "CD8_Memory_T_cell",
    "CD8_Naive_T_cell",
    "Granulocyte",
    "HSPC",
    "ILC",
    "Intermediate_B_cell",
    "MAIT",
    "NKT",
    "NK_CD56hi",
    "NK_CD56low",
    "Naive_B_cell",
    "Plasmablast",
    "Platelet",
    "Treg",
    "cDC",
    "pDC",
)
EXCLUDED_CELL_TYPES: Final = (*MERGED_CELL_TYPES, "Platelet")
KNOWN_CELL_TYPES: Final = (*FINE_CELL_TYPES, *MERGED_CELL_TYPES)
TARGET_SUM: Final = 1e4
GIB: Final = 2**30

# ---------------------------------------------------------------------------------------------
# Settings (the notebook writes them to a JSON file that every step reads)


@dataclass(frozen=True)
class Filters:
    """D4 quality filters."""

    min_cells_pseudobulk: int = 10
    min_cells_cell_type: int = 20
    cell_type_fraction: float = 0.95
    min_pbs_wells: int = 2
    min_cell_types_per_cytokine: int = 4


@dataclass(frozen=True)
class Settings:
    """Everything a step needs; written by the notebook as JSON (``Settings.from_json``)."""

    data_dir: str
    run_dir: str
    url: str = DATA_URL
    size: int = DATA_SIZE
    cell_types: list[str] | None = None  # None: every fine type except the excluded ones
    cytokines: list[str] | None = None  # None: all
    donors: list[str] | None = None  # None: all
    filters: Filters = field(default_factory=Filters)
    n_genes: int = 2000
    detection_fraction: float = 0.9
    n_folds: int = 4
    seed: int = 0
    validation_fraction: float | None = None  # None: one validation donor per fold
    linear_ridge: float = 1.0
    workers: int = 4
    cpa: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: Path) -> Settings:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["filters"] = Filters(**data.get("filters", {}))
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True) + "\n"

    @property
    def prepared(self) -> Path:
        return Path(self.run_dir) / "prepared"

    def fold_dir(self, index: int) -> Path:
        return Path(self.run_dir) / "folds" / f"fold_{index}"


class StepError(RuntimeError):
    """A step cannot go on; the message says why (the notebook prints it and stops)."""


def donor_sort_key(donor: str) -> tuple[str, int, str]:
    """Sort donors by their number ("Donor2" before "Donor10")."""
    match = re.fullmatch(r"(\D*)(\d+)(.*)", donor)
    if match is None:
        return (donor, -1, "")
    return (match.group(1), int(match.group(2)), match.group(3))


def _clean(values: Iterable[Any]) -> list[str]:
    return [str(v).strip("_ ") for v in values]


def _peak_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 2)


def _write_text(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _write_json(path: Path, data: Any) -> None:
    _write_text(path, json.dumps(data, indent=1, sort_keys=True) + "\n")


def _write_csv(path: Path, table: pd.DataFrame) -> None:
    partial = path.with_name(path.name + ".partial")
    table.to_csv(partial, index=False)
    os.replace(partial, path)


def _sha256_lines(lines: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------
# Download: chosen members of the remote zip, by HTTP range requests


class DownloadError(RuntimeError):
    """A download failed after all retries."""


Fetch = Callable[[int, int], bytes]
"""``fetch(start, end)``: bytes ``start`` to ``end`` (inclusive) of the remote file."""


def http_fetcher(
    url: str, *, timeout: float = 120.0, retries: int = 8, backoff: float = 2.0
) -> Fetch:
    """A ``Fetch`` over HTTP range requests, retried with exponential backoff."""

    def fetch(start: int, end: int) -> bytes:
        error: Exception | None = None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Python-urllib"}
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    if response.status != 206:
                        raise OSError(f"HTTP {response.status}: the server ignored the range")
                    data: bytes = response.read()
                if len(data) != end - start + 1:
                    raise OSError(f"got {len(data)} bytes, expected {end - start + 1}")
                return data
            except (OSError, http.client.HTTPException) as caught:
                error = caught
                time.sleep(min(60.0, backoff * 2**attempt))
        raise DownloadError(f"bytes {start}-{end} of {url}: {error}")

    return fetch


def remote_size(url: str, *, timeout: float = 60.0) -> int:
    """The remote file's size (HTTP HEAD)."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Python-urllib"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.headers["Content-Length"])


class RangeReader:
    """A read-only, seekable file over ``fetch``, with a small read-ahead block.

    ``zipfile.ZipFile`` reads the central directory and members through it; a whole member is
    read with one request (``ZipExtFile.read()`` asks for all remaining compressed bytes).
    """

    def __init__(self, fetch: Fetch, size: int, *, block: int = 2**20) -> None:
        self._fetch = fetch
        self._size = size
        self._block = block
        self._pos = 0
        self._cache_start = 0
        self._cache = b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        else:
            self._pos = self._size + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._size - self._pos
        end = min(self._size, self._pos + n)
        if end <= self._pos:
            return b""
        cache_end = self._cache_start + len(self._cache)
        if not (self._cache_start <= self._pos and end <= cache_end):
            fetch_end = min(self._size, max(end, self._pos + self._block))
            self._cache = self._fetch(self._pos, fetch_end - 1)
            self._cache_start = self._pos
        out = self._cache[self._pos - self._cache_start : end - self._cache_start]
        self._pos += len(out)
        return out

    def close(self) -> None:
        self._cache = b""


@dataclass(frozen=True)
class Member:
    """A file of the Parse zip, classified by its name (names are used to choose files only)."""

    name: str
    kind: str  # "cytokine", "pbs_well" or "pbs_sum"
    cell_type: str
    cytokine_hint: str


def parse_member(name: str) -> Member | None:
    """Classify a zip member by its name; None for files the notebook never uses.

    Raises
    ------
    StepError
        For an ``.h5ad`` file whose cell type is unknown (so a changed zip is noticed).
    """
    path = PurePosixPath(name)
    if not path.parts or path.parts[0] != "pseudobulks" or not path.name.endswith(".h5ad"):
        return None
    if path.name.startswith(".") or not path.name.startswith("pbulk_"):
        return None
    by_well = len(path.parts) == 3 and path.parts[1] == "PBS_by_well"
    if len(path.parts) != 2 and not by_well:
        return None
    stem = path.name[len("pbulk_") : -len(".h5ad")]
    matches = [t for t in KNOWN_CELL_TYPES if stem.startswith(t + "_")]
    if not matches:
        raise StepError(f"unexpected file in the Parse zip (unknown cell type): {name}")
    cell_type = max(matches, key=len)
    rest = stem[len(cell_type) :].strip("_ ")
    if by_well:
        if rest != "PBS_sum":
            raise StepError(f"unexpected file in PBS_by_well: {name}")
        return Member(name, "pbs_well", cell_type, CONTROL)
    if rest == CONTROL:
        return Member(name, "pbs_sum", cell_type, CONTROL)
    return Member(name, "cytokine", cell_type, rest)


def choose_members(
    names: Iterable[str],
    *,
    cell_types: Sequence[str] | None,
    cytokines: Sequence[str] | None,
) -> list[Member]:
    """The members to download: cytokine files and PBS_by_well files of the chosen cell types.

    ``cell_types`` None means every fine cell type except ``EXCLUDED_CELL_TYPES``;
    ``cytokines`` None means every cytokine. The top-level ``pbulk_<type>_PBS.h5ad`` files (the
    wells summed) are never used.
    """
    wanted_types = (
        [t for t in FINE_CELL_TYPES if t not in EXCLUDED_CELL_TYPES]
        if cell_types is None
        else list(cell_types)
    )
    bad = sorted(set(wanted_types) & set(EXCLUDED_CELL_TYPES))
    if bad:
        raise StepError(f"excluded cell types cannot be chosen: {bad}")
    members = [m for m in (parse_member(n) for n in names) if m is not None]
    chosen = [
        m
        for m in members
        if m.cell_type in wanted_types
        and (
            m.kind == "pbs_well"
            or (m.kind == "cytokine" and (cytokines is None or m.cytokine_hint in cytokines))
        )
    ]
    found_types = {m.cell_type for m in chosen if m.kind == "pbs_well"}
    missing = sorted(set(wanted_types) - found_types)
    if missing:
        raise StepError(f"no PBS_by_well file for cell types {missing}")
    if cytokines is not None:
        absent = sorted(set(cytokines) - {m.cytokine_hint for m in chosen})
        if absent:
            raise StepError(f"no files for cytokines {absent}")
    return sorted(chosen, key=lambda m: m.name)


def listing_hash(infos: Iterable[zipfile.ZipInfo]) -> str:
    """SHA-256 of the zip's member list (name, size, CRC), to record which release was read."""
    return _sha256_lines(
        sorted(f"{i.filename}\t{i.file_size}\t{i.CRC:08x}" for i in infos if not i.is_dir())
    )


def download_members(
    fetch: Fetch,
    size: int,
    members: Sequence[str],
    target: Path,
    *,
    workers: int = 4,
    attempts: int = 3,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Extract ``members`` of the remote zip into ``target`` (keeping their paths).

    Each member is read whole (zipfile checks its CRC-32), written under a temporary name and
    renamed; a member already present with the right size is skipped, so an interrupted
    download continues where it stopped. Returns counts, bytes and seconds.
    """
    local = threading.local()

    def archive() -> zipfile.ZipFile:
        if not hasattr(local, "zip"):
            local.zip = zipfile.ZipFile(RangeReader(fetch, size))
        found: zipfile.ZipFile = local.zip
        return found

    infos = {i.filename: i for i in archive().infolist()}
    unknown = sorted(set(members) - set(infos))
    if unknown:
        raise StepError(f"not in the zip: {unknown[:5]}")
    started = time.time()
    skipped: list[str] = []
    todo: list[zipfile.ZipInfo] = []
    for name in members:
        path = target / name
        if path.is_file() and path.stat().st_size == infos[name].file_size:
            skipped.append(name)
        else:
            todo.append(infos[name])

    def one(info: zipfile.ZipInfo) -> int:
        path = target / info.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        error: Exception | None = None
        for _ in range(attempts):
            try:
                with archive().open(info) as source:
                    data = source.read()  # zipfile raises BadZipFile on a CRC mismatch
                if len(data) != info.file_size:
                    raise zipfile.BadZipFile(f"{info.filename}: wrong size")
                partial.write_bytes(data)
                os.replace(partial, path)
                return int(info.compress_size)
            except (zipfile.BadZipFile, DownloadError, OSError) as caught:
                error = caught
                local.__dict__.pop("zip", None)
        raise DownloadError(f"{info.filename}: {error}")

    fetched = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for compressed in pool.map(one, todo):
            fetched += compressed
            done += 1
            if done % 100 == 0 or done == len(todo):
                log(f"downloaded {done}/{len(todo)} files ({fetched / 1e9:.2f} GB)")
    return {
        "members": len(members),
        "fetched": len(todo),
        "already_present": len(skipped),
        "compressed_bytes_fetched": fetched,
        "uncompressed_bytes": int(sum(infos[n].file_size for n in members)),
        "seconds": round(time.time() - started, 1),
        "listing_sha256": listing_hash(infos.values()),
        "zip_entries": len(infos),
    }


# ---------------------------------------------------------------------------------------------
# Reading the pseudobulk files

OBS_COLUMNS: Final = ("donor", "cytokine", "cell_type", "bc1_well", "psbulk_n_cells")


def read_obs(path: Path, member: Member) -> pd.DataFrame:
    """One row per pseudobulk: donor, cytokine, cell type, well and cell count, from ``obs``.

    Raises
    ------
    StepError
        When a column is missing or the file does not hold what its name says.
    """
    with h5py.File(path, "r") as handle:
        obs = cast(pd.DataFrame, read_elem(handle["obs"]))
    missing = [c for c in OBS_COLUMNS if c not in obs.columns]
    if missing:
        raise StepError(f"{member.name}: obs has no {missing}")
    table: pd.DataFrame = pd.DataFrame(
        {
            "file": member.name,
            "file_row": np.arange(len(obs)),
            "kind": "pbs" if member.kind == "pbs_well" else "cytokine",
            "donor": _clean(obs["donor"]),
            "cytokine": _clean(obs["cytokine"]),
            "cell_type": _clean(obs["cell_type"]),
            "well": _clean(obs["bc1_well"]),
            "n_cells": pd.to_numeric(obs["psbulk_n_cells"]).to_numpy(dtype=np.float64),
        }
    )
    if set(table["cell_type"]) != {member.cell_type}:
        raise StepError(f"{member.name}: cell_type {sorted(set(table['cell_type']))} in obs")
    if member.kind == "pbs_well":
        if set(table["cytokine"]) != {CONTROL}:
            raise StepError(f"{member.name}: not only {CONTROL} rows")
        key = ["donor", "well"]
    else:
        if len(set(table["cytokine"])) != 1 or CONTROL in set(table["cytokine"]):
            raise StepError(f"{member.name}: expected one cytokine, got {set(table['cytokine'])}")
        key = ["donor"]
    if table.duplicated(key).any():
        raise StepError(f"{member.name}: duplicate {key} rows")
    return table


def read_counts(path: Path) -> tuple[sp.csr_matrix, NDArray[Any]]:
    """The file's count matrix (CSR, float64) and gene names; checks the values are counts.

    Read with h5py (about 7 times faster than ``anndata.read_h5ad`` for these small files).
    """
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        if group.attrs.get("encoding-type") == "csr_matrix":
            shape = tuple(int(n) for n in group.attrs["shape"])
            x = sp.csr_matrix(
                (group["data"][:], group["indices"][:], group["indptr"][:]), shape=shape
            ).astype(np.float64)
        else:
            x = sp.csr_matrix(read_elem(group), dtype=np.float64)
        genes = np.asarray(cast(pd.DataFrame, read_elem(handle["var"])).index.astype(str))
    if x.nnz and (
        not np.all(np.isfinite(x.data))
        or float(x.data.min()) < 0
        or not np.array_equal(x.data, np.round(x.data))
    ):
        raise StepError(f"{path.name}: X does not hold raw counts")
    if genes.size != x.shape[1]:
        raise StepError(f"{path.name}: {genes.size} gene names for {x.shape[1]} columns")
    return x, genes


def log_normalise(counts: sp.csr_matrix, target_sum: float = TARGET_SUM) -> sp.csr_matrix:
    """``log1p(counts / total * target_sum)`` per row (scanpy's convention); rows of 0 stay 0."""
    totals = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    result = sp.csr_matrix(sp.diags(scale) @ counts, dtype=np.float64)
    result.data = np.log1p(result.data)
    return result


# ---------------------------------------------------------------------------------------------
# Filters (D4)


def apply_filters(table: pd.DataFrame, filters: Filters) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the D4 filters to the pseudobulk table (``read_obs`` rows); return the kept rows
    and a report of what each filter dropped."""
    report: dict[str, Any] = {"filters": asdict(filters), "rows_in": len(table)}
    excluded = table["cell_type"].isin(EXCLUDED_CELL_TYPES)
    report["dropped_excluded_cell_type_rows"] = int(excluded.sum())
    table = table[~excluded]

    cytokine_rows = table[table["kind"] == "cytokine"]
    donors = sorted(set(table["donor"]), key=donor_sort_key)
    cytokines = sorted(set(cytokine_rows["cytokine"]))
    expected = len(donors) * len(cytokines)
    big = cytokine_rows[cytokine_rows["n_cells"] >= filters.min_cells_cell_type]
    fraction = (big.groupby("cell_type").size() / max(expected, 1)).reindex(
        sorted(set(table["cell_type"])), fill_value=0.0
    )
    kept_types = sorted(str(t) for t, f in fraction.items() if f >= filters.cell_type_fraction)
    report["cell_type_fraction_with_enough_cells"] = {
        str(t): round(float(f), 4) for t, f in fraction.items()
    }
    report["cell_types_kept"] = kept_types
    report["cell_types_dropped"] = sorted(set(fraction.index) - set(kept_types))
    before = len(table)
    table = table[table["cell_type"].isin(kept_types)]
    report["dropped_rows_of_dropped_cell_types"] = before - len(table)

    small = table["n_cells"] < filters.min_cells_pseudobulk
    report["dropped_small_pseudobulks"] = {
        "cytokine": int((small & (table["kind"] == "cytokine")).sum()),
        "pbs_well": int((small & (table["kind"] == "pbs")).sum()),
    }
    table = table[~small]

    wells = table[table["kind"] == "pbs"].groupby(["donor", "cell_type"]).size()
    ok = {key for key, n in wells.items() if n >= filters.min_pbs_wells}
    pairs = list(zip(table["donor"], table["cell_type"], strict=True))
    has_wells = np.array([p in ok for p in pairs], dtype=bool)
    report["dropped_donor_cell_types_without_wells"] = sorted(
        {f"{d}:{t}" for (d, t), good in zip(pairs, has_wells, strict=True) if not good}
    )
    report["dropped_rows_without_wells"] = int((~has_wells).sum())
    table = table[has_wells]

    cyto = table[table["kind"] == "cytokine"]
    per = cyto.groupby(["donor", "cytokine"]).size()
    too_few = {
        (str(d), str(c))
        for (d, c), n in zip(per.index.tolist(), per.tolist(), strict=True)
        if n < filters.min_cell_types_per_cytokine
    }
    drop = np.array(
        [
            kind == "cytokine" and (d, c) in too_few
            for kind, d, c in zip(table["kind"], table["donor"], table["cytokine"], strict=True)
        ],
        dtype=bool,
    )
    report["dropped_donor_cytokines_with_too_few_cell_types"] = sorted(
        f"{d}:{c}" for d, c in too_few
    )
    report["dropped_rows_too_few_cell_types"] = int(drop.sum())
    table = table[~drop].reset_index(drop=True)
    kept_cyto = table[table["kind"] == "cytokine"]
    report["rows_kept"] = {
        "cytokine": len(kept_cyto),
        "pbs_well": int((table["kind"] == "pbs").sum()),
    }
    report["donors"] = sorted(set(table["donor"]), key=donor_sort_key)
    report["cytokines"] = sorted(set(kept_cyto["cytokine"]))
    report["donor_cytokine_pairs"] = int(kept_cyto.groupby(["donor", "cytokine"]).ngroups)
    return table, report


def check_labels(cytokines: Iterable[str], cell_types: Iterable[str]) -> None:
    """The linear baseline reads ``"<cytokine>+<cell type>"``: no '+', no 'ctrl', disjoint."""
    cytokine_set, type_set = set(cytokines), set(cell_types)
    problems = [f"{name!r} contains '+'" for name in sorted(cytokine_set | type_set) if "+" in name]
    problems += [
        f"{name!r} is 'ctrl'" for name in sorted(cytokine_set | type_set) if name == "ctrl"
    ]
    shared = sorted(cytokine_set & type_set)
    if shared:
        problems.append(f"names both a cytokine and a cell type: {shared}")
    if problems:
        raise StepError("labels the linear baseline cannot read: " + "; ".join(problems))


# ---------------------------------------------------------------------------------------------
# Folds (D5) and genes (D6)


@dataclass(frozen=True)
class Fold:
    """One fold: its test donors, the validation donor(s) of CPA, and the training donors."""

    index: int
    test: tuple[str, ...]
    valid: tuple[str, ...]
    train: tuple[str, ...]

    @property
    def fitting(self) -> tuple[str, ...]:
        """Every non-test donor (the baselines and the gene selection use all of them)."""
        return tuple(sorted(self.train + self.valid, key=donor_sort_key))


def make_folds(
    donors: Iterable[str], n_folds: int, seed: int, *, validation_donor: bool = True
) -> list[Fold]:
    """D5: donors sorted by number, shuffled once, cut into ``n_folds`` groups of test donors.

    With ``validation_donor`` the last non-test donor in the shuffled order validates CPA;
    otherwise (smoke test: too few donors) ``valid`` is empty and a share of the training rows
    validates instead (``validation_rows``).
    """
    ordered = sorted(set(donors), key=donor_sort_key)
    if n_folds < 2 or len(ordered) < n_folds:
        raise StepError(f"{len(ordered)} donors cannot make {n_folds} folds")
    shuffled = [str(d) for d in np.random.default_rng(seed).permutation(np.array(ordered))]
    folds = []
    for index, chunk in enumerate(np.array_split(np.array(shuffled), n_folds)):
        test = tuple(sorted((str(d) for d in chunk), key=donor_sort_key))
        others = [d for d in shuffled if d not in test]
        valid = (others[-1],) if validation_donor else ()
        train = tuple(sorted((d for d in others if d not in valid), key=donor_sort_key))
        if not train:
            raise StepError(f"fold {index} has no training donor")
        folds.append(Fold(index=index, test=test, valid=valid, train=train))
    return folds


def validation_rows(n_rows: int, fraction: float, seed: int) -> NDArray[np.bool_]:
    """Smoke test only: a seeded random share of the training rows that validates CPA."""
    if n_rows < 2:
        raise StepError("too few training rows to hold some out for validation")
    rng = np.random.default_rng(seed)
    chosen = rng.random(n_rows) < fraction
    if not chosen.any():
        chosen[int(rng.integers(n_rows))] = True
    if chosen.all():
        chosen[int(rng.integers(n_rows))] = False
    return chosen


def control_means(x: NDArray[Any], obs: pd.DataFrame) -> dict[tuple[str, str], NDArray[np.float64]]:
    """``ctrl(d,t)``: the mean log-normalised profile of the PBS wells of each donor and type.

    ``x`` holds the rows of ``obs`` (in its order); only rows with ``kind == "pbs"`` are used.
    """
    wells = obs[obs["kind"].to_numpy() == "pbs"]
    result: dict[tuple[str, str], NDArray[np.float64]] = {}
    for (donor, cell_type), group in wells.groupby(["donor", "cell_type"], sort=True):
        rows = group.index.to_numpy()
        result[(str(donor), str(cell_type))] = np.asarray(x[rows], dtype=np.float64).mean(axis=0)
    return result


def deltas(
    x: NDArray[Any],
    obs: pd.DataFrame,
    ctrl: Mapping[tuple[str, str], NDArray[np.float64]],
    rows: NDArray[np.int64],
) -> NDArray[np.float64]:
    """``x(d,t,c) - ctrl(d,t)`` for the given rows of ``obs`` (cytokine rows)."""
    base = np.vstack(
        [ctrl[(str(d), str(t))] for d, t in obs.loc[rows, ["donor", "cell_type"]].to_numpy()]
    )
    return np.asarray(x[rows], dtype=np.float64) - base


def select_genes(
    x: NDArray[Any],
    obs: pd.DataFrame,
    donors: Sequence[str],
    *,
    n_genes: int,
    detection_fraction: float,
    block: int = 1024,
) -> NDArray[np.int64]:
    """D6: columns of ``x`` detected in at least ``detection_fraction`` of the kept
    pseudobulks of ``donors``, then the ``n_genes`` with the largest variance of their deltas
    ``x(d,t,c) - ctrl(d,t)``; returned in column order. Only rows of ``donors`` are read.
    """
    own = obs[obs["donor"].isin(donors)]
    if own.empty:
        raise StepError("no rows for the gene selection")
    rows = own.index.to_numpy()
    detected = np.zeros(x.shape[1], dtype=np.float64)
    for start in range(0, len(rows), block):
        detected += (np.asarray(x[rows[start : start + block]]) > 0).sum(axis=0)
    candidates = np.flatnonzero(detected / len(rows) >= detection_fraction)
    if candidates.size == 0:
        raise StepError("no gene passes the detection filter")
    ctrl = control_means(x, own)
    cyto_rows = own.index[own["kind"].to_numpy() == "cytokine"].to_numpy()
    variance = np.empty(candidates.size, dtype=np.float64)
    for start in range(0, candidates.size, block):
        columns = candidates[start : start + block]
        sub = deltas(x[:, columns], obs, {k: v[columns] for k, v in ctrl.items()}, cyto_rows)
        variance[start : start + block] = sub.var(axis=0)
    order = np.argsort(-variance, kind="stable")[:n_genes]
    return np.sort(candidates[order]).astype(np.int64)


def training_delta_table(
    x: NDArray[Any], obs: pd.DataFrame, donors: Sequence[str], genes: Sequence[str]
) -> pd.DataFrame:
    """D7: the training deltas of ``donors`` averaged over donors, one row per
    ``"<cytokine>+<cell type>"``; ``x`` has one column per gene of ``genes``."""
    own = obs[obs["donor"].isin(donors)]
    ctrl = control_means(x, own)
    rows = own.index[own["kind"].to_numpy() == "cytokine"].to_numpy()
    values = deltas(x, obs, ctrl, rows)
    labels = [f"{c}+{t}" for c, t in obs.loc[rows, ["cytokine", "cell_type"]].to_numpy()]
    table = pd.DataFrame(values, index=pd.Index(labels), columns=pd.Index(list(genes)))
    mean: pd.DataFrame = table.groupby(level=0, sort=True).mean()
    return mean


# ---------------------------------------------------------------------------------------------
# Response form (D2) and the cell-eval files


@dataclass(frozen=True)
class ResponseFiles:
    """The real and predicted AnnData of one test donor and the fraction of values clipped."""

    real: ad.AnnData
    predicted: dict[str, ad.AnnData]
    clipped: dict[str, float]


def response_anndata(
    donor: str,
    x: NDArray[Any],
    obs: pd.DataFrame,
    genes: Sequence[str],
    predicted_deltas: Mapping[str, pd.DataFrame],
) -> ResponseFiles:
    """D2: the real and predicted cells of one test donor in the response form.

    ``x`` holds the donor's rows of ``obs`` (PBS wells and cytokine pseudobulks, log-normalised,
    one column per gene). ``predicted_deltas[model]`` is a table indexed by
    ``(cell_type, cytokine)`` with one column per gene; it must cover every cytokine row.
    """
    own = obs[obs["donor"] == donor]
    if own.empty:
        raise StepError(f"no rows for donor {donor}")
    ctrl = control_means(x, own)
    types = sorted({t for d, t in ctrl if d == donor})
    base = np.mean([ctrl[(donor, t)] for t in types], axis=0)
    wells = own[own["kind"] == "pbs"]
    cyto = own[own["kind"] == "cytokine"]
    if set(cyto["cell_type"]) - set(types):
        raise StepError(f"{donor}: cytokine rows of a cell type without PBS wells")
    keys = list(zip(cyto["cell_type"].astype(str), cyto["cytokine"].astype(str), strict=True))

    def control_block() -> NDArray[np.float64]:
        rows = wells.index.to_numpy()
        shift = np.vstack([ctrl[(donor, str(t))] for t in wells["cell_type"]])
        block: NDArray[np.float64] = base + np.asarray(x[rows], dtype=np.float64) - shift
        return block

    controls = control_block()
    real_rows = cyto.index.to_numpy()
    real_shift = np.vstack([ctrl[(donor, t)] for t, _ in keys])
    real_cells = base + np.asarray(x[real_rows], dtype=np.float64) - real_shift

    names = [
        f"{donor}|{t}|{CONTROL}|{w}" for t, w in zip(wells["cell_type"], wells["well"], strict=True)
    ]
    names += [f"{donor}|{t}|{c}" for t, c in keys]
    obs_out = pd.DataFrame(
        {
            PERT_COL: pd.Categorical([CONTROL] * len(wells) + [c for _, c in keys]),
            "cell_type": pd.Categorical(
                [str(t) for t in wells["cell_type"]] + [t for t, _ in keys]
            ),
            "donor": pd.Categorical([donor] * (len(wells) + len(keys))),
        },
        index=pd.Index(names),
    )
    var = pd.DataFrame(index=pd.Index([str(g) for g in genes]))

    def anndata(values: NDArray[np.float64]) -> tuple[ad.AnnData, float]:
        clipped = float(np.mean(values < 0)) if values.size else 0.0
        out = ad.AnnData(
            X=np.clip(values, 0, None).astype(np.float32), obs=obs_out.copy(), var=var.copy()
        )
        return out, clipped

    real, real_clip = anndata(np.vstack([controls, real_cells]))
    clipped = {"real": round(real_clip, 6)}
    predicted: dict[str, ad.AnnData] = {}
    for model, table in predicted_deltas.items():
        if list(table.columns.astype(str)) != [str(g) for g in genes]:
            raise StepError(f"{model}: predicted deltas have other genes")
        missing = [k for k in keys if k not in table.index]
        if missing:
            raise StepError(f"{model}: no prediction for {missing[:3]}")
        values = table.loc[keys].to_numpy(dtype=np.float64)
        predicted[model], share = anndata(np.vstack([controls, base + values]))
        clipped[model] = round(share, 6)
    return ResponseFiles(real=real, predicted=predicted, clipped=clipped)


# ---------------------------------------------------------------------------------------------
# Combining cell-eval's per-donor tables (D8)


def combine_results(per_donor: Mapping[str, pd.DataFrame], *, agg: bool = False) -> pd.DataFrame:
    """Stack per-donor cell-eval tables.

    ``results.csv``/``ceiling_results.csv`` (``agg=False``): ``perturbation`` becomes
    ``"<donor>:<cytokine>"`` and a ``donor`` column is added last (perturbstats reads it as
    ``group_col``; any other text column would be taken for a metric). ``agg_*.csv``
    (``agg=True``): a ``donor`` column is added first, the rest is unchanged.
    """
    tables = []
    for donor in sorted(per_donor, key=donor_sort_key):
        table = per_donor[donor].copy()
        if agg:
            table.insert(0, "donor", donor)
        else:
            if table.columns[0] != "perturbation" or "donor" in table.columns:
                raise StepError(f"{donor}: unexpected columns {list(table.columns[:3])}")
            table["perturbation"] = [f"{donor}:{p}" for p in table["perturbation"].astype(str)]
            table["donor"] = donor
        tables.append(table)
    combined: pd.DataFrame = pd.concat(tables, ignore_index=True)
    if not agg and combined["perturbation"].duplicated().any():
        raise StepError("duplicate perturbation ids after combining")
    return combined


# ---------------------------------------------------------------------------------------------
# Steps (run by the notebook in its cell-eval environment)


def _log(message: str) -> None:
    print(message, flush=True)


def step_download(settings: Settings) -> dict[str, Any]:
    data = Path(settings.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    fetch = http_fetcher(settings.url)
    size = remote_size(settings.url)
    if size != settings.size:
        raise StepError(
            f"the Parse zip has {size:,} bytes, expected {settings.size:,}: the file was "
            "replaced; the notebook needs updating"
        )
    names = zipfile.ZipFile(RangeReader(fetch, size)).namelist()
    members = choose_members(names, cell_types=settings.cell_types, cytokines=settings.cytokines)
    summary = download_members(
        fetch, size, [m.name for m in members], data, workers=settings.workers, log=_log
    )
    summary["chosen"] = [m.name for m in members]
    summary["chosen_sha256"] = _sha256_lines(m.name for m in members)
    summary["url"] = settings.url
    summary["zip_bytes"] = size
    return summary


def _members_on_disk(settings: Settings, download: Mapping[str, Any]) -> list[Member]:
    members = [parse_member(name) for name in download["chosen"]]
    return [m for m in members if m is not None]


def step_prepare(settings: Settings, download: Mapping[str, Any]) -> dict[str, Any]:
    """Read, filter, normalise; folds; genes per fold. Writes ``<run>/prepared/``."""
    started = time.time()
    data = Path(settings.data_dir)
    out = settings.prepared
    out.mkdir(parents=True, exist_ok=True)
    members = _members_on_disk(settings, download)
    tables = [read_obs(data / m.name, m) for m in members]
    table = pd.concat(tables, ignore_index=True)
    if settings.donors is not None:
        table = table[table["donor"].isin(settings.donors)].reset_index(drop=True)
    kept, report = apply_filters(table, settings.filters)
    check_labels(report["cytokines"], report["cell_types_kept"])
    _log(
        f"kept {len(report['cell_types_kept'])} cell types, {len(report['donors'])} donors, "
        f"{len(report['cytokines'])} cytokines; rows {report['rows_kept']}"
    )
    folds = make_folds(
        report["donors"],
        settings.n_folds,
        settings.seed,
        validation_donor=settings.validation_fraction is None,
    )

    # Pass 1: genes detected per donor (counts > 0), over the kept rows, all genes.
    by_file = {str(name): group for name, group in kept.groupby("file", sort=True)}
    reference: NDArray[Any] | None = None
    detected: dict[str, NDArray[np.int64]] = {}
    rows_per_donor: dict[str, int] = {}
    for name, group in by_file.items():
        counts, genes = read_counts(data / name)
        if reference is None:
            reference = genes
        elif not np.array_equal(genes, reference):
            raise StepError(f"{name}: genes differ from the first file")
        sub = counts[group["file_row"].to_numpy()]
        for key, rows in group.groupby("donor").indices.items():
            donor = str(key)
            part = sub[rows]
            hits = np.bincount(part.indices[part.data > 0], minlength=counts.shape[1])
            detected[donor] = detected.get(donor, np.zeros_like(hits)) + hits
            rows_per_donor[donor] = rows_per_donor.get(donor, 0) + len(rows)
    assert reference is not None
    if len(set(reference.tolist())) != len(reference):
        raise StepError("gene names are not unique")
    union = np.zeros(len(reference), dtype=bool)
    for fold in folds:
        hits = np.sum([detected[d] for d in fold.fitting], axis=0)
        n = sum(rows_per_donor[d] for d in fold.fitting)
        union |= np.asarray(hits, dtype=np.float64) / n >= settings.detection_fraction
    union_idx = np.flatnonzero(union)
    if union_idx.size == 0:
        raise StepError("no gene passes the detection filter in any fold")
    _log(f"{union_idx.size} of {len(reference)} genes are detected in some fold's donors")

    # Pass 2: log-normalised values of those genes, one row per kept pseudobulk.
    order = kept.sort_values(["file", "file_row"]).index.to_numpy()
    kept = kept.loc[order].reset_index(drop=True)
    partial = out / "X.partial.npy"
    x = np.lib.format.open_memmap(  # type: ignore[no-untyped-call,unused-ignore]
        partial, mode="w+", dtype=np.float32, shape=(len(kept), union_idx.size)
    )
    position = 0
    for key, group in kept.groupby("file", sort=True):
        counts, _ = read_counts(data / str(key))
        values = log_normalise(counts[group["file_row"].to_numpy()])[:, union_idx].toarray()
        rows = group.index.to_numpy()
        if rows[0] != position or rows[-1] != position + len(rows) - 1:
            raise StepError("internal error: rows out of order")
        x[rows] = values.astype(np.float32)
        position += len(rows)
    x.flush()
    del x
    os.replace(partial, out / "X.npy")
    x = np.load(out / "X.npy", mmap_mode="r")
    if float(np.max(x)) >= 15:
        raise StepError("log-normalised values of 15 or more: not what this notebook expects")
    gene_names = [str(g) for g in reference[union_idx]]

    fold_records = []
    for fold in folds:
        columns = select_genes(
            x,
            kept,
            fold.fitting,
            n_genes=settings.n_genes,
            detection_fraction=settings.detection_fraction,
        )
        names = [gene_names[i] for i in columns]
        fold_records.append(
            {
                **asdict(fold),
                "gene_columns": columns.tolist(),
                "genes": names,
                "n_genes": len(names),
                "genes_sha256": _sha256_lines(names),
            }
        )
        _log(f"fold {fold.index}: test {list(fold.test)}, {len(names)} genes")
    _write_text(out / "genes.txt", "\n".join(gene_names) + "\n")
    _write_csv(out / "obs.csv", kept)
    _write_json(out / "folds.json", fold_records)
    report.update(
        {
            "genes_in_files": len(reference),
            "genes_detected_in_some_fold": int(union_idx.size),
            "rows": len(kept),
            "seconds": round(time.time() - started, 1),
            "peak_gib": _peak_gib(),
        }
    )
    _write_json(out / "report.json", report)
    return report


def _load_prepared(settings: Settings) -> tuple[pd.DataFrame, NDArray[Any], list[dict[str, Any]]]:
    out = settings.prepared
    obs = pd.read_csv(out / "obs.csv", dtype={"well": str, "donor": str, "cytokine": str})
    for column in ("donor", "cytokine", "cell_type", "well", "kind", "file"):
        obs[column] = obs[column].astype(str)
    x = np.load(out / "X.npy", mmap_mode="r")
    folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    return obs, x, folds


def _fold_parts(
    obs: pd.DataFrame, x: NDArray[Any], record: Mapping[str, Any]
) -> tuple[pd.DataFrame, NDArray[np.float32]]:
    """The rows of every donor of the fold, with the fold's genes (row positions reset)."""
    donors = [*record["test"], *record["valid"], *record["train"]]
    own = obs[obs["donor"].isin(donors)]
    values = np.asarray(x[own.index.to_numpy()][:, record["gene_columns"]], dtype=np.float32)
    return own.reset_index(drop=True), values


def step_fold_inputs(settings: Settings, index: int) -> dict[str, Any]:
    """Write the CPA runner's inputs for fold ``index`` (``cpa_runner.py`` documents them)."""
    obs, x, folds = _load_prepared(settings)
    record = folds[index]
    own, values = _fold_parts(obs, x, record)
    genes = np.asarray(record["genes"], dtype=str)
    target = settings.fold_dir(index) / "cpa_input"
    target.mkdir(parents=True, exist_ok=True)
    fitting = own["donor"].isin([*record["train"], *record["valid"]]).to_numpy()
    split = np.where(own["donor"].isin(record["valid"]).to_numpy(), "valid", "train")
    if settings.validation_fraction is not None:
        held = validation_rows(int(fitting.sum()), settings.validation_fraction, settings.seed)
        part = split[fitting]
        part[held] = "valid"
        split[fitting] = part
    train_obs = pd.DataFrame(
        {
            "cytokine": own["cytokine"].to_numpy()[fitting],
            "cell_type": own["cell_type"].to_numpy()[fitting],
            "donor": own["donor"].to_numpy()[fitting],
            "split": split[fitting],
        }
    )
    test = own["donor"].isin(record["test"]).to_numpy()
    wells = test & (own["kind"].to_numpy() == "pbs")
    cyto = test & (own["kind"].to_numpy() == "cytokine")
    np.savez(target / "train.partial.npz", X=values[fitting], genes=genes)
    os.replace(target / "train.partial.npz", target / "train.npz")
    np.savez(target / "counterfactual.partial.npz", X=values[wells], genes=genes)
    os.replace(target / "counterfactual.partial.npz", target / "counterfactual.npz")
    _write_csv(target / "train_obs.csv", train_obs)
    _write_csv(
        target / "counterfactual_obs.csv",
        own.loc[wells, ["donor", "cell_type", "well"]].reset_index(drop=True),
    )
    _write_csv(
        target / "requests.csv",
        own.loc[cyto, ["donor", "cell_type", "cytokine"]].reset_index(drop=True),
    )
    run = {"seed": settings.seed, "control": CONTROL, **settings.cpa}
    _write_json(target / "run.json", run)
    counts = {
        "train_rows": int((train_obs["split"] == "train").sum()),
        "valid_rows": int((train_obs["split"] == "valid").sum()),
        "counterfactual_wells": int(wells.sum()),
        "requests": int(cyto.sum()),
    }
    _write_json(target / "inputs.json", counts)
    return counts


def step_predictions(settings: Settings, index: int) -> dict[str, Any]:
    """Baselines, CPA's deltas and the response-form h5ad files of fold ``index``."""
    import baselines  # next to this file (the notebook writes both)

    obs, x, folds = _load_prepared(settings)
    record = folds[index]
    own, values = _fold_parts(obs, x, record)
    genes = list(record["genes"])
    fitting = list(record["train"]) + list(record["valid"])
    train_table = training_delta_table(values, own, fitting, genes)
    test_rows = own[own["donor"].isin(record["test"])]
    check_labels(set(own["cytokine"]) - {CONTROL}, set(own["cell_type"]))
    keys = [
        f"{c}+{t}"
        for t, c in test_rows.loc[test_rows["kind"] == "cytokine", ["cell_type", "cytokine"]]
        .drop_duplicates()
        .to_numpy()
    ]
    mean = baselines.mean_baseline_predictions(baselines.fit_mean_baseline(train_table), keys)
    linear = baselines.fit_linear_baseline(train_table, ridge=settings.linear_ridge).predict(keys)

    def by_type_and_cytokine(table: pd.DataFrame) -> pd.DataFrame:
        parts = [label.split("+") for label in table.index]
        out: pd.DataFrame = table.copy()
        out.index = pd.MultiIndex.from_tuples([(t, c) for c, t in parts])
        return out

    # CPA: mean predicted profile over the donor's PBS wells, minus the donor's real PBS mean.
    cpa_dir = settings.fold_dir(index) / "cpa_input"
    requests = pd.read_csv(cpa_dir / "requests.csv", dtype=str, keep_default_na=False)
    with np.load(cpa_dir / "predictions.npz", allow_pickle=False) as data:
        cpa_means = np.asarray(data["X"], dtype=np.float64)
        if [str(g) for g in data["genes"].tolist()] != genes:
            raise StepError(f"fold {index}: CPA predicted other genes")
    if cpa_means.shape != (len(requests), len(genes)):
        raise StepError(f"fold {index}: CPA predictions have shape {cpa_means.shape}")

    out = settings.fold_dir(index) / "h5ad"
    clipped: dict[str, dict[str, float]] = {}
    for donor in record["test"]:
        mine = own[own["donor"] == donor]
        donor_x = values[mine.index.to_numpy()]
        mine = mine.reset_index(drop=True)
        ctrl = control_means(donor_x, mine)
        ask = requests[requests["donor"] == donor]
        cpa_delta = pd.DataFrame(
            cpa_means[ask.index.to_numpy()]
            - np.vstack([ctrl[(donor, t)] for t in ask["cell_type"]]),
            index=pd.MultiIndex.from_arrays([ask["cell_type"], ask["cytokine"]]),
            columns=pd.Index(genes),
        )
        files = response_anndata(
            donor,
            donor_x,
            mine,
            genes,
            {
                "cpa": cpa_delta,
                "mean": by_type_and_cytokine(mean),
                "linear": by_type_and_cytokine(linear),
            },
        )
        folder = out / donor
        folder.mkdir(parents=True, exist_ok=True)
        for predicted in files.predicted.values():
            baselines.validate_for_cell_eval(
                predicted, files.real, pert_col=PERT_COL, control=CONTROL
            )
        for name, data_out in [("real", files.real)] + [
            (f"{m}_pred", a) for m, a in files.predicted.items()
        ]:
            partial = folder / f"{name}.partial.h5ad"
            data_out.write_h5ad(partial)
            os.replace(partial, folder / f"{name}.h5ad")
        clipped[donor] = files.clipped
        _log(f"fold {index}: {donor}: {files.real.n_obs} cells written; clipped {files.clipped}")
    summary = {"clipped_fraction": clipped, "peak_gib": _peak_gib()}
    _write_json(settings.fold_dir(index) / "predictions_done.json", summary)
    return summary


def step_combine(settings: Settings, models: Sequence[str]) -> dict[str, Any]:
    """Stack cell-eval's per-donor tables into ``<run>/scores/`` (layout of the zip)."""
    _, _, folds = _load_prepared(settings)
    donors = sorted((d for f in folds for d in f["test"]), key=donor_sort_key)
    evaluated = Path(settings.run_dir) / "cell_eval"
    scores = Path(settings.run_dir) / "scores"
    nan_counts: dict[str, dict[str, int]] = {}
    for model in models:
        for name, agg in (("results.csv", False), ("agg_results.csv", True)):
            tables = {d: pd.read_csv(evaluated / d / model / name) for d in donors}
            combined = combine_results(tables, agg=agg)
            (scores / model).mkdir(parents=True, exist_ok=True)
            _write_csv(scores / model / name, combined)
            if not agg:
                metrics = combined.drop(columns=["perturbation", "donor"])
                nan_counts[model] = {
                    str(k): int(v) for k, v in metrics.isna().sum().items() if int(v) > 0
                }
    (scores / "real").mkdir(parents=True, exist_ok=True)
    for name, agg in (("ceiling_results.csv", False), ("agg_ceiling_results.csv", True)):
        tables = {d: pd.read_csv(evaluated / d / models[0] / name) for d in donors}
        _write_csv(scores / "real" / name, combine_results(tables, agg=agg))
    results = pd.read_csv(scores / models[0] / "results.csv")
    return {
        "donors": len(donors),
        "rows": len(results),
        "cytokines": int(results["perturbation"].str.split(":", n=1).str[1].nunique()),
        "nan_values_per_metric": nan_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python cytokine.py STEP CONFIG [--fold K] [--models ...] --result FILE``."""
    parser = argparse.ArgumentParser(description="Parse cytokine showcase steps.")
    parser.add_argument(
        "step", choices=["download", "prepare", "fold-inputs", "predictions", "combine"]
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=["cpa", "mean", "linear"])
    parser.add_argument("--download", type=Path, default=None, help="download step's result")
    parser.add_argument("--result", type=Path, required=True, help="where to write the result")
    args = parser.parse_args(argv)
    settings = Settings.from_json(args.config)
    try:
        if args.step == "download":
            result = step_download(settings)
        elif args.step == "prepare":
            if args.download is None:
                raise StepError("prepare needs --download")
            download = json.loads(args.download.read_text(encoding="utf-8"))
            result = step_prepare(settings, download)
        elif args.step in ("fold-inputs", "predictions"):
            if args.fold is None:
                raise StepError(f"{args.step} needs --fold")
            run = step_fold_inputs if args.step == "fold-inputs" else step_predictions
            result = run(settings, args.fold)
        else:
            result = step_combine(settings, args.models)
    except (StepError, DownloadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    result["peak_gib"] = max(float(result.get("peak_gib", 0.0)), _peak_gib())
    _write_json(args.result, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
