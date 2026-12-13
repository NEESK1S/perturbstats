"""Tests for showcase/cytokine.py, the data steps of notebooks/parse_cpa.ipynb (CYTO-01).

Everything runs on small synthetic pseudobulk files written here in the layout of the Parse
zip (``pseudobulks/pbulk_<cell type>_<cytokine>.h5ad`` with one row per donor and
``pseudobulks/PBS_by_well/pbulk_<cell type>_PBS_sum.h5ad`` with one row per donor and PBS
well; categorical ``obs`` columns ``donor``, ``cytokine``, ``cell_type``, ``bc1_well`` and a
float ``psbulk_n_cells``; raw counts in CSR). The download is tested against a local zip read
through a fake range fetcher. CPA and cell-eval are not needed: their outputs are faked.
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")
pytest.importorskip("h5py")
import scipy.sparse as sp  # noqa: E402

import cytokine  # noqa: E402
from cytokine import (  # noqa: E402
    CONTROL,
    DownloadError,
    Filters,
    Settings,
    StepError,
)
from perturbstats import compare  # noqa: E402

DONORS = ("Donor1", "Donor2", "Donor3", "Donor4")
TYPES = ("CD14_Mono", "NK_CD56low", "Naive_B_cell", "CD4_Naive_T_cell", "CD8_Naive_T_cell")
SMALL_TYPE = "cDC"  # always too few cells: dropped by the cell-type rule
CYTOKINES = ("IFN-beta", "IL-10", "IL-4")
WELLS = ("A1", "B2", "C3")
N_GENES = 40
GENES = [f"G{i}" for i in range(N_GENES)]
FILTERS = Filters(cell_type_fraction=0.9)  # 12 pseudobulks per type here: allow one small one


def _n_cells(donor: str, cell_type: str, cytokine_name: str) -> float:
    if cell_type == SMALL_TYPE:
        return 15.0
    if (donor, cell_type, cytokine_name) == ("Donor2", "NK_CD56low", "IL-10"):
        return 5.0  # one small pseudobulk: dropped; Donor2 keeps 4 cell types for IL-10
    if (donor, cytokine_name) == ("Donor3", "IL-4") and cell_type in ("CD14_Mono", "Naive_B_cell"):
        return 8.0  # two small: Donor3 keeps 3 cell types for IL-4, so the pair is dropped
    return 500.0


def _counts(rng: np.random.Generator, donor: str, cell_type: str, label: str) -> np.ndarray:
    """Poisson counts: gene level x cell type x donor, cytokine effects on some genes."""
    level = np.linspace(2.0, 60.0, N_GENES)
    level *= 1.0 + 0.3 * (*TYPES, SMALL_TYPE).index(cell_type) / 5
    level *= 1.0 + 0.1 * DONORS.index(donor)
    if label != CONTROL:
        level[CYTOKINES.index(label) :: 7] *= 3.0
    level[-1] = 0.0  # never detected
    level[-2] = 30.0 if donor == "Donor1" else 0.0  # detected in Donor1 only
    return rng.poisson(level).astype(np.float32)


def _write_h5ad(path: Path, obs: pd.DataFrame, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obs = obs.copy()
    for column in ("donor", "cytokine", "cell_type", "bc1_well"):
        obs[column] = pd.Categorical(obs[column])
    adata = ad.AnnData(X=sp.csr_matrix(x), obs=obs, var=pd.DataFrame(index=pd.Index(GENES)))
    adata.write_h5ad(path)


def write_parse_files(root: Path, *, seed: int = 0) -> list[str]:
    """Write the synthetic Parse layout under ``root``; return the member names."""
    rng = np.random.default_rng(seed)
    names: list[str] = []
    for cell_type in (*TYPES, SMALL_TYPE):
        for label in CYTOKINES:
            rows = [
                {
                    "donor": d,
                    "cytokine": label,
                    "cell_type": cell_type,
                    "bc1_well": "G9",
                    "psbulk_n_cells": _n_cells(d, cell_type, label),
                }
                for d in DONORS
            ]
            x = np.vstack([_counts(rng, d, cell_type, label) for d in DONORS])
            name = f"pseudobulks/pbulk_{cell_type}_{label}.h5ad"
            obs = pd.DataFrame(rows, index=pd.Index([f"{d}_{label}" for d in DONORS]))
            _write_h5ad(root / name, obs, x)
            names.append(name)
        well_rows = []
        well_x = []
        for d in DONORS:
            # Donor4 has a single PBS well of CD8_Naive_T_cell: that (donor, type) is dropped.
            wells = WELLS[:1] if (d, cell_type) == ("Donor4", "CD8_Naive_T_cell") else WELLS
            for w in wells:
                well_rows.append(
                    {
                        "donor": d,
                        "cytokine": CONTROL,
                        "cell_type": cell_type,
                        "bc1_well": w,
                        "psbulk_n_cells": 15.0 if cell_type == SMALL_TYPE else 400.0,
                    }
                )
                well_x.append(_counts(rng, d, cell_type, CONTROL))
        name = f"pseudobulks/PBS_by_well/pbulk_{cell_type}_PBS_sum.h5ad"
        index = pd.Index([f"{r['donor']}_{r['bc1_well']}" for r in well_rows])
        _write_h5ad(root / name, pd.DataFrame(well_rows, index=index), np.vstack(well_x))
        names.append(name)
    return names


def make_zip(path: Path, root: Path, names: list[str]) -> bytes:
    """A zip of the files, plus members the notebook must ignore."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(root / name, name)
        archive.writestr("pseudobulks/.DS_Store", b"x")
        archive.writestr("pseudobulks/pbulk_Mono_IL-4.h5ad", b"merged type: never read")
        archive.writestr("pseudobulks/pbulk_CD14_Mono_PBS.h5ad", b"wells summed: never read")
    return path.read_bytes()


def local_fetcher(blob: bytes, calls: list[tuple[int, int]] | None = None) -> Any:
    def fetch(start: int, end: int) -> bytes:
        if calls is not None:
            calls.append((start, end))
        return blob[start : end + 1]

    return fetch


@pytest.fixture(scope="module")
def parse_zip(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, list[str]]:
    root = tmp_path_factory.mktemp("parse_src")
    names = write_parse_files(root)
    blob = make_zip(root / "parse.zip", root, names)
    return blob, names


# ---------------------------------------------------------------------------------------------
# Member names


@pytest.mark.parametrize(
    ("name", "kind", "cell_type", "hint"),
    [
        ("pseudobulks/pbulk_CD14_Mono_IL-4.h5ad", "cytokine", "CD14_Mono", "IL-4"),
        ("pseudobulks/pbulk_NK_CD56low_IL-1-beta.h5ad", "cytokine", "NK_CD56low", "IL-1-beta"),
        ("pseudobulks/pbulk_NK_IL-4.h5ad", "cytokine", "NK", "IL-4"),
        ("pseudobulks/pbulk_Mono_IFN-beta.h5ad", "cytokine", "Mono", "IFN-beta"),
        ("pseudobulks/pbulk_cDC_PBS.h5ad", "pbs_sum", "cDC", "PBS"),
        (
            "pseudobulks/PBS_by_well/pbulk_CD8_Naive_T_cell_PBS_sum.h5ad",
            "pbs_well",
            "CD8_Naive_T_cell",
            "PBS",
        ),
    ],
)
def test_parse_member(name: str, kind: str, cell_type: str, hint: str) -> None:
    member = cytokine.parse_member(name)
    assert member is not None
    assert (member.kind, member.cell_type, member.cytokine_hint) == (kind, cell_type, hint)


@pytest.mark.parametrize(
    "name",
    ["pseudobulks/.DS_Store", "pseudobulks/", "README.txt", "other/pbulk_CD14_Mono_IL-4.h5ad"],
)
def test_parse_member_ignores_other_files(name: str) -> None:
    assert cytokine.parse_member(name) is None


def test_parse_member_refuses_unknown_cell_types() -> None:
    with pytest.raises(StepError, match="unknown cell type"):
        cytokine.parse_member("pseudobulks/pbulk_Alien_cell_IL-4.h5ad")


def test_choose_members_defaults_skip_merged_and_platelet() -> None:
    names = [
        "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad",
        "pseudobulks/pbulk_Mono_IL-4.h5ad",
        "pseudobulks/pbulk_Platelet_IL-4.h5ad",
        "pseudobulks/pbulk_CD14_Mono_PBS.h5ad",
    ] + [f"pseudobulks/PBS_by_well/pbulk_{t}_PBS_sum.h5ad" for t in cytokine.FINE_CELL_TYPES]
    chosen = cytokine.choose_members(names, cell_types=None, cytokines=None)
    chosen_names = {m.name for m in chosen}
    assert "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad" in chosen_names
    assert not any("Mono_IL" in n and "CD14" not in n for n in chosen_names)
    assert not any("Platelet" in n for n in chosen_names)
    assert "pseudobulks/pbulk_CD14_Mono_PBS.h5ad" not in chosen_names
    assert len([m for m in chosen if m.kind == "pbs_well"]) == len(cytokine.FINE_CELL_TYPES) - 1


def test_choose_members_subsets_and_errors() -> None:
    names = [
        "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad",
        "pseudobulks/pbulk_CD14_Mono_IL-10.h5ad",
        "pseudobulks/PBS_by_well/pbulk_CD14_Mono_PBS_sum.h5ad",
    ]
    chosen = cytokine.choose_members(names, cell_types=["CD14_Mono"], cytokines=["IL-4"])
    assert [m.name for m in chosen] == [
        "pseudobulks/PBS_by_well/pbulk_CD14_Mono_PBS_sum.h5ad",
        "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad",
    ]
    with pytest.raises(StepError, match="excluded"):
        cytokine.choose_members(names, cell_types=["Mono"], cytokines=None)
    with pytest.raises(StepError, match="no PBS_by_well"):
        cytokine.choose_members(names, cell_types=["CD14_Mono", "cDC"], cytokines=None)
    with pytest.raises(StepError, match="no files for cytokines"):
        cytokine.choose_members(names, cell_types=["CD14_Mono"], cytokines=["IL-99"])


# ---------------------------------------------------------------------------------------------
# Download by range requests


def test_range_reader_reads_like_a_file() -> None:
    blob = bytes(range(256)) * 50
    reader = cytokine.RangeReader(local_fetcher(blob), len(blob), block=100)
    assert reader.read(10) == blob[:10]
    reader.seek(-5, io.SEEK_END)
    assert reader.read() == blob[-5:]
    reader.seek(1000)
    assert reader.read(300) == blob[1000:1300]
    assert reader.tell() == 1300


def test_download_members_and_resume(tmp_path: Path, parse_zip: tuple[bytes, list[str]]) -> None:
    blob, names = parse_zip
    wanted = names[:5]
    target = tmp_path / "data"
    lines: list[str] = []
    first = cytokine.download_members(
        local_fetcher(blob), len(blob), wanted, target, workers=2, log=lines.append
    )
    assert first["fetched"] == 5 and first["already_present"] == 0
    assert first["zip_entries"] == len(names) + 3
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for name in wanted:
            assert (target / name).read_bytes() == archive.read(name)
    assert not list(target.rglob("*.partial"))
    assert lines and lines[-1].startswith("downloaded 5/5")

    # Interrupted: one file missing, one cut short. Only those two are fetched again.
    (target / wanted[0]).unlink()
    (target / wanted[1]).write_bytes(b"cut")
    second = cytokine.download_members(local_fetcher(blob), len(blob), wanted, target, log=print)
    assert (second["fetched"], second["already_present"]) == (2, 3)
    assert second["listing_sha256"] == first["listing_sha256"]
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        assert (target / wanted[1]).read_bytes() == archive.read(wanted[1])


def _data_offset(blob: bytes, name: str) -> int:
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        info = archive.getinfo(name)
    header = blob[info.header_offset : info.header_offset + 30]
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return int(info.header_offset) + 30 + name_len + extra_len


def test_download_detects_corrupt_bytes(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("pseudobulks/pbulk_CD14_Mono_IL-4.h5ad", b"A" * 5000)
    blob = bytearray(buffer.getvalue())
    blob[_data_offset(bytes(blob), "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad") + 100] ^= 0xFF
    with pytest.raises(DownloadError, match=r"CRC|Bad"):
        cytokine.download_members(
            local_fetcher(bytes(blob)),
            len(blob),
            ["pseudobulks/pbulk_CD14_Mono_IL-4.h5ad"],
            tmp_path,
            attempts=2,
            log=print,
        )
    assert not (tmp_path / "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad").exists()


def test_download_retries_a_flaky_fetch(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("pseudobulks/pbulk_CD14_Mono_IL-4.h5ad", b"B" * 5000)
    blob = buffer.getvalue()
    offset = _data_offset(blob, "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad")
    failures = [1]

    def flaky(start: int, end: int) -> bytes:
        if start <= offset + 10 <= end and failures:
            failures.pop()
            raise DownloadError("connection reset")
        return blob[start : end + 1]

    result = cytokine.download_members(
        flaky, len(blob), ["pseudobulks/pbulk_CD14_Mono_IL-4.h5ad"], tmp_path, log=print
    )
    assert result["fetched"] == 1
    assert (tmp_path / "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad").read_bytes() == b"B" * 5000


def test_download_refuses_unknown_members(
    tmp_path: Path, parse_zip: tuple[bytes, list[str]]
) -> None:
    blob, _ = parse_zip
    with pytest.raises(StepError, match="not in the zip"):
        cytokine.download_members(local_fetcher(blob), len(blob), ["nope.h5ad"], tmp_path)


# ---------------------------------------------------------------------------------------------
# Reading, normalising, filtering


@pytest.fixture(scope="module")
def parse_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    root = tmp_path_factory.mktemp("parse_files")
    return root, write_parse_files(root)


def _read_all(root: Path, names: list[str]) -> pd.DataFrame:
    members = [cytokine.parse_member(n) for n in names]
    return pd.concat(
        [cytokine.read_obs(root / m.name, m) for m in members if m is not None],
        ignore_index=True,
    )


def test_read_obs_and_counts(parse_files: tuple[Path, list[str]]) -> None:
    root, _ = parse_files
    name = "pseudobulks/PBS_by_well/pbulk_CD14_Mono_PBS_sum.h5ad"
    member = cytokine.parse_member(name)
    assert member is not None
    table = cytokine.read_obs(root / name, member)
    assert list(table.columns) == [
        "file",
        "file_row",
        "kind",
        "donor",
        "cytokine",
        "cell_type",
        "well",
        "n_cells",
    ]
    assert set(table["kind"]) == {"pbs"}
    assert len(table) == len(DONORS) * len(WELLS)
    counts, genes = cytokine.read_counts(root / name)
    assert counts.shape == (len(table), N_GENES)
    assert list(genes) == GENES


def test_read_obs_checks_the_name(tmp_path: Path, parse_files: tuple[Path, list[str]]) -> None:
    root, _ = parse_files
    source = root / "pseudobulks/pbulk_CD14_Mono_IL-4.h5ad"
    wrong = tmp_path / "pseudobulks/pbulk_NK_CD56low_IL-4.h5ad"
    wrong.parent.mkdir(parents=True)
    wrong.write_bytes(source.read_bytes())
    member = cytokine.parse_member("pseudobulks/pbulk_NK_CD56low_IL-4.h5ad")
    assert member is not None
    with pytest.raises(StepError, match="cell_type"):
        cytokine.read_obs(wrong, member)


def test_read_counts_refuses_non_counts(tmp_path: Path) -> None:
    path = tmp_path / "x.h5ad"
    _write_h5ad(
        path,
        pd.DataFrame(
            {"donor": ["D1"], "cytokine": ["IL-4"], "cell_type": ["cDC"], "bc1_well": ["A1"]},
            index=pd.Index(["r"]),
        ),
        np.full((1, N_GENES), 0.5, dtype=np.float32),
    )
    with pytest.raises(StepError, match="raw counts"):
        cytokine.read_counts(path)


def test_log_normalise() -> None:
    counts = sp.csr_matrix(np.array([[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [2.0, 2.0, 4.0]]))
    result = cytokine.log_normalise(counts).toarray()
    expected = np.log1p(np.array([[2500.0, 7500.0, 0.0], [0.0, 0.0, 0.0], [2500, 2500, 5000]]))
    np.testing.assert_allclose(result, expected)


def test_apply_filters(parse_files: tuple[Path, list[str]]) -> None:
    root, names = parse_files
    table = _read_all(root, names)
    merged = table[table["cell_type"] == "CD14_Mono"].assign(cell_type="Mono")
    table = pd.concat([table, merged], ignore_index=True)
    kept, report = cytokine.apply_filters(table, FILTERS)
    assert report["dropped_excluded_cell_type_rows"] == len(merged)
    assert report["cell_types_kept"] == sorted(TYPES)
    assert report["cell_types_dropped"] == [SMALL_TYPE]
    assert report["cell_type_fraction_with_enough_cells"][SMALL_TYPE] == 0.0
    assert report["dropped_small_pseudobulks"] == {"cytokine": 3, "pbs_well": 0}
    assert report["dropped_donor_cell_types_without_wells"] == ["Donor4:CD8_Naive_T_cell"]
    assert report["dropped_donor_cytokines_with_too_few_cell_types"] == ["Donor3:IL-4"]
    assert report["donors"] == list(DONORS)
    assert report["cytokines"] == sorted(CYTOKINES)
    assert report["donor_cytokine_pairs"] == 4 * 3 - 1
    # Every kept cytokine pseudobulk has >= 4 cell types for its donor and >= 2 wells per type.
    cyto = kept[kept["kind"] == "cytokine"]
    assert cyto.groupby(["donor", "cytokine"]).size().min() >= 4
    wells = kept[kept["kind"] == "pbs"].groupby(["donor", "cell_type"]).size()
    assert wells.min() >= 2
    assert (kept["n_cells"] >= 10).all()
    assert not ((kept["donor"] == "Donor3") & (kept["cytokine"] == "IL-4")).any()


def test_cell_type_rule_counts_missing_pseudobulks_as_too_small(
    parse_files: tuple[Path, list[str]],
) -> None:
    root, names = parse_files
    table = _read_all(root, names)
    gone = (
        (table["cell_type"] == "CD14_Mono")
        & (table["donor"] == "Donor1")
        & (table["kind"] == "cytokine")
    )
    _, report = cytokine.apply_filters(table[~gone], Filters(cell_type_fraction=0.9))
    # 9 of 12 pseudobulks have enough cells (3 missing; Donor3 IL-4 is small).
    assert report["cell_type_fraction_with_enough_cells"]["CD14_Mono"] == round(8 / 12, 4)
    assert "CD14_Mono" in report["cell_types_dropped"]


def test_check_labels() -> None:
    cytokine.check_labels(["IL-4", "IFN-beta"], ["CD14_Mono"])
    with pytest.raises(StepError, match=r"contains '\+'"):
        cytokine.check_labels(["IL-4+IL-2"], ["CD14_Mono"])
    with pytest.raises(StepError, match="'ctrl'"):
        cytokine.check_labels(["ctrl"], ["CD14_Mono"])
    with pytest.raises(StepError, match="both a cytokine and a cell type"):
        cytokine.check_labels(["X"], ["X"])


# ---------------------------------------------------------------------------------------------
# Folds and genes


def test_make_folds_is_the_d5_rule() -> None:
    donors = [f"Donor{i}" for i in range(12, 0, -1)]
    folds = cytokine.make_folds(donors, 4, 0)
    order = [
        str(d)
        for d in np.random.default_rng(0).permutation(np.array([f"Donor{i}" for i in range(1, 13)]))
    ]
    assert [list(f.test) for f in folds] == [
        sorted(order[3 * k : 3 * k + 3], key=cytokine.donor_sort_key) for k in range(4)
    ]
    tested = [d for f in folds for d in f.test]
    assert sorted(tested) == sorted(donors)
    for fold in folds:
        others = [d for d in order if d not in fold.test]
        assert fold.valid == (others[-1],)
        assert len(fold.train) == 8
        assert not set(fold.test) & set(fold.fitting)
        assert set(fold.fitting) | set(fold.test) == set(donors)
    # The folds the development run used (recorded in the hand-off report).
    assert folds[0].test == ("Donor3", "Donor8", "Donor10")
    assert folds[0].valid == ("Donor2",)


def test_make_folds_smoke_mode_and_errors() -> None:
    folds = cytokine.make_folds(["Donor1", "Donor2"], 2, 0, validation_donor=False)
    assert [f.valid for f in folds] == [(), ()]
    assert sorted(d for f in folds for d in f.test) == ["Donor1", "Donor2"]
    with pytest.raises(StepError):
        cytokine.make_folds(["Donor1"], 2, 0)
    with pytest.raises(StepError, match="no training donor"):
        cytokine.make_folds(["Donor1", "Donor2"], 2, 0, validation_donor=True)


def test_validation_rows() -> None:
    rows = cytokine.validation_rows(100, 0.2, 0)
    assert 5 < rows.sum() < 40
    assert np.array_equal(rows, cytokine.validation_rows(100, 0.2, 0))
    assert 0 < cytokine.validation_rows(3, 0.01, 0).sum() < 3
    with pytest.raises(StepError):
        cytokine.validation_rows(1, 0.2, 0)


def _toy(n_genes: int = 6) -> tuple[np.ndarray, pd.DataFrame]:
    rows = []
    for donor in ("D1", "D2", "D3"):
        for t in ("T1", "T2"):
            rows += [{"donor": donor, "cell_type": t, "kind": "pbs", "cytokine": CONTROL}] * 2
            rows += [{"donor": donor, "cell_type": t, "kind": "cytokine", "cytokine": "C1"}]
    obs = pd.DataFrame(rows)
    rng = np.random.default_rng(3)
    x = rng.uniform(0.5, 2.0, size=(len(obs), n_genes))
    return x, obs


def test_select_genes_ignores_other_donors() -> None:
    x, obs = _toy()
    x[:, 5] = 0.0
    x[(obs["donor"] == "D3").to_numpy(), 5] = 1.0  # detected only in the test donor
    test = (obs["donor"] == "D3").to_numpy()
    x[test & (obs["kind"] == "cytokine").to_numpy(), 0] = 1000.0  # huge delta, test donor
    chosen = cytokine.select_genes(x, obs, ["D1", "D2"], n_genes=3, detection_fraction=0.9)
    assert 5 not in chosen.tolist()
    changed = x.copy()
    changed[test] = 7.0
    again = cytokine.select_genes(changed, obs, ["D1", "D2"], n_genes=3, detection_fraction=0.9)
    np.testing.assert_array_equal(chosen, again)
    assert list(chosen) == sorted(chosen)


def test_select_genes_takes_the_largest_delta_variance() -> None:
    x, obs = _toy()
    cyto = (obs["kind"] == "cytokine").to_numpy()
    x[cyto, 2] += np.linspace(0, 10, cyto.sum())  # most variable delta
    x[cyto, 4] += np.linspace(0, 5, cyto.sum())  # second
    chosen = cytokine.select_genes(x, obs, ["D1", "D2", "D3"], n_genes=2, detection_fraction=0.9)
    assert chosen.tolist() == [2, 4]


def test_training_delta_table() -> None:
    x, obs = _toy(3)
    table = cytokine.training_delta_table(x, obs, ["D1", "D2"], ["a", "b", "c"])
    assert list(table.index) == ["C1+T1", "C1+T2"]
    expected = []
    for donor in ("D1", "D2"):
        mine = (obs["donor"] == donor) & (obs["cell_type"] == "T1")
        wells = x[(mine & (obs["kind"] == "pbs")).to_numpy()].mean(axis=0)
        expected.append(x[(mine & (obs["kind"] == "cytokine")).to_numpy()][0] - wells)
    np.testing.assert_allclose(table.loc["C1+T1"].to_numpy(), np.mean(expected, axis=0))


# ---------------------------------------------------------------------------------------------
# Response form (D2)


def test_response_anndata_algebra_and_clipping() -> None:
    x, obs = _toy(3)
    own = obs[obs["donor"] == "D1"].reset_index(drop=True)
    xd = x[(obs["donor"] == "D1").to_numpy()]
    own["well"] = ["w1", "w2", "-", "w1", "w2", "-"]
    ctrl = {
        t: xd[((own["cell_type"] == t) & (own["kind"] == "pbs")).to_numpy()].mean(axis=0)
        for t in ("T1", "T2")
    }
    base = (ctrl["T1"] + ctrl["T2"]) / 2
    index = pd.MultiIndex.from_tuples([("T1", "C1"), ("T2", "C1")])
    deltas = {
        "good": pd.DataFrame(
            [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]], index=index, columns=["a", "b", "c"]
        ),
        "neg": pd.DataFrame(
            [[-50.0, 0.0, 0.0], [0.0, 0.0, 0.0]], index=index, columns=["a", "b", "c"]
        ),
    }
    files = cytokine.response_anndata("D1", xd, own, ["a", "b", "c"], deltas)
    real = files.real
    assert list(real.obs["cytokine"]) == [CONTROL] * 4 + ["C1", "C1"]
    assert list(real.obs_names[:2]) == ["D1|T1|PBS|w1", "D1|T1|PBS|w2"]
    assert list(real.obs_names[4:]) == ["D1|T1|C1", "D1|T2|C1"]
    # Control cell = base + well - ctrl(d,t); real cell = base + x - ctrl(d,t).
    np.testing.assert_allclose(real.X[0], np.clip(base + xd[0] - ctrl["T1"], 0, None), rtol=1e-6)
    np.testing.assert_allclose(real.X[4], np.clip(base + xd[2] - ctrl["T1"], 0, None), rtol=1e-6)
    good = files.predicted["good"]
    assert list(good.obs_names) == list(real.obs_names)
    np.testing.assert_array_equal(good.X[:4], real.X[:4])  # the same control cells
    np.testing.assert_allclose(good.X[4], base + np.array([0.1, 0.2, 0.3]), rtol=1e-6)
    assert files.predicted["neg"].X[4, 0] == 0.0
    assert files.clipped["neg"] == round(1 / 18, 6)
    assert good.X.dtype == np.float32


def test_response_anndata_needs_every_prediction() -> None:
    x, obs = _toy(3)
    own = obs[obs["donor"] == "D1"].reset_index(drop=True)
    own["well"] = ["w1", "w2", "-", "w1", "w2", "-"]
    xd = x[(obs["donor"] == "D1").to_numpy()]
    partial = pd.DataFrame(
        [[0.0, 0.0, 0.0]], index=pd.MultiIndex.from_tuples([("T1", "C1")]), columns=["a", "b", "c"]
    )
    with pytest.raises(StepError, match="no prediction"):
        cytokine.response_anndata("D1", xd, own, ["a", "b", "c"], {"m": partial})


def test_combine_results() -> None:
    one = pd.DataFrame({"perturbation": ["IL-4", "IL-10"], "mae": [0.1, 0.2]})
    two = pd.DataFrame({"perturbation": ["IL-4"], "mae": [0.3]})
    combined = cytokine.combine_results({"Donor10": two, "Donor2": one})
    assert list(combined.columns) == ["perturbation", "mae", "donor"]
    assert list(combined["perturbation"]) == ["Donor2:IL-4", "Donor2:IL-10", "Donor10:IL-4"]
    agg = cytokine.combine_results({"Donor2": one}, agg=True)
    assert list(agg.columns) == ["donor", "perturbation", "mae"]
    with pytest.raises(StepError, match="unexpected columns"):
        cytokine.combine_results({"Donor2": one.assign(donor="x")})


# ---------------------------------------------------------------------------------------------
# The steps end to end (CPA and cell-eval faked)


def _fake_cpa(fold_dir: Path) -> None:
    """CPA's output with zero predicted response: each request's mean PBS well profile."""
    inputs = fold_dir / "cpa_input"
    with np.load(inputs / "counterfactual.npz") as data:
        x = data["X"]
        genes = data["genes"]
    wells = pd.read_csv(inputs / "counterfactual_obs.csv", dtype=str)
    requests = pd.read_csv(inputs / "requests.csv", dtype=str)
    means = [
        x[((wells["donor"] == d) & (wells["cell_type"] == t)).to_numpy()].mean(axis=0)
        for d, t in requests[["donor", "cell_type"]].itertuples(index=False)
    ]
    np.savez(inputs / "predictions.npz", X=np.asarray(means, dtype=np.float32), genes=genes)


def _fake_cell_eval(run_dir: Path, donor: str, model: str, real: Any, pred: Any) -> None:
    folder = run_dir / "cell_eval" / donor / model
    folder.mkdir(parents=True, exist_ok=True)
    cytokines = sorted(set(real.obs["cytokine"]) - {CONTROL})
    rows, ceiling = [], []
    for c in cytokines:
        mask = (real.obs["cytokine"] == c).to_numpy()
        err = float(np.abs(np.asarray(real.X[mask]) - np.asarray(pred.X[mask])).mean())
        rows.append({"perturbation": c, "mae": err, "pearson_delta": 1 - err})
        ceiling.append({"perturbation": c, "mae": 0.01, "pearson_delta": 0.99})
    for name, table in (("results.csv", rows), ("ceiling_results.csv", ceiling)):
        pd.DataFrame(table).to_csv(folder / name, index=False)
        agg = pd.DataFrame(table).drop(columns="perturbation").describe().reset_index()
        agg.to_csv(folder / f"agg_{name}", index=False)


def test_steps_end_to_end(tmp_path: Path, parse_zip: tuple[bytes, list[str]]) -> None:
    blob, names = parse_zip
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        run_dir=str(tmp_path / "run"),
        filters=FILTERS,
        n_genes=12,
        detection_fraction=0.5,
        n_folds=2,
        cpa={"use_gpu": False, "max_epochs": 1},
    )
    config = tmp_path / "config.json"
    config.write_text(settings.to_json(), encoding="utf-8")
    assert Settings.from_json(config) == settings

    members = cytokine.choose_members(
        zipfile.ZipFile(io.BytesIO(blob)).namelist(),
        cell_types=[*TYPES, SMALL_TYPE],
        cytokines=None,
    )
    chosen = [m.name for m in members]
    assert len(chosen) == len(names)
    cytokine.download_members(local_fetcher(blob), len(blob), chosen, Path(settings.data_dir))
    download = tmp_path / "download.json"
    download.write_text(json.dumps({"chosen": chosen}), encoding="utf-8")

    result = tmp_path / "prepare.json"
    assert (
        cytokine.main(
            ["prepare", str(config), "--download", str(download), "--result", str(result)]
        )
        == 0
    )
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["cell_types_kept"] == sorted(TYPES)
    assert report["genes_in_files"] == N_GENES
    folds = json.loads((settings.prepared / "folds.json").read_text(encoding="utf-8"))
    assert len(folds) == 2
    genes_in_x = (settings.prepared / "genes.txt").read_text(encoding="utf-8").split()
    assert f"G{N_GENES - 1}" not in genes_in_x  # never detected
    x = np.load(settings.prepared / "X.npy")
    assert x.dtype == np.float32 and x.min() >= 0 and x.max() < 15
    for fold in folds:
        assert fold["n_genes"] == 12
        assert f"G{N_GENES - 2}" not in fold["genes"]  # detected in Donor1 only

    for index, fold in enumerate(folds):
        assert (
            cytokine.main(
                [
                    "fold-inputs",
                    str(config),
                    "--fold",
                    str(index),
                    "--result",
                    str(tmp_path / "fi.json"),
                ]
            )
            == 0
        )
        inputs = settings.fold_dir(index) / "cpa_input"
        train_obs = pd.read_csv(inputs / "train_obs.csv", dtype=str)
        assert not set(train_obs["donor"]) & set(fold["test"])
        assert set(train_obs.loc[train_obs["split"] == "valid", "donor"]) == set(fold["valid"])
        requests = pd.read_csv(inputs / "requests.csv", dtype=str)
        assert set(requests["donor"]) == set(fold["test"])
        assert json.loads((inputs / "run.json").read_text())["max_epochs"] == 1
        _fake_cpa(settings.fold_dir(index))
        assert (
            cytokine.main(
                [
                    "predictions",
                    str(config),
                    "--fold",
                    str(index),
                    "--result",
                    str(tmp_path / "p.json"),
                ]
            )
            == 0
        )
        done = json.loads((settings.fold_dir(index) / "predictions_done.json").read_text())
        assert set(done["clipped_fraction"]) == set(fold["test"])
        for donor in fold["test"]:
            folder = settings.fold_dir(index) / "h5ad" / donor
            real = ad.read_h5ad(folder / "real.h5ad")
            assert real.var_names.tolist() == fold["genes"]
            for model in ("cpa", "mean", "linear"):
                pred = ad.read_h5ad(folder / f"{model}_pred.h5ad")
                assert pred.obs_names.tolist() == real.obs_names.tolist()
                controls = (pred.obs["cytokine"] == CONTROL).to_numpy()
                np.testing.assert_array_equal(pred.X[controls], real.X[controls])
                _fake_cell_eval(Path(settings.run_dir), donor, model, real, pred)
            # CPA predicted no response, so its cells equal the donor's base profile.
            cpa = ad.read_h5ad(folder / "cpa_pred.h5ad")
            treated = cpa.X[(cpa.obs["cytokine"] != CONTROL).to_numpy()]
            np.testing.assert_allclose(treated, np.repeat(treated[:1], len(treated), 0), atol=1e-5)

    assert cytokine.main(["combine", str(config), "--result", str(tmp_path / "c.json")]) == 0
    combined = json.loads((tmp_path / "c.json").read_text())
    assert combined["donors"] == 4
    assert combined["rows"] == 11  # 4 donors x 3 cytokines, minus Donor3:IL-4
    scores = Path(settings.run_dir) / "scores"
    results = pd.read_csv(scores / "cpa" / "results.csv")
    assert list(results.columns)[-1] == "donor"
    assert "Donor3:IL-4" not in set(results["perturbation"])
    comparison = compare(
        scores / "cpa" / "results.csv",
        scores / "mean" / "results.csv",
        ceiling=scores / "real" / "ceiling_results.csv",
        group_col="donor",
        n_boot=200,
        n_perm=200,
        seed=0,
    )
    assert comparison.table["n_groups"].eq(4).all()


def test_main_reports_step_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "config.json"
    config.write_text(Settings(data_dir=str(tmp_path), run_dir=str(tmp_path)).to_json())
    assert cytokine.main(["prepare", str(config), "--result", str(tmp_path / "r.json")]) == 2
    assert "prepare needs --download" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()
