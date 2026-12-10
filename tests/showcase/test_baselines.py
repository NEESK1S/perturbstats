"""Tests for the showcase baselines, showcase/baselines.py (checklist item NORM-01).

Everything runs on CPU on small synthetic AnnData built here (60 genes; a control, 10 single-gene
perturbations "Gk+ctrl" and 8 doubles "Ga+Gb"; additive truth plus noise; seeded; dense and
sparse). The last test really runs cell-eval when the environment variable
PERTURBSTATS_CELL_EVAL points to a ``cell-eval`` executable (it is not a project dependency, so
the test is skipped otherwise, for example in CI).

The tests skip when anndata is missing: the CI job "lowest dependencies" installs the library's
own dependencies only (``--no-group showcase``).
"""

from __future__ import annotations

import itertools
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")
import scipy.sparse as sp  # noqa: E402

import baselines  # noqa: E402
from baselines import (  # noqa: E402
    DEFAULT_MAX_CELLS,
    components,
    fit_linear_baseline,
    fit_mean_baseline,
    mean_baseline_predictions,
    perturbation_means,
    predictions_to_anndata,
    run_baselines,
    validate_for_cell_eval,
)

REPO = Path(__file__).resolve().parents[2]
PERT_COL = "condition"
CONTROL = "ctrl"
N_GENES = 60
GENES = [f"G{i:02d}" for i in range(N_GENES)]
SINGLE_GENES = [f"G{k:02d}" for k in range(10)]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 2), (1, 3), (4, 6)]
SINGLES = [f"{g}+ctrl" for g in SINGLE_GENES]
DOUBLES = [f"{SINGLE_GENES[a]}+{SINGLE_GENES[b]}" for a, b in PAIRS]
HELD_OUT_DOUBLES = DOUBLES[5:]  # both singles of each are in training


# ---------------------------------------------------------------------------------------------
# Synthetic data


def make_truth(seed: int = 0) -> dict[str, Any]:
    """Control mean per gene and an additive effect per single gene (log-normalised space)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 3.0, size=N_GENES)
    effects = np.zeros((len(SINGLE_GENES), N_GENES))
    for k in range(len(SINGLE_GENES)):
        downstream = rng.choice(N_GENES, size=12, replace=False)
        effects[k, downstream] = rng.normal(0.0, 0.7, size=12)
        effects[k, k] = 1.5  # CRISPR activation of the target gene
    shared = rng.normal(0.0, 0.3, size=N_GENES)  # generic response shared by all perturbations
    return {"base": base, "effects": effects, "shared": shared}


def true_delta(truth: dict[str, Any], label: str) -> np.ndarray:
    delta = truth["shared"].copy()
    for c in components(label):
        delta = delta + truth["effects"][SINGLE_GENES.index(c)]
    return np.asarray(delta)


def make_adata(
    seed: int = 0,
    *,
    sparse: bool = False,
    noise_sd: float = 0.3,
    n_cells: int = 30,
    n_control: int = 60,
    labels: list[str] | None = None,
) -> Any:
    """Cells = control mean + true delta + noise, clipped at 0, ~20% dropout zeros."""
    truth = make_truth(0)
    rng = np.random.default_rng(seed)
    labels = SINGLES + DOUBLES if labels is None else labels
    blocks, obs_labels = [], []
    for label, n in [(CONTROL, n_control)] + [(p, n_cells) for p in labels]:
        delta = np.zeros(N_GENES) if label == CONTROL else true_delta(truth, label)
        x = truth["base"] + delta + rng.normal(0.0, noise_sd, size=(n, N_GENES))
        x = np.maximum(x, 0.0)
        x[rng.random(x.shape) < 0.2] = 0.0
        blocks.append(x.astype(np.float32))
        obs_labels += [label] * n
    x_all = np.vstack(blocks)
    order = rng.permutation(x_all.shape[0])  # cells of a group are not contiguous
    obs = pd.DataFrame(
        {PERT_COL: pd.Categorical(np.asarray(obs_labels)[order])},
        index=[f"cell{i:04d}" for i in range(x_all.shape[0])],
    )
    x_out = sp.csr_matrix(x_all[order]) if sparse else x_all[order]
    return ad.AnnData(X=x_out, obs=obs, var=pd.DataFrame(index=GENES))


def exact_deltas(labels: list[str]) -> pd.DataFrame:
    truth = make_truth(0)
    return pd.DataFrame([true_delta(truth, p) for p in labels], index=labels, columns=GENES)


def groupby_means(adata: Any) -> pd.DataFrame:
    x = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    frame = pd.DataFrame(x.astype(np.float64), columns=adata.var_names)
    frame["label"] = adata.obs[PERT_COL].astype(str).to_numpy()
    return frame.groupby("label").mean()


def deltas_of(adata: Any) -> pd.DataFrame:
    means, control_mean = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL)
    return means - control_mean


# ---------------------------------------------------------------------------------------------
# perturbation_means


@pytest.mark.parametrize("sparse", [False, True])
def test_perturbation_means_equal_a_pandas_groupby(sparse: bool) -> None:
    adata = make_adata(1, sparse=sparse)
    means, control_mean = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL)
    expected = groupby_means(adata)
    assert CONTROL not in means.index
    assert list(means.index) == sorted(SINGLES + DOUBLES)
    assert list(means.columns) == GENES
    np.testing.assert_allclose(means.to_numpy(), expected.loc[means.index].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(control_mean.to_numpy(), expected.loc[CONTROL].to_numpy(), atol=1e-9)


def test_perturbation_means_sparse_equals_dense() -> None:
    dense = perturbation_means(make_adata(2), pert_col=PERT_COL, control=CONTROL)
    sparse = perturbation_means(make_adata(2, sparse=True), pert_col=PERT_COL, control=CONTROL)
    pd.testing.assert_frame_equal(dense[0], sparse[0], rtol=0, atol=1e-12)
    pd.testing.assert_series_equal(dense[1], sparse[1], rtol=0, atol=1e-12)


def test_perturbation_means_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Summing over several blocks of cells gives the same means as one block."""
    adata = make_adata(3, sparse=True)
    whole = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL)
    monkeypatch.setattr(baselines, "_CHUNK_ROWS", 7)
    blocks = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL)
    pd.testing.assert_frame_equal(whole[0], blocks[0], rtol=0, atol=1e-12)


def test_perturbation_means_layer() -> None:
    adata = make_adata(4)
    adata.layers["doubled"] = adata.X * 2
    plain = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL)
    doubled = perturbation_means(adata, pert_col=PERT_COL, control=CONTROL, layer="doubled")
    pd.testing.assert_frame_equal(doubled[0], plain[0] * 2, rtol=1e-12)


def test_perturbation_means_errors() -> None:
    adata = make_adata(5)
    with pytest.raises(ValueError, match="perturbation column 'nope'"):
        perturbation_means(adata, pert_col="nope", control=CONTROL)
    with pytest.raises(ValueError, match="control label 'NT'"):
        perturbation_means(adata, pert_col=PERT_COL, control="NT")


def test_components() -> None:
    assert components("KLF1+ctrl") == ("KLF1",)
    assert components("ctrl+KLF1") == ("KLF1",)
    assert components("MAPK1+KLF1") == ("KLF1", "MAPK1")
    assert components("ctrl") == ()
    assert components("A|B|none", sep="|", ignore=("none",)) == ("A", "B")


# ---------------------------------------------------------------------------------------------
# Mean-response baseline


def test_mean_baseline_is_the_average_delta_per_perturbation() -> None:
    adata = make_adata(6)
    deltas = deltas_of(adata)
    x = adata.X.astype(np.float64)
    labels = adata.obs[PERT_COL].astype(str).to_numpy()
    control_mean = x[labels == CONTROL].mean(axis=0)
    by_hand = np.zeros(N_GENES)
    perts = SINGLES + DOUBLES
    for p in perts:  # each perturbation weighs the same, whatever its cell count
        by_hand += x[labels == p].mean(axis=0) - control_mean
    by_hand /= len(perts)
    mean_delta = fit_mean_baseline(deltas)
    np.testing.assert_allclose(mean_delta.to_numpy(), by_hand, atol=1e-9)
    assert list(mean_delta.index) == GENES


def test_mean_baseline_weighs_perturbations_not_cells() -> None:
    deltas = pd.DataFrame([[0.0, 2.0], [4.0, 6.0]], index=["A+ctrl", "B+ctrl"], columns=["g", "h"])
    np.testing.assert_array_equal(fit_mean_baseline(deltas).to_numpy(), [2.0, 4.0])


def test_mean_baseline_predicts_the_same_vector_everywhere() -> None:
    mean_delta = fit_mean_baseline(deltas_of(make_adata(7)))
    pred = mean_baseline_predictions(mean_delta, [*HELD_OUT_DOUBLES, "NEW+ctrl"])
    assert list(pred.index) == [*HELD_OUT_DOUBLES, "NEW+ctrl"]
    for label in pred.index:
        np.testing.assert_array_equal(pred.loc[label].to_numpy(), mean_delta.to_numpy())
    with pytest.raises(ValueError, match="duplicate"):
        mean_baseline_predictions(mean_delta, ["A+ctrl", "A+ctrl"])


def test_mean_baseline_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        fit_mean_baseline(pd.DataFrame(columns=GENES, dtype=float))
    with pytest.raises(ValueError, match="duplicate perturbation labels"):
        fit_mean_baseline(exact_deltas(["G00+ctrl", "G00+ctrl"]))


# ---------------------------------------------------------------------------------------------
# Linear (additive) baseline


def test_linear_recovers_held_out_doubles_exactly() -> None:
    train = exact_deltas(SINGLES + DOUBLES[:5])
    model = fit_linear_baseline(train, ridge=0.0)
    pred = model.predict(HELD_OUT_DOUBLES)
    np.testing.assert_allclose(
        pred.to_numpy(), exact_deltas(HELD_OUT_DOUBLES).to_numpy(), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(model.intercept.to_numpy(), make_truth(0)["shared"], atol=1e-8)
    assert list(model.effects.index) == SINGLE_GENES


def test_linear_unseen_gene_gives_the_intercept() -> None:
    seen = [p for p in SINGLES + DOUBLES if "G09" not in components(p)]
    model = fit_linear_baseline(exact_deltas(seen), ridge=0.5)
    assert "G09" not in model.effects.index
    pred = model.predict(["G09+ctrl", "G09+G00", "G00+G01"])
    np.testing.assert_array_equal(pred.loc["G09+ctrl"].to_numpy(), model.intercept.to_numpy())
    np.testing.assert_allclose(
        pred.loc["G09+G00"].to_numpy(),
        (model.intercept + model.effects.loc["G00"]).to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pred.loc["G00+G01"].to_numpy(),
        (model.intercept + model.effects.loc["G00"] + model.effects.loc["G01"]).to_numpy(),
        atol=1e-12,
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_linear_beats_mean_on_held_out_doubles_with_noise(sparse: bool) -> None:
    adata = make_adata(8, sparse=sparse)
    deltas = deltas_of(adata)
    train = deltas.drop(index=HELD_OUT_DOUBLES)
    observed = deltas.loc[HELD_OUT_DOUBLES]
    truth = exact_deltas(HELD_OUT_DOUBLES)
    linear = fit_linear_baseline(train).predict(HELD_OUT_DOUBLES)
    mean = mean_baseline_predictions(fit_mean_baseline(train), HELD_OUT_DOUBLES)
    for target in (observed, truth):
        mse_linear = float(((linear - target) ** 2).to_numpy().mean())
        mse_mean = float(((mean - target) ** 2).to_numpy().mean())
        assert mse_linear < 0.5 * mse_mean, (mse_linear, mse_mean)


def test_linear_closed_form_equals_augmented_least_squares() -> None:
    train = deltas_of(make_adata(9)).drop(index=HELD_OUT_DOUBLES)
    ridge = 2.5
    model = fit_linear_baseline(train, ridge=ridge)
    labels = list(train.index)
    vocabulary = sorted({c for p in labels for c in components(p)})
    d = np.array([[1.0 if c in components(p) else 0.0 for c in vocabulary] for p in labels])
    x = np.hstack([np.ones((len(labels), 1)), d])
    penalty_rows = np.hstack(
        [np.zeros((len(vocabulary), 1)), np.sqrt(ridge) * np.eye(len(vocabulary))]
    )
    x_aug = np.vstack([x, penalty_rows])
    y_aug = np.vstack([train.to_numpy(), np.zeros((len(vocabulary), train.shape[1]))])
    coef = np.linalg.lstsq(x_aug, y_aug, rcond=None)[0]
    np.testing.assert_allclose(model.intercept.to_numpy(), coef[0], atol=1e-10)
    np.testing.assert_allclose(model.effects.to_numpy(), coef[1:], atol=1e-10)
    assert list(model.effects.index) == vocabulary


def test_ridge_shrinks_effects_toward_zero() -> None:
    train = deltas_of(make_adata(10)).drop(index=HELD_OUT_DOUBLES)
    norms = [
        float(np.linalg.norm(fit_linear_baseline(train, ridge=r).effects.to_numpy()))
        for r in (0.0, 1.0, 10.0, 100.0, 1e8)
    ]
    assert all(a > b for a, b in itertools.pairwise(norms)), norms
    assert norms[-1] < 1e-5 * norms[0]
    # With effects shrunk to nothing, the intercept is the mean-response baseline.
    huge = fit_linear_baseline(train, ridge=1e8)
    np.testing.assert_allclose(
        huge.intercept.to_numpy(), fit_mean_baseline(train).to_numpy(), atol=1e-6
    )


def test_one_hot_linear_is_a_shrunken_mean() -> None:
    """One component per label, no combinations (the cytokine case)."""
    rng = np.random.default_rng(11)
    labels = [f"C{k}" for k in range(6)]
    train = pd.DataFrame(rng.normal(size=(6, 5)), index=labels, columns=list("abcde"))
    ridge = 3.0
    model = fit_linear_baseline(train, ridge=ridge, ignore=())
    mean = fit_mean_baseline(train)
    np.testing.assert_allclose(model.intercept.to_numpy(), mean.to_numpy(), atol=1e-12)
    expected = mean + (train - mean) / (1 + ridge)
    np.testing.assert_allclose(model.predict(labels).to_numpy(), expected.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(
        model.predict(["NEW"]).loc["NEW"].to_numpy(), mean.to_numpy(), atol=1e-12
    )


def test_linear_errors() -> None:
    good = exact_deltas(SINGLES)
    with pytest.raises(ValueError, match="empty"):
        fit_linear_baseline(good.iloc[:0])
    with pytest.raises(ValueError, match="duplicate perturbation labels"):
        fit_linear_baseline(exact_deltas(["G00+ctrl", "G01+ctrl", "G00+ctrl"]))
    with pytest.raises(ValueError, match="duplicate gene columns"):
        fit_linear_baseline(good.set_axis(["G00"] * N_GENES, axis=1))
    bad = good.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fit_linear_baseline(bad)
    for ridge in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ridge"):
            fit_linear_baseline(good, ridge=ridge)
    with pytest.raises(ValueError, match="duplicate"):
        fit_linear_baseline(good).predict(["G00+ctrl", "G00+ctrl"])


# ---------------------------------------------------------------------------------------------
# predictions_to_anndata


def control_cells_of(adata: Any) -> Any:
    return adata[adata.obs[PERT_COL].astype(str) == CONTROL].copy()


def dense(x: Any) -> np.ndarray:
    return np.asarray(x.toarray() if sp.issparse(x) else x)


@pytest.mark.parametrize("sparse", [False, True])
def test_predictions_to_anndata_layout(sparse: bool) -> None:
    adata = make_adata(12, sparse=sparse)
    ctrl = control_cells_of(adata)
    deltas = exact_deltas(HELD_OUT_DOUBLES)
    shuffled = deltas[list(reversed(GENES))]  # gene order of the input does not matter
    out = predictions_to_anndata(shuffled, ctrl, pert_col=PERT_COL, control=CONTROL, n_cells=25)
    n_ctrl = ctrl.n_obs
    assert out.shape == (n_ctrl + 25 * len(HELD_OUT_DOUBLES), N_GENES)
    assert list(out.var_names) == list(ctrl.var_names)
    assert isinstance(out.X, np.ndarray)
    assert out.X.dtype == np.float32
    assert out.obs_names.is_unique
    assert isinstance(out.obs[PERT_COL].dtype, pd.CategoricalDtype)
    counts = out.obs[PERT_COL].astype(str).value_counts()
    assert counts.to_dict() == {CONTROL: n_ctrl, **dict.fromkeys(HELD_OUT_DOUBLES, 25)}
    assert len(out.uns) == 0
    # The control cells are included unchanged, first and in order.
    np.testing.assert_array_equal(out.X[:n_ctrl], dense(ctrl.X))
    assert list(out.obs["source_cell"][:n_ctrl]) == list(ctrl.obs_names)


def test_predicted_cells_are_control_cells_plus_delta() -> None:
    adata = make_adata(13)
    ctrl = control_cells_of(adata)
    ctrl_x = pd.DataFrame(dense(ctrl.X).astype(np.float64), index=ctrl.obs_names, columns=GENES)
    deltas = exact_deltas(HELD_OUT_DOUBLES)
    out = predictions_to_anndata(deltas, ctrl, pert_col=PERT_COL, control=CONTROL, n_cells=40)
    labels = out.obs[PERT_COL].astype(str).to_numpy()
    n_unclipped_genes = 0
    for p in HELD_OUT_DOUBLES:
        rows = labels == p
        cells = out.X[rows].astype(np.float64)
        source = ctrl_x.loc[out.obs["source_cell"][rows]].to_numpy()
        expected = np.maximum(source + deltas.loc[p].to_numpy(), 0.0)
        np.testing.assert_allclose(cells, expected, atol=1e-5)
        unclipped = np.all(source + deltas.loc[p].to_numpy() > 0.0, axis=0)
        n_unclipped_genes += int(unclipped.sum())
        mean_gap = cells.mean(axis=0) - source.mean(axis=0)
        np.testing.assert_allclose(
            mean_gap[unclipped], deltas.loc[p].to_numpy()[unclipped], atol=1e-5
        )
        assert cells.min() >= 0.0
    assert n_unclipped_genes > 0


def test_clipping_never_goes_below_clip_min() -> None:
    adata = make_adata(14)
    ctrl = control_cells_of(adata)
    deltas = exact_deltas(HELD_OUT_DOUBLES) - 2.0  # many values pushed below 0
    for clip_min in (0.0, 0.25):
        out = predictions_to_anndata(
            deltas, ctrl, pert_col=PERT_COL, control=CONTROL, n_cells=30, clip_min=clip_min
        )
        perturbed = out.X[out.obs[PERT_COL].astype(str).to_numpy() != CONTROL]
        assert perturbed.min() == pytest.approx(clip_min)
        assert (perturbed == np.float32(clip_min)).mean() > 0.1


def test_predictions_to_anndata_seed_and_cell_counts() -> None:
    adata = make_adata(15)
    ctrl = control_cells_of(adata)
    deltas = exact_deltas(HELD_OUT_DOUBLES)
    kwargs: dict[str, Any] = {"pert_col": PERT_COL, "control": CONTROL}
    a = predictions_to_anndata(deltas, ctrl, seed=1, **kwargs)
    b = predictions_to_anndata(deltas, ctrl, seed=1, **kwargs)
    c = predictions_to_anndata(deltas, ctrl, seed=2, **kwargs)
    np.testing.assert_array_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert not np.array_equal(a.X, c.X)
    # Default: as many cells as control cells, at most DEFAULT_MAX_CELLS.
    expected_default = min(ctrl.n_obs, DEFAULT_MAX_CELLS)
    assert (a.obs[PERT_COL].astype(str) == HELD_OUT_DOUBLES[0]).sum() == expected_default
    # A mapping gives each perturbation its own count; extra keys are ignored.
    sizes = {p: 5 + 3 * i for i, p in enumerate(HELD_OUT_DOUBLES)} | {"other": 99}
    m = predictions_to_anndata(deltas, ctrl, n_cells=sizes, **kwargs)
    counts = m.obs[PERT_COL].astype(str).value_counts()
    for p in HELD_OUT_DOUBLES:
        assert counts[p] == sizes[p]
    with pytest.raises(ValueError, match="no entry for perturbation"):
        predictions_to_anndata(deltas, ctrl, n_cells={HELD_OUT_DOUBLES[0]: 3}, **kwargs)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            predictions_to_anndata(deltas, ctrl, n_cells=bad, **kwargs)


def test_predictions_to_anndata_errors() -> None:
    adata = make_adata(16)
    ctrl = control_cells_of(adata)
    deltas = exact_deltas(HELD_OUT_DOUBLES)
    kwargs: dict[str, Any] = {"pert_col": PERT_COL, "control": CONTROL}
    with pytest.raises(ValueError, match="genes do not match"):
        predictions_to_anndata(deltas.drop(columns=["G05"]), ctrl, **kwargs)
    with pytest.raises(ValueError, match="genes do not match"):
        predictions_to_anndata(deltas.rename(columns={"G05": "X"}), ctrl, **kwargs)
    with pytest.raises(ValueError, match="control label"):
        predictions_to_anndata(
            exact_deltas([*SINGLES[:2]]).rename(index={SINGLES[0]: CONTROL}), ctrl, **kwargs
        )
    nan = deltas.copy()
    nan.iloc[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        predictions_to_anndata(nan, ctrl, **kwargs)
    with pytest.raises(ValueError, match="non-control labels"):
        predictions_to_anndata(deltas, adata, **kwargs)
    with pytest.raises(ValueError, match="duplicate perturbation labels"):
        predictions_to_anndata(exact_deltas([SINGLES[0], SINGLES[0]]), ctrl, **kwargs)


def test_h5ad_round_trip(tmp_path: Path) -> None:
    adata = make_adata(17, sparse=True)
    out = run_baselines(adata, HELD_OUT_DOUBLES, pert_col=PERT_COL, control=CONTROL, n_cells=20)
    for name, pred in out.items():
        path = tmp_path / f"{name}.h5ad"
        pred.write_h5ad(path)
        back = ad.read_h5ad(path)
        np.testing.assert_array_equal(back.X, pred.X)
        assert back.X.dtype == np.float32
        pd.testing.assert_frame_equal(back.obs, pred.obs)
        pd.testing.assert_index_equal(back.var_names, pred.var_names)
        assert len(back.uns) == 0


# ---------------------------------------------------------------------------------------------
# validate_for_cell_eval


def real_for(adata: Any, perts: list[str]) -> Any:
    keep = adata.obs[PERT_COL].astype(str).isin([CONTROL, *perts]).to_numpy()
    real = adata[keep].copy()
    real.obs[PERT_COL] = real.obs[PERT_COL].astype(str).astype("category")
    return real


def test_validate_accepts_the_baseline_outputs() -> None:
    adata = make_adata(18)
    out = run_baselines(adata, HELD_OUT_DOUBLES, pert_col=PERT_COL, control=CONTROL)
    real = real_for(adata, HELD_OUT_DOUBLES)
    for pred in out.values():
        validate_for_cell_eval(pred, real, pert_col=PERT_COL, control=CONTROL)
    sparse_real = real.copy()
    sparse_real.X = sp.csr_matrix(sparse_real.X)
    validate_for_cell_eval(out["linear"], sparse_real, pert_col=PERT_COL, control=CONTROL)


def _check_rejects(pred: Any, real: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_for_cell_eval(pred, real, pert_col=PERT_COL, control=CONTROL)


def test_validate_rejects_each_broken_case() -> None:
    adata = make_adata(19)
    pred = run_baselines(adata, HELD_OUT_DOUBLES, pert_col=PERT_COL, control=CONTROL)["linear"]
    real = real_for(adata, HELD_OUT_DOUBLES)

    p = pred.copy()
    del p.obs[PERT_COL]
    _check_rejects(p, real, "pred: perturbation column 'condition' not found")

    _check_rejects(pred, real_for(adata, HELD_OUT_DOUBLES[:2]), "1 only in pred")
    _check_rejects(pred[pred.obs[PERT_COL] != HELD_OUT_DOUBLES[0]].copy(), real, "1 only in real")

    no_ctrl = real[real.obs[PERT_COL] != CONTROL].copy()
    _check_rejects(pred, no_ctrl, "real: no control cells")
    is_ctrl = (real.obs[PERT_COL] == CONTROL).to_numpy()
    keep = ~is_ctrl
    keep[np.flatnonzero(is_ctrl)[0]] = True  # keep exactly one control cell
    one_ctrl = real[keep].copy()
    _check_rejects(pred, one_ctrl, "fewer than 2 control cells")

    only_ctrl = real[real.obs[PERT_COL] == CONTROL].copy()
    _check_rejects(pred[pred.obs[PERT_COL] == CONTROL].copy(), only_ctrl, "no non-control")

    _check_rejects(pred[:, 1:].copy(), real, "gene count differs")
    renamed = real.copy()
    renamed.var_names = [*GENES[:-1], "OTHER"]
    _check_rejects(pred, renamed, "var_names")
    _check_rejects(pred, real[:, list(reversed(GENES))].copy(), "another order")

    for bad_value in (np.nan, np.inf):
        p = pred.copy()
        p.X[3, 4] = bad_value
        _check_rejects(p, real, "pred: X contains NaN or infinite")

    counts = real.copy()
    counts.X = np.round(np.expm1(counts.X) * 10).astype(np.float32)
    _check_rejects(pred, counts, "different scales")

    negative = pred.copy()
    negative.X[0, 0] = -0.5
    _check_rejects(negative, real, "pred: negative value")
    too_big = pred.copy()
    too_big.X[0, 0] = 15.5
    _check_rejects(too_big, real, "pred: maximum")

    # Several problems are reported together.
    with pytest.raises(ValueError) as info:
        validate_for_cell_eval(pred[:, 1:].copy(), no_ctrl, pert_col=PERT_COL, control=CONTROL)
    assert "gene count differs" in str(info.value)
    assert "real: no control cells" in str(info.value)


def test_validate_mirrors_cell_eval_lognorm_guess() -> None:
    """Whole numbers everywhere -> counts; one fractional value above 1e-3 -> log-normalised."""
    x = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert baselines._reads_as_lognorm(x)[0] is False
    x[0, 1] = 1.0005  # fractional part 5e-4 < 1e-3: still counts
    assert baselines._reads_as_lognorm(x)[0] is False
    x[0, 1] = 1.5
    assert baselines._reads_as_lognorm(x)[0] is True
    lognorm, lo, hi = baselines._reads_as_lognorm(sp.csr_matrix(np.array([[0.0, 2.5], [3.5, 0]])))
    assert (lognorm, lo, hi) == (True, 0.0, 3.5)


def test_lognorm_guess_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the values in blocks gives the same answer as reading them at once, wherever
    the one fractional value, the minimum and the maximum sit."""
    rng = np.random.default_rng(3)
    base = rng.integers(0, 9, size=(13, 11)).astype(np.float32)
    cases = []
    for flat in (0, 57, 142):
        x = base.copy()
        x.flat[flat] = 2.5
        x.flat[(flat + 31) % x.size] = -1.0
        x.flat[(flat + 77) % x.size] = 14.0
        cases += [x, sp.csr_matrix(x)]
    cases += [base, sp.csr_matrix(base)]
    whole = [baselines._reads_as_lognorm(x) for x in cases]
    for size in (1, 7, 64):
        monkeypatch.setattr(baselines, "_CHUNK_VALUES", size)
        assert [baselines._reads_as_lognorm(x) for x in cases] == whole
    assert [w[0] for w in whole] == [True] * 6 + [False, False]


# ---------------------------------------------------------------------------------------------
# run_baselines


def _assert_same_output(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert a.keys() == b.keys() == {"mean", "linear"}
    for name in a:
        np.testing.assert_array_equal(a[name].X, b[name].X)
        pd.testing.assert_frame_equal(a[name].obs, b[name].obs)
        pd.testing.assert_index_equal(a[name].var_names, b[name].var_names)


@pytest.mark.parametrize("sparse", [False, True])
def test_run_baselines_does_not_read_test_cells(sparse: bool) -> None:
    adata = make_adata(20, sparse=sparse)
    kwargs: dict[str, Any] = {"pert_col": PERT_COL, "control": CONTROL, "n_cells": 15}
    base = run_baselines(adata, HELD_OUT_DOUBLES, **kwargs)

    labels = adata.obs[PERT_COL].astype(str).to_numpy()
    is_test = np.isin(labels, HELD_OUT_DOUBLES)
    altered = adata.copy()
    x = dense(altered.X).copy()
    x[is_test] = x[is_test] * 3.0 + 1.0
    altered.X = sp.csr_matrix(x) if sparse else x
    _assert_same_output(base, run_baselines(altered, HELD_OUT_DOUBLES, **kwargs))

    removed = adata[~is_test].copy()
    _assert_same_output(base, run_baselines(removed, HELD_OUT_DOUBLES, **kwargs))

    # Changing a training cell does change the output (the check above is not vacuous).
    changed = adata.copy()
    x = dense(changed.X).copy()
    x[np.flatnonzero(labels == SINGLES[0])[0]] += 1.0
    changed.X = sp.csr_matrix(x) if sparse else x
    other = run_baselines(changed, HELD_OUT_DOUBLES, **kwargs)
    assert not np.array_equal(base["linear"].X, other["linear"].X)


def test_run_baselines_sparse_equals_dense_and_matches_parts() -> None:
    kwargs: dict[str, Any] = {"pert_col": PERT_COL, "control": CONTROL, "n_cells": 12, "seed": 3}
    a = run_baselines(make_adata(21), HELD_OUT_DOUBLES, **kwargs)
    b = run_baselines(make_adata(21, sparse=True), HELD_OUT_DOUBLES, **kwargs)
    for name in a:
        np.testing.assert_allclose(a[name].X, b[name].X, atol=1e-6)
    # The two models get the same drawn control cells (same seed, same counts).
    assert list(a["mean"].obs["source_cell"]) == list(a["linear"].obs["source_cell"])
    # The linear output is predictions_to_anndata of the linear model fitted on the train cells.
    adata = make_adata(21)
    train = adata[~adata.obs[PERT_COL].isin(HELD_OUT_DOUBLES).to_numpy()]
    model = fit_linear_baseline(deltas_of(train))
    expected = predictions_to_anndata(
        model.predict(HELD_OUT_DOUBLES),
        control_cells_of(adata),
        pert_col=PERT_COL,
        control=CONTROL,
        n_cells=12,
        seed=3,
    )
    np.testing.assert_array_equal(a["linear"].X, expected.X)


def test_run_baselines_errors() -> None:
    adata = make_adata(22)
    kwargs: dict[str, Any] = {"pert_col": PERT_COL, "control": CONTROL}
    with pytest.raises(ValueError, match="empty"):
        run_baselines(adata, [], **kwargs)
    with pytest.raises(ValueError, match="duplicate"):
        run_baselines(adata, [DOUBLES[0], DOUBLES[0]], **kwargs)
    with pytest.raises(ValueError, match="control label"):
        run_baselines(adata, [CONTROL], **kwargs)
    with pytest.raises(ValueError, match="no training perturbation"):
        run_baselines(adata, SINGLES + DOUBLES, **kwargs)


# ---------------------------------------------------------------------------------------------
# Integration: really run cell-eval (only when PERTURBSTATS_CELL_EVAL is set)

CELL_EVAL_ENV = "PERTURBSTATS_CELL_EVAL"
IT_GENES = 200
IT_SINGLES = [f"G{k:03d}" for k in range(12)]
IT_PAIRS = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (8, 0),
    (9, 1),
    (3, 6),
]
IT_DOUBLES = [f"{IT_SINGLES[a]}+{IT_SINGLES[b]}" for a, b in IT_PAIRS]
# Held out: six doubles whose singles are in training, and two singles whose gene is never seen.
IT_TEST = [*IT_DOUBLES[6:], "G010+ctrl", "G011+ctrl"]


def make_log_normalised_counts(seed: int = 0) -> Any:
    """Negative-binomial counts with additive log fold changes, then normalise_total + log1p.

    Shaped like scripts/make_cell_eval_fixtures.py (a few hundred genes, 60+ cells per group,
    a 300-cell control), so every metric of cell-eval's full profile can be computed.
    """
    rng = np.random.default_rng(seed)
    genes = [f"G{i:03d}" for i in range(IT_GENES)]
    base_mean = np.exp(rng.normal(0.5, 1.0, size=IT_GENES))
    lfc_single = np.zeros((len(IT_SINGLES), IT_GENES))
    for k in range(len(IT_SINGLES)):
        downstream = rng.choice(IT_GENES, size=25, replace=False)
        lfc_single[k, downstream] = rng.normal(0.0, rng.uniform(0.5, 1.5), size=25)
        lfc_single[k, k] = 2.0
    shared = rng.normal(0.0, 0.3, size=IT_GENES)
    groups: list[tuple[str, np.ndarray, int]] = [(CONTROL, np.zeros(IT_GENES), 300)]
    for k, g in enumerate(IT_SINGLES):
        groups.append((f"{g}+ctrl", shared + lfc_single[k], int(rng.integers(60, 90))))
    for (a, b), label in zip(IT_PAIRS, IT_DOUBLES, strict=True):
        groups.append((label, shared + lfc_single[a] + lfc_single[b], int(rng.integers(60, 90))))
    blocks, labels = [], []
    for label, lfc, n in groups:
        size_factor = rng.lognormal(0.0, 0.3, size=(n, 1))
        mean = size_factor * base_mean[None, :] * np.exp(lfc)[None, :]
        lam = rng.gamma(shape=5.0, scale=mean / 5.0)
        blocks.append(rng.poisson(lam).astype(np.float64))
        labels += [label] * n
    counts = np.vstack(blocks)
    totals = counts.sum(axis=1, keepdims=True)
    x = np.log1p(counts / np.maximum(totals, 1.0) * 1e4).astype(np.float32)
    obs = pd.DataFrame(
        {PERT_COL: pd.Categorical(labels)}, index=[f"cell{i:05d}" for i in range(len(labels))]
    )
    return ad.AnnData(X=sp.csr_matrix(x), obs=obs, var=pd.DataFrame(index=genes))


def run_cell_eval(exe: str, real: Path, pred: Path, outdir: Path) -> None:
    """The command of docs/cell-eval-schema.md section 1."""
    cmd = [
        exe,
        "run",
        "--adata-pred",
        str(pred),
        "--adata-real",
        str(real),
        "--pert-col",
        PERT_COL,
        "--control-pert",
        CONTROL,
        "--profile",
        "full",
        "--num-threads",
        "1",
        "--ceiling",
        "--ceiling-seed",
        "0",
        "--outdir",
        str(outdir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=1800)
    log = proc.stdout + proc.stderr
    (outdir.parent / f"{outdir.name}.log").write_text(log, encoding="utf-8")
    assert proc.returncode == 0, log[-4000:]
    assert "Error computing metric" not in log, log[-4000:]


def test_cell_eval_scores_both_baselines_and_perturbstats_compares_them(tmp_path: Path) -> None:
    exe = os.environ.get(CELL_EVAL_ENV)
    if not exe:
        pytest.skip(f"{CELL_EVAL_ENV} is not set (path to a cell-eval executable)")
    if not Path(exe).is_file():
        pytest.fail(f"{CELL_EVAL_ENV}={exe} is not a file")
    from perturbstats import compare

    assert not tmp_path.resolve().is_relative_to(REPO), "h5ad files must stay outside the repo"
    data = make_log_normalised_counts(0)
    real = real_for(data, IT_TEST)
    real_counts = real.obs[PERT_COL].astype(str).value_counts().to_dict()
    preds = run_baselines(
        data,
        IT_TEST,
        pert_col=PERT_COL,
        control=CONTROL,
        n_cells={p: int(real_counts[p]) for p in IT_TEST},
    )
    real_path = tmp_path / "real.h5ad"
    real.write_h5ad(real_path)
    for name, pred in preds.items():
        validate_for_cell_eval(pred, real, pert_col=PERT_COL, control=CONTROL)
        pred_path = tmp_path / f"{name}_pred.h5ad"
        pred.write_h5ad(pred_path)
        run_cell_eval(exe, real_path, pred_path, tmp_path / f"out_{name}")

    for name in ("linear", "mean"):
        results = pd.read_csv(tmp_path / f"out_{name}" / "results.csv")
        assert sorted(results["perturbation"]) == sorted(IT_TEST)
    result = compare(
        tmp_path / "out_linear" / "results.csv",
        tmp_path / "out_mean" / "results.csv",
        ceiling=tmp_path / "out_linear" / "ceiling_results.csv",
    )
    table = result.table
    metrics = set(table["metric"])
    assert {
        "pearson_delta",
        "mse",
        "mae_delta",
        "overlap_at_N",
        "discrimination_score_l1",
    } <= metrics
    assert (table["n"] == len(IT_TEST)).all()
    print(result.to_markdown())
    # The additive model should beat "every perturbation looks like the average" on the
    # pseudobulk deltas of held-out doubles.
    row = table.set_index("metric").loc["pearson_delta"]
    assert row["gap"] > 0
