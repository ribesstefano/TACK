"""Diagnostic pDC50 kernel baseline; deployment code is unchanged.

Run in the training image inside a compute allocation:
python scripts/training/compare_fast_kernel.py --source-run RUN --output-dir STUDY --device cuda

Uses the source run's exact HF feature layout, CV rows and scaffold folds.
Kernel and optional tree/kernel mixture parameters are selected using OOF RMSE
only. Calibration/test labels never select them. Saved NPZ coefficients are
research artifacts, not a new supported deployment format.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

from compare_fast_capacity import load_study_data
from train_fast_models import regression_scores
from tackai.fusion.data import make_splits


GRID = list(itertools.product((1, 2), (0., .5, .9), (.01, .1, 1., 10.)))
BLENDS = (0., .25, .5, .75, 1.)  # kernel contribution; zero retains the original tree model


def components(X: np.ndarray, Y: np.ndarray, blocks: dict, device: str = "cpu") -> tuple:
    """Tanimoto fingerprints and a context kernel, with no fitted preprocessing.

    Context requires matching POI/E3; cell and assay matches each double its
    weight, while log-time differences decay smoothly. A mixture with the
    global molecular kernel still transfers across different proteins.
    """
    A = torch.as_tensor(X[:, blocks["fingerprint"]], dtype=torch.float64, device=device)
    B = torch.as_tensor(Y[:, blocks["fingerprint"]], dtype=torch.float64, device=device)
    intersection = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - intersection
    molecular = torch.where(union > 0, intersection / union.clamp_min(1e-30), 1.)
    context = torch.ones_like(molecular)
    for name in ("poi", "e3", "cell", "assay"):
        # Exact vector identity is independent of row order and target labels.
        _, labels = np.unique(np.concatenate([X[:, blocks[name]], Y[:, blocks[name]]]),
                              axis=0, return_inverse=True)
        labels = torch.as_tensor(labels, device=device)
        same = (labels[:len(X), None] == labels[len(X):][None, :]).to(torch.float64)
        context *= same if name in ("poi", "e3") else .5 + .5 * same
    ta = torch.as_tensor(np.log1p(np.maximum(X[:, blocks["assay_time"]].ravel(), 0.)),
                         dtype=torch.float64, device=device)
    tb = torch.as_tensor(np.log1p(np.maximum(Y[:, blocks["assay_time"]].ravel(), 0.)),
                         dtype=torch.float64, device=device)
    context *= torch.exp(-.5 * (ta[:, None] - tb[None, :]).square())
    return molecular, context


def centered_fit(K: torch.Tensor, y: torch.Tensor, alpha: float) -> tuple:
    """Fit ridge coefficients and an unpenalized intercept using training rows only."""
    row_mean, grand_mean, target_mean = K.mean(1), K.mean(), y.mean()
    centered = K - row_mean[:, None] - row_mean[None, :] + grand_mean
    coefficients = torch.linalg.solve(centered + alpha * torch.eye(len(y), dtype=K.dtype, device=K.device),
                                      y - target_mean)
    return coefficients, row_mean, grand_mean, target_mean


def centered_predict(K: torch.Tensor, state: tuple) -> torch.Tensor:
    coefficients, row_mean, grand_mean, target_mean = state
    centered = K - K.mean(1)[:, None] - row_mean[None, :] + grand_mean
    return centered @ coefficients + target_mean


def compare(source_run: Path, output: Path, device: str = "cuda") -> dict:
    provenance, template, data, rows = load_study_data(source_run)
    if (provenance["training"].get("n_folds", 5) != 5
            or provenance["training"].get("n_repeats", 1) != 1):
        raise ValueError("The reference OOF comparison requires one five-fold source repeat")
    X, y, groups = data.X[rows], data.target("pdc50")[rows], data.groups[rows]
    folds = make_splits(y, groups, n_repeats=1, n_folds=5)[0]
    output.mkdir(parents=True, exist_ok=True)
    contract = dict(source_provenance_sha256=hashlib.sha256(
        (source_run / "provenance.json").read_bytes()).hexdigest(),
        grid=GRID, blends=BLENDS, folds=5, device=device, seed=1000,
        criterion="pooled scaffold OOF RMSE", context="exact POI/E3; soft cell/assay; log-time RBF",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # JSON round trip normalizes tuple/list spelling for resume comparisons.
    contract = json.loads(json.dumps(contract))
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Experiment contract changed; choose a new output directory")
    path.write_text(json.dumps(contract, indent=2))
    torch.set_num_threads(1)
    molecular, context = components(X, X, data.blocks_indexes, device)
    targets = torch.as_tensor(y, dtype=torch.float64, device=device)
    predictions = np.zeros((len(GRID), len(y)))
    trees = np.zeros(len(y))
    for fold, (train, valid) in enumerate(folds):
        model = xgb.XGBRegressor(n_jobs=1, device="cpu")
        model.load_model(source_run / "pdc50" / f"pdc50_repeat0_fold{fold}.json")
        model.set_params(n_jobs=1, device="cpu")
        trees[valid] = model.predict(X[valid])
        tr = torch.as_tensor(train, device=device)
        va = torch.as_tensor(valid, device=device)
        for power, mix in sorted({(p, m) for p, m, _ in GRID}):
            K = molecular.pow(power) * (1. - mix + mix * context)
            Ktr, Kva = K[tr][:, tr], K[va][:, tr]
            row_mean, grand_mean = Ktr.mean(1), Ktr.mean()
            centered = Ktr - row_mean[:, None] - row_mean[None, :] + grand_mean
            eigenvalues, eigenvectors = torch.linalg.eigh(centered)
            rhs = eigenvectors.T @ (targets[tr] - targets[tr].mean())
            for alpha in sorted({a for p, m, a in GRID if p == power and m == mix}):
                coefficients = eigenvectors @ (rhs / (eigenvalues + alpha))
                state = (coefficients, row_mean, grand_mean, targets[tr].mean())
                index = GRID.index((power, mix, alpha))
                predictions[index, valid] = centered_predict(Kva, state).cpu().numpy()
        print(f"Completed scaffold fold {fold + 1}/5", flush=True)
    scores = []
    for index, (power, mix, alpha) in enumerate(GRID):
        for weight in BLENDS:
            pred = weight * predictions[index] + (1. - weight) * trees
            scores.append(dict(power=power, context_mix=mix, alpha=alpha, kernel_weight=weight,
                               **regression_scores(y, pred, None)))
    selected = min(scores, key=lambda row: row["rmse"])
    selection = dict(criterion=contract["criterion"], selected=selected, candidates=scores,
                     tree_oof=regression_scores(y, trees, None))
    np.savez_compressed(output / "oof.npz", y=y, row_index=rows,
                        kernel_predictions=predictions, tree_predictions=trees)
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    (output / "provenance.json").write_text(json.dumps(
        dict(source_run=str(source_run), source=provenance, feature_spec=template.feature_spec), indent=2))
    print("Selected from validation:", selected, flush=True)
    if selected["kernel_weight"] == 0.:
        print("Kernel did not improve validation; deployment retained and test not rescored.", flush=True)
        return selection
    # No test label or matrix is read until selection is saved above.
    test = np.load(source_run / "pdc50" / "test.npz")
    test_mol, test_context = components(test["X"], X, data.blocks_indexes, device)
    K = molecular.pow(selected["power"]) * (1. - selected["context_mix"] + selected["context_mix"] * context)
    Ktest = test_mol.pow(selected["power"]) * (1. - selected["context_mix"] + selected["context_mix"] * test_context)
    kernel_predictions = []
    for fold, (train, _) in enumerate(folds):
        tr = torch.as_tensor(train, device=device)
        state = centered_fit(K[tr][:, tr], targets[tr], selected["alpha"])
        kernel_predictions.append(centered_predict(Ktest[:, tr], state).cpu().numpy())
        np.savez_compressed(output / f"kernel_fold{fold}.npz", X=X[train],
                            coefficients=state[0].cpu().numpy(), row_mean=state[1].cpu().numpy(),
                            grand_mean=state[2].item(), target_mean=state[3].item())
    tree_prediction = template.predict(test["X"])["mean"]
    prediction = (selected["kernel_weight"] * np.mean(kernel_predictions, axis=0)
                  + (1. - selected["kernel_weight"]) * tree_prediction)
    metrics = regression_scores(test["y"], prediction, None)
    np.savez_compressed(output / "test_predictions.npz", y=test["y"], prediction=prediction,
                        kernel_prediction=np.mean(kernel_predictions, axis=0),
                        tree_prediction=tree_prediction,
                        **{key: test[key] for key in ("row_index", "benchmark_row_id") if key in test})
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Fixed-test metrics:", metrics, flush=True)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    compare(args.source_run, args.output_dir, args.device)
