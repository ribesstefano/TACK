"""Compare interval-aware pDC50 fitting with the recorded exact-label baseline.

Run in the training image on a compute node, for example:
python scripts/training/compare_fast_interval.py --source-run RUN --output-dir STUDY --device cuda

Reported inequalities/ranges constrain pDC50; they are not converted into point
labels. Point CV/calibration rows and tree counts come from RUN. Added censored
rows cannot share validation/calibration scaffolds. Selection uses pooled OOF
distance-to-interval RMSE, then untouched point calibration and the frozen test.
Export remains the existing native XGBStackedEnsemble format.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from audit_fast_models import _load_run_source
from compare_fast_capacity import load_study_data
from train_fast_models import build_ensemble, make_model, regression_scores, test_overlap_smiles
from tackai.fusion.data import FusionData, build_table, make_splits


BOUND_WEIGHTS = (0., .25, 1.)


def dc50_intervals(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pDC50 lower/upper bounds and an encoding-only DC50 representative.

    Bounds are the intersection of reported ranges/inequalities and DC50 > 0.
    Missing operators mean point observations unless a nondegenerate range is
    supplied. Approximate/unknown operators and inconsistent records are omitted.
    Open boundaries use their closure for continuous squared-distance loss.
    Representatives never enter the interval objective as exact labels.
    """
    def numbers(name):
        values = raw.get(name, pd.Series(np.nan, index=raw.index))
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    values, minima, maxima = numbers("DC50"), numbers("DC50_Range_Min"), numbers("DC50_Range_Max")
    operators = raw.get("DC50_operator", pd.Series("", index=raw.index)).fillna("").astype(str).str.strip()
    lower, upper, representative = (np.full(len(raw), np.nan) for _ in range(3))
    for i, op in enumerate(operators):
        op = {"≤": "<=", "≥": ">="}.get(op, op)
        if op not in ("", "=", "==", "<", "<=", ">", ">="):
            continue
        value, lo, hi = values[i], 0., np.inf
        has_range = np.isfinite(minima[i]) or np.isfinite(maxima[i])
        if np.isfinite(minima[i]): lo = max(0., minima[i])
        if np.isfinite(maxima[i]): hi = maxima[i]
        if op in ("<", "<=", ">", ">="):
            if not np.isfinite(value) or value <= 0: continue
            if op.startswith("<"): hi = min(hi, value)
            else: lo = max(lo, value)
        elif not has_range:
            if not np.isfinite(value) or value <= 0: continue
            lo = hi = value
        elif np.isfinite(value) and not lo <= value <= hi:
            continue
        if lo > hi or hi <= 0 or (lo == 0 and np.isinf(hi)):
            continue
        if lo == hi and ((op == "<" and hi == value) or (op == ">" and lo == value)):
            continue
        if np.isfinite(value) and value > 0:
            representative[i] = np.clip(value, lo, hi)
        elif lo > 0 and np.isfinite(hi):
            representative[i] = np.exp((np.log(lo) + np.log(hi)) / 2.)
        else:
            representative[i] = hi if np.isfinite(hi) else lo
        with np.errstate(divide="ignore"):
            lower[i], upper[i] = 9. - np.log10(hi), 9. - np.log10(lo)
    return lower, upper, representative


def interval_objective(lower: np.ndarray, upper: np.ndarray, weights: np.ndarray):
    """Half squared distance to each row's interval, with a positive Hessian floor."""
    lower, upper, weights = np.asarray(lower), np.asarray(upper), np.asarray(weights)
    def objective(y_true, prediction):
        if len(prediction) != len(lower):
            raise ValueError("Interval bounds and training rows are misaligned")
        residual = prediction - np.clip(prediction, lower, upper)
        active = (prediction < lower) | (prediction > upper) | (lower == upper)
        return residual * weights, np.where(active, 1., 1e-6) * weights
    return objective


def interval_residual(prediction, lower, upper):
    return np.asarray(prediction) - np.clip(prediction, lower, upper)


def compare(source_run: Path, output: Path, device: str, n_jobs: int) -> dict:
    provenance, template, data, rows = load_study_data(source_run)
    if provenance["training"].get("measurement_policy") != "exact":
        raise ValueError("Use the recorded exact-label source run")
    if provenance["training"]["n_repeats"] != 1 or provenance["training"]["n_folds"] != 5:
        raise ValueError("This diagnostic requires one five-fold source repeat")
    X, y, groups = data.X[rows], data.target("pdc50")[rows], data.groups[rows]
    point_keys = np.array([data.scaffold_info["scaffold"][s] for s in data.smiles[rows]])
    cal = np.load(source_run / "pdc50/calibration.npz")
    calibration_keys = set(cal["scaffold_keys"])
    _, frames, _ = _load_run_source(source_run)
    raw = pd.concat(frames, ignore_index=True)
    raw["benchmark_row_id"] = np.arange(len(raw))
    lower, upper, representative = dc50_intervals(raw)
    censored = ~np.isnan(lower) & ~np.isnan(upper) & (lower < upper)
    # Resolve missing protein sequences using the full source's existing harmonizer,
    # then encode only censored rows, at their own DC50 time. No embeddings are fit.
    harmonized = build_table([raw]).set_index("benchmark_row_id")
    raw["Degradation_Target_Sequence"] = raw.benchmark_row_id.map(harmonized.poi_seq)
    extra_raw = raw.loc[censored].copy()
    extra_raw["DC50"] = representative[censored]
    extra_raw[["Dmax", "Dmax_h"]] = np.nan
    excluded = test_overlap_smiles(frames, provenance["test_file"])
    extra = FusionData.from_csv([extra_raw], encoder=data.encoder, featurizer=data.featurizer,
                                exclude_smiles=excluded, verbose=True)
    _ = extra.groups
    extra_keys = np.array([extra.scaffold_info["scaffold"][s] for s in extra.smiles])
    keep = ~np.isin(extra_keys, list(calibration_keys))
    extra_ids = extra.table.benchmark_row_id.to_numpy(int)[keep]
    extra_X, extra_keys = extra.X[keep], extra_keys[keep]
    lo, hi, extra_y = lower[extra_ids], upper[extra_ids], extra.target("pdc50")[keep]
    if not len(extra_X):
        raise ValueError("No censored observations remain outside test/calibration scaffolds")
    assert not set(extra_keys) & calibration_keys
    folds = make_splits(y, groups, n_repeats=1, n_folds=5)[0]
    key_fold = {key: fold for fold, (_, valid) in enumerate(folds) for key in point_keys[valid]}
    extra_fold = np.array([key_fold.get(key, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 5)
                           for key in extra_keys])
    output.mkdir(parents=True, exist_ok=True)
    matrix_hash = hashlib.sha256()
    for array in (X, y, extra_X, lo, hi, extra_ids, extra_fold):
        matrix_hash.update(np.ascontiguousarray(array).tobytes())
    contract = dict(source_provenance_sha256=hashlib.sha256((source_run / "provenance.json").read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    parent_params_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in sorted((source_run / "pdc50").glob("*.params.json"))},
                    matrix_sha256=matrix_hash.hexdigest(),
                    bound_weights=BOUND_WEIGHTS, folds=5, device=device,
                    tree_counts="fixed from source grouped inner stopping", calibration="point only",
                    selection="pooled point+bound OOF distance-to-interval RMSE", n_added_bounds=len(extra_X),
                    bound_rows_before_filtering=int(censored.sum()), bound_rows_encoded=len(extra.table),
                    bound_rows_reserved_calibration=int((~keep).sum()),
                    bound_rows_excluded_test=extra.excluded)
    contract = json.loads(json.dumps(contract))
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Experiment contract changed; use a new output directory")
    path.write_text(json.dumps(contract, indent=2))
    scores = []
    for bound_weight in BOUND_WEIGHTS:
        directory = output / "candidates" / f"weight_{bound_weight:g}"
        directory.mkdir(parents=True, exist_ok=True)
        point_prediction, bound_prediction = np.empty(len(y)), np.empty(len(extra_y))
        for fold, (train, valid) in enumerate(folds):
            extra_train, extra_valid = np.flatnonzero(extra_fold != fold), np.flatnonzero(extra_fold == fold)
            assert not (set(point_keys[train]) | set(extra_keys[extra_train])) & (set(point_keys[valid]) | set(extra_keys[extra_valid]))
            state = json.loads((source_run / "pdc50" / f"pdc50_repeat0_fold{fold}.params.json").read_text())
            path = directory / f"fold_{fold}.json"
            params = dict(state["best_params"], base_score=float(y[train].mean()))
            if path.exists() and path.with_suffix(".params.json").exists():
                model = xgb.XGBRegressor(n_jobs=n_jobs, device=device)
                model.load_model(path)
            else:
                if bound_weight:
                    Xt, yt = np.concatenate([X[train], extra_X[extra_train]]), np.concatenate([y[train], extra_y[extra_train]])
                    objective = interval_objective(np.r_[y[train], lo[extra_train]], np.r_[y[train], hi[extra_train]],
                                                   np.r_[np.ones(len(train)), np.full(len(extra_train), bound_weight)])
                    model = make_model(dict(params, objective=objective), "pdc50", state["n_estimators"], 42 + fold,
                                       n_jobs=n_jobs, device=device)
                else:
                    Xt, yt = X[train], y[train]
                    model = make_model(params, "pdc50", state["n_estimators"], 42 + fold, n_jobs=n_jobs, device=device)
                model.fit(Xt, yt, verbose=False)
                model.save_model(path)
                (directory / f"fold_{fold}.params.json").write_text(json.dumps(
                    dict(best_params=params, n_estimators=state["n_estimators"], inner_score=state["inner_score"],
                         inner_score_origin="source grouped stopping, no retuning", bound_weight=bound_weight, cut=None), indent=2))
            model.set_params(n_jobs=n_jobs, device="cpu")
            point_prediction[valid] = model.predict(X[valid])
            if len(extra_valid): bound_prediction[extra_valid] = model.predict(extra_X[extra_valid])
            print(f"Bound weight {bound_weight:g}: completed fold {fold + 1}/5", flush=True)
        if not (np.isfinite(point_prediction).all() and np.isfinite(bound_prediction).all()):
            raise ValueError("Interval study produced non-finite OOF predictions")
        residual = np.r_[point_prediction - y, interval_residual(bound_prediction, lo, hi)]
        record = dict(bound_weight=bound_weight, interval_rmse=float(np.sqrt(np.mean(residual**2))),
                      point_rmse=float(np.sqrt(np.mean((point_prediction-y)**2))),
                      bound_rmse=float(np.sqrt(np.mean(interval_residual(bound_prediction, lo, hi)**2))))
        scores.append(record)
        np.savez(directory / "oof.npz", y=y, prediction=point_prediction, row_index=rows,
                 bound_prediction=bound_prediction, lower=lo, upper=hi, source_row_index=extra_ids, fold=extra_fold)
    selected = min(scores, key=lambda row: row["interval_rmse"])
    selection = dict(selected=selected, candidates=scores, criterion=contract["selection"])
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Selected from validation:", selected, flush=True)
    directory = output / "candidates" / f"weight_{selected['bound_weight']:g}"
    task = output / "pdc50"
    task.mkdir(exist_ok=True)
    for path in directory.glob("fold_*.json"): shutil.copy2(path, task / path.name)
    for filename in ("calibration.npz", "test.npz", "split_rows.npz"):
        shutil.copy2(source_run / "pdc50" / filename, task / filename)
    ensemble = build_ensemble(task, cal["X"], cal["y"], 42, groups_cal=cal["groups"])
    ensemble.feature_spec, ensemble.target_name = template.feature_spec, "pdc50"
    training = dict(template.training_provenance["training"], pdc50_objective="distance_to_reported_interval",
                    censored_measurement_policy="reported_DC50_bounds_at_endpoint_time")
    ensemble.training_provenance = dict(template.training_provenance, training=training, interval_selection=selection)
    ensemble.save_pretrained(output / "ensembles/pdc50")
    provenance["training"]["interval_selection"] = selection
    provenance["training"]["pdc50_objective"] = "distance_to_reported_interval"
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    # Test data are consumed only after selection and calibration are fixed.
    test = np.load(task / "test.npz")
    prediction = ensemble.predict(test["X"])["mean"]
    metrics = regression_scores(test["y"], prediction, None)
    np.savez(output / "ensembles/pdc50/test_predictions.npz", y=test["y"], prediction=prediction)
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Fixed-test metrics:", metrics, flush=True)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = parser.parse_args()
    compare(args.source_run, args.output_dir, args.device, args.n_jobs)
