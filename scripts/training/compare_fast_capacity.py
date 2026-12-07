"""Compare a small, fixed XGBoost capacity grid on a recorded AutoTPD+ run.

Run in the training image inside a CPU allocation. Example:
python scripts/training/compare_fast_capacity.py --source-run outputs/fast_models_stable
--output-dir outputs/fast_models_capacity --n-jobs 8

Selection uses scaffold out-of-fold RMSE only. An inner scaffold holdout sets
the tree count, then each member is refitted without its outer validation rows.
Calibration and test labels never select capacity. The selected five members
are exported using the source run's exact HF feature spec and calibration set.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from train_fast_models import build_ensemble, make_model, regression_scores, test_overlap_smiles
from audit_fast_models import _load_run_source
from tackai.fusion.data import FusionData, make_splits, prepare_measurements
from tackai.fusion.xgb_ensemble import XGBStackedEnsemble


CAPACITIES = {
    "shallow": dict(max_depth=3, learning_rate=.05, reg_lambda=10., min_child_weight=5.),
    "medium": dict(max_depth=5, learning_rate=.03, reg_lambda=5., min_child_weight=3.),
    "deep_regularized": dict(max_depth=8, learning_rate=.02, reg_lambda=10., min_child_weight=3.),
    "deep_conservative": dict(max_depth=10, learning_rate=.02, reg_lambda=10., min_child_weight=5.),
    "sampled": dict(max_depth=6, learning_rate=.05, reg_lambda=1., min_child_weight=1.,
                    subsample=.8, colsample_bytree=.8),
    "deep_light_penalty": dict(max_depth=8, learning_rate=.02, reg_lambda=1., min_child_weight=1.),
}


def export_selection(study: Path, output: Path, candidates: list[str], provenance: dict,
                     template: XGBStackedEnsemble, calibration_dir: Path, selection: dict) -> dict:
    """Export a validation-selected uniform pool, calibrate, then evaluate test."""
    task_dir = output / "pdc50"
    task_dir.mkdir(parents=True, exist_ok=True)
    members = []
    for name in candidates:
        files = sorted((study / "candidates" / name).glob("fold_*.json"))
        models = [p for p in files if not p.name.endswith(".params.json")]
        if len(models) != 5:
            raise ValueError(f"{name} has {len(models)} members; expected five completed folds")
        for path in files:
            destination = task_dir / f"{name}__{path.name}"
            shutil.copy2(path, destination)
            if path in models:
                members.append(destination.name)
    # An explicit member list excludes stale or diagnostic JSON during loading.
    (task_dir / "config.json").write_text(json.dumps({"model_files": members}))
    for filename in ("calibration.npz", "test.npz", "split_rows.npz"):
        source = calibration_dir / filename
        if source.resolve() != (task_dir / filename).resolve():
            shutil.copy2(source, task_dir / filename)
    cal = np.load(task_dir / "calibration.npz")
    ensemble = build_ensemble(task_dir, cal["X"], cal["y"], 42, groups_cal=cal["groups"])
    ensemble.feature_spec, ensemble.target_name = template.feature_spec, "pdc50"
    ensemble.training_provenance = dict(template.training_provenance,
                                        capacity_selection=selection)
    ensemble_dir = output / "ensembles" / "pdc50"
    ensemble.save_pretrained(ensemble_dir)
    provenance = json.loads(json.dumps(provenance))
    provenance["training"]["capacity_selection"] = selection
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    # Test labels are consumed only after selection and calibration have finished.
    test = np.load(task_dir / "test.npz")
    reloaded = XGBStackedEnsemble.from_pretrained(ensemble_dir)
    prediction = reloaded.predict(test["X"])["mean"]
    metrics = regression_scores(test["y"], prediction, None)
    np.savez(ensemble_dir / "test_predictions.npz", y=test["y"], prediction=prediction)
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Fixed-test metrics:", metrics, flush=True)
    return metrics


def select_pool(study: Path) -> dict:
    """Select a uniform prefix of validation-ranked profiles using OOF error only."""
    summary = json.loads((study / "selection.json").read_text())
    ranked = sorted(summary["candidates"], key=lambda row: row["rmse"])
    arrays = [np.load(study / "candidates" / row["candidate"] / "oof.npz") for row in ranked]
    for array in arrays[1:]:
        np.testing.assert_array_equal(array["y"], arrays[0]["y"])
        np.testing.assert_array_equal(array["row_index"], arrays[0]["row_index"])
    scores = []
    for count in range(1, len(arrays) + 1):
        prediction = np.mean([array["prediction"] for array in arrays[:count]], axis=0)
        metrics = regression_scores(arrays[0]["y"], prediction, None)
        scores.append(dict(profiles=[row["candidate"] for row in ranked[:count]], **metrics))
    return dict(criterion="pooled scaffold OOF RMSE; uniform validation-ranked prefixes",
                selected=min(scores, key=lambda row: row["rmse"]), candidates=scores)


def pool_study(study: Path, output: Path) -> dict:
    """Build a uniform pool from existing checkpoints without fitting new trees."""
    selection = select_pool(study)
    output.mkdir(parents=True, exist_ok=True)
    selection_file = output / "selection.json"
    if selection_file.exists() and json.loads(selection_file.read_text()) != selection:
        raise ValueError("The selected pool changed; use a new output directory")
    selection_file.write_text(json.dumps(selection, indent=2))
    template = XGBStackedEnsemble.from_pretrained(study / "ensembles" / "pdc50")
    provenance = json.loads((study / "provenance.json").read_text())
    export_selection(study, output, selection["selected"]["profiles"], provenance,
                     template, study / "pdc50", selection)
    return selection


def load_study_data(source_run: Path) -> tuple:
    """Restore a recorded AutoTPD+ CV matrix and verify its untouched calibration rows."""
    provenance, frames, _ = _load_run_source(source_run)
    if provenance["source"]["dataset"] != "ailab-bio/AutoTPDplus":
        raise ValueError("This comparison is restricted to AutoTPDplus")
    if not provenance.get("test_file") or provenance["training"].get("exclude_test_scaffolds"):
        raise ValueError("Use the recorded molecule-excluded external-benchmark run")
    template = XGBStackedEnsemble.from_pretrained(source_run / "ensembles" / "pdc50")
    features = template.load_data(local_files_only=True)
    excluded = test_overlap_smiles(frames, provenance["test_file"])
    policy = provenance["training"].get("measurement_policy", "legacy")
    prepared = [prepare_measurements(f, policy) for f in frames]
    data = FusionData.from_csv(prepared, encoder=features.encoder, featurizer=features.featurizer,
                               exclude_smiles=excluded, verbose=True)
    row_file = source_run / "pdc50" / "split_rows.npz"
    row_split = np.load(row_file)
    rows = row_split["cv_row_index"]
    cal = np.load(source_run / "pdc50" / "calibration.npz")
    np.testing.assert_array_equal(data.X[row_split["calibration_row_index"]], cal["X"])
    np.testing.assert_array_equal(data.target("pdc50")[row_split["calibration_row_index"]], cal["y"])
    return provenance, template, data, rows


def compare(source_run: Path, output_dir: Path, n_jobs: int = 1) -> dict:
    """Select pDC50 capacity on the source run's CV rows and export the winner."""
    provenance, template, data, rows = load_study_data(source_run)
    X, y, groups = data.X[rows], data.target("pdc50")[rows], data.groups[rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = dict(source_provenance_sha256=hashlib.sha256(
                        (source_run / "provenance.json").read_bytes()).hexdigest(),
                    capacities=CAPACITIES, outer_folds=5, inner_stopping_folds=4,
                    max_trees=3000, patience=80, seed=42)
    contract_file = output_dir / "experiment.json"
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise ValueError("The experiment contract changed; use a new output directory")
    contract_file.write_text(json.dumps(contract, indent=2))
    folds = make_splits(y, groups, n_repeats=1, n_folds=5)[0]
    records, scores = [], []
    for name, capacity in CAPACITIES.items():
        directory = output_dir / "candidates" / name
        directory.mkdir(parents=True, exist_ok=True)
        predictions = np.empty(len(y))
        params = {"subsample": 1., "colsample_bytree": 1., **capacity}
        for fold, (train, valid) in enumerate(folds):
            started = time.monotonic()
            path = directory / f"fold_{fold}.json"
            params_path = directory / f"fold_{fold}.params.json"
            if path.exists() and params_path.exists():
                model = xgb.XGBRegressor(n_jobs=n_jobs)
                model.load_model(path)
                state = json.loads(params_path.read_text())
            else:
                fit, stop = make_splits(y[train], groups[train], n_repeats=1,
                                        n_folds=4, seeds=[42 + fold])[0][0]
                early = make_model(params, "pdc50", 3000, 42 + fold, n_jobs=n_jobs)
                early.set_params(early_stopping_rounds=80)
                early.fit(X[train[fit]], y[train[fit]],
                          eval_set=[(X[train[stop]], y[train[stop]])], verbose=False)
                trees = early.best_iteration + 1
                model = make_model(params, "pdc50", trees, 42 + fold, n_jobs=n_jobs)
                model.fit(X[train], y[train], verbose=False)
                model.save_model(path)
                state = dict(best_params=params, n_estimators=trees, cut=None,
                             inner_score=float(early.best_score))
                params_path.write_text(json.dumps(state, indent=2))
            predictions[valid] = model.predict(X[valid])
            metrics = regression_scores(y[valid], predictions[valid], None)
            records.append(dict(candidate=name, fold=fold, n_valid=len(valid),
                                trees=state["n_estimators"], **metrics))
            pd.DataFrame(records).to_csv(output_dir / "validation_folds.csv", index=False)
            print(f"{name} fold {fold}: RMSE {metrics['rmse']:.4f}, "
                  f"{state['n_estimators']} trees, {time.monotonic()-started:.1f}s", flush=True)
        metrics = regression_scores(y, predictions, None)
        scores.append(dict(candidate=name, **metrics))
        np.savez(directory / "oof.npz", y=y, prediction=predictions, row_index=rows)
        pd.DataFrame(scores).to_csv(output_dir / "validation_candidates.csv", index=False)
    selected = min(scores, key=lambda row: row["rmse"])
    (output_dir / "selection.json").write_text(json.dumps(
        {"criterion": "pooled scaffold out-of-fold RMSE", "selected": selected,
         "candidates": scores}, indent=2))
    print("Selected from validation:", selected, flush=True)
    export_selection(output_dir, output_dir, [selected["candidate"]], provenance,
                     template, source_run / "pdc50",
                     {"contract": contract, "selected": selected,
                      "criterion": "pooled scaffold out-of-fold RMSE"})
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-run", type=Path)
    mode.add_argument("--pool-study", type=Path,
                      help="Select a uniform pool from an existing completed study; no new tree fitting.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = parser.parse_args()
    if args.pool_study:
        pool_study(args.pool_study, args.output_dir)
    else:
        compare(args.source_run, args.output_dir, args.n_jobs)
