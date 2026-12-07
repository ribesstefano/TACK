"""Audit saved fast-model runs without refitting or downloading anything.

Run inside the training image: python scripts/training/audit_fast_models.py
--run-dir outputs/fast_models --output-dir outputs/fast_model_audit
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embeddings"))
from _dataset import load_env, load_frames
load_env()  # HF_HOME must be set before huggingface_hub is imported below.
from tackai.fusion.xgb_ensemble import XGBStackedEnsemble


def _load_run_source(run_dir: Path) -> tuple[dict, list[pd.DataFrame], list[str]]:
    provenance = json.loads((run_dir / "provenance.json").read_text())
    source = provenance["source"]
    frames = load_frames(argparse.Namespace(
        dataset=source["dataset"], dataset_config=source["config"],
        dataset_revision=source["revision"], dataset_files=source.get("files")))
    hashes = [hashlib.sha256(pd.util.hash_pandas_object(f, index=True).values.tobytes()).hexdigest()
              for f in frames]
    expected = provenance.get("dataset_identity", {}).get("frames")
    if expected is not None and hashes != expected:
        raise ValueError("The downloaded source rows differ from this run's recorded content hashes")
    return provenance, frames, hashes


def export_fixed_test(run_dir: Path, output_csv: Path) -> dict:
    """Export a run's internal test rows as a reusable, feature-verified external benchmark."""
    from tackai.fusion.data import FusionData, prepare_measurements
    from tackai.fusion.mol_encoder import MolEncoder

    provenance, frames, _ = _load_run_source(run_dir)
    if provenance.get("test_split", {}).get("source") != "butina":
        raise ValueError("Test export requires an internal Butina split with development-row indices")
    template = XGBStackedEnsemble.from_pretrained(run_dir / "ensembles" / "dmax")
    features = template.load_data(local_files_only=True)
    policy = provenance.get("training", {}).get("measurement_policy", "legacy")
    prepared = [prepare_measurements(f, policy) for f in frames]
    dev = FusionData.from_csv(prepared, encoder=features.encoder, featurizer=features.featurizer)
    tests = {task: np.load(run_dir / task / "test.npz") for task in ("dmax", "pdc50", "activity")}
    rows = np.unique(np.concatenate([t["row_index"] for t in tests.values()]))
    tab = dev.table.iloc[rows]
    external = pd.DataFrame({
        "SMILES": tab.smiles, "Recruiter": tab.e3_raw, "Recruiter_Sequence": tab.e3_seq,
        "Degradation_Target_Uniprot": tab.poi_uniprot,
        "Degradation_Target_Sequence": tab.poi_seq, "Cell_Line_ID": tab.cell_key,
        "Cell_Line": tab.cell_key, "Assay": tab.assay_raw,
        "DC50_h": tab.assay_time, "Dmax_h": tab.assay_time,
        "DC50": tab.dc50_nM, "DC50_units": "nM", "Dmax": tab.dmax_pct,
        "benchmark_row_id": rows,
    })
    raw = pd.concat(frames, ignore_index=True)
    if "Connectivity_Key" in raw:
        keys = raw.dropna(subset=["SMILES"]).copy()
        keys["SMILES"] = keys.SMILES.astype(str).str.strip()
        mapping = keys.drop_duplicates("SMILES").set_index("SMILES").Connectivity_Key
        external["Connectivity_Key"] = external.SMILES.astype(str).str.strip().map(mapping)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_csv.with_suffix(".tmp.csv")
    external.to_csv(temporary, index=False, float_format="%.17g")
    names = np.array(features.feature_names)
    stable = ~np.isin(names, ["rdkit:Ipc", "rdkit:AvgIpc"])
    stable_molecules = MolEncoder(
        radius=features.featurizer.radius, fp_size=features.featurizer.fp_size,
        descriptors=[name for name in features.featurizer.descriptors if name not in ("Ipc", "AvgIpc")])
    restored = FusionData.from_csv([temporary], encoder=features.encoder, featurizer=stable_molecules)
    np.testing.assert_array_equal(restored.feature_names, names[stable])
    frozen = {"feature_names": names}
    for task, expected in tests.items():
        _, X, y, _ = restored.task_rows(task)
        np.testing.assert_array_equal(X, expected["X"][:, stable])
        np.testing.assert_allclose(y, expected["y"], rtol=0, atol=1e-12)
        frozen.update({f"{task}_{key}": expected[key] for key in ("X", "y", "row_index")})
    params = sorted((run_dir / "dmax").glob("*.params.json"))
    if params:
        frozen["dmax_cut"] = json.loads(params[0].read_text())["cut"]
    frozen_file = output_csv.with_suffix(".features.npz")
    np.savez(frozen_file, **frozen)
    temporary.replace(output_csv)
    manifest = dict(source=provenance["source"], context_fingerprint=features.encoder.fingerprint(),
                    development_row_index=rows.tolist(), n_rows=len(external),
                    task_rows={task: len(t["y"]) for task, t in tests.items()},
                    csv_sha256=hashlib.sha256(output_csv.read_bytes()).hexdigest(),
                    features_sha256=hashlib.sha256(frozen_file.read_bytes()).hexdigest(),
                    feature_spec=template.feature_spec,
                    excluded_unstable_descriptors=["Ipc", "AvgIpc"])
    output_csv.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(external)} fixed test rows to {output_csv}; stable features verified for all tasks")
    return manifest


def audit_source_quality(run_dir: Path, output_dir: Path) -> dict:
    """Describe censoring and assay-time conflicts in a run's pinned source tables."""
    provenance, frames, hashes = _load_run_source(run_dir)
    source = provenance["source"]
    raw = pd.concat(frames, ignore_index=True)
    usable = raw.SMILES.notna() & raw.SMILES.astype(str).str.strip().ne("")
    raw = raw.loc[usable].copy()
    tasks = {}
    for task, column in (("dmax", "Dmax"), ("pdc50", "DC50")):
        values = pd.to_numeric(raw[column], errors="coerce")
        measured = values.notna()
        operators = raw.loc[measured, column + "_operator"].fillna("unspecified").astype(str)
        tasks[task] = {"n_measurements": int(measured.sum()),
                       "operators": {str(k): int(v) for k, v in operators.value_counts().items()},
                       "nonpositive": int((values <= 0).sum())}
        if task == "dmax":
            tasks[task]["outside_0_to_100"] = int(((values < 0) | (values > 100)).sum())
    hours = raw[["DC50_h", "Dmax_h"]].apply(pd.to_numeric, errors="coerce")
    paired = hours.notna().all(axis=1)
    result = dict(source=source, source_content_hashes=hashes, rows_with_smiles=len(raw),
                  tasks=tasks, paired_assay_times=int(paired.sum()),
                  disagreeing_assay_times=int((hours.loc[paired, "DC50_h"] !=
                                               hours.loc[paired, "Dmax_h"]).sum()))
    (output_dir / "source_quality.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    return result


def quality_scores(quality: pd.DataFrame, row_ids: np.ndarray, y: np.ndarray,
                   predictions: dict, task: str) -> pd.DataFrame:
    """Describe prediction errors by source quality, joining on verified row IDs."""
    metadata = quality.set_index("benchmark_row_id").loc[row_ids]
    exact = metadata[task + "_time_consistent"].to_numpy(bool)
    rows = []
    for stratum, mask in (("all", np.ones(len(y), dtype=bool)),
                          ("point_and_consistent_time", exact), ("other", ~exact)):
        if mask.sum() < 2:
            continue
        for name, prediction in predictions.items():
            error = np.asarray(prediction)[mask] - y[mask]
            metrics = (dict(roc_auc=float(roc_auc_score(y[mask], np.asarray(prediction)[mask]))
                            if len(np.unique(y[mask])) == 2 else np.nan,
                            pr_auc=float(average_precision_score(y[mask], np.asarray(prediction)[mask]))
                            if y[mask].sum() else np.nan, brier=float(np.mean(error**2)))
                       if task == "activity" else
                       dict(mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error**2)))))
            rows.append(dict(task=task, stratum=stratum, predictor=name, n=int(mask.sum()),
                             mean_error=float(error.mean()), **metrics))
    return pd.DataFrame(rows)


def benchmark_quality(run_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Recover source censoring/time metadata for an immutable exported benchmark.

    The historical export retained numeric endpoints but not their operators.
    Reconstruct its original legacy row order, verify identities/labels/contexts,
    then write a separate annotation file. The frozen CSV and labels are unchanged.
    """
    from tackai.fusion.data import FusionData, prepare_measurements

    provenance, frames, _ = _load_run_source(run_dir)
    benchmark_path = Path(provenance["test_file"])
    manifest = json.loads(benchmark_path.with_suffix(".json").read_text())
    if hashlib.sha256(benchmark_path.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("The frozen benchmark CSV has changed")
    if any(manifest["source"][k] != provenance["source"][k] for k in ("dataset", "config", "revision")):
        raise ValueError("Benchmark and run use different source snapshots")
    features = XGBStackedEnsemble.from_pretrained(run_dir / "ensembles/pdc50").load_data(local_files_only=True)
    if features.encoder.fingerprint() != manifest["context_fingerprint"]:
        raise ValueError("Benchmark and run use different context snapshots")
    raw = pd.concat(frames, ignore_index=True)
    raw["benchmark_row_id"] = np.arange(len(raw))  # temporary source-row trace through filtering
    legacy = FusionData.from_csv([raw], encoder=features.encoder, featurizer=features.featurizer)
    benchmark = pd.read_csv(benchmark_path, float_precision="round_trip")
    ids = benchmark.benchmark_row_id.to_numpy(int)
    np.testing.assert_array_equal(ids, manifest["development_row_index"])
    mapped = legacy.table.iloc[ids].reset_index(drop=True)
    for left, right in (("smiles", "SMILES"), ("poi_seq", "Degradation_Target_Sequence"),
                        ("e3_seq", "Recruiter_Sequence"), ("cell_key", "Cell_Line"),
                        ("assay_raw", "Assay")):
        np.testing.assert_array_equal(mapped[left].fillna("").astype(str),
                                      benchmark[right].fillna("").astype(str))
    for left, right in (("dc50_nM", "DC50"), ("dmax_pct", "Dmax"), ("assay_time", "DC50_h")):
        np.testing.assert_allclose(mapped[left], benchmark[right], rtol=1e-12, atol=1e-12, equal_nan=True)
    source_ids = mapped.benchmark_row_id.to_numpy(int)
    source = raw.iloc[source_ids].copy().reset_index(drop=True)
    source["benchmark_row_id"] = ids  # annotations now use the fixed benchmark's identity
    clean = prepare_measurements(source)
    quality = pd.DataFrame(dict(benchmark_row_id=ids, source_row_index=source_ids))
    for task, endpoint in (("dmax", "Dmax"), ("pdc50", "DC50")):
        remaining = clean.loc[clean[endpoint].notna()].set_index("benchmark_row_id")
        quality[task + "_point"] = quality.benchmark_row_id.isin(remaining.index)
        times = quality.benchmark_row_id.map(remaining[endpoint + "_h"])
        matches = times.eq(benchmark.DC50_h) | (times.isna() & benchmark.DC50_h.isna())
        quality[task + "_time_consistent"] = quality[task + "_point"] & matches
        quality[task + "_operator"] = source.get(endpoint + "_operator", pd.Series("", index=source.index))
        quality[task + "_recorded_time"] = source[endpoint + "_h"]
    # Active requires two consistent point endpoints. Either consistent point
    # that fails its threshold is already sufficient to establish inactivity.
    d_known, p_known = quality.dmax_time_consistent, quality.pdc50_time_consistent
    quality["activity_time_consistent"] = ((d_known & p_known)
        | (d_known & benchmark.Dmax.le(80.)) | (p_known & benchmark.DC50.ge(100.)))
    output_dir.mkdir(parents=True, exist_ok=True)
    quality.to_csv(output_dir / "benchmark_quality.csv", index=False)
    for task in ("dmax", "pdc50", "activity"):
        path = output_dir / f"{task}_predictions.npz"
        if path.exists():
            predictions = np.load(path)
            metrics = quality_scores(quality, predictions["row_index"], predictions["y"],
                                     {key: predictions[key] for key in predictions.files
                                      if key not in ("y", "row_index")}, task)
            metrics.to_csv(output_dir / f"{task}_quality_metrics.csv", index=False)
    print("Frozen benchmark source annotations:", len(quality), "rows; CSV/labels unchanged")
    return quality


def plot_comparison(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Save a standalone figure comparing old and new models on the current labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(task, metric, label) for task, metric, label in
              [("dmax", "rmse", "RMSE (fraction) ↓"), ("pdc50", "rmse", "RMSE (pDC50) ↓"),
               ("activity", "roc_auc", "ROC-AUC ↑")] if task in set(metrics.task)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.5), layout="constrained")
    for ax, (task, metric, label) in zip(np.atleast_1d(axes), panels):
        table = metrics.loc[metrics.task == task].set_index("predictor")
        values = [table.loc[name, metric] for name in
                  ("reference_ensemble_on_current_labels", "saved_calibrated_ensemble")]
        ax.bar(["Original", "New"], values, color=["#64748b", "#167d8d"])
        ax.set(title=task, ylabel=label, ylim=(0, 1 if task == "activity" else max(values) * 1.2))
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fixed test split; both models use the current labels")
    fig.savefig(output_dir / "comparison.png", dpi=180)
    fig.savefig(output_dir / "comparison.pdf")
    plt.close(fig)


def audit(run_dir: Path, output_dir: Path, reference_run_dir: Path | None = None) -> pd.DataFrame:
    """Compare members and ensembles with calibration-only constant baselines on test."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, details = [], {}
    for task in ("dmax", "pdc50", "activity"):
        root = run_dir / task
        model_dir = root / task if (root / task).is_dir() else root
        if not (model_dir / "test.npz").exists():
            continue
        test = np.load(model_dir / "test.npz")
        cal = np.load(model_dir / "calibration.npz")
        params = [json.loads(p.read_text()) for p in model_dir.glob("*.params.json")]
        cut = params[0].get("cut") if params else None
        run_record = json.loads((run_dir / "provenance.json").read_text())
        frozen = frozen_manifest = None
        if run_record.get("test_file"):
            benchmark = Path(run_record["test_file"])
            frozen_file = benchmark.with_suffix(".features.npz")
            if frozen_file.exists():
                frozen_manifest = json.loads(benchmark.with_suffix(".json").read_text())
                if hashlib.sha256(frozen_file.read_bytes()).hexdigest() != frozen_manifest["features_sha256"]:
                    raise ValueError("The frozen benchmark feature file has changed")
                if run_record.get("test_sha256") != frozen_manifest["csv_sha256"]:
                    raise ValueError("This run uses a different test CSV than the frozen benchmark")
                frozen = np.load(frozen_file)
                np.testing.assert_array_equal(test["benchmark_row_id"], frozen[f"{task}_row_index"])
                np.testing.assert_allclose(test["y"], frozen[f"{task}_y"], rtol=0, atol=1e-12)
                common, new_cols, old_cols = np.intersect1d(
                    test["feature_names"], frozen["feature_names"], return_indices=True)
                stable = ~np.isin(common, ["rdkit:Ipc", "rdkit:AvgIpc"])
                if not stable.any():
                    raise ValueError("No stable shared feature columns in the frozen benchmark")
                np.testing.assert_array_equal(test["X"][:, new_cols[stable]],
                                              frozen[f"{task}_X"][:, old_cols[stable]])
                if task == "dmax" and "dmax_cut" in frozen:
                    cut = float(frozen["dmax_cut"])
        ensemble = XGBStackedEnsemble.from_pretrained(str(model_dir))
        for model in ensemble.models:
            model.set_params(n_jobs=1)
        y, yc = test["y"], cal["y"]
        pred = ensemble.predict(test["X"])
        candidates = {"constant_calibration_mean": np.full(len(y), yc.mean()),
                      "uniform_ensemble": pred["proba" if task == "activity" else "mean"]}
        saved = root / "ensembles" / task
        if not saved.exists():
            saved = run_dir / "ensembles" / task
        if saved.exists():
            fitted = XGBStackedEnsemble.from_pretrained(str(saved))
            for model in fitted.models:
                model.set_params(n_jobs=1)
            candidates["saved_calibrated_ensemble"] = fitted.predict(test["X"])[
                "proba" if task == "activity" else "mean"]
        if reference_run_dir is not None:
            reference = reference_run_dir / task / "ensembles" / task
            if not reference.exists():
                reference = reference_run_dir / "ensembles" / task
            reference_models = reference_run_dir / task / task
            if not reference_models.exists():
                reference_models = reference_run_dir / task
            reference_X = frozen[f"{task}_X"] if frozen is not None else test["X"]
            if frozen is None:
                previous_test = np.load(reference_models / "test.npz")
                if not np.array_equal(test["X"], previous_test["X"]):
                    _, new_idx, old_idx = np.intersect1d(test["row_index"], previous_test["row_index"],
                                                       return_indices=True)
                    if not len(new_idx) or not np.array_equal(test["X"][new_idx], previous_test["X"][old_idx]):
                        raise ValueError(f"{task}: shared test rows have different features; compare encoders first")
            fitted = XGBStackedEnsemble.from_pretrained(str(reference))
            for model in fitted.models:
                model.set_params(n_jobs=1)
            if fitted.models[0].n_features_in_ != reference_X.shape[1]:
                raise ValueError("The reference model needs a different layout than the frozen reference features")
            candidates["reference_ensemble_on_current_labels"] = fitted.predict(reference_X)[
                "proba" if task == "activity" else "mean"]
        np.savez_compressed(output_dir / f"{task}_predictions.npz", y=y,
                            row_index=test["benchmark_row_id"] if "benchmark_row_id" in test else test["row_index"],
                            **candidates)
        for name, p in candidates.items():
            metrics = ({"roc_auc": roc_auc_score(y, p),
                        "pr_auc": average_precision_score(y, p),
                        "brier": np.mean((p-y)**2)} if task == "activity" else
                       {"mae": mean_absolute_error(y, p),
                        "rmse": np.sqrt(mean_squared_error(y, p)), "r2": r2_score(y, p),
                        "spearman": float(spearmanr(y, p).statistic)
                        if len(np.unique(y)) > 1 and len(np.unique(p)) > 1 else np.nan})
            if task == "dmax" and cut is not None:
                rare = y <= cut
                metrics.update(n_rare=int(rare.sum()),
                               rmse_rare=float(np.sqrt(np.mean((y[rare] - p[rare])**2)))
                               if rare.any() else np.nan,
                               rmse_common=float(np.sqrt(np.mean((y[~rare] - p[~rare])**2)))
                               if (~rare).any() else np.nan)
            rows.append(dict(task=task, predictor=name, n_test=len(y), **metrics))
        metrics_file = root / "fold_metrics.csv"
        if not metrics_file.exists():
            metrics_file = run_dir / "fold_metrics.csv"
        metrics = pd.read_csv(metrics_file) if metrics_file.exists() else pd.DataFrame()
        if len(metrics):
            summary = metrics.loc[metrics.task == task].groupby("split").mean(numeric_only=True)
            fold_summary = summary.astype(object).where(pd.notna(summary), None).to_dict("index")
        else:
            fold_summary = {}
        details[task] = dict(n_models=len(ensemble.models), n_features=int(test["X"].shape[1]),
                             test_mean=float(y.mean()), calibration_mean=float(yc.mean()),
                             test_std=float(y.std()), calibration_std=float(yc.std()),
                             test_prediction_mean=float(candidates["uniform_ensemble"].mean()),
                             calibration_prediction_mean=float(ensemble.predict(cal["X"])[
                                 "proba" if task == "activity" else "mean"].mean()),
                             inner_score_mean=float(np.mean([p["inner_score"] for p in params])),
                             fold_metrics=fold_summary,
                             calibration_test_group_overlap=(
                                 len(set(cal["scaffold_keys"]) & set(test["scaffold_keys"]))
                                 if "scaffold_keys" in cal and "scaffold_keys" in test else
                                 len(set(cal["groups"]) & set(test["groups"]))))
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "test_metrics.csv", index=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(details, indent=2, allow_nan=False))
    if reference_run_dir is not None:
        plot_comparison(result, output_dir)
    print(result.to_string(index=False))
    print(f"Saved metrics and diagnostics to {output_dir}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-run-dir", type=Path)
    parser.add_argument("--source-quality", action="store_true",
                        help="Also inspect censoring and assay times in the pinned HF source (needs its cache).")
    parser.add_argument("--benchmark-quality", action="store_true",
                        help="Recover source censoring/time annotations for a frozen external benchmark.")
    parser.add_argument("--export-test-csv", type=Path,
                        help="Export the run's internal test rows for a fixed-benchmark data-expansion experiment.")
    args = parser.parse_args()
    audit(args.run_dir, args.output_dir, args.reference_run_dir)
    if args.source_quality:
        audit_source_quality(args.run_dir, args.output_dir)
    if args.benchmark_quality:
        benchmark_quality(args.run_dir, args.output_dir)
    if args.export_test_csv:
        export_fixed_test(args.run_dir, args.export_test_csv)
