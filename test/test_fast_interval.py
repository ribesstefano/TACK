"""Reported potency limits are constraints, not manufactured exact targets."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/training"))
import compare_fast_interval as interval


def test_reported_dc50_limits_reverse_when_converted_to_potency():
    raw = pd.DataFrame(dict(DC50=[10., 100., 1000., 100., np.nan, 10., -1., 0., 100.],
                            DC50_operator=["=", "<", ">", "<=", "", "~", "=", "<", "="],
                            DC50_Range_Min=[np.nan, np.nan, np.nan, 10., 10., np.nan, np.nan, np.nan, 200.],
                            DC50_Range_Max=[np.nan, np.nan, np.nan, 100., 1000., np.nan, np.nan, np.nan, 300.]))
    original = raw.copy(deep=True)
    lower, upper, representative = interval.dc50_intervals(raw)
    np.testing.assert_allclose(lower[:5], [8., 7., -np.inf, 7., 6.])
    np.testing.assert_allclose(upper[:5], [8., np.inf, 6., 8., 8.])
    np.testing.assert_allclose(representative[4], 100.)
    assert np.isnan(lower[5:]).all()  # approximate, negative, impossible, inconsistent
    pd.testing.assert_frame_equal(raw, original)


def test_interval_gradients_vanish_inside_constraints_and_match_point_loss():
    lower = np.array([7., -np.inf, 7., 7., 8.])
    upper = np.array([7., 6., np.inf, 8., 8.])
    pred = np.array([8., 5., 6., 7.5, 8.])
    weights = np.array([1., .25, .25, 1., 1.])
    grad, hess = interval.interval_objective(lower, upper, weights)(np.zeros(5), pred)
    np.testing.assert_allclose(grad, [1., 0., -.25, 0., 0.])
    assert (hess > 0).all() and hess[0] == hess[-1] == 1.
    np.testing.assert_array_equal(interval.interval_residual(pred, lower, upper), [1., 0., -1., 0., 0.])


def test_censored_rows_respect_scaffold_holdouts_and_test_waits_for_selection(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "study"
    (source / "pdc50").mkdir(parents=True)
    X, y = np.arange(30, dtype=float)[:, None], np.linspace(7., 9., 30)
    smiles = np.array([f"point{i}" for i in range(30)])
    point_keys = {s: f"g{i//2}" for i, s in enumerate(smiles)}
    data = SimpleNamespace(X=X, target=lambda task: y, groups=np.arange(30)//2, smiles=smiles,
                           scaffold_info={"scaffold": point_keys}, encoder=None, featurizer=None)
    provenance = {"source": {"dataset": "ailab-bio/AutoTPDplus"}, "test_file": "benchmark.csv",
                  "training": {"measurement_policy": "exact", "n_repeats": 1, "n_folds": 5}}
    (source / "provenance.json").write_text(json.dumps(provenance))
    raw = pd.DataFrame(dict(DC50=[1000.] * 4, DC50_h=[24.] * 4,
                            Dmax=[90.] * 4, Dmax_h=[24.] * 4, DC50_operator=[">"] * 4))
    raw["benchmark_row_id"] = np.arange(4)
    monkeypatch.setattr(interval, "_load_run_source", lambda p: (provenance, [raw], []))
    monkeypatch.setattr(interval, "build_table", lambda frames: pd.DataFrame(dict(
        benchmark_row_id=np.arange(4), poi_seq=["seq"] * 4)))
    monkeypatch.setattr(interval, "test_overlap_smiles", lambda *a: set())
    extra_smiles = np.array(["extra0", "extra1", "extra2", "extra3"])
    extra_keys = dict(zip(extra_smiles, ["cal", "g0", "novel1", "novel2"]))
    extra = SimpleNamespace(X=np.arange(100, 104, dtype=float)[:, None], groups=np.arange(4),
                            target=lambda task: np.full(4, 6.), table=raw,
                            smiles=extra_smiles, scaffold_info={"scaffold": extra_keys}, excluded=0)
    monkeypatch.setattr(interval.FusionData, "from_csv", lambda *a, **kw: extra)
    np.savez(source / "pdc50/calibration.npz", X=[[200.], [201.]], y=[7., 8.],
             groups=["cal", "cal"], scaffold_keys=["cal", "cal"])
    np.savez(source / "pdc50/test.npz", X=[[999.], [1000.]], y=[7.7, 7.9])
    np.savez(source / "pdc50/split_rows.npz", cv_row_index=np.arange(30))
    for fold in range(5):
        (source / "pdc50" / f"pdc50_repeat0_fold{fold}.params.json").write_text(json.dumps(
            dict(best_params={}, n_estimators=10, inner_score=.5)))
    fitted = []
    class Model:
        def __init__(self, params): self.params = params
        def fit(self, X, y, **kwargs):
            ids = set(X[:, 0])
            assert not ids & {100., 200., 201., 999., 1000.}
            fitted.append(ids)
            return self
        def predict(self, X): return np.full(len(X), 7.8 if "objective" in self.params else 9.)
        def save_model(self, path): path.write_text("{}")
        def set_params(self, **kwargs): return self
    monkeypatch.setattr(interval, "make_model", lambda params, *a, **kw: Model(params))
    class Ensemble:
        feature_spec = {"test": True}
        training_provenance = {"training": {}}
        def save_pretrained(self, path): path.mkdir(parents=True, exist_ok=True)
        def predict(self, X): return {"mean": np.full(len(X), 7.8)}
    monkeypatch.setattr(interval, "load_study_data", lambda p: (provenance, Ensemble(), data, np.arange(30)))
    monkeypatch.setattr(interval, "build_ensemble", lambda *a, **kw: Ensemble())
    original_load = np.load
    def guarded_load(path, *a, **kw):
        if Path(path).name == "test.npz": assert (output / "selection.json").exists()
        return original_load(path, *a, **kw)
    monkeypatch.setattr(interval.np, "load", guarded_load)
    selection = interval.compare(source, output, "cpu", 1)
    assert selection["selected"]["bound_weight"] > 0
    folds = interval.make_splits(y, data.groups, n_repeats=1, n_folds=5)[0]
    for weight_index in range(len(interval.BOUND_WEIGHTS)):
        for fold, (_, valid) in enumerate(folds):
            ids = fitted[weight_index*5+fold]
            assert not ids & set(valid.astype(float))
            if 101. in ids: assert "g0" not in {point_keys[s] for s in smiles[valid]}
