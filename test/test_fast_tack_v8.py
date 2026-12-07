"""Binary-classification framing of Dmax and pDC50 in the v8 notebook.

Only definitions are loaded: importing these tests never trains models or reads the PROTAC
datasets. Run in the notebook's training environment (the RetroTAC training container).

Positive labels follow v6's inclusive convention for ``activity``: Dmax >= 80 % and
DC50 <= 100 nM (pDC50 >= 7), with bounds counted only when they certify the outcome.
"""
import ast
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from lightning import pytorch as pl

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/fast_tack_v8.ipynb"
DEFS = {"normalize_operator", "passes_ge", "passes_le", "attach_targets", "task_arrays",
        "SingleTaskModule", "censored_gaussian_nll", "bounded_huber_terms", "fit_xgb", "predict_xgb",
        "prediction_frame"}
ASSIGNS = {"TASKS", "REGRESSION_TASKS", "CLASSIFICATION_TASKS", "TARGET_COLUMNS", "HIDDEN_DIM",
           "STANDARDIZE_TARGET"}


def load_v8():
    namespace = dict(np=np, pd=pd, torch=torch, nn=torch.nn, pl=pl, xgb=xgb, HUBER_DELTA=1.0,
                     XGB_ROUNDS=60, XGB_PATIENCE=10, XGB_CENSOR_MODE="bounded", N_THREADS=2, DEVICE="cpu")
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            wanted = (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFS) or (
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ASSIGNS for t in node.targets))
            if wanted:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def frame(**cols):
    n = max(len(v) for v in cols.values())
    base = dict(Dmax=[np.nan] * n, Dmax_operator=[np.nan] * n, DC50=[np.nan] * n,
                DC50_operator=[np.nan] * n, pDC50=[np.nan] * n)
    base.update(cols)
    return pd.DataFrame(base)


class TestBinaryLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v8 = load_v8()

    def test_dmax_bin_thresholds_and_bounds(self):
        # 90, 80 (inclusive), 79.9, ">85", ">70", "<90", "<60", "<=80", missing
        df = frame(Dmax=[90.0, 80.0, 79.9, 85.0, 70.0, 90.0, 60.0, 80.0, np.nan],
                   Dmax_operator=[np.nan, "=", "=", ">", ">", "<", "<", "<=", np.nan])
        out = self.v8["attach_targets"](df)["dmax_bin"].to_numpy()
        np.testing.assert_array_equal(out[:8], [1, 1, 0, 1, np.nan, np.nan, 0, np.nan])
        assert np.isnan(out[8])

    def test_pdc50_bin_thresholds_and_bounds(self):
        # 50 nM, 100 nM (inclusive), 100.1 nM, "<20", "<500", ">200", ">50", ">=100", missing
        df = frame(DC50=[50.0, 100.0, 100.1, 20.0, 500.0, 200.0, 50.0, 100.0, np.nan],
                   DC50_operator=[np.nan, "=", "=", "<", "<", ">", ">", ">=", np.nan])
        out = self.v8["attach_targets"](df)["pdc50_bin"].to_numpy()
        np.testing.assert_array_equal(out[:8], [1, 1, 0, 1, np.nan, 0, np.nan, np.nan])
        assert np.isnan(out[8])

    def test_activity_is_exactly_the_conjunction_of_the_two_binary_labels(self):
        rng = np.random.default_rng(0)
        n = 400
        df = frame(Dmax=rng.choice([np.nan, 40.0, 79.9, 80.0, 95.0], n), DC50=rng.choice([np.nan, 5.0, 100.0, 150.0], n),
                   Dmax_operator=rng.choice(np.array([None, "=", ">", "<", "<=", ">="], dtype=object), n),
                   DC50_operator=rng.choice(np.array([None, "=", ">", "<", "<=", ">="], dtype=object), n))
        out = self.v8["attach_targets"](df)
        a, b, act = out.dmax_bin.to_numpy(), out.pdc50_bin.to_numpy(), out.activity.to_numpy()
        expected = np.where((a == 0) | (b == 0), 0.0, np.where((a == 1) & (b == 1), 1.0, np.nan))
        np.testing.assert_array_equal(act, expected)
        assert set(np.unique(a[~np.isnan(a)])) <= {0.0, 1.0} and set(np.unique(b[~np.isnan(b)])) <= {0.0, 1.0}

    def test_regression_targets_and_censoring_masks_are_untouched(self):
        out = self.v8["attach_targets"](frame(Dmax=[90.0], Dmax_operator=[">"], DC50=[50.0], DC50_operator=["<"], pDC50=[7.3]))
        assert bool(out.dmax_gt[0]) and not bool(out.dmax_lt[0]) and bool(out.pdc50_gt[0])


class TestTaskPlumbing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v8 = load_v8()

    def test_task_sets(self):
        v8 = self.v8
        assert v8["REGRESSION_TASKS"] == ("dmax", "pdc50")
        assert v8["CLASSIFICATION_TASKS"] == ("activity", "dmax_bin", "pdc50_bin")
        assert tuple(v8["TASKS"]) == v8["REGRESSION_TASKS"] + v8["CLASSIFICATION_TASKS"]
        for task in v8["CLASSIFICATION_TASKS"]:
            assert task in v8["HIDDEN_DIM"] and task in v8["TARGET_COLUMNS"]
        assert v8["TARGET_COLUMNS"]["dmax_bin"] == "dmax_bin" and v8["TARGET_COLUMNS"]["pdc50_bin"] == "pdc50_bin"

    def test_task_arrays_give_labels_and_no_censoring_for_binary_tasks(self):
        df = pd.DataFrame({"dmax_bin": [1.0, np.nan, 0.0], "pdc50_bin": [0.0, 1.0, np.nan]})
        for task, expected in (("dmax_bin", [1, np.nan, 0]), ("pdc50_bin", [0, 1, np.nan])):
            y, lt, gt = self.v8["task_arrays"](df, task)
            np.testing.assert_array_equal(y, np.array(expected, dtype=np.float32))
            assert not lt.any() and not gt.any()

    def test_binary_neural_head_emits_one_logit_and_uses_observed_bce(self):
        for task in ("dmax_bin", "pdc50_bin"):
            model = self.v8["SingleTaskModule"](task, 1, 1, 4, dropout=0.0)
            out = model(torch.zeros(3, 1), torch.zeros(3, 1))
            assert out.shape == (3,), out.shape
            target = torch.tensor([1.0, float("nan"), 0.0])
            masks = torch.zeros(3, dtype=torch.bool)
            model._shared_step((torch.zeros(3, 1), torch.zeros(3, 1), target, masks, masks), "val")
            assert model.val_totals[1] == 2 and model.val_totals[0] > 0
            assert model.val_totals[3] == 0, "no exact-regression bookkeeping for a classifier"

    def test_binary_tasks_train_xgboost_with_logistic_loss(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 4)).astype(np.float32)
        y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(np.float32)
        y[::11] = np.nan
        df = pd.DataFrame({"dmax_bin": y, "pdc50_bin": y})
        for task in ("dmax_bin", "pdc50_bin"):
            booster, history = self.v8["fit_xgb"](task, X[:200], df.iloc[:200], X[200:], df.iloc[200:], seed=0)
            assert "logloss" in history["val"]
            p = self.v8["predict_xgb"](booster, X[200:])
            assert ((p > 0) & (p < 1)).all(), "logistic output must be a probability"
            ok = np.isfinite(y[200:])
            assert np.corrcoef(p[ok], y[200:][ok])[0, 1] > 0.5

    def test_prediction_frame_marks_binary_tasks_uncensored(self):
        df = pd.DataFrame({"row_id": [0, 1], "Dataset_Source": ["a", "b"], "dmax_bin": [1.0, 0.0]})
        out = self.v8["prediction_frame"](df, 0, "XGBoost", "dmax_bin", np.array([0.9, 0.2]))
        assert (~out["lt"]).all() and (~out["gt"]).all() and out.target.tolist() == [1.0, 0.0]


if __name__ == "__main__":
    unittest.main()
