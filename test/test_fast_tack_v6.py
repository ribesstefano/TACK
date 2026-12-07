"""Numerical regression checks for the self-contained v6 notebook.

Only definitions are loaded: importing these tests never trains models or reads
the PROTAC datasets. Run in the notebook's training environment.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import unittest
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
from lightning import pytorch as pl


def load_v6():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/fast_tack_v6.ipynb"
    names = {
        "censored_gaussian_nll", "SingleTaskModule", "bounded_huber_terms",
        "regression_metrics", "bound_metrics", "passes_ge", "passes_le",
    }
    namespace = dict(np=np, pd=pd, torch=torch, nn=torch.nn, pl=pl,
                     HUBER_DELTA=1.0, mean_squared_error=mean_squared_error,
                     mean_absolute_error=mean_absolute_error, r2_score=r2_score)
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace



class TestFastTackV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v6 = load_v6()

    def test_censored_likelihood_matches_scipy_and_has_finite_tail_gradients(self):
        v6 = self.v6
        mean = torch.tensor([-1., 1., .5, 40., -40.], dtype=torch.float64, requires_grad=True)
        variance = torch.tensor([1., 1., 2., 1., 1.], dtype=torch.float64, requires_grad=True)
        target = torch.zeros(5, dtype=torch.float64)
        upper = torch.tensor([True, False, False, True, False])
        lower = torch.tensor([False, True, False, False, True])
        loss = v6["censored_gaussian_nll"](mean, variance, target, upper, lower)
        expected = [-norm.logcdf(1), -norm.logsf(-1),
                    -norm.logpdf(0, loc=.5, scale=np.sqrt(2)),
                    -norm.logcdf(-40), -norm.logsf(40)]
        np.testing.assert_allclose(loss.detach().numpy(), expected)
        loss.sum().backward()
        assert torch.isfinite(mean.grad).all() and torch.isfinite(variance.grad).all()

    def test_satisfied_bound_cannot_gain_negative_density_loss(self):
        v6 = self.v6
        loss = v6["censored_gaussian_nll"](
            torch.tensor([-1.]), torch.tensor([1e-4]), torch.tensor([0.]),
            torch.tensor([True]), torch.tensor([False]),
        )
        assert 0 <= loss.item() < 1e-6

    def test_epoch_totals_are_invariant_to_missing_labels_and_batch_partition(self):
        v6 = self.v6
        model = v6["SingleTaskModule"]("dmax", 1, 1, 4, dropout=0.)
        model.forward = lambda fp, ctx: torch.stack([fp[:, 0], torch.ones_like(fp[:, 0])], dim=1)
        fp = torch.arange(5, dtype=torch.float32).reshape(-1, 1)
        target = torch.tensor([0., float("nan"), 0., float("nan"), 0.])
        masks = torch.zeros(5, dtype=torch.bool)
        batch = (fp, torch.zeros_like(fp), target, masks, masks)
        model._shared_step(batch, "val")
        expected = model.val_totals.clone()
        model.val_totals.zero_()
        # Include an entirely unlabelled batch and batches with different label counts.
        for indices in ([1, 3], [0], [2, 4]):
            model._shared_step(tuple(value[indices] for value in batch), "val")
        torch.testing.assert_close(model.val_totals, expected)
        assert model.val_totals[1] == 3

    def test_point_metrics_exclude_bounds_and_use_columns_not_pandas_methods(self):
        v6 = self.v6
        frame = pd.DataFrame({
            "target": [0., 2., 100., np.nan], "prediction": [0., 1., 1000., 2.],
            "lt": [False] * 4, "gt": [False, False, True, False],
        })
        metrics = v6["regression_metrics"](frame)
        assert metrics["n_exact"] == 2 and metrics["r2"] == .5
        assert v6["bound_metrics"](frame) == {
            "n_censored": 1, "mean_bound_violation": 0., "fraction_violating": 0.,
        }

    def test_bounded_huber_derivatives_match_finite_differences(self):
        v6 = self.v6
        prediction = np.array([-2., 2., -.5, .5])
        target = np.zeros(4)
        upper = np.array([False, True, True, False])
        lower = np.array([False, False, False, True])
        terms = v6["bounded_huber_terms"]
        _, gradient, hessian = terms(prediction, target, upper, lower)
        epsilon = 1e-5
        plus_loss, plus_gradient, _ = terms(prediction + epsilon, target, upper, lower)
        minus_loss, minus_gradient, _ = terms(prediction - epsilon, target, upper, lower)
        np.testing.assert_allclose(gradient, (plus_loss - minus_loss) / (2 * epsilon), atol=1e-7)
        np.testing.assert_allclose(hessian, (plus_gradient - minus_gradient) / (2 * epsilon), atol=1e-7)

    def test_inclusive_activity_bounds_do_not_assert_inactivity(self):
        v6 = self.v6
        assert v6["passes_ge"](80., "<=", 80.) is None
        assert v6["passes_le"](100., ">=", 100.) is None


if __name__ == "__main__":
    unittest.main()
