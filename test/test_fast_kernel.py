"""Mathematical and held-out-label guards for the diagnostic kernel study."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import KernelCenterer
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/training"))
import compare_fast_kernel as kernel


BLOCKS = dict(fingerprint=np.array([0, 1]), poi=np.array([2]), e3=np.array([3]),
              cell=np.array([4]), assay=np.array([5]), assay_time=np.array([6]))


def test_molecular_context_kernel_is_symmetric_and_positive_semidefinite():
    X = np.array([[1, 0, 1, 1, 1, 1, 24], [1, 1, 1, 1, 2, 1, 24],
                  [0, 1, 2, 1, 1, 1, 4], [0, 0, 2, 1, 1, 1, 4]], dtype=float)
    molecular, context = kernel.components(X, X, BLOCKS)
    assert molecular[0, 1] == .5 and molecular[3, 3] == 1.
    assert context[0, 1] == .5 and context[0, 2] == 0.
    for power, mix in ((1, 0), (1, .9), (2, .5)):
        K = molecular.pow(power) * (1. - mix + mix * context)
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        assert torch.linalg.eigvalsh(K).min() > -1e-10


def test_centered_ridge_matches_sklearn_and_is_batch_independent():
    X = np.arange(24, dtype=float).reshape(6, 4) / 10
    K = torch.as_tensor(X @ X.T, dtype=torch.float64)
    y = np.array([1., 3., 2., 7.])
    state = kernel.centered_fit(K[:4, :4], torch.as_tensor(y), .1)
    predicted = kernel.centered_predict(K[4:, :4], state).numpy()
    centerer = KernelCenterer()
    regressor = KernelRidge(kernel="precomputed", alpha=.1)
    regressor.fit(centerer.fit_transform(K[:4, :4]), y - y.mean())
    expected = regressor.predict(centerer.transform(K[4:, :4])) + y.mean()
    np.testing.assert_allclose(predicted, expected, atol=1e-10)
    for i in range(2):
        np.testing.assert_allclose(kernel.centered_predict(K[4+i:5+i, :4], state), predicted[i:i+1])


@pytest.mark.parametrize("useful_kernel", [True, False])
def test_kernel_selection_is_saved_before_test_data_is_read(tmp_path, monkeypatch, useful_kernel):
    X = np.tile(np.array([[1, 0, 1, 1, 1, 1, 24.], [1, 1, 2, 1, 1, 1, 4.]]), (15, 1))
    y = np.where(X[:, 1] == 0., 6., 8.)
    data = SimpleNamespace(X=X, groups=np.arange(len(X)) // 2, target=lambda task: y,
                           blocks_indexes=BLOCKS)
    template = SimpleNamespace(feature_spec={"source": "mock"},
                                predict=lambda X: {"mean": np.full(len(X), 7.)})
    monkeypatch.setattr(kernel, "load_study_data", lambda path: (
        {"training": {}}, template, data, np.arange(len(X))))
    monkeypatch.setattr(kernel, "GRID", [(1, 0., .1), (2, .5, 1.)])
    class Tree:
        def __init__(self, **kwargs): pass
        def load_model(self, path): pass
        def set_params(self, **kwargs): pass
        def predict(self, X):
            return np.full(len(X), 7.) if useful_kernel else np.where(X[:, 1] == 0., 6., 8.)
    monkeypatch.setattr(kernel.xgb, "XGBRegressor", Tree)
    source, output = tmp_path / "source", tmp_path / "study"
    (source / "pdc50").mkdir(parents=True)
    (source / "provenance.json").write_text("{}")
    if useful_kernel:
        np.savez(source / "pdc50/test.npz", X=X[:4], y=y[:4])
    original_load = np.load
    def guarded_load(path, *args, **kwargs):
        if Path(path).name == "test.npz":
            assert (output / "selection.json").exists()
            assert "selected" in json.loads((output / "selection.json").read_text())
        return original_load(path, *args, **kwargs)
    monkeypatch.setattr(kernel.np, "load", guarded_load)
    selection = kernel.compare(source, output, "cpu")
    assert len(selection["candidates"]) == 2 * len(kernel.BLENDS)
    assert (selection["selected"]["kernel_weight"] > 0) == useful_kernel
    assert (output / "test_metrics.json").exists() == useful_kernel
