"""Tests for the TACKPredictor-backed HTTP server.

The fixtures fit a deliberately tiny predictor rather than loading a published
bundle: the server's contract is about alignment, key shape and error handling,
none of which depend on the model being good.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi", reason="needs the `serve` extra")

from fastapi.testclient import TestClient  # noqa: E402

from tackai.fast.model import TACKPredictor  # noqa: E402
from tackai.serve.app import Service, create_app, load_service  # noqa: E402
from tackai.serve.schemas import OUTPUT_KEYS, ContextSpec  # noqa: E402

SMILES = ["CCO", "c1ccccc1", "CCN", "CCC", "CCOC", "c1ccncc1", "CCCO", "CC(=O)O",
          "CCCC", "c1ccc(O)cc1", "CCCN", "CNC"]
POI = "MEVQLGLGRVYPRPPSKTYRGAFQNLFQSVREVIQ"
CELLS = ["CVCL_0030", "CVCL_0395"]


def _context() -> dict:
    return {"poi": POI, "e3": "CRBN", "cell": CELLS[0], "assay": "western blot",
            "time": 24.0}


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = len(SMILES)
    return pd.DataFrame({
        "smiles": SMILES,
        "poi": [POI] * n,
        "e3": ["CRBN" if i % 2 else "VHL" for i in range(n)],
        "cell": [CELLS[i % 2] for i in range(n)],
        "assay": ["western blot"] * n,
        "time": [24.0] * n,
        # A regression target and a classification one, so the uniform key shape is
        # exercised across both task types.
        "dmax": rng.uniform(0.1, 0.95, n),
        "activity": np.array([i % 2 for i in range(n)], dtype=float),
    })


def _predictor(target: str, kind: str) -> TACKPredictor:
    """A two-fold predictor over a handful of molecules."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    estimator = (RandomForestClassifier(n_estimators=4, random_state=0)
                 if kind == "classification"
                 else RandomForestRegressor(n_estimators=4, random_state=0))
    model = TACKPredictor(fp_size=64, radius=2, estimator=estimator,
                          task_types={target: kind}, n_jobs=1,
                          cell_encoding="onehot")
    model.fit(_frame(), target, n_folds=2, n_repeats=1, random_seed=0, verbose=0)
    return model


@pytest.fixture(scope="module")
def service() -> Service:
    return Service({"dmax": _predictor("dmax", "regression"),
                    "activity": _predictor("activity", "classification")},
                   model_source="test-bundles",
                   default_context=ContextSpec(**_context()))


@pytest.fixture(scope="module")
def client(service) -> TestClient:
    return TestClient(create_app(service))


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_describes_every_loaded_task(client):
    body = client.get("/info").json()
    assert set(body["tasks"]) == {"dmax", "activity"}
    assert body["has_default_context"] is True
    assert body["tasks"]["dmax"]["task_type"] == "regression"
    assert body["tasks"]["activity"]["task_type"] == "classification"
    assert body["n_columns"] > 0


def test_info_reports_the_closed_vocabularies(client):
    """An unseen category encodes as all-zeros, so a caller needs to see the list."""
    vocab = client.get("/info").json()["tasks"]["dmax"]["vocabularies"]
    assert "CRBN" in vocab["e3"] and "VHL" in vocab["e3"]


# ---------------------------------------------------------------------------
# The response contract
# ---------------------------------------------------------------------------

def test_every_task_returns_the_same_keys(client):
    """Uniform keys are the point: no `activity`-returns-proba-never-mean trap."""
    body = client.post("/predict", json={"smiles": SMILES[:3]}).json()
    for task in body["tasks"]:
        assert sorted(body["predictions"][task]) == sorted(OUTPUT_KEYS)


def test_raw_equals_weighted_mean(client):
    """They coincide by construction; a divergence means the pooling changed."""
    body = client.post("/predict", json={"smiles": SMILES[:4]}).json()
    for task in body["tasks"]:
        out = body["predictions"][task]
        assert out["raw"] == pytest.approx(out["weighted_mean"])


def test_invalid_smiles_is_null_not_an_error(client):
    """REINVENT posts whatever its policy proposes; a 4xx would abort the run."""
    smiles = [SMILES[0], "not-a-molecule", SMILES[1]]
    response = client.post("/predict", json={"smiles": smiles})
    assert response.status_code == 200
    body = response.json()
    assert body["n_invalid"] == 1
    for task in body["tasks"]:
        for key in OUTPUT_KEYS:
            values = body["predictions"][task][key]
            assert len(values) == 3
            assert values[1] is None
            assert values[0] is not None


def test_all_invalid_batch_still_aligns(client):
    body = client.post("/predict", json={"smiles": ["xx", "yy"]}).json()
    assert body["n_invalid"] == 2
    assert body["predictions"]["dmax"]["calibrated"] == [None, None]


def test_empty_batch_keeps_the_task_keys(client):
    """An empty batch is shaped like a full one, so a client need not special-case."""
    body = client.post("/predict", json={"smiles": []}).json()
    assert body["n_invalid"] == 0
    for task in body["tasks"]:
        assert sorted(body["predictions"][task]) == sorted(OUTPUT_KEYS)
        assert body["predictions"][task]["raw"] == []


def test_values_line_up_with_the_population(client):
    body = client.post("/predict", json={"smiles": SMILES}).json()
    for task in body["tasks"]:
        assert len(body["predictions"][task]["raw"]) == len(SMILES)


# ---------------------------------------------------------------------------
# Context handling
# ---------------------------------------------------------------------------

def test_explicit_context_reaches_the_model(client, service):
    """A per-request context must override the server's default, not be ignored.

    Asserted on the design matrix rather than on the returned numbers: a four-tree
    forest over 64 fingerprint bits may well split on no cell column at all, so
    identical predictions would prove nothing either way. `transform` builds the
    override's blocks locally and leaves the cached context alone, so calling it
    here cannot perturb the module-scoped service.
    """
    other = {**_context(), "cell": CELLS[1]}
    model = service.predictors["dmax"]
    default = model.transform(SMILES[:3], context=_context())
    override = model.transform(SMILES[:3], context=other)
    assert not np.allclose(default, override)

    body = client.post("/predict", json={"smiles": SMILES[:3],
                                         "context": other}).json()
    raw = body["predictions"]["dmax"]["raw"]
    assert len(raw) == 3 and all(value is not None for value in raw)


def test_a_server_without_a_default_context_refuses_a_bare_batch():
    bare = Service({"dmax": _predictor("dmax", "regression")},
                   model_source="test-bundles")
    response = TestClient(create_app(bare)).post("/predict",
                                                 json={"smiles": SMILES[:2]})
    assert response.status_code == 422
    assert "context" in response.json()["detail"].lower()


def test_records_path_accepts_per_row_contexts(client):
    records = [dict(_context(), smiles=s, cell=CELLS[i % 2])
               for i, s in enumerate(SMILES[:4])]
    body = client.post("/predict/records", json={"records": records}).json()
    assert len(body["predictions"]["dmax"]["raw"]) == 4


def test_records_must_not_be_empty(client):
    assert client.post("/predict/records", json={"records": []}).status_code == 422


def test_unknown_context_field_is_rejected(client):
    """`extra="forbid"` catches a client still sending the pre-rewrite field names."""
    response = client.post("/predict", json={
        "smiles": SMILES[:1], "context": {"poi_seq": POI, "e3_seq": "x"}})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Shared featuriser
# ---------------------------------------------------------------------------

def test_tasks_of_one_geometry_share_a_featuriser(service):
    """Molecules are fingerprinted once per request, not once per task."""
    assert service._encoders["dmax"] is service._encoders["activity"]


def test_a_differing_geometry_gets_its_own_featuriser():
    """Sharing an encoder across geometries would silently mis-featurise."""
    wide = TACKPredictor(fp_size=128, radius=2,
                         task_types={"dmax": "regression"}, n_jobs=1,
                         cell_encoding="onehot")
    wide.fit(_frame(), "dmax", n_folds=2, n_repeats=1, random_seed=0, verbose=0)
    mixed = Service({"dmax": _predictor("dmax", "regression"), "other": wide},
                    model_source="test-bundles")
    assert mixed._encoders["dmax"] is not mixed._encoders["other"]


# ---------------------------------------------------------------------------
# Bundle portability -- the server image has no pyarrow
# ---------------------------------------------------------------------------

def test_a_saved_bundle_carries_no_pyarrow_reference(tmp_path):
    """pandas 3 backs its string dtype with Arrow and prints it as a bare `str`.

    One Arrow-backed label anywhere in the state makes pyarrow a hard import for
    every consumer, including `apptainer/serve.sif`, which does not have it.
    """
    model = _predictor("dmax", "regression")
    bundle = model.save_pretrained(tmp_path / "bundle")
    assert b"pyarrow" not in (bundle / "state.pkl").read_bytes()


def test_a_saved_bundle_round_trips_without_changing_predictions(tmp_path):
    model = _predictor("dmax", "regression")
    before = model.predict(SMILES[:4], context=_context())["dmax"]
    bundle = model.save_pretrained(tmp_path / "bundle")
    after = TACKPredictor.from_pretrained(bundle).predict(
        SMILES[:4], context=_context())["dmax"]
    np.testing.assert_allclose(before, after, atol=1e-9)


def test_loading_a_directory_of_task_subfolders(tmp_path):
    """The published layout: one subfolder per task, named after the task."""
    _predictor("dmax", "regression").save_pretrained(tmp_path / "dmax")
    service = load_service(model=str(tmp_path), tasks=["dmax"],
                           context=ContextSpec(**_context()))
    assert service.tasks == ["dmax"]


def test_asking_for_a_task_the_bundle_does_not_hold_is_refused(tmp_path):
    _predictor("dmax", "regression").save_pretrained(tmp_path / "pdc50")
    with pytest.raises(ValueError, match="holds"):
        load_service(model=str(tmp_path), tasks=["pdc50"],
                     context=ContextSpec(**_context()))


def test_reports_survive_the_portability_conversion(tmp_path):
    """The conversion must not quietly drop the provenance it is rewriting."""
    model = _predictor("dmax", "regression")
    restored = TACKPredictor.from_pretrained(
        model.save_pretrained(tmp_path / "bundle"))
    assert set(restored.training_results_) == set(model.training_results_)
    before = model.training_results_["fold_metrics"].reset_index(drop=True)
    after = restored.training_results_["fold_metrics"].reset_index(drop=True)
    # The labels are deliberately object dtype after conversion where they were
    # Arrow-backed before, which is the whole point, so neither the column nor the
    # value dtypes are compared -- only that every label and every number survived.
    assert after.columns.dtype == object
    pd.testing.assert_frame_equal(after, before, check_dtype=False,
                                  check_column_type=False, check_index_type=False)
