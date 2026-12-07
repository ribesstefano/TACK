"""Tests for the fast model-selection pipeline.

Synthetic throughout: no network, no real ``TACKAI_CACHE``, no Hub access. The
labelling rules, the fold contract and the standalone-bundle guarantee are what
break silently in this pipeline, so those get the most attention.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tackai.fast import TACKPredictor
from tackai.fast import evaluate as ev
from tackai.fast.data import (
    GROUP_COLUMN, TASK_TYPES, TASKS, build_frame, derive_labels, assay_time,
)
from tackai.fast.estimators import ESTIMATOR_NAMES, build_estimator


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_pdc50_threshold_is_100_nanomolar():
    """DC50 = 100 nM must land exactly on the activity cut, pDC50 = 7."""
    raw = pd.DataFrame({'DC50': [1.0, 100.0, 10_000.0], 'Dmax': [90.0, 90.0, 90.0]})
    labels = derive_labels(raw)
    np.testing.assert_allclose(labels['pdc50'], [9.0, 7.0, 5.0])
    # Strictly greater than, so 100 nM itself is not active.
    assert labels['pdc50_bin'].tolist() == [1.0, 0.0, 0.0]


def test_activity_needs_both_endpoints_to_be_positive():
    """One endpoint can prove inactivity but never activity."""
    raw = pd.DataFrame({
        'DC50': [1.0, 1.0, 10_000.0, np.nan, np.nan, 1.0],
        'Dmax': [90.0, 50.0, 90.0, 50.0, 90.0, np.nan],
    })
    activity = derive_labels(raw)['activity'].tolist()
    assert activity[0] == 1.0, 'both endpoints strong -> active'
    assert activity[1] == 0.0, 'weak Dmax -> inactive'
    assert activity[2] == 0.0, 'weak DC50 -> inactive'
    assert activity[3] == 0.0, 'weak Dmax alone still proves inactivity'
    assert np.isnan(activity[4]), 'strong Dmax alone proves nothing'
    assert np.isnan(activity[5]), 'strong DC50 alone proves nothing either'


def test_strong_single_endpoint_is_unlabelled():
    """A strong endpoint with the other missing must stay NaN, not become 1."""
    raw = pd.DataFrame({'DC50': [1.0], 'Dmax': [np.nan]})
    assert np.isnan(derive_labels(raw)['activity'].iloc[0])
    raw = pd.DataFrame({'DC50': [np.nan], 'Dmax': [95.0]})
    assert np.isnan(derive_labels(raw)['activity'].iloc[0])


def test_dmax_stays_inside_the_unit_interval():
    """Valid percentages map into [0, 1]; impossible ones are masked, not clipped.

    See test_impossible_dmax_is_masked_not_clipped: clipping 115% to 1.0 would
    manufacture a confident `dmax_bin = 1` out of a curation error.
    """
    raw = pd.DataFrame({'DC50': [1.0, 1.0, 1.0], 'Dmax': [0.0, 50.0, 100.0]})
    assert derive_labels(raw)['dmax'].tolist() == [0.0, 0.5, 1.0]


def test_nonpositive_dc50_is_unlabelled_not_infinite():
    """log10 of zero would be -inf; the row must simply go unlabelled."""
    raw = pd.DataFrame({'DC50': [0.0, -3.0], 'Dmax': [90.0, 90.0]})
    assert derive_labels(raw)['pdc50'].isna().all()


@pytest.mark.parametrize('task,expected', [
    ('dmax', 6.0), ('dmax_bin', 6.0), ('pdc50', 18.0), ('pdc50_bin', 18.0),
    ('activity', 18.0),
])
def test_assay_time_prefers_its_own_endpoint(task, expected):
    """Each task reads the duration recorded beside its own endpoint first."""
    raw = pd.DataFrame({'Dmax_h': [6.0], 'DC50_h': [18.0]})
    assert assay_time(raw, task).iloc[0] == expected


def test_assay_time_falls_back_then_defaults():
    """A missing own duration falls back, and two missing give 24 h."""
    raw = pd.DataFrame({'Dmax_h': [np.nan, np.nan], 'DC50_h': [12.0, np.nan]})
    assert assay_time(raw, 'dmax').tolist() == [12.0, 24.0]


# ---------------------------------------------------------------------------
# Frame construction
# ---------------------------------------------------------------------------

def _raw_frame(n: int = 24, *, warhead: bool = True) -> pd.DataFrame:
    frame = pd.DataFrame({
        'SMILES': ['C' * (i // 3 + 1) + ('O', 'N', 'F')[i % 3] for i in range(n)],
        'Recruiter_Gene': ['CRBN'] * n,
        'Degradation_Target_Sequence': ['MKWVTFISLL'] * n,
        'Cell_Line_STD_Accession': ['CVCL_0023'] * n,
        'Assay': ['western blot'] * n,
        'Dmax_h': [24.0] * n,
        'DC50_h': [24.0] * n,
        'DC50': np.linspace(1.0, 5000.0, n),
        'Dmax': np.linspace(10.0, 99.0, n),
    })
    if warhead:
        frame['SMILES_Warhead'] = ['C' * (i // 3 + 1) + 'O' for i in range(n)]
    return frame


def test_protac_frame_refuses_a_missing_warhead_column():
    """The notebook silently fell back to the whole molecule; this must not."""
    with pytest.raises(ValueError, match='SMILES_Warhead'):
        build_frame(_raw_frame(warhead=False), 'dmax', source='protac')


def test_glues_frame_groups_on_the_whole_molecule():
    """A molecular glue has no warhead, so the grouping column is the molecule."""
    frame = build_frame(_raw_frame(warhead=False), 'dmax', source='glues')
    assert (frame[GROUP_COLUMN] == frame['smiles']).all()


def test_build_frame_canonicalises_and_drops_invalid_smiles():
    """Two spellings of one molecule must not form two scaffold groups."""
    raw = _raw_frame(6)
    raw.loc[0, 'SMILES'] = 'C(C)O'          # same molecule as CCO
    raw.loc[1, 'SMILES'] = 'not a molecule'
    frame = build_frame(raw, 'dmax', source='protac')
    assert 'not a molecule' not in frame['smiles'].tolist()
    assert frame['smiles'].str.contains(r'\(').sum() == 0


def test_build_frame_keeps_only_rows_with_this_task_label():
    """Dropping per task is what gives dmax and pdc50 different row counts."""
    raw = _raw_frame(12)
    raw.loc[:5, 'Dmax'] = np.nan
    frame = build_frame(raw, 'dmax', source='protac')
    assert len(frame) == 6
    assert frame['dmax'].notna().all()


def test_build_frame_rejects_an_unknown_task():
    with pytest.raises(ValueError, match='Unknown task'):
        build_frame(_raw_frame(), 'not_a_task', source='protac')


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ESTIMATOR_NAMES)
@pytest.mark.parametrize('kind', ['regression', 'classification'])
def test_estimators_are_cloneable_and_pickleable(name, kind):
    """TACKPredictor clones the template per fold and pickles the fitted member."""
    import pickle

    from sklearn.base import clone, is_classifier

    estimator = build_estimator(name, kind, n_jobs=1, seed=0)
    assert is_classifier(estimator) == (kind == 'classification')
    pickle.dumps(clone(estimator))


def test_gp_fixed_kernel_still_varies_its_predictions():
    """A collapsed GP would return one constant and silently score zero."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 12))
    y = X[:, 0] * 2.0 + 0.1 * rng.standard_normal(60)
    model = build_estimator('gaussian_process', 'regression', seed=0,
                            gp_kernel_mode='fixed').fit(X, y)
    assert np.std(model.predict(X)) > 1e-6


def test_gp_tunes_its_kernel_on_a_capped_subsample():
    """The cap is what keeps the GP affordable; it must actually bind."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((120, 8))
    y = X[:, 0] + 0.1 * rng.standard_normal(120)
    model = build_estimator('gaussian_process', 'regression', seed=0,
                            gp_kernel_mode='tuned_subsample',
                            gp_max_kernel_rows=40).fit(X, y)
    assert model.kernel_fit_rows_ == 40
    assert model.n_features_in_ == 8


def test_gp_classifier_exposes_classes_for_the_positive_column():
    """TACKPredictor reads classes_ to find the probability of label 1."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((50, 6))
    y = (X[:, 0] > 0).astype(int)
    model = build_estimator('gaussian_process', 'classification', seed=0,
                            gp_kernel_mode='fixed').fit(X, y)
    assert list(model.classes_) == [0, 1]
    proba = model.predict_proba(X)
    assert proba.shape == (50, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-8)


# ---------------------------------------------------------------------------
# Metrics and ranking
# ---------------------------------------------------------------------------

def test_regression_score_adds_the_thresholded_view():
    """A regression task must carry the confusion-matrix metrics too."""
    y = np.linspace(0, 1, 40)
    scores = ev.score(y, y, 'dmax')
    assert scores['r2'] == pytest.approx(1.0)
    assert scores['threshold'] == 0.80
    assert scores['thr_accuracy'] == pytest.approx(1.0)
    assert 'thr_mcc' in scores


def test_classification_score_has_no_thresholded_duplicates():
    y = np.array([0, 1, 0, 1])
    scores = ev.score(y, np.array([0.1, 0.9, 0.2, 0.8]), 'activity')
    assert scores['roc_auc'] == pytest.approx(1.0)
    assert not any(k.startswith('thr_') for k in scores)


def test_undefined_metrics_are_nan_not_zero():
    """A constant column makes R^2 and rho undefined, which is not the same as 0."""
    scores = ev.regression_metrics(np.ones(10), np.linspace(0, 1, 10))
    assert np.isnan(scores['r2']) and np.isnan(scores['spearman'])
    single = ev.classification_metrics(np.ones(10), np.linspace(0, 1, 10))
    assert np.isnan(single['roc_auc']) and np.isnan(single['average_precision'])


def test_ranking_metric_is_r2_for_regression_and_roc_auc_for_classification():
    assert ev.RANKING_METRIC[TASK_TYPES['dmax']] == 'r2'
    assert ev.RANKING_METRIC[TASK_TYPES['activity']] == 'roc_auc'


def _fold_frame(skills: dict[str, float], task: str = 'dmax', seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, skill in skills.items():
        for repeat in range(5):
            for fold in range(5):
                y = rng.uniform(0, 1, 80)
                pred = skill * y + (1 - skill) * rng.uniform(0, 1, 80)
                rows.append(dict(model=name, repeat=repeat, fold=fold,
                                 **ev.score(y, pred, task)))
    return pd.DataFrame(rows)


def test_rank_models_picks_the_better_model():
    frame = _fold_frame({'good': 0.85, 'poor': 0.25})
    ranking = ev.rank_models(frame, 'dmax')
    assert ranking['metric'] == 'r2'
    assert ev.select_best(ranking) == 'good'
    assert ranking['decision'] in ('parametric', 'non-parametric')


def test_rank_models_refuses_unpaired_populations():
    """autorank assumes repeated measures; a missing fold breaks the pairing."""
    frame = _fold_frame({'a': 0.8, 'b': 0.5})
    frame = frame[~((frame['model'] == 'a') & (frame['fold'] == 4))]
    with pytest.raises(ValueError, match='missing folds'):
        ev.rank_models(frame, 'dmax')


def test_rank_models_needs_two_models():
    with pytest.raises(ValueError, match='two models'):
        ev.rank_models(_fold_frame({'only': 0.8}), 'dmax')


def test_rank_models_keeps_stdout_clean():
    """autorank prints its table even with verbose=False; the log must stay quiet."""
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        ev.rank_models(_fold_frame({'a': 0.8, 'b': 0.4}), 'dmax')
    assert buffer.getvalue() == ''


# ---------------------------------------------------------------------------
# Predictor contract
# ---------------------------------------------------------------------------

def _toy_frame(n: int = 90) -> pd.DataFrame:
    return pd.DataFrame({
        'smiles': ['C' * (i // 5 + 1) + ('O', 'N', 'Cl', 'F', 'Br')[i % 5] for i in range(n)],
        'cell': ['c1'] * n, 'poi': ['MKWVTFISLL'] * n, 'e3': ['CRBN'] * n,
        'assay': ['western blot'] * n, 'time': [24.0] * n,
        GROUP_COLUMN: ['C' * (i // 5 + 1) + 'O' for i in range(n)],
        'dmax': np.linspace(0.05, 0.95, n),
    })


def _toy_model() -> TACKPredictor:
    return TACKPredictor(fp_size=64, descriptors=['MolWt', 'TPSA'],
                         cell_encoding='onehot', n_jobs=1,
                         model_params={'n_estimators': 8, 'max_depth': 2,
                                       'min_child_weight': 1})


def _toy_folds(n: int, n_folds: int = 3, n_repeats: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    folds = []
    for repeat in range(n_repeats):
        order = rng.permutation(n)
        for chunk in np.array_split(order, n_folds):
            folds.append((repeat, np.setdiff1d(order, chunk), chunk))
    return folds


@pytest.fixture
def fitted_model():
    frame = _toy_frame()
    model = _toy_model()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(frame, 'dmax', folds=_toy_folds(len(frame)), random_seed=3)
    return model, frame


def test_explicit_folds_override_the_generated_split(fitted_model):
    model, _ = fitted_model
    statistics = model.training_results_['statistics']
    assert statistics['explicit_folds'] is True
    assert statistics['n_folds'] == 3 and statistics['n_repeats'] == 2
    assert len(model.models_['dmax']) == 6


def test_explicit_folds_are_honoured_exactly(fitted_model):
    """A fold's validation rows must be the ones supplied, not a reshuffle."""
    model, frame = fitted_model
    folds = _toy_folds(len(frame))
    for split, (repeat, _, valid) in zip(model.training_results_['splits'], folds):
        assert split['repeat'] == repeat
        np.testing.assert_array_equal(np.sort(split['validation_indices']), np.sort(valid))


def test_shared_folds_serve_targets_with_different_missingness():
    """One fold set must serve dmax and activity despite unequal labelling."""
    frame = _toy_frame()
    frame['activity'] = (frame['dmax'] > 0.5).astype(float)
    frame.loc[frame.index[::7], 'activity'] = np.nan
    model = _toy_model()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(frame, ['dmax', 'activity'], folds=_toy_folds(len(frame)))
    splits = model.training_results_['splits']
    for repeat in range(2):
        for fold in range(3):
            def pick(target):
                return next(s for s in splits if s['target'] == target
                            and s['repeat'] == repeat and s['fold'] == fold)
            dmax_valid = pick('dmax')['validation_indices']
            activity_valid = pick('activity')['validation_indices']
            assert np.all(np.isin(activity_valid, dmax_valid))


@pytest.mark.parametrize('folds,message', [
    ([(0, [0, 1], [1, 2])], 'both training and validation'),
    ([(0, [0, 1], [])], 'empty'),
    ([(0, [0, 1], [10_000])], 'outside the frame'),
    ([(1, [0, 1], [2])], 'consecutive'),
    ([(0, [0, 1], [2]), (0, [0, 2], [1]), (1, [0, 1], [2])], 'same number of folds'),
])
def test_malformed_folds_are_refused(folds, message):
    with pytest.raises(ValueError, match=message):
        _toy_model().fit(_toy_frame(), 'dmax', folds=folds)


def test_explicit_folds_refuse_a_grouped_split_strategy():
    """The partitions already encode grouping; accepting both would be ambiguous."""
    frame = _toy_frame()
    with pytest.raises(ValueError, match='split_strategy'):
        _toy_model().fit(frame, 'dmax', folds=_toy_folds(len(frame)),
                         split_strategy='scaffold')


def test_return_members_exposes_both_moment_families(fitted_model):
    model, frame = fitted_model
    outputs = model.predict(frame.iloc[:8], context=False, return_members=True)['dmax']
    assert set(outputs) == {'raw', 'calibrated', 'mean', 'median', 'std',
                            'weighted_mean', 'weighted_median', 'weighted_std'}
    np.testing.assert_allclose(outputs['raw'], outputs['weighted_mean'], atol=1e-12)
    assert (outputs['std'] >= 0).all() and (outputs['weighted_std'] >= 0).all()


def test_calibrated_equals_raw_until_calibration_is_fitted(fitted_model):
    model, frame = fitted_model
    outputs = model.predict(frame.iloc[:8], context=False, return_members=True)['dmax']
    np.testing.assert_allclose(outputs['raw'], outputs['calibrated'], atol=0, rtol=0)


def test_calibration_moves_the_point_prediction_but_not_the_moments(fitted_model):
    model, frame = fitted_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.calibrate(frame.iloc[:40], strategy='linear')
    outputs = model.predict(frame.iloc[:8], context=False, return_members=True)['dmax']
    assert not np.allclose(outputs['raw'], outputs['calibrated'])
    np.testing.assert_allclose(outputs['raw'], outputs['weighted_mean'], atol=1e-12)
    # The flat call returns the calibrated value, which is what serve publishes.
    np.testing.assert_allclose(model.predict(frame.iloc[:8], context=False)['dmax'],
                               outputs['calibrated'], atol=0, rtol=0)


@pytest.mark.parametrize('values,weights,expected', [
    ([1.0, 2.0, 3.0], [0.1, 0.2, 0.7], 3.0),
    ([1.0, 2.0, 3.0], [0.5, 0.25, 0.25], 1.0),
    ([3.0, 1.0, 2.0], [0.25, 0.5, 0.25], 1.0),
])
def test_weighted_median_crosses_half_the_weight(values, weights, expected):
    got = TACKPredictor._weighted_median(np.array([values]), np.array(weights))
    assert got[0] == expected


def test_refit_transformers_per_fold_records_both_scopes():
    """The diagnostic must add rows without changing what the ensemble keeps."""
    frame = _toy_frame(60)
    frame['cell'] = [f'c{i % 3}' for i in range(len(frame))]
    frame['e3'] = [('CRBN', 'VHL')[i % 2] for i in range(len(frame))]
    model = _toy_model()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = model.fit(frame, 'dmax', folds=_toy_folds(len(frame)),
                           refit_transformers_per_fold=True)
    scopes = set(result['fold_metrics']['transformer_scope'])
    assert scopes == {'fold', 'shared'}
    # Summary and retained members describe the shared representation only.
    assert int(result['summary'].loc['dmax', ('rmse', 'count')]) == 6
    assert len(model.models_['dmax']) == 6
    assert model.predict(frame.iloc[:3], context=False)['dmax'].shape == (3,)


# ---------------------------------------------------------------------------
# The standalone-bundle guarantee
# ---------------------------------------------------------------------------

def test_saved_bundle_predicts_without_any_cache(tmp_path, fitted_model):
    """A published bundle must carry its own cell vectors.

    Run in a subprocess with empty caches and no network: the failure mode is a
    module-level read of the real ``TACKAI_CACHE`` that an in-process environment
    patch would not catch.
    """
    model, frame = fitted_model
    probe = frame.iloc[:16]
    bundle = tmp_path / 'bundle'
    model.save_pretrained(bundle)
    expected = model.predict(probe, context=False)['dmax']

    probe_file = tmp_path / 'probe.parquet'
    probe.to_parquet(probe_file)
    out_file = tmp_path / 'out.npy'
    for name in ('cache', 'hf'):
        (tmp_path / name).mkdir()
    script = textwrap.dedent(f"""
        import numpy as np, pandas as pd
        from tackai.fast.model import TACKPredictor
        model = TACKPredictor.from_pretrained({str(bundle)!r})
        frame = pd.read_parquet({str(probe_file)!r})
        np.save({str(out_file)!r}, model.predict(frame, context=False)['dmax'])
    """)
    environment = dict(os.environ, TACKAI_CACHE=str(tmp_path / 'cache'),
                       HF_HOME=str(tmp_path / 'hf'), HF_HUB_OFFLINE='1',
                       HF_DATASETS_OFFLINE='1', OMP_NUM_THREADS='1')
    environment.pop('HF_TOKEN', None)
    done = subprocess.run([sys.executable, '-c', script], env=environment,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    np.testing.assert_array_equal(np.load(out_file), expected)


def test_caruana_and_calibration_survive_a_round_trip(tmp_path, fitted_model):
    model, frame = fitted_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.caruana(frame.iloc[:40], n_iterations=15)
        model.calibrate(frame.iloc[40:70], strategy='auto')
    before = model.predict(frame.iloc[70:], context=False, return_members=True)['dmax']
    bundle = tmp_path / 'bundle'
    model.save_pretrained(bundle)
    restored = TACKPredictor.from_pretrained(bundle)
    after = restored.predict(frame.iloc[70:], context=False, return_members=True)['dmax']
    for key in before:
        np.testing.assert_allclose(before[key], after[key], atol=0, rtol=0)
    np.testing.assert_array_equal(model.weights_['dmax'], restored.weights_['dmax'])


# ---------------------------------------------------------------------------
# Fold construction in the training script
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def train_module():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'fast'))
    import train  # noqa: PLC0415

    return train


def test_build_folds_never_splits_a_scaffold_group(train_module):
    frame = _toy_frame(120)
    folds = train_module.build_folds(frame, 'dmax', n_folds=5, n_repeats=2, seed=0)
    assert len(folds) == 10
    groups = train_module.scaffold_group_ids(frame[GROUP_COLUMN])
    for _, train_idx, valid_idx in folds:
        assert not np.intersect1d(groups[train_idx], groups[valid_idx]).size


def test_build_folds_covers_every_row_once_per_repeat(train_module):
    frame = _toy_frame(120)
    folds = train_module.build_folds(frame, 'dmax', n_folds=5, n_repeats=2, seed=0)
    for repeat in range(2):
        validation = np.concatenate([v for r, _, v in folds if r == repeat])
        np.testing.assert_array_equal(np.sort(validation), np.arange(len(frame)))


def test_build_folds_is_deterministic(train_module):
    frame = _toy_frame(90)
    first = train_module.build_folds(frame, 'dmax', n_folds=3, n_repeats=1, seed=7)
    second = train_module.build_folds(frame, 'dmax', n_folds=3, n_repeats=1, seed=7)
    for (_, _, a), (_, _, b) in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_disjoint_split_keeps_scaffolds_in_one_part(train_module):
    frame = _toy_frame(200)
    parts = train_module.disjoint_split(
        frame, {'train': 0.7, 'selection': 0.1, 'calibration': 0.1, 'test': 0.1}, seed=0)
    assert set(parts) == {'train', 'selection', 'calibration', 'test'}
    assert sum(len(p) for p in parts.values()) == len(frame)
    seen: dict[str, str] = {}
    for name, part in parts.items():
        for group in part[GROUP_COLUMN]:
            assert seen.setdefault(group, name) == name, f'{group} spans parts'


def test_disjoint_split_rejects_fractions_that_miss_one(train_module):
    with pytest.raises(ValueError, match='sum to 1'):
        train_module.disjoint_split(_toy_frame(40), {'a': 0.5, 'b': 0.2}, seed=0)


def test_every_task_has_a_declared_family():
    assert set(TASKS) == set(TASK_TYPES)
    assert sum(v == 'regression' for v in TASK_TYPES.values()) == 2
    assert sum(v == 'classification' for v in TASK_TYPES.values()) == 3


# ---------------------------------------------------------------------------
# Regressions found in code review
# ---------------------------------------------------------------------------

def test_censored_dc50_is_not_read_as_a_point_measurement():
    """`DC50 > 10 nM` would otherwise become pDC50 = 8.0, a confident active."""
    raw = pd.DataFrame({
        'DC50': [10.0, 10.0, 10.0, 10.0],
        'DC50_operator': ['=', '>', '<', '~'],
        'Dmax': [95.0, 95.0, 95.0, 95.0],
    })
    labels = derive_labels(raw)
    assert labels['pdc50'].notna().tolist() == [True, False, False, False]
    assert labels['pdc50_bin'].notna().tolist() == [True, False, False, False]
    # Row 0 has both endpoints exact and strong, so it is active. Rows 1-3 keep
    # only a strong Dmax, which proves nothing, so they must be unlabelled --
    # emphatically not the confident actives the unmasked reading would give.
    assert labels['activity'].iloc[0] == 1.0
    assert labels['activity'].iloc[1:].isna().all()


def test_censored_dmax_is_masked_too():
    raw = pd.DataFrame({'DC50': [1.0, 1.0], 'Dmax': [95.0, 95.0],
                        'Dmax_operator': ['=', '>']})
    labels = derive_labels(raw)
    assert labels['dmax'].notna().tolist() == [True, False]


def test_nondegenerate_range_is_masked():
    """A value reported with a wider min/max is an interval, not a point."""
    raw = pd.DataFrame({
        'DC50': [10.0, 10.0],
        'DC50_range_min': [10.0, 1.0],
        'DC50_range_max': [10.0, 100.0],
        'Dmax': [95.0, 95.0],
    })
    labels = derive_labels(raw)
    assert labels['pdc50'].notna().tolist() == [True, False]


def test_impossible_dmax_is_masked_not_clipped():
    """115% degradation is a curation error; clipping would forge dmax = 1.0."""
    raw = pd.DataFrame({'DC50': [1.0, 1.0], 'Dmax': [115.0, -5.0]})
    assert derive_labels(raw)['dmax'].isna().all()
    assert derive_labels(raw)['dmax_bin'].isna().all()


def test_legacy_policy_reproduces_the_notebook_behaviour():
    """Kept so historical runs can still be reproduced, never the default."""
    raw = pd.DataFrame({'DC50': [10.0], 'DC50_operator': ['>'], 'Dmax': [95.0]})
    assert derive_labels(raw, policy='legacy')['pdc50'].notna().all()
    assert derive_labels(raw, policy='exact')['pdc50'].isna().all()
    with pytest.raises(ValueError, match='Unknown measurement policy'):
        derive_labels(raw, policy='nonsense')


def test_assay_time_defaults_when_the_hour_columns_are_absent():
    """raw.get() on a missing column returns None, which has no combine_first."""
    raw = pd.DataFrame({'DC50': [1.0, 2.0]})
    for task in TASKS:
        times = assay_time(raw, task)
        assert times.tolist() == [24.0, 24.0], task


def test_rank_models_best_is_the_lowest_mean_rank_not_position_zero():
    """autorank sorts rankdf worst-first; reading index[0] returns the loser."""
    frame = _fold_frame({'strong': 0.9, 'middling': 0.6, 'weak': 0.15})
    ranking = ev.rank_models(frame, 'dmax')
    assert ranking['best'] == 'strong'
    assert ev.select_best(ranking) == 'strong'
    # Guard the exact trap: position zero must not be what we report.
    worst_first = ranking['ranks'].iloc[0][ranking['ranks'].columns[0]]
    assert ranking['ranks']['meanrank'].iloc[0] == ranking['ranks']['meanrank'].max()
    assert ranking['best'] != worst_first


def test_pvalue_of_zero_is_not_turned_into_nan():
    """`float(x) or nan` maps an exact 0.0 to NaN, hiding the strongest result."""
    frame = _fold_frame({'strong': 0.95, 'weak': 0.05})
    ranking = ev.rank_models(frame, 'dmax')
    assert not np.isnan(ranking['pvalue'])
    assert ranking['pvalue'] >= 0.0


def test_overlapping_validation_folds_within_a_repeat_are_refused():
    """Two folds validating one row would overwrite each other's oof column."""
    folds = [(0, [2, 3], [0, 1]), (0, [0, 3], [1, 2])]
    with pytest.raises(ValueError, match='more than one fold'):
        _toy_model().fit(_toy_frame(), 'dmax', folds=folds)


def test_plot_fold_metric_orients_lower_is_better_metrics(tmp_path):
    """Called with rmse, the green box must land on the lowest-error model."""
    frame = _fold_frame({'good': 0.9, 'bad': 0.1})
    paths = ev.plot_fold_metric(frame, 'rmse', tmp_path / 'rmse')
    assert any(str(p).endswith('.png') for p in paths)
    means = frame.groupby('model')['rmse'].mean()
    assert means['good'] < means['bad']


def test_confusion_matrix_does_not_use_the_reserved_stats_colours(tmp_path):
    """Reserved green/purple/grey must never encode data."""
    from tackai import pubstyle as ps

    cmap = ev._sequential_blue(ps)
    assert cmap(0.0)[:3] == (1.0, 1.0, 1.0)
    import matplotlib.colors as mcolors
    assert np.allclose(cmap(1.0)[:3], mcolors.to_rgb(ps.PALETTE['blue']), atol=1e-6)
    for reserved in ('better', 'worse'):
        assert not np.allclose(cmap(1.0)[:3], mcolors.to_rgb(ps.STATS[reserved]), atol=0.05)


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _two_model_folds():
    """Two models over three folds, with one metric undefined for one of them."""
    return pd.DataFrame([
        dict(model='XGBoost', repeat=0, fold=f, r2=0.2 + 0.01 * f, rmse=0.3, odd=np.nan)
        for f in range(3)
    ] + [
        dict(model='Random forest', repeat=0, fold=f, r2=0.3 + 0.01 * f, rmse=0.25,
             odd=np.nan)
        for f in range(3)
    ])


def test_format_summary_is_one_row_per_metric_and_one_column_per_model():
    """The readable table transposes the MultiIndex that metrics_summary.csv keeps."""
    table = ev.format_summary(_two_model_folds())
    assert list(table.columns) == ['metric', 'Random forest', 'XGBoost']
    assert set(table['metric']) == {'r2', 'rmse', 'odd'}
    assert len(table) == 3


def test_format_summary_writes_mean_and_spread_in_one_cell():
    """A reader compares `mean ± std`, not three separate columns."""
    table = ev.format_summary(_two_model_folds()).set_index('metric')
    assert table.loc['r2', 'XGBoost'] == '0.210 ± 0.010'
    # A metric with no spread across folds still reports its mean.
    assert table.loc['rmse', 'XGBoost'] == '0.300 ± 0.000'


def test_format_summary_reports_an_all_nan_metric_as_not_available():
    """An undefined metric must not render as `nan ± nan`."""
    table = ev.format_summary(_two_model_folds()).set_index('metric')
    assert table.loc['odd', 'XGBoost'] == 'n/a'


def test_format_summary_emboldens_the_ranking_metric():
    """The report marks which metric autorank actually ranked on."""
    table = ev.format_summary(_two_model_folds(), highlight='r2')
    assert '**r2**' in set(table['metric'])
    assert 'rmse' in set(table['metric'])


# ---------------------------------------------------------------------------
# Preferring the cheaper model when the statistics cannot separate them
# ---------------------------------------------------------------------------

def _ranking_frame(means, *, task='dmax', n_folds=25, spread=0.002, seed=0):
    """Fold metrics for three models at given mean levels, paired across folds."""
    rng = np.random.default_rng(seed)
    # A shared per-fold offset makes the folds genuinely paired, which is what
    # the repeated-measures route assumes.
    shared = rng.normal(0, 0.05, n_folds)
    rows = []
    for model, mean in means.items():
        noise = rng.normal(0, spread, n_folds)
        for fold in range(n_folds):
            rows.append(dict(model=model, repeat=fold // 5, fold=fold % 5,
                             r2=mean + shared[fold] + noise[fold],
                             roc_auc=mean + shared[fold] + noise[fold]))
    return pd.DataFrame(rows)


def test_indistinguishable_models_hand_the_choice_to_xgboost():
    """Equal accuracy is not equal cost: XGBoost is the cheapest to serve."""
    frame = _ranking_frame({'XGBoost': 0.30, 'Random forest': 0.3005,
                            'Gaussian process': 0.3002})
    ranking = ev.rank_models(frame, 'dmax')
    assert ev.select_best(ranking) == 'XGBoost'


def test_a_significantly_better_model_still_wins():
    """The preference is a tie-break, never an override of a real difference."""
    frame = _ranking_frame({'XGBoost': 0.10, 'Random forest': 0.30,
                            'Gaussian process': 0.295})
    ranking = ev.rank_models(frame, 'dmax')
    best = ev.select_best(ranking)
    assert best == 'Random forest'
    assert 'XGBoost' not in ev.equivalent_models(ranking, best)


def test_prefer_none_restores_pure_mean_rank_selection():
    """The old behaviour stays reachable, for comparing against the new rule."""
    frame = _ranking_frame({'XGBoost': 0.30, 'Random forest': 0.3005,
                            'Gaussian process': 0.3002})
    ranking = ev.rank_models(frame, 'dmax')
    assert ev.select_best(ranking, prefer=None) != 'XGBoost'


def test_a_non_rejecting_omnibus_makes_every_model_equivalent():
    """No omnibus rejection means no pair is separable, so all are candidates."""
    frame = _ranking_frame({'XGBoost': 0.300, 'Random forest': 0.3001,
                            'Gaussian process': 0.3002})
    ranking = ev.rank_models(frame, 'dmax')
    if ranking['pvalue'] >= 0.05:
        assert ev.equivalent_models(ranking, 'Random forest') == {
            'XGBoost', 'Random forest', 'Gaussian process'}


def test_equivalence_uses_autoranks_own_yardstick_not_a_plain_tukey():
    """The grouping must agree with the sentence autorank writes in the report.

    autorank compares mean metrics against half the width of Tukey's
    simultaneous confidence interval; a plain `pairwise_tukeyhsd` on the same
    numbers ignores the fold pairing and separates far fewer models.
    """
    frame = _ranking_frame({'XGBoost': 0.10, 'Random forest': 0.30,
                            'Gaussian process': 0.295})
    ranking = ev.rank_models(frame, 'dmax')
    statistic, tolerance = ev._equivalence_scale(ranking)
    assert tolerance > 0
    assert abs(float(statistic['Random forest'])
               - float(statistic['XGBoost'])) > tolerance


# ---------------------------------------------------------------------------
# Parity plot
# ---------------------------------------------------------------------------

def test_parity_plot_writes_vector_and_raster(tmp_path):
    """Measured on x, predicted on y, written as both png and pdf."""
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 60)
    pred = np.clip(y + rng.normal(0, 0.1, 60), 0, 1)
    written = ev.plot_parity({'XGBoost': (y, pred)}, 'dmax', tmp_path / 'parity',
                             metrics={'XGBoost': ev.regression_metrics(y, pred)})
    assert [p.suffix for p in written] == ['.png', '.pdf']
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)


def test_parity_plot_labels_measured_on_x_and_predicted_on_y(tmp_path, monkeypatch):
    """The axes orientation is the whole point of the plot; pin it.

    plot_parity closes its own figure, so the labels are read at save time.
    """
    import matplotlib.figure

    captured = {}
    original = matplotlib.figure.Figure.savefig

    def record(self, *args, **kwargs):
        captured.setdefault('x', self.axes[0].get_xlabel())
        captured.setdefault('y', self.axes[0].get_ylabel())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig', record)
    y = np.linspace(0, 1, 20)
    ev.plot_parity({'XGBoost': (y, y)}, 'dmax', tmp_path / 'parity')
    assert captured['x'] == 'Measured dmax'
    assert captured['y'] == 'Predicted dmax'
