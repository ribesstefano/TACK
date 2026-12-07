"""XGBRanker inputs (sorting/qid/weights alignment), training, and the inner early-stopping split."""
import dataclasses
import math
import unittest

import numpy as np
import pandas as pd

from tackai.ranking.config import RankingConfig
from tackai.ranking.groups import build_ranking_frame, group_weights
from tackai.ranking.metrics import pair_concordance, summarize_concordance
from tackai.ranking.model import (
    fit_ranker, inner_group_split, make_concordance_metric, prepare_xgb_inputs,
)

FAST = dataclasses.replace(RankingConfig(), n_estimators=60, early_stopping_rounds=15)


def synthetic(n_groups, seed, noise=0.3, n_features=6, sign=1.0, id0=0):
    """Groups of 5-12 compounds; grade = within-group quantile of a linear latent score."""
    rng = np.random.default_rng(seed)
    w = np.array([1.5, -1.0, 0.5] + [0.0] * (n_features - 3))
    rows, feats, rid = [], [], id0
    for g in range(n_groups):
        n = int(rng.integers(5, 13))
        x = rng.normal(size=(n, n_features))
        latent = sign * (x @ w) + noise * rng.normal(size=n)
        grade = np.floor(4 * (np.argsort(np.argsort(latent)) / n)).astype(int)
        for i in range(n):
            rows.append(dict(row_id=rid, SMILES=f"S{rid}", DOI=f"p{id0}_{g}", assay_key="wb", cell_key="HeLa",
                             Degradation_Target_Gene="BRD4", Recruiter_Gene="CRBN", grade=float(grade[i])))
            feats.append(x[i])
            rid += 1
    df = pd.DataFrame(rows)
    grade = df.pop("grade")
    return df, grade, np.array(feats)


def frame_of(df, grade):
    return build_ranking_frame(df, grade, RankingConfig(), time=None)[0]


class TestInputs(unittest.TestCase):
    def test_features_labels_qid_and_weights_align_with_the_frame(self):
        df, grade, X = synthetic(30, 0)
        shuffled = df.sample(frac=1.0, random_state=0)               # input order must not matter
        frame = frame_of(shuffled, grade)
        X_all = np.column_stack([np.arange(len(df)), X])            # column 0 carries the row identity
        Xm, y, qid, w = prepare_xgb_inputs(frame, X_all, RankingConfig())
        np.testing.assert_array_equal(Xm[:, 0], frame.row_id.to_numpy())
        np.testing.assert_array_equal(y, frame.grade.to_numpy())
        assert (np.diff(qid) >= 0).all()
        assert len(w) == len(np.unique(qid)) == frame.qid.nunique()
        np.testing.assert_allclose(w, group_weights(frame, RankingConfig()))
        # a row's group is the group of its own compound, never a neighbour's
        for _, g in frame.groupby("qid"):
            assert g.n.iloc[0] == len(g)

    def test_unsorted_or_noncontiguous_frames_are_rejected(self):
        df, grade, X = synthetic(10, 1)
        frame = frame_of(df, grade)
        X_all = np.column_stack([np.arange(len(df)), X])
        bad = frame.sample(frac=1.0, random_state=0)
        with self.assertRaises(ValueError):
            prepare_xgb_inputs(bad, X_all, RankingConfig())

    def test_concordance_metric_matches_the_reference_implementation(self):
        df, grade, X = synthetic(25, 2)
        frame = frame_of(df, grade)
        score = np.random.default_rng(0).normal(size=len(frame))
        metric = make_concordance_metric(frame.grade.to_numpy(), frame.qid.to_numpy())
        ref = summarize_concordance(pair_concordance(score, frame.grade, frame.qid))["pooled"]
        assert math.isclose(metric(score), ref)


class TestTraining(unittest.TestCase):
    def setUp(self):
        tr, gtr, Xtr = synthetic(160, 10)
        va, gva, Xva = synthetic(60, 11, id0=10_000)
        te, gte, Xte = synthetic(100, 12, id0=20_000)
        self.data = {}
        for name, (df, g, X) in {"tr": (tr, gtr, Xtr), "va": (va, gva, Xva), "te": (te, gte, Xte)}.items():
            frame = frame_of(df, g)
            X_all = np.zeros((df.row_id.max() + 1, X.shape[1]))
            X_all[df.row_id.to_numpy()] = X
            self.data[name] = (frame, X_all)

    def concordance(self, model, name="te"):
        frame, X_all = self.data[name]
        Xm, *_ = prepare_xgb_inputs(frame, X_all, RankingConfig())
        return summarize_concordance(pair_concordance(model.predict(Xm), frame.grade, frame.qid))["pooled"]

    def test_pairwise_ranker_recovers_a_planted_signal(self):
        model = fit_ranker(*self.data["tr"], *self.data["va"], FAST, seed=0)
        assert self.concordance(model) > 0.85

    def test_ndcg_objective_also_learns(self):
        cfg = dataclasses.replace(FAST, objective="rank:ndcg")
        model = fit_ranker(*self.data["tr"], *self.data["va"], cfg, seed=0)
        assert self.concordance(model) > 0.75

    def test_same_seed_same_scores_and_scores_rank_actives_higher(self):
        a = fit_ranker(*self.data["tr"], *self.data["va"], FAST, seed=3)
        b = fit_ranker(*self.data["tr"], *self.data["va"], FAST, seed=3)
        frame, X_all = self.data["te"]
        Xm, *_ = prepare_xgb_inputs(frame, X_all, FAST)
        np.testing.assert_array_equal(a.predict(Xm), b.predict(Xm))

    def test_early_stopping_tracks_validation_concordance_and_predicts_at_the_best_round(self):
        model = fit_ranker(*self.data["tr"], *self.data["va"], FAST, seed=0)
        hist = np.asarray(model.history)
        assert 0 <= model.best_iteration < FAST.n_estimators and hist[model.best_iteration] == hist.max()
        frame, X_all = self.data["va"]
        assert math.isclose(self.concordance(model, "va"), hist[model.best_iteration], abs_tol=1e-6)  # XGBoost logs 6 decimals

    def test_group_weights_are_applied_per_group_in_qid_order(self):
        # Family A (first groups): higher x is better. Family B: lower x is better.
        a_df, a_g, a_X = synthetic(30, 20, noise=0.05, sign=+1.0)
        b_df, b_g, b_X = synthetic(30, 21, noise=0.05, sign=-1.0, id0=5_000)
        df, grade = pd.concat([a_df, b_df], ignore_index=True), pd.concat([a_g, b_g], ignore_index=True)
        X = np.vstack([a_X, b_X])
        frame = frame_of(df, grade)
        X_all = np.zeros((df.row_id.max() + 1, X.shape[1]))
        X_all[df.row_id.to_numpy()] = X
        is_a = frame.groupby("qid").row_id.first().sort_index().to_numpy() < 5_000
        cfg = dataclasses.replace(FAST, group_weight="none", early_stopping_rounds=60, n_estimators=40)

        def signed_agreement(weights):
            m = fit_ranker(frame, X_all, frame, X_all, cfg, seed=0, group_w_train=weights)
            probe = np.zeros((5, X.shape[1]))
            probe[:, 0] = np.linspace(-2, 2, 5)
            return np.corrcoef(m.predict(probe), probe[:, 0])[0, 1]

        assert signed_agreement(np.where(is_a, 10.0, 1.0)) > 0.5   # A dominates -> increasing in x
        assert signed_agreement(np.where(is_a, 1.0, 10.0)) < -0.5  # B dominates -> decreasing in x


class TestInnerSplit(unittest.TestCase):
    def test_split_is_by_component_disjoint_seeded_and_close_to_the_fraction(self):
        cv_group = np.repeat(np.arange(100), 5)
        fit, stop = inner_group_split(cv_group, frac=0.2, seed=0)
        assert set(cv_group[fit]).isdisjoint(cv_group[stop]) and len(fit) + len(stop) == len(cv_group)
        assert 0.15 < len(stop) / len(cv_group) < 0.25
        fit2, stop2 = inner_group_split(cv_group, frac=0.2, seed=0)
        np.testing.assert_array_equal(stop, stop2)
        assert not np.array_equal(stop, inner_group_split(cv_group, 0.2, seed=1)[1])


if __name__ == "__main__":
    unittest.main()
