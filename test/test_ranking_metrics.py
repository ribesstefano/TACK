"""Pairwise concordance and secondary metrics, checked against independent brute force."""
import dataclasses
import itertools
import math
import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from tackai.ranking.config import RankingConfig
from tackai.ranking.metrics import (
    cluster_bootstrap, group_spearman, ndcg_at_k, pair_concordance, paired_cluster_bootstrap,
    per_group_metrics, summarize_concordance, topk_enrichment,
)


def brute(score, grade, qid, pdc50=None, delta=None):
    """Independent O(n^2) double loop: (concordant, pairs) per group."""
    out = {}
    for g in sorted(set(qid)):
        idx = [i for i in range(len(qid)) if qid[i] == g]
        conc = pairs = 0.0
        for i, j in itertools.combinations(idx, 2):
            if grade[i] == grade[j]:
                continue
            if delta is not None:
                if not (np.isfinite(pdc50[i]) and np.isfinite(pdc50[j]) and abs(pdc50[i] - pdc50[j]) > delta):
                    continue
            hi, lo = (i, j) if grade[i] > grade[j] else (j, i)
            pairs += 1
            conc += 1.0 if score[hi] > score[lo] else 0.5 if score[hi] == score[lo] else 0.0
        out[g] = (conc, pairs)
    return out


class TestConcordance(unittest.TestCase):
    def test_toy_example_with_ties_and_equal_grades(self):
        score = np.array([3, 2, 1, 1, 1, 1, 0, 5, 1], float)
        grade = np.array([2, 1, 0, 0, 1, 2, 1, 1, 0])
        qid = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        got = pair_concordance(score, grade, qid).set_index("qid")
        # group 0: 3 pairs, all concordant; group 1: 3 pairs, all tied -> 1.5;
        # group 2: grades 1,1,0 -> 2 informative pairs; (0 vs 1): discordant, (5 vs 1): concordant
        assert got.loc[0, ["n_pairs", "concordant"]].tolist() == [3, 3.0]
        assert got.loc[1, ["n_pairs", "concordant"]].tolist() == [3, 1.5]
        assert got.loc[2, ["n_pairs", "concordant"]].tolist() == [2, 1.0]
        s = summarize_concordance(got.reset_index())
        assert math.isclose(s["pooled"], 5.5 / 8) and math.isclose(s["macro"], np.mean([1.0, 0.5, 0.5]))

    def test_matches_brute_force_on_random_tied_data(self):
        rng = np.random.default_rng(0)
        n = 400
        qid = np.sort(rng.integers(0, 25, n))
        grade = rng.integers(0, 5, n)
        score = rng.integers(0, 6, n).astype(float)  # heavy ties
        got = pair_concordance(score, grade, qid).set_index("qid")
        ref = brute(score, grade, qid)
        for g, (c, p) in ref.items():
            assert got.loc[g, "n_pairs"] == p and math.isclose(got.loc[g, "concordant"], c), g

    def test_delta_restriction_matches_brute_force_and_ignores_missing_or_bound_pdc50(self):
        rng = np.random.default_rng(1)
        n = 300
        qid = np.sort(rng.integers(0, 12, n))
        grade = rng.integers(0, 4, n)
        score = rng.normal(size=n)
        pdc50 = rng.uniform(5, 9, n)
        pdc50[rng.random(n) < 0.3] = np.nan
        got = pair_concordance(score, grade, qid, pdc50=pdc50, delta=0.5).set_index("qid")
        ref = brute(score, grade, qid, pdc50, 0.5)
        for g, (c, p) in ref.items():
            assert got.loc[g, "n_pairs_delta"] == p and math.isclose(got.loc[g, "concordant_delta"], c), g

    def test_perfect_and_reversed_scores(self):
        grade = np.repeat([[0, 1, 2, 3]], 6, axis=0).ravel()
        qid = np.repeat(np.arange(6), 4)
        perfect = pair_concordance(grade.astype(float), grade, qid)
        reverse = pair_concordance(-grade.astype(float), grade, qid)
        assert summarize_concordance(perfect)["pooled"] == 1.0
        assert summarize_concordance(reverse)["pooled"] == 0.0

    def test_unsorted_qid_is_handled_by_group_not_by_position(self):
        score, grade = np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 0, 0, 1])
        qid = np.array([0, 1, 0, 1])  # interleaved
        got = pair_concordance(score, grade, qid).set_index("qid")
        assert got.loc[0, "concordant"] == 1.0 and got.loc[1, "concordant"] == 0.0


class TestSecondaryMetrics(unittest.TestCase):
    def test_ndcg_hand_computed(self):
        # order by score: grades 2, 3, 0  -> DCG = 2 + 3/log2(3);  ideal 3, 2, 0
        got = ndcg_at_k(np.array([0.9, 0.5, 0.1]), np.array([2, 3, 0]), k=3)
        ideal = 3 + 2 / math.log2(3)
        assert math.isclose(got, (2 + 3 / math.log2(3)) / ideal)

    def test_ndcg_matches_sklearn_including_ties(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            n = int(rng.integers(5, 15))
            grade, score = rng.integers(0, 5, n), rng.integers(0, 4, n).astype(float)
            if grade.max() == 0:
                continue
            for k in (3, 5):
                ref = ndcg_score(grade[None], score[None], k=k, ignore_ties=False)
                assert math.isclose(ndcg_at_k(score, grade, k), ref, abs_tol=1e-12), (grade, score, k)

    def test_spearman_matches_scipy_and_constant_scores_give_zero(self):
        rng = np.random.default_rng(3)
        score, grade = rng.normal(size=12), rng.integers(0, 4, 12)
        assert math.isclose(group_spearman(score, grade), spearmanr(score, grade).statistic)
        assert group_spearman(np.ones(6), np.array([0, 1, 2, 0, 1, 2])) == 0.0

    def test_topk_enrichment_counts_hits_and_splits_ties_fractionally(self):
        score = np.arange(25, dtype=float)
        active = np.zeros(25, bool)
        active[[24, 23, 0]] = True                       # k = ceil(2.5) = 3 -> top-3 hits 2
        r = topk_enrichment(score, active, frac=0.10)
        assert r["k"] == 3 and r["hits"] == 2 and r["n_active"] == 3
        assert math.isclose(r["enrichment"], (2 / 3) / (3 / 25))
        tied = topk_enrichment(np.zeros(10), np.array([1, 1, 1] + [0] * 7, bool), frac=0.10)
        assert tied["k"] == 1 and math.isclose(tied["hits"], 0.3) and math.isclose(tied["enrichment"], 1.0)

    def test_topk_enrichment_undefined_without_both_classes(self):
        assert np.isnan(topk_enrichment(np.arange(10.0), np.zeros(10, bool), 0.1)["enrichment"])
        assert np.isnan(topk_enrichment(np.arange(10.0), np.ones(10, bool), 0.1)["enrichment"])

    def test_per_group_metrics_restricts_secondary_metrics_to_groups_of_five_or_more(self):
        cfg = RankingConfig()
        frame = pd.DataFrame({
            "qid": [0] * 3 + [1] * 6, "group_id": ["a"] * 3 + ["b"] * 6,
            "grade": [0, 1, 2, 0, 1, 2, 3, 0, 3], "pdc50": np.nan, "n": [3] * 3 + [6] * 6,
            "gene": "X", "assay": "wb", "paper_source": "doi", "n_pairs": [3] * 3 + [13] * 6})
        pg = per_group_metrics(frame, np.arange(9, dtype=float), cfg, task="pdc50")
        small, large = pg.set_index("qid").loc[0], pg.set_index("qid").loc[1]
        assert np.isnan(small.ndcg) and np.isnan(small.spearman) and np.isnan(small.enrichment)
        assert np.isfinite(large.ndcg) and np.isfinite(large.spearman)
        assert small.n_pairs == 3 and small.concordant == 3


class TestBootstrap(unittest.TestCase):
    def table(self, ratios, pairs=50):
        ratios = np.asarray(ratios, float)
        return pd.DataFrame({"qid": np.arange(len(ratios)), "n_pairs": pairs,
                             "concordant": ratios * pairs})

    def test_resamples_groups_not_pairs(self):
        t = self.table([1.0] * 10 + [0.0] * 10)  # 1000 pairs, but only 20 independent groups
        ci = cluster_bootstrap(t, n_boot=2000, seed=0)
        assert ci["pooled"] == 0.5 and ci["pooled_hi"] - ci["pooled_lo"] > 0.3
        # a pair-level bootstrap would give roughly +-0.03; the group-level one must be far wider

    def test_seeded_and_contains_the_estimate(self):
        t = self.table(np.random.default_rng(0).uniform(0.3, 0.9, 60))
        a, b = cluster_bootstrap(t, 500, seed=7), cluster_bootstrap(t, 500, seed=7)
        assert a == b and a["pooled_lo"] <= a["pooled"] <= a["pooled_hi"]
        assert a["macro_lo"] <= a["macro"] <= a["macro_hi"]

    def test_paired_difference_is_zero_for_identical_models_and_positive_for_a_better_one(self):
        base = np.random.default_rng(1).uniform(0.4, 0.7, 80)
        same = paired_cluster_bootstrap(self.table(base), self.table(base), n_boot=500, seed=0)
        assert same["pooled_diff"] == 0 and same["pooled_lo"] == same["pooled_hi"] == 0
        better = paired_cluster_bootstrap(self.table(base + 0.2), self.table(base), n_boot=500, seed=0)
        assert better["pooled_lo"] > 0 and better["p_value"] < 0.01

    def test_paired_bootstrap_requires_identical_groups(self):
        a, b = self.table([0.5, 0.6]), self.table([0.5, 0.6]).assign(qid=[0, 5])
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(a, b, n_boot=10, seed=0)


if __name__ == "__main__":
    unittest.main()
