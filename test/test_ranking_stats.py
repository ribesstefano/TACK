"""Baseline scorers and the Friedman + Wilcoxon (BH) comparison protocol."""
import math
import unittest

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from tackai.ranking.baselines import (
    descriptor_sign, member_scores, mol_descriptors, random_scores,
)
from tackai.ranking.metrics import pair_concordance
from tackai.ranking.stats import (
    benjamini_hochberg, concordance_matrix, friedman_wilcoxon, min_wilcoxon_p,
)


class TestBaselines(unittest.TestCase):
    def test_member_scores_average_replicates_and_require_every_member(self):
        frame = pd.DataFrame({"row_id": [5, 7], "members": [[5, 6], [7]]})
        by_row = pd.Series({5: 1.0, 6: 3.0, 7: 10.0})
        np.testing.assert_allclose(member_scores(frame, by_row), [2.0, 10.0])
        with self.assertRaises(KeyError):
            member_scores(frame, by_row.drop(6))

    def test_random_scores_are_seeded_and_differ_between_seeds(self):
        assert np.array_equal(random_scores(50, 1), random_scores(50, 1))
        assert not np.array_equal(random_scores(50, 1), random_scores(50, 2))

    def test_descriptors_match_known_values(self):
        d = mol_descriptors(["CCO", "c1ccccc1"])
        assert math.isclose(d.loc[0, "mol_weight"], 46.069, abs_tol=1e-3)
        assert math.isclose(d.loc[1, "mol_weight"], 78.114, abs_tol=1e-3)
        assert d.loc[1, "logp"] > d.loc[0, "logp"]
        with self.assertRaises(ValueError):
            mol_descriptors(["not a smiles ((("])

    def test_descriptor_direction_is_fitted_on_training_groups_only(self):
        grade = np.tile([0, 1, 2, 3], 10)
        qid = np.repeat(np.arange(10), 4)
        assert descriptor_sign(grade * 1.0, grade, qid) == 1
        assert descriptor_sign(-grade * 1.0, grade, qid) == -1


class TestStats(unittest.TestCase):
    def test_benjamini_hochberg_matches_statsmodels(self):
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.74, 0.9])
        np.testing.assert_allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])
        np.testing.assert_allclose(benjamini_hochberg(np.array([0.5])), [0.5])

    def test_friedman_wilcoxon_flags_a_real_gap_and_not_a_null_one(self):
        rng = np.random.default_rng(0)
        blocks = 80
        base = rng.uniform(0.3, 0.7, blocks)
        values = pd.DataFrame({"ranker": np.clip(base + 0.15 + rng.normal(0, .05, blocks), 0, 1),
                               "worse": base, "same": base + rng.normal(0, .001, blocks),
                               "noise": rng.uniform(0.3, 0.7, blocks)})
        out = friedman_wilcoxon(values, reference="ranker")
        assert out["friedman_p"] < 1e-6
        t = out["table"].set_index("model")
        assert t.loc["worse", "p_bh"] < 1e-6 and t.loc["worse", "mean_diff"] > 0.1
        assert t.loc["worse", "frac_ref_wins"] > 0.9
        assert (t["p_bh"] >= t["wilcoxon_p"] - 1e-15).all()          # BH never lowers a p-value

    def test_identical_columns_give_p_of_one_and_two_models_skip_friedman(self):
        v = pd.DataFrame({"a": [0.5, 0.6, 0.7, 0.8], "b": [0.5, 0.6, 0.7, 0.8]})
        out = friedman_wilcoxon(v, reference="a")
        assert out["table"].set_index("model").loc["b", "wilcoxon_p"] == 1.0 and math.isnan(out["friedman_p"])

    def test_five_fold_blocks_cannot_reach_conventional_significance(self):
        assert min_wilcoxon_p(5) == 2 / 2 ** 5 == 0.0625
        v = pd.DataFrame({"a": np.arange(5) + 10.0, "b": np.arange(5) * 1.0})   # a beats b in every block
        t = friedman_wilcoxon(v, reference="a")["table"].set_index("model")
        assert math.isclose(t.loc["b", "wilcoxon_p"], 0.0625) and t.loc["b", "min_possible_p"] == 0.0625

    def test_concordance_matrix_aligns_groups_and_drops_pairless_ones(self):
        mk = lambda c: pd.DataFrame({"group_id": ["g1", "g2", "g3"], "n_pairs": [4, 0, 2],
                                     "concordant": c})
        m = concordance_matrix({"a": mk([4.0, 0.0, 1.0]), "b": mk([2.0, 0.0, 2.0])})
        assert list(m.index) == ["g1", "g3"]
        np.testing.assert_allclose(m["a"], [1.0, 0.5]); np.testing.assert_allclose(m["b"], [0.5, 1.0])
        bad = mk([1, 1, 1]).assign(group_id=["g1", "g2", "zz"])
        with self.assertRaises(ValueError):
            concordance_matrix({"a": mk([4.0, 0.0, 1.0]), "b": bad})


if __name__ == "__main__":
    unittest.main()
