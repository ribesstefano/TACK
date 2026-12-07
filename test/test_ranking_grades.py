"""Relevance grades and the ranking config (TDD spec for tackai.ranking.grades/config).

Operators follow the v6 convention: normalised strings, "=" when absent. DC50 ">X" and
Dmax "<X" are *adverse* bounds (the compound is at most as active as recorded); DC50 "<X"
and Dmax ">X" are *favourable* bounds.
"""
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tackai.ranking.config import RankingConfig
from tackai.ranking.grades import relevance_grades


def frame(**cols):
    n = max(len(v) for v in cols.values())
    base = dict(pDC50=[np.nan] * n, DC50_operator=["="] * n,
                Dmax=[np.nan] * n, Dmax_operator=["="] * n, activity=[np.nan] * n)
    base.update(cols)
    return pd.DataFrame(base)


class TestConfig(unittest.TestCase):
    def test_defaults_match_the_spec(self):
        cfg = RankingConfig()
        assert cfg.objective == "rank:pairwise"
        assert cfg.group_weight == "inv_sqrt_pairs"
        assert cfg.fallback_merge is False, "fallback merging must default to off"
        assert cfg.censored_adverse == "lowest"
        assert cfg.paper_fallback == "reference"

    def test_yaml_roundtrip_and_stable_hash(self):
        cfg = dataclasses.replace(RankingConfig(), fallback_merge=True, pdc50_edges=(5.5, 6.5, 7.5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.yaml"
            path.write_text(cfg.to_yaml())
            loaded = RankingConfig.from_yaml(path)
        assert loaded == cfg
        assert loaded.sha256() == cfg.sha256()
        assert RankingConfig().sha256() != cfg.sha256()

    def test_shipped_yaml_is_the_frozen_config_and_matches_the_defaults(self):
        path = Path(__file__).resolve().parents[1] / "configs/ranking/fast_tack_v7.yaml"
        assert RankingConfig.from_yaml(path) == RankingConfig(), "YAML and dataclass defaults have drifted"

    def test_rejects_unknown_or_invalid_values(self):
        with self.assertRaises(ValueError):
            RankingConfig.from_dict({"not_a_field": 1})
        with self.assertRaises(ValueError):
            RankingConfig(objective="rank:map")
        with self.assertRaises(ValueError):
            RankingConfig(censored_adverse="ignore")
        with self.assertRaises(ValueError):
            RankingConfig(pdc50_edges=(7.0, 6.0, 8.0))  # must be increasing


class TestPdc50Grades(unittest.TestCase):
    def setUp(self):
        self.cfg = RankingConfig()

    def grade(self, cfg=None, **cols):
        return relevance_grades(frame(**cols), "pdc50", cfg or self.cfg).to_numpy()

    def test_potency_bins_are_inclusive_at_the_lower_edge(self):
        out = self.grade(pDC50=[8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.9], Dmax=[90.0] * 9)
        np.testing.assert_array_equal(out, [4, 4, 3, 3, 2, 2, 1, 1, 0])

    def test_weak_dmax_demotes_one_grade_but_not_below_one(self):
        out = self.grade(pDC50=[8.5, 5.5, 8.5, 8.5], Dmax=[40.0, 40.0, 50.0, 49.99])
        np.testing.assert_array_equal(out, [3, 1, 4, 3])

    def test_very_low_dmax_is_inactive_whatever_the_potency(self):
        out = self.grade(pDC50=[8.5, 8.5], Dmax=[10.0, 19.99])
        np.testing.assert_array_equal(out, [0, 0])

    def test_dmax_bounds_only_act_when_they_certify_the_condition(self):
        out = self.grade(pDC50=[8.5] * 6, Dmax=[40.0, 60.0, 30.0, 50.0, 50.0, 10.0],
                         Dmax_operator=["<", "<", ">", "<=", "<", "<"])
        # "<40" certifies <50 -> demote; "<60" cannot; ">30" cannot; "<=50" may equal 50;
        # "<50" certifies <50; "<10" certifies <20 -> inactive.
        np.testing.assert_array_equal(out, [3, 4, 4, 4, 3, 0])

    def test_adverse_dc50_bound_follows_the_flag(self):
        cols = dict(pDC50=[5.0, 6.5], DC50_operator=[">", ">="])
        np.testing.assert_array_equal(self.grade(**cols), [0, 0])
        out = self.grade(dataclasses.replace(self.cfg, censored_adverse="exclude"), **cols)
        assert np.isnan(out).all()

    def test_favourable_dc50_bound_follows_the_flag(self):
        cols = dict(pDC50=[8.0, 7.0], DC50_operator=["<", "<="], Dmax=[90.0, 90.0])
        np.testing.assert_array_equal(self.grade(**cols), [4, 3])
        out = self.grade(dataclasses.replace(self.cfg, censored_favourable="exclude"), **cols)
        assert np.isnan(out).all()

    def test_missing_dc50_is_inactive_only_when_dmax_says_so(self):
        out = self.grade(Dmax=[5.0, 90.0, 90.0, np.nan], Dmax_operator=["=", "=", ">", "="])
        assert out[0] == 0 and np.isnan(out[1:]).all()

    def test_grades_are_non_negative_integers_or_nan(self):
        rng = np.random.default_rng(0)
        n = 300
        df = frame(pDC50=rng.uniform(3, 11, n), Dmax=rng.uniform(-10, 110, n),
                   DC50_operator=rng.choice(["=", "~", ">", "<", ">=", "<="], n),
                   Dmax_operator=rng.choice(["=", "~", ">", "<", ">=", "<="], n))
        out = relevance_grades(df, "pdc50", self.cfg)
        finite = out.dropna()
        assert (finite >= 0).all() and (finite == finite.round()).all()


class TestDmaxAndActivityGrades(unittest.TestCase):
    def test_dmax_bins(self):
        cfg = RankingConfig()
        out = relevance_grades(frame(Dmax=[10.0, 20.0, 49.9, 50.0, 79.0, 80.0, 100.0, np.nan]),
                               "dmax", cfg).to_numpy()
        np.testing.assert_array_equal(out[:-1], [0, 1, 1, 2, 2, 3, 3])
        assert np.isnan(out[-1])

    def test_dmax_bounds_follow_the_flags(self):
        cfg = RankingConfig()
        cols = dict(Dmax=[30.0, 85.0], Dmax_operator=["<", ">"])
        np.testing.assert_array_equal(relevance_grades(frame(**cols), "dmax", cfg), [0, 3])
        ex = dataclasses.replace(cfg, censored_adverse="exclude", censored_favourable="exclude")
        assert relevance_grades(frame(**cols), "dmax", ex).isna().all()

    def test_activity_is_the_v6_binary_label_passthrough(self):
        out = relevance_grades(frame(activity=[0.0, 1.0, np.nan]), "activity", RankingConfig())
        assert out.iloc[0] == 0 and out.iloc[1] == 1 and np.isnan(out.iloc[2])

    def test_unknown_task_is_an_error(self):
        with self.assertRaises(ValueError):
            relevance_grades(frame(Dmax=[1.0]), "auc", RankingConfig())


if __name__ == "__main__":
    unittest.main()
