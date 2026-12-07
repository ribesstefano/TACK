"""Stratified summaries and leave-one-stratum-out differences (so one target can't hide)."""
import math
import unittest

import numpy as np
import pandas as pd

from tackai.ranking.metrics import cluster_bootstrap_mean
from tackai.ranking.sensitivity import leave_one_out, stratum_table


def per_group(rows):
    """rows: (model, group_id, gene, assay, pairs, concordant)."""
    cols = ["model", "group_id", "gene", "assay", "n_pairs", "concordant"]
    df = pd.DataFrame(rows, columns=cols)
    df["n_pairs_delta"], df["concordant_delta"] = df.n_pairs, df.concordant
    return df


class TestStratified(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(12):  # 4 groups per target X, Y, Z; ranker great only on X
            gene = "XYZ"[i % 3]
            rows.append(("rank", f"g{i}", gene, "wb", 10, 10.0 if gene == "X" else 5.0))
            rows.append(("base", f"g{i}", gene, "wb", 10, 5.0))
        self.pg = per_group(rows)

    def test_stratum_table_reports_each_stratum_for_each_model(self):
        t = stratum_table(self.pg, by=["gene"], n_boot=200, seed=0).set_index(["gene", "model"])
        assert t.loc[("X", "rank"), "pooled"] == 1.0 and t.loc[("Y", "rank"), "pooled"] == 0.5
        assert t.loc[("X", "base"), "n_groups"] == 4 and t.loc[("X", "base"), "n_pairs"] == 40
        assert {"pooled_lo", "pooled_hi", "macro"} <= set(t.columns)

    def test_leave_one_out_exposes_a_gain_driven_by_one_stratum(self):
        loo = leave_one_out(self.pg, "gene", model="rank", baseline="base").set_index("excluded")
        full = loo.loc["(none)", "pooled_diff"]
        assert math.isclose(full, (4 * 10 + 8 * 5) / 120 - 0.5)          # +1/6
        assert math.isclose(loo.loc["X", "pooled_diff"], 0.0)            # without X the gain vanishes
        assert loo.loc["Y", "pooled_diff"] > 0.15 and loo.loc["Z", "pooled_diff"] > 0.15
        assert loo.loc["X", "n_groups_removed"] == 4

    def test_leave_one_out_requires_matching_groups(self):
        with self.assertRaises(ValueError):
            leave_one_out(self.pg[self.pg.group_id != "g0"].query("model == 'rank'").pipe(
                lambda d: pd.concat([d, self.pg.query("model == 'base'")])), "gene", "rank", "base")


class TestBootstrapMean(unittest.TestCase):
    def test_mean_interval_brackets_the_estimate_and_ignores_nan(self):
        v = np.r_[np.random.default_rng(0).normal(0.6, 0.2, 200), [np.nan] * 30]
        out = cluster_bootstrap_mean(v, n_boot=500, seed=1)
        assert out["n"] == 200 and out["lo"] < out["mean"] < out["hi"]
        assert math.isclose(out["mean"], np.nanmean(v))

    def test_all_nan_gives_nan_not_an_error(self):
        out = cluster_bootstrap_mean(np.array([np.nan, np.nan]), n_boot=10, seed=0)
        assert out["n"] == 0 and math.isnan(out["mean"])


if __name__ == "__main__":
    unittest.main()
