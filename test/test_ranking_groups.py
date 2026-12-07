"""Group construction, filtering, replicate collapse, fallback merge, qid layout, diagnostics."""
import dataclasses
import itertools
import unittest

import numpy as np
import pandas as pd

from tackai.ranking.config import RankingConfig
from tackai.ranking.groups import (
    build_ranking_frame, build_split_frames, group_weights, informative_pair_counts,
    paper_keys, task_time,
)
from tackai.ranking.diagnostics import group_summary


def toy(rows):
    """rows: dicts with smiles/grade plus optional key fields; row_id is positional."""
    defaults = dict(DOI="10.1/a", Reference=np.nan, assay_key="western blot", cell_key="HeLa",
                    Degradation_Target_Gene="BRD4", Recruiter_Gene="CRBN", time=24.0,
                    pDC50=np.nan, DC50_operator="=")
    recs = []
    for i, r in enumerate(rows):
        rec = {**defaults, **r}
        rec["SMILES"] = rec.pop("smiles", f"C{i}")
        recs.append({"row_id": i, **rec})
    df = pd.DataFrame(recs)
    return df, df.pop("grade").astype(float), df.pop("time")


def build(rows, cfg=None, **kw):
    df, grade, time = toy(rows)
    return build_ranking_frame(df, grade, cfg or RankingConfig(), time=time, **kw)


def brute_pairs(grades):
    return sum(1 for a, b in itertools.combinations(grades, 2) if a != b)


class TestPaperKeys(unittest.TestCase):
    def test_doi_then_reference_then_unknown(self):
        df = pd.DataFrame({"DOI": ["10.1/x ", np.nan, "", np.nan],
                           "Reference": ["ignored", "https://pubmed/1", np.nan, " "]})
        out = paper_keys(df, RankingConfig())
        assert out.paper_source.tolist() == ["doi", "reference", "unknown", "unknown"]
        assert out.paper_key.tolist()[:2] == ["10.1/x", "https://pubmed/1"]
        assert out.paper_key[2] == out.paper_key[3] == "__unknown_paper__"

    def test_reference_fallback_can_be_disabled(self):
        df = pd.DataFrame({"DOI": [np.nan], "Reference": ["https://pubmed/1"]})
        out = paper_keys(df, RankingConfig(paper_fallback="none"))
        assert out.paper_source.tolist() == ["unknown"]

    def test_unknown_never_collides_with_a_real_paper_key(self):
        df = pd.DataFrame({"DOI": ["unknown", np.nan], "Reference": [np.nan, np.nan]})
        out = paper_keys(df, RankingConfig())
        assert out.paper_key[0] != out.paper_key[1]  # a paper literally called "unknown"


class TestGroupConstruction(unittest.TestCase):
    def test_assay_methods_are_never_pooled(self):
        rng = np.random.default_rng(1)
        rows = [dict(assay_key=rng.choice(["western blot", "hibit", "missing"]),
                     DOI=rng.choice(["10.1/a", "10.1/b"]), cell_key=rng.choice(["HeLa", "293T"]),
                     Degradation_Target_Gene=rng.choice(["BRD4", "KRAS"]), grade=float(rng.integers(0, 4)),
                     smiles=f"S{i}") for i in range(200)]
        df, grade, time = toy(rows)
        frame, _ = build_ranking_frame(df, grade, RankingConfig(), time=time)
        raw = df.set_index("row_id")  # check the INPUT rows behind each group, not the frame's own columns
        for _, g in frame.groupby("group_id"):
            members = [m for ms in g.members for m in ms]
            for col in ("assay_key", "DOI", "cell_key", "Degradation_Target_Gene"):
                assert raw.loc[members, col].nunique() == 1, col

    def test_gene_symbol_casing_is_preserved(self):
        frame, _ = build([dict(Degradation_Target_Gene="KRAS", grade=0), dict(Degradation_Target_Gene="KRAS", grade=2),
                          dict(Degradation_Target_Gene="Kras", grade=0), dict(Degradation_Target_Gene="Kras", grade=2)])
        assert frame.group_id.nunique() == 2
        assert set(frame.gene) == {"KRAS", "Kras"}

    def test_e3_and_time_split_groups_and_are_skipped_when_absent(self):
        rows = [dict(grade=0, Recruiter_Gene="CRBN", time=24.0), dict(grade=2, Recruiter_Gene="CRBN", time=24.0),
                dict(grade=0, Recruiter_Gene="VHL", time=24.0), dict(grade=2, Recruiter_Gene="VHL", time=24.0),
                dict(grade=0, Recruiter_Gene="CRBN", time=6.0), dict(grade=2, Recruiter_Gene="CRBN", time=6.0)]
        assert build(rows)[0].group_id.nunique() == 3
        df, grade, _ = toy(rows)
        no_e3 = build_ranking_frame(df.drop(columns="Recruiter_Gene"), grade, RankingConfig(), time=None)[0]
        assert no_e3.group_id.nunique() == 1

    def test_missing_doi_forms_its_own_unknown_group_never_a_real_papers(self):
        rows = [dict(DOI="10.1/a", grade=0), dict(DOI="10.1/a", grade=2),
                dict(DOI=np.nan, grade=0), dict(DOI=np.nan, grade=2)]
        frame, _ = build(rows)
        assert sorted(frame.paper_source.unique()) == ["doi", "unknown"]
        assert frame.group_id.nunique() == 2
        singleton, _ = build(rows, dataclasses.replace(RankingConfig(), unknown_paper="singleton"))
        assert singleton.group_id.nunique() == 1  # each unknown row is alone -> no pairs -> dropped

    def test_no_minimum_size_but_every_kept_group_has_an_informative_pair(self):
        rows = ([dict(smiles="p", grade=0, DOI="d1"), dict(smiles="q", grade=3, DOI="d1")]  # size 2, informative
                + [dict(smiles=f"e{i}", grade=1, DOI="d2") for i in range(5)]                # size 5, all equal
                + [dict(smiles="lone", grade=2, DOI="d3")])                                  # singleton
        frame, report = build(rows)
        assert frame.group_id.nunique() == 1 and len(frame) == 2
        assert report["n_groups_total"] == 3 and report["n_groups_kept"] == 1
        assert report["dropped"] == {"singleton": 1, "no_informative_pair": 1}
        assert report["n_rows_dropped"] == 6

    def test_pair_counts_match_brute_force(self):
        rng = np.random.default_rng(3)
        rows = [dict(DOI=f"d{rng.integers(0, 6)}", grade=float(rng.integers(0, 5)), smiles=f"S{i}") for i in range(80)]
        frame, _ = build(rows)
        for _, g in frame.groupby("group_id"):
            assert g.n_pairs.iloc[0] == brute_pairs(g.grade)
        assert informative_pair_counts(np.array([0, 0, 1, 2, 2, 2])) == brute_pairs([0, 0, 1, 2, 2, 2])


class TestReplicates(unittest.TestCase):
    def test_same_compound_in_a_group_collapses_to_the_lower_median_grade(self):
        rows = [dict(smiles="A", grade=3), dict(smiles="A", grade=4), dict(smiles="B", grade=0),
                dict(smiles="A", grade=3, DOI="10.1/other"), dict(smiles="C", grade=1, DOI="10.1/other")]
        frame, report = build(rows)
        a = frame[(frame.SMILES == "A") & (frame.paper_key == "10.1/a")].iloc[0]
        assert a.grade == 3 and a.n_replicates == 2 and sorted(a.members) == [0, 1]
        assert (frame.SMILES == "A").sum() == 2, "replicates in *different* groups are not collapsed"
        assert report["n_replicates_collapsed"] == 1 and report["n_conflicting_replicates"] == 1

    def test_manually_curated_rule_drops_automatic_duplicates_only_when_a_manual_one_exists(self):
        df, grade, time = toy([dict(smiles="A", grade=4), dict(smiles="A", grade=1), dict(smiles="B", grade=0),
                               dict(smiles="C", grade=2), dict(smiles="C", grade=3)])
        df["Manually_Curated"] = [True, False, False, False, False]
        frame, report = build_ranking_frame(df, grade, RankingConfig(), time=time)
        assert report["manual_rule_applied"] is True and report["n_dropped_by_manual_rule"] == 1
        assert frame.set_index("SMILES").loc["A", "grade"] == 4      # the manual value, not the median
        assert frame.set_index("SMILES").loc["C", "n_replicates"] == 2  # no manual entry -> kept and collapsed

    def test_manually_curated_rule_is_a_reported_noop_without_the_column(self):
        _, report = build([dict(grade=0), dict(grade=1)])
        assert report["manual_rule_applied"] is False and report["n_dropped_by_manual_rule"] == 0


class TestFallbackMerge(unittest.TestCase):
    ROWS = [dict(DOI=f"10.1/p{i}", smiles=f"S{i}", grade=float(g))
            for i, g in enumerate([0, 2, 3, 3])]  # four single-compound papers

    def test_default_keeps_sparse_groups_unmerged_and_dropped(self):
        frame, report = build(self.ROWS)
        assert len(frame) == 0 and report["fallback"]["enabled"] is False

    def test_merge_pools_sparse_groups_by_coarse_key_and_logs_the_change(self):
        cfg = dataclasses.replace(RankingConfig(), fallback_merge=True)
        frame, report = build(self.ROWS, cfg)
        assert frame.group_id.nunique() == 1 and len(frame) == 4
        assert set(frame.paper_source) == {"merged"}
        fb = report["fallback"]
        assert (fb["groups_kept_before"], fb["groups_kept_after"]) == (0, 1)
        assert (fb["pairs_before"], fb["pairs_after"]) == (0, 5)
        assert fb["rows_merged"] == 4 and fb["groups_merged_away"] == 4

    def test_merge_leaves_informative_groups_untouched(self):
        rows = self.ROWS + [dict(DOI="10.1/rich", smiles="R1", grade=0), dict(DOI="10.1/rich", smiles="R2", grade=3)]
        off, _ = build(rows)
        on, _ = build(rows, dataclasses.replace(RankingConfig(), fallback_merge=True))
        rich = lambda f: f[f.paper_key == "10.1/rich"].group_id.unique()
        assert list(rich(off)) == list(rich(on))
        assert (on.paper_source == "doi").sum() == 2 and (on.paper_source == "merged").sum() == 4

    def test_merge_never_crosses_assay_target_cell_e3_unknown_paper_or_missing_assay(self):
        cfg = dataclasses.replace(RankingConfig(), fallback_merge=True)
        rows = [dict(DOI="10.1/p0", smiles="a", grade=0, assay_key="hibit"),
                dict(DOI="10.1/p1", smiles="b", grade=3, assay_key="western blot"),   # other assay
                dict(DOI="10.1/p2", smiles="c", grade=3, Degradation_Target_Gene="KRAS"),
                dict(DOI="10.1/p3", smiles="d", grade=3, cell_key="293T"),
                dict(DOI="10.1/p4", smiles="e", grade=3, Recruiter_Gene="VHL"),
                dict(DOI=np.nan, smiles="f", grade=3, assay_key="hibit"),             # unknown paper
                dict(DOI="10.1/p6", smiles="g", grade=0, assay_key="missing"),
                dict(DOI="10.1/p7", smiles="h", grade=3, assay_key="missing")]         # unknown method
        frame, _ = build(rows, cfg)
        assert len(frame) == 0

    def test_merged_replicates_are_collapsed_again(self):
        cfg = dataclasses.replace(RankingConfig(), fallback_merge=True)
        rows = [dict(DOI="10.1/p0", smiles="A", grade=3), dict(DOI="10.1/p1", smiles="A", grade=3),
                dict(DOI="10.1/p2", smiles="B", grade=0)]
        frame, _ = build(rows, cfg)
        assert sorted(frame.SMILES) == ["A", "B"] and frame.set_index("SMILES").loc["A", "n_replicates"] == 2


class TestLayoutAndSplits(unittest.TestCase):
    def test_rows_are_contiguous_by_group_with_ascending_qid(self):
        rng = np.random.default_rng(5)
        rows = [dict(DOI=f"d{rng.integers(0, 9)}", grade=float(rng.integers(0, 4)), smiles=f"S{i}") for i in range(120)]
        rng.shuffle(rows)
        frame, _ = build(rows)
        qid = frame.qid.to_numpy()
        assert (np.diff(qid) >= 0).all() and set(qid) == set(range(len(set(qid))))
        assert frame.groupby("group_id").qid.nunique().max() == 1
        assert frame.groupby("qid").group_id.nunique().max() == 1

    def test_groups_are_formed_after_the_split_so_none_crosses_it(self):
        df, grade, time = toy([dict(smiles=f"S{i}", grade=float(i % 3)) for i in range(12)])  # ONE nominal key
        train_idx, val_idx = np.arange(0, 8), np.arange(8, 12)
        frames, _ = build_split_frames(df, grade, RankingConfig(), {"train": train_idx, "val": val_idx}, time=time)
        assert set(frames["train"].group_id).isdisjoint(frames["val"].group_id)
        members = {k: {r for m in f.members for r in m} for k, f in frames.items()}
        assert members["train"] <= set(df.row_id.iloc[train_idx]) and members["val"] <= set(df.row_id.iloc[val_idx])
        # pairs are counted inside each side only: 8 rows (grades 0,1,2 pattern) vs 4 rows
        assert frames["train"].n_pairs.iloc[0] == brute_pairs(grade.iloc[train_idx])
        assert frames["val"].n_pairs.iloc[0] == brute_pairs(grade.iloc[val_idx])

    def test_overlapping_splits_are_rejected(self):
        df, grade, time = toy([dict(grade=0), dict(grade=1), dict(grade=2)])
        with self.assertRaises(ValueError):
            build_split_frames(df, grade, RankingConfig(), {"train": np.array([0, 1]), "val": np.array([1, 2])}, time=time)

    def test_group_weights_follow_qid_order_and_average_to_one(self):
        rows = ([dict(DOI="a", smiles=f"a{i}", grade=float(i)) for i in range(4)]        # 6 pairs
                + [dict(DOI="b", smiles=f"b{i}", grade=float(i % 2)) for i in range(4)])  # 4 pairs
        frame, _ = build(rows)
        w = group_weights(frame, RankingConfig())
        assert w.shape == (2,) and abs(w.mean() - 1) < 1e-12
        pairs = frame.groupby("qid").n_pairs.first().to_numpy()
        np.testing.assert_allclose(w / w[0], np.sqrt(pairs[0] / pairs))
        np.testing.assert_array_equal(group_weights(frame, dataclasses.replace(RankingConfig(), group_weight="none")), [1, 1])


class TestTaskTime(unittest.TestCase):
    def test_time_follows_the_readout_that_defines_the_grade(self):
        df = pd.DataFrame({"DC50": [10.0, np.nan, 5.0], "DC50_h": [24.0, np.nan, np.nan], "Dmax_h": [6.0, 12.0, 8.0]})
        assert task_time(df, "pdc50").tolist()[0] == 24.0
        assert task_time(df, "dmax").tolist() == [6.0, 12.0, 8.0]
        act = task_time(df, "activity").tolist()
        assert act[0] == 24.0 and act[1] == 12.0 and np.isnan(act[2])  # DC50 present but its time missing -> missing


class TestDiagnostics(unittest.TestCase):
    def test_summary_counts_and_top_shares(self):
        rows = ([dict(DOI="big", Degradation_Target_Gene="KRAS", smiles=f"k{i}", grade=float(i % 2)) for i in range(6)]   # 3*3=9 pairs
                + [dict(DOI="mid", Degradation_Target_Gene="KRAS", smiles=f"m{i}", grade=float(i % 2)) for i in range(4)]  # 4 pairs
                + [dict(DOI="s1", Degradation_Target_Gene="BRD4", smiles="x", grade=0.0),
                   dict(DOI="s1", Degradation_Target_Gene="BRD4", smiles="y", grade=2.0)])                                 # 1 pair
        frame, _ = build(rows)
        s = group_summary(frame, top=1)
        assert s["n_groups"] == 3 and s["n_rows"] == 12 and s["n_pairs"] == 14
        assert s["size"]["max"] == 6 and s["size"]["min"] == 2
        assert abs(s["top_groups_pair_share"] - 9 / 14) < 1e-12
        assert abs(s["top_targets_pair_share"] - 13 / 14) < 1e-12
        assert s["pairs_per_group"]["max"] == 9


if __name__ == "__main__":
    unittest.main()


class TestGroupReport(unittest.TestCase):
    def dev(self):
        rng = np.random.default_rng(0)
        n = 240
        df = pd.DataFrame({
            "row_id": np.arange(n), "SMILES": [f"S{i}" for i in range(n)],
            "DOI": [f"10.1/p{i % 12}" for i in range(n)], "Reference": np.nan,
            "assay_key": rng.choice(["western blot", "hibit", "missing"], n),
            "cell_key": rng.choice(["HeLa", "293T"], n),
            "Degradation_Target_Gene": rng.choice(["BRD4", "KRAS", "Kras"], n),
            "Recruiter_Gene": "CRBN", "DC50_h": 24.0, "Dmax_h": 24.0,
            "pDC50": rng.uniform(4, 9, n), "DC50_operator": "=", "DC50": 10.0,
            "Dmax": rng.uniform(0, 100, n), "Dmax_operator": "=",
            "activity": rng.integers(0, 2, n).astype(float)})
        return df

    def test_report_covers_pool_folds_and_fallback_for_every_task(self):
        from tackai.ranking.diagnostics import group_report, render_group_report
        df = self.dev()
        folds = [(np.arange(0, 160), np.arange(160, 240)), (np.arange(80, 240), np.arange(0, 80))]
        rep = group_report(df, folds, RankingConfig())
        assert set(rep) == {"dmax", "pdc50", "activity"}
        for task, r in rep.items():
            assert set(r) == {"no_fallback", "fallback"}
            pool = r["no_fallback"]["pool"]
            assert pool["summary"]["n_groups"] > 0 and pool["summary"]["n_pairs"] > 0
            assert len(r["no_fallback"]["folds"]) == 2
            for fold in r["no_fallback"]["folds"]:
                assert fold["train"]["report"]["n_rows_in"] == 160 and fold["val"]["report"]["n_rows_in"] == 80
            assert r["fallback"]["pool"]["report"]["fallback"]["enabled"] is True
            assert r["no_fallback"]["pool"]["report"]["fallback"]["enabled"] is False
        md = render_group_report(rep)
        assert "pdc50" in md and "informative pairs" in md and "top 5 targets" in md
