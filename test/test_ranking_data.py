"""The shared data layer must reproduce v6's rows, row ids and folds exactly, because the
classifier baselines are looked up by v6's ``row_id`` and its saved ``fold_assignment.csv``.
Skipped when the private datasets / v6 outputs are not on disk."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "outputs/fast_tack_v6"
HAVE_DATA = (ROOT / "data/yaochen/TACKv2.csv").exists() and (V6 / "fold_assignment.csv").exists()

from tackai.ranking.data import (  # noqa: E402
    attach_targets, folds_from_assignment, load_development_data, make_folds, normalize_assay,
    normalize_operator, passes_ge, passes_le,
)


class TestPureHelpers(unittest.TestCase):
    def test_assay_and_operator_normalisation_match_v6(self):
        assert normalize_assay("quantitative western blotting") == normalize_assay("Western Blot") == "western blot"
        assert normalize_assay("HTRF LTC (L858R / T790M / C797S triple mutation)") == "htrf"
        assert normalize_assay("Automated capillary Western blot (JESS)") == "capillary immunoassay"
        assert normalize_assay(np.nan) == "missing"
        assert normalize_operator(np.nan) == "=" and normalize_operator("≥") == ">="
        assert passes_ge(80.0, "<=", 80.0) is None and passes_le(100.0, ">=", 100.0) is None

    def test_attach_targets_direction_of_bounds(self):
        df = pd.DataFrame({"Dmax": [90.0, 70.0], "Dmax_operator": [np.nan, np.nan],
                           "DC50": [50.0, 50.0], "DC50_operator": [np.nan, ">"], "pDC50": [7.3, 7.3]})
        out = attach_targets(df)
        assert out.activity.tolist() == [1.0, 0.0]                # Dmax 70 < 80 -> certain inactive
        assert out.pdc50_lt.tolist() == [False, True]              # DC50 ">" -> pDC50 upper bound


@unittest.skipUnless(HAVE_DATA, "datasets or v6 outputs unavailable")
class TestAgainstV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.held = load_development_data(ROOT)
        cls.v6 = pd.read_csv(V6 / "fold_assignment.csv")

    def test_rows_and_ids_match_v6(self):
        cols = ["row_id", "SMILES", "Dataset_Source", "paper_id", "cv_group"]
        pd.testing.assert_frame_equal(self.dev[cols].reset_index(drop=True), self.v6[cols], check_dtype=False)

    def test_saved_v6_assignment_is_the_authoritative_fold_source(self):
        # GroupKFold's assignment differed between two machines with identical inputs and
        # versions (ties in group size), so equality with v6 is only guaranteed by loading
        # the saved assignment, never by recomputing it.
        splits = folds_from_assignment(self.dev, V6 / "fold_assignment.csv")
        fold = np.full(len(self.dev), -1)
        for k, (train, val) in enumerate(splits):
            fold[val] = k
            assert len(np.intersect1d(train, val)) == 0 and len(train) + len(val) == len(self.dev)
            assert set(self.dev.cv_group.iloc[train]).isdisjoint(self.dev.cv_group.iloc[val])
        np.testing.assert_array_equal(fold, self.v6.fold.to_numpy())

    def test_recomputed_folds_are_a_valid_partition_even_if_not_identical_to_v6(self):
        splits = make_folds(self.dev, 5)
        assert sorted(np.concatenate([v for _, v in splits])) == list(range(len(self.dev)))
        for train, val in splits:
            assert set(self.dev.cv_group.iloc[train]).isdisjoint(self.dev.cv_group.iloc[val])

    def test_assignment_file_that_does_not_match_the_rows_is_rejected(self):
        import tempfile
        bad = self.v6.copy()
        bad.loc[0, "SMILES"] = "CCO"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold_assignment.csv"
            bad.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                folds_from_assignment(self.dev, path)

    def test_columns_needed_for_ranking_exist(self):
        for col in ("assay_key", "cell_key", "Degradation_Target_Gene", "Recruiter_Gene",
                    "DC50_h", "Dmax_h", "pDC50", "activity", "DC50_operator", "Dmax_operator"):
            assert col in self.dev and col in self.held, col
        for frame in (self.dev, self.held):  # each source carries at least one paper identifier
            assert "DOI" in frame or "Reference" in frame

    def test_held_out_is_disjoint_from_dev_by_smiles_and_warhead_scaffold(self):
        assert set(self.dev.SMILES).isdisjoint(self.held.SMILES)
        assert set(self.dev.POI_Warhead_Scaffold).isdisjoint(self.held.POI_Warhead_Scaffold)


if __name__ == "__main__":
    unittest.main()
