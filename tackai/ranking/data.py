"""Data layer shared by the fast_tack_v7 notebook, the group-report script and the tests.

The loading, assay-family merging, operator handling and fold construction below are
**verbatim copies of the fast_tack_v6 notebook's functions** (extracted mechanically), so
row ids, folds and labels are identical to v6 -- ``test/test_ranking_data.py`` asserts this
against v6's saved ``fold_assignment.csv``. That identity is what lets v6's classifier
predictions serve as baselines on the very same rows.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

SMILES_COL = "SMILES"
POI_COL = "Degradation_Target_Sequence"
POI_GENE_COL = "Degradation_Target_Gene"
E3_SEQ_COL = "Recruiter_Sequence"
E3_GENE_COL = "Recruiter_Gene"  # casing preserved: HGNC (human, all-caps) vs MGI (mouse, Title-case)
CELL_ACC_COL = "Cell_Line_STD_Accession"
CELL_STD_COL = "Cell_Line_STD"
CELL_ID_COL = "Cell_Line_ID"
CELL_RAW_COL = "Cell_Line"
ASSAY_STD_COL = "Assay_STD"   # present in AutoTPDplus and PROTAC-test
ASSAY_COL = "Assay"           # the only assay column TACKv2 carries
WARHEAD_SCAFFOLD_COL = "POI_Warhead_Scaffold"
GROUP_COL = "Warhead_Scaffold_Cluster"

DATA_DIR = "data/yaochen"
DEV_CSV = "AutoTPDplus-PROTAC-training.csv"
TACKV2_CSV = "TACKv2.csv"
HELDOUT_CSV = "PROTAC-test.csv"


def convert_dc50_to_pdc50(dc50: float, unit: str = "nM") -> float:
    """DC50 -> pDC50 (-log10 M). Copied from
    tackai.data.datamodule.DegradationComplexDataModule.convert_dc50_to_pdc50
    (that module isn't importable in this container -- see the setup note above).
    """
    if pd.isnull(dc50) or dc50 <= 0:
        return np.nan
    unit_factors = {"pM": 1e-12, "nM": 1e-9, "uM": 1e-6, "M": 1.0}
    return -np.log10(dc50 * unit_factors[unit] + 1e-20)


def normalize_assay(value):
    if pd.isna(value):
        return "missing"
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    text = re.sub(r"[‐‑–—−]", "-", text)
    text = re.sub(r"\s+", " ", text)
    if text in {"", "nan", "none", "missing", "unknown", "n/a"}:
        return "missing"
    # Specific methods precede generic words such as western / ELISA / fluorescence.
    if "capillary" in text or "simple western" in text:
        return "capillary immunoassay"
    if "htrf" in text:
        return "htrf"
    if "hibit" in text:
        return "hibit"
    if "nanoluc" in text or "nanoluciferase" in text:
        return "nanoluc reporter"
    if "msd" in text or "meso scale" in text:
        return "msd"
    if "flow cytometr" in text or "facs" in text:
        return "flow cytometry"
    if "incell hunter" in text or "incellhunter" in text:
        return "incell hunter"
    if "in-cell" in text or "in cell" in text or "cytoblot" in text:
        if "/western blot" in text:
            return "in-cell immunoassay + western blot"
        return "in-cell immunoassay"
    if "dot blot" in text:
        return "dot blot"
    western = "western" in text or "immunoblot" in text
    if western and "elisa" in text:
        return "elisa + western blot"
    if western:
        return "western blot"
    if "elisa" in text:
        return "elisa"
    if "high-content" in text or "high content" in text:
        return "high-content imaging"
    if "fluorescence" in text or "immunofluorescence" in text or "imaging" in text:
        return "fluorescence imaging"
    if "mts" in text or "cck8" in text or "celltiter" in text:
        return "viability assay"
    return text


def coalesce_text(df, columns):
    result = pd.Series(pd.NA, index=df.index, dtype="object")
    for col in columns:
        if col in df:
            value = df[col].replace(r"^\s*$", np.nan, regex=True)
            result = result.fillna(value)
    return result


def load_and_clean(path, source: str, split_path) -> pd.DataFrame:
    """Load a raw TACK2.0-style CSV, drop rows with no SMILES, no label at
    all, a missing POI/E3 sequence (can't be featurized), or no
    PROTAC-Splitter warhead scaffold (can't be grouped or leakage-checked),
    and attach the Dmax/pDC50 regression targets plus a cell-line cache
    lookup key.

    Different source CSVs spell the Cellosaurus-accession column differently
    (`Cell_Line_STD_Accession` vs. `Cell_Line_ID`) -- the cascade below just
    skips whichever of those columns this particular CSV doesn't have.
    """
    df = pd.read_csv(path)
    n0 = len(df)
    df = df[df[SMILES_COL].notna()].reset_index(drop=True)
    df = df[~(df["Dmax"].isna() & df["DC50"].isna())].reset_index(drop=True)
    df = df[df[POI_COL].notna() & df[E3_SEQ_COL].notna()].reset_index(drop=True)
    n_cleaned = len(df)

    split_df = pd.read_csv(split_path)[[SMILES_COL, WARHEAD_SCAFFOLD_COL]]
    df = df.merge(split_df, on=SMILES_COL, how="left", validate="many_to_one")
    df = df[df[WARHEAD_SCAFFOLD_COL].notna()].reset_index(drop=True)
    print(f"{Path(path).name}: {n0} -> {n_cleaned} rows after cleaning -> "
          f"{len(df)} after dropping rows PROTAC-Splitter couldn't split")

    df["Dataset_Source"] = source
    df["Dmax_model"] = df["Dmax"].astype(float)
    df["pDC50"] = df["DC50"].apply(lambda v: convert_dc50_to_pdc50(v) if pd.notna(v) else np.nan)

    cell_key = pd.Series(np.nan, index=df.index, dtype=object)
    for col in (CELL_ACC_COL, CELL_STD_COL, CELL_ID_COL, CELL_RAW_COL):
        if col in df.columns:
            cell_key = cell_key.fillna(df[col])
    df["cell_key"] = cell_key.fillna("Unknown cell line.")

    df["assay_raw"] = coalesce_text(df, (ASSAY_STD_COL, ASSAY_COL))
    df["assay_key"] = df["assay_raw"].map(normalize_assay)
    n_missing = int((df["assay_key"] == "missing").sum())
    print(f"  assay: {df['assay_key'].nunique()} distinct, {n_missing} rows "
          f"({100 * n_missing / max(len(df), 1):.0f}%) with no assay recorded")
    return df


def scaffold_paper_components(df: pd.DataFrame) -> np.ndarray:
    """Row -> connected-component id of the bipartite (warhead scaffold) -- (paper_id) graph, so
    GroupKFold on this id can never split a paper or a scaffold cluster across folds.
    """
    scaf = df[WARHEAD_SCAFFOLD_COL].astype(str)
    paper = df["paper_id"].astype(str)
    scaf_ids = {v: i for i, v in enumerate(scaf.unique())}
    paper_ids = {v: i for i, v in enumerate(paper.unique())}
    n_scaf = len(scaf_ids)
    rows = scaf.map(scaf_ids).to_numpy()
    cols = paper.map(paper_ids).to_numpy() + n_scaf
    n = n_scaf + len(paper_ids)
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    adj = adj + adj.T
    _, labels = connected_components(adj, directed=False)
    return labels[rows]


def normalize_operator(value):
    if pd.isna(value):
        return "="
    value = str(value).strip().replace("≥", ">=").replace("≤", "<=").replace("≈", "~")
    if value == "":
        return "="
    if value not in {"=", "~", ">", ">=", "<", "<="}:
        raise ValueError(f"Unsupported measurement operator {value!r}")
    return value


def passes_ge(value, operator, threshold):
    if pd.isna(value):
        return None
    if operator in (">", ">="):
        return True if value >= threshold else None
    if operator == "<":
        return False if value <= threshold else None
    if operator == "<=":
        return False if value < threshold else None
    return bool(value >= threshold)


def passes_le(value, operator, threshold):
    if pd.isna(value):
        return None
    if operator == ">":
        return False if value >= threshold else None
    if operator == ">=":
        return False if value > threshold else None
    if operator in ("<", "<="):
        return True if value <= threshold else None
    return bool(value <= threshold)


def attach_targets(df):
    df = df.copy()
    for col in ("Dmax_operator", "DC50_operator"):
        df[col] = df[col].map(normalize_operator)
    df["dmax_gt"] = df.Dmax_operator.isin([">", ">="]) & df.Dmax.notna()
    df["dmax_lt"] = df.Dmax_operator.isin(["<", "<="]) & df.Dmax.notna()
    df["pdc50_gt"] = df.DC50_operator.isin(["<", "<="]) & df.pDC50.notna()
    df["pdc50_lt"] = df.DC50_operator.isin([">", ">="]) & df.pDC50.notna()
    labels = []
    for d, do, c, co in zip(df.Dmax, df.Dmax_operator, df.DC50, df.DC50_operator):
        a, b = passes_ge(d, do, 80.0), passes_le(c, co, 100.0)
        labels.append(0.0 if a is False or b is False else 1.0 if a is True and b is True else np.nan)
    df["activity"] = labels
    return df


def _split_csv(path: Path) -> Path:
    return path.with_name(f"{path.stem}_protac_split.csv")


def load_development_data(project_root, verbose: bool = True):
    """Development pool and held-out set exactly as v6 builds them.

    Returns:
        ``(dev_df, heldout_df)``, each with ``row_id`` (positional), assay/cell keys,
        targets and censoring masks (``attach_targets``); ``dev_df`` also has ``paper_id``
        and the scaffold-paper component ``cv_group`` that the outer folds respect.
    """
    import contextlib
    import io
    root = Path(project_root) / DATA_DIR
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        heldout_df = load_and_clean(root / HELDOUT_CSV, source="PROTAC-test", split_path=_split_csv(root / HELDOUT_CSV))
        heldout_smiles = set(heldout_df[SMILES_COL])
        heldout_scaffolds = set(heldout_df[WARHEAD_SCAFFOLD_COL])
        autotpd_df = load_and_clean(root / DEV_CSV, source="AutoTPDplus", split_path=_split_csv(root / DEV_CSV))
        tackv2_df = load_and_clean(root / TACKV2_CSV, source="TACKv2", split_path=_split_csv(root / TACKV2_CSV))
    dev_df = pd.concat([autotpd_df, tackv2_df], ignore_index=True)
    overlap = dev_df[SMILES_COL].isin(heldout_smiles) | dev_df[WARHEAD_SCAFFOLD_COL].isin(heldout_scaffolds)
    dev_df = dev_df[~overlap].reset_index(drop=True)
    dev_df[GROUP_COL] = pd.factorize(dev_df[WARHEAD_SCAFFOLD_COL])[0]
    assert not dev_df[SMILES_COL].isin(heldout_smiles).any(), "dev/held-out SMILES overlap remains"
    assert not dev_df[WARHEAD_SCAFFOLD_COL].isin(heldout_scaffolds).any(), "dev/held-out scaffold overlap remains"

    dev_df["paper_id"] = dev_df["DOI"].fillna(dev_df["Reference"])
    dev_df["paper_id"] = dev_df["paper_id"].fillna(
        pd.Series([f"__no_paper_{i}__" for i in dev_df.index], index=dev_df.index))
    dev_df["row_id"] = np.arange(len(dev_df))
    heldout_df["row_id"] = np.arange(len(heldout_df))
    dev_df["cv_group"] = scaffold_paper_components(dev_df)
    return attach_targets(dev_df), attach_targets(heldout_df)


def make_folds(dev_df: pd.DataFrame, n_splits: int = 5):
    """v6's outer folds: ``GroupKFold`` on scaffold-paper components (no component spans two folds)."""
    return list(GroupKFold(n_splits=n_splits).split(dev_df, groups=dev_df["cv_group"]))


def folds_from_assignment(dev_df: pd.DataFrame, path):
    """Outer folds read from a saved ``fold_assignment.csv`` (row_id, SMILES, fold).

    ``GroupKFold`` is not reproducible across machines when component sizes tie (the same
    inputs and library versions gave different folds on a login node and a compute node),
    so the folds v6 actually used are loaded, not recomputed. Rows and SMILES must match
    ``dev_df`` exactly and every row must be assigned.

    Returns:
        ``[(train_positions, val_positions), ...]`` like ``make_folds``.
    """
    saved = pd.read_csv(path)
    if (len(saved) != len(dev_df) or not (saved["row_id"].to_numpy() == dev_df["row_id"].to_numpy()).all()
            or not (saved["SMILES"].to_numpy() == dev_df["SMILES"].to_numpy()).all()):
        raise ValueError(f"{path} does not describe the rows of dev_df")
    fold = saved["fold"].to_numpy()
    if (fold < 0).any():
        raise ValueError(f"{path} leaves rows unassigned")
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(int(fold.max()) + 1)]
