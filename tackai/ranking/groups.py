"""Group construction for learning to rank.

A *group* is a set of measurements that may legitimately be ranked against each other:
same paper, assay method, cell line, target gene (and E3 ligase / treatment time when
available). Groups are formed **inside each split** (``build_split_frames``), so a group
lives entirely in train or test and no pair crosses the split.

Pipeline in ``build_ranking_frame``: drop ungraded rows -> Manually_Curated duplicate
rule (when that column exists) -> collapse replicate compounds within a group ->
optional fallback merge of groups with no informative pair -> drop groups with no
informative pair (no minimum size) -> sort rows contiguously by group and assign ``qid``.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from tackai.ranking.config import RankingConfig

UNKNOWN_PAPER = "__unknown_paper__"
MISSING = "missing"


def informative_pair_counts(grades) -> int:
    """Number of row pairs with different grades: ``(n^2 - sum_v count_v^2) / 2``."""
    _, counts = np.unique(np.asarray(grades), return_counts=True)
    n = counts.sum()
    return int((n * n - (counts.astype(np.int64) ** 2).sum()) // 2)


def _clean(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.mask(text == "")


def paper_keys(df: pd.DataFrame, cfg: RankingConfig) -> pd.DataFrame:
    """Per-row paper identifier and where it came from.

    DOI first; with ``paper_fallback="reference"`` the free-text ``Reference`` column
    (a PubMed URL or a patent title in TACKv2) next; otherwise ``unknown``. Unknown rows
    share one reserved key that can never equal a real paper's key, or (policy
    ``singleton``) each get a key of their own.
    """
    nan = pd.Series(pd.NA, index=df.index, dtype="string")
    doi = _clean(df["DOI"]) if "DOI" in df else nan
    ref = _clean(df["Reference"]) if "Reference" in df and cfg.paper_fallback == "reference" else nan
    key = doi.fillna(ref)
    source = pd.Series(np.where(doi.notna(), "doi", np.where(ref.notna(), "reference", "unknown")), index=df.index)
    unknown = key.isna()
    if cfg.unknown_paper == "singleton":
        key = key.mask(unknown, [f"{UNKNOWN_PAPER}:{i}" for i in range(len(df))])
    else:
        key = key.fillna(UNKNOWN_PAPER)
    return pd.DataFrame({"paper_key": key.astype(object), "paper_source": source}, index=df.index)


def _field_values(df: pd.DataFrame, paper: pd.DataFrame, time: Optional[pd.Series]) -> Dict[str, pd.Series]:
    def text(col):
        return _clean(df[col]).fillna(MISSING).astype(object)  # gene symbols keep their case (HGNC vs MGI)
    fields = {"paper": paper["paper_key"], "assay": text("assay_key"), "cell": text("cell_key"),
              "gene": text("Degradation_Target_Gene")}
    if "Recruiter_Gene" in df:
        fields["e3"] = text("Recruiter_Gene")
    if time is not None:
        fields["time"] = time.map(lambda v: MISSING if pd.isna(v) else f"{float(v):g}").astype(object)
    return fields


def _join_key(fields: Mapping[str, pd.Series], names, index) -> pd.Series:
    parts = [fields[n].map(lambda v, n=n: f"{n}={v}") for n in names if n in fields]
    if not parts:
        return pd.Series("all", index=index, dtype=object)
    out = parts[0]
    for p in parts[1:]:
        out = out + "|" + p
    return out


def task_time(df: pd.DataFrame, task: str) -> pd.Series:
    """Treatment time of the readout that defines the task's grade.

    ``pdc50`` -> ``DC50_h``; ``dmax`` -> ``Dmax_h``; ``activity`` -> ``DC50_h`` where a DC50
    is recorded (even if its time is missing), else ``Dmax_h``.
    """
    if task == "pdc50":
        return df["DC50_h"].astype(float)
    if task == "dmax":
        return df["Dmax_h"].astype(float)
    return df["DC50_h"].astype(float).where(df["DC50"].notna(), df["Dmax_h"].astype(float))


def _pair_stats(d: pd.DataFrame, key: str) -> pd.DataFrame:
    return d.groupby(key, sort=False).grade.agg(
        n="size", n_pairs=lambda g: informative_pair_counts(g.to_numpy()))


def _collapse(d: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """One row per (group_key, SMILES); grade = lower median of the replicate grades.

    Returns the collapsed frame and the number of compounds whose replicates disagreed.
    """
    d = d.sort_values(["group_key", "SMILES", "row_id"], kind="stable")
    grouped = d.groupby(["group_key", "SMILES"], sort=False)
    out = grouped.first()
    out["grade"] = grouped.grade.agg(lambda g: float(np.floor(np.median(g))))
    out["members"] = grouped.members.agg(lambda ms: [m for lst in ms for m in lst])
    out["n_replicates"] = grouped.n_replicates.sum()
    out["pdc50"] = grouped.pdc50.median()
    return out.reset_index(), int((grouped.grade.nunique() > 1).sum())


def build_ranking_frame(df: pd.DataFrame, grade: pd.Series, cfg: RankingConfig,
                        time: Optional[pd.Series] = None, split: str = "") -> Tuple[pd.DataFrame, dict]:
    """Build the grouped, sorted ranking frame for one split.

    Args:
        df: Rows of ONE split with ``row_id``, ``SMILES``, ``assay_key``, ``cell_key``,
            ``Degradation_Target_Gene`` and optionally ``DOI``, ``Reference``,
            ``Recruiter_Gene``, ``pDC50``/``DC50_operator``, ``Manually_Curated``.
        grade: Relevance grade per row (NaN = excluded), aligned to ``df.index``.
        cfg: Grouping and fallback options.
        time: Treatment time per row (``task_time``); ``None`` omits the time field.
        split: Prefix that namespaces ``group_id`` so groups of different splits never collide.

    Returns:
        ``(frame, report)``. ``frame`` has one row per kept (group, compound) sorted so each
        group is contiguous, with ``qid`` ascending; ``report`` counts what was dropped,
        collapsed and merged.
    """
    df = df.copy()
    df["grade"] = grade.reindex(df.index).astype(float)
    if time is not None:
        df["_time"] = time.reindex(df.index)
    paper = paper_keys(df, cfg)
    fields = _field_values(df, paper, df["_time"] if time is not None else None)
    df["group_key"] = _join_key(fields, [f for f in cfg.group_fields if f in fields], df.index)
    for name in ("paper_key", "paper_source"):
        df[name] = paper[name]
    for name in ("assay", "cell", "gene"):
        df[name] = fields[name]
    df["e3"] = fields.get("e3", pd.Series("NA", index=df.index, dtype=object))
    df["time"] = df["_time"] if time is not None else np.nan
    if "pDC50" in df and "DC50_operator" in df:
        df["pdc50"] = df["pDC50"].where(df["DC50_operator"].isin(["=", "~"]))
    else:
        df["pdc50"] = np.nan
    df["n_replicates"] = 1
    df["members"] = [[r] for r in df["row_id"]]

    report = {"n_rows_in": int(len(df)), "n_rows_graded": int(df.grade.notna().sum())}
    d = df[df.grade.notna()].copy()

    report["manual_rule_applied"] = "Manually_Curated" in d
    report["n_dropped_by_manual_rule"] = 0
    if report["manual_rule_applied"]:
        manual = d["Manually_Curated"].fillna(False).astype(bool)
        has_manual = manual.groupby([d.group_key, d.SMILES]).transform("any")
        keep = ~has_manual | manual
        report["n_dropped_by_manual_rule"] = int((~keep).sum())
        d = d[keep]

    n_before = len(d)
    d, conflicts = _collapse(d)
    report["n_replicates_collapsed"] = int(n_before - len(d))
    report["n_conflicting_replicates"] = conflicts

    stats = _pair_stats(d, "group_key")
    report["n_groups_total"] = int(len(stats))
    kept_before = stats[stats.n_pairs > 0]
    fb = {"enabled": bool(cfg.fallback_merge), "groups_kept_before": int(len(kept_before)),
          "pairs_before": int(kept_before.n_pairs.sum())}

    if cfg.fallback_merge:
        sparse_keys = set(stats.index[stats.n_pairs == 0])
        eligible = (d.group_key.isin(sparse_keys) & (d.paper_source != "unknown") & (d.assay != MISSING))
        coarse = _join_key(_field_values(d, d[["paper_key"]], None), [f for f in cfg.fallback_fields], d.index)
        fb["rows_merged"] = int(eligible.sum())
        fb["groups_merged_away"] = int(d.loc[eligible, "group_key"].nunique())
        d.loc[eligible, "group_key"] = "merged|" + coarse[eligible]
        d.loc[eligible, ["paper_source", "paper_key"]] = "merged"
        d.loc[eligible, "time"] = np.nan
        d, more_conflicts = _collapse(d)
        report["n_replicates_collapsed"] = int(n_before - len(d))
        report["n_conflicting_replicates"] += more_conflicts
        stats = _pair_stats(d, "group_key")
        report["n_groups_total"] = int(len(stats))
    kept = stats[stats.n_pairs > 0]
    fb.update(groups_kept_after=int(len(kept)), pairs_after=int(kept.n_pairs.sum()))
    report["fallback"] = fb

    dropped = stats[stats.n_pairs == 0]
    report["n_groups_kept"] = int(len(kept))
    report["dropped"] = {"singleton": int((dropped.n == 1).sum()), "no_informative_pair": int((dropped.n > 1).sum())}
    report["n_rows_dropped"] = int(dropped.n.sum())
    dropped_rows = d[d.group_key.isin(dropped.index)]
    report["dropped_groups_by_paper_source"] = (
        dropped_rows.groupby("paper_source").group_key.nunique().to_dict())

    d = d[d.group_key.isin(kept.index)].copy()
    d["group_id"] = (f"{split}|" if split else "") + d["group_key"]
    d["n"] = d.group_key.map(kept.n).astype(int)
    d["n_pairs"] = d.group_key.map(kept.n_pairs).astype(int)
    d = d.sort_values(["group_id", "grade", "row_id"], kind="stable").reset_index(drop=True)
    d["qid"] = pd.factorize(d.group_id)[0]
    d["grade"] = d.grade.astype(int)
    cols = ["row_id", "members", "SMILES", "grade", "n_replicates", "group_id", "qid", "paper_key",
            "paper_source", "assay", "cell", "gene", "e3", "time", "pdc50", "n", "n_pairs"]
    return d[cols], report


def build_split_frames(df: pd.DataFrame, grade: pd.Series, cfg: RankingConfig,
                       splits: Mapping[str, np.ndarray], time: Optional[pd.Series] = None):
    """Build one ranking frame per split, forming groups strictly inside each split.

    Args:
        splits: ``{name: positional row indices into df}``; must be pairwise disjoint.

    Returns:
        ``({name: frame}, {name: report})``.
    """
    seen = {}
    for name, idx in splits.items():
        for other, other_idx in seen.items():
            if np.intersect1d(idx, other_idx).size:
                raise ValueError(f"splits {other!r} and {name!r} share rows; groups would cross the split")
        seen[name] = np.asarray(idx)
    frames, reports = {}, {}
    for name, idx in splits.items():
        part = df.iloc[np.asarray(idx)]
        frames[name], reports[name] = build_ranking_frame(
            part, grade.iloc[np.asarray(idx)], cfg,
            time=None if time is None else time.iloc[np.asarray(idx)], split=name)
    return frames, reports


def group_weights(frame: pd.DataFrame, cfg: RankingConfig) -> np.ndarray:
    """Per-group sample weights in ascending ``qid`` order, normalised to mean 1.

    ``inv_sqrt_pairs`` gives ``1/sqrt(informative pairs)`` so a group with many pairs
    cannot dominate; ``none`` gives ones.
    """
    pairs = frame.groupby("qid").n_pairs.first().sort_index().to_numpy(float)
    if cfg.group_weight == "none" or len(pairs) == 0:
        return np.ones(len(pairs))
    w = 1.0 / np.sqrt(pairs)
    return w / w.mean()
