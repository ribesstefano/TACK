"""Group-level diagnostics: how many groups, how big, and where the pairs come from."""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per group with its size, informative pairs and descriptive keys."""
    cols = ["group_id", "n", "n_pairs", "gene", "assay", "paper_source", "paper_key", "cell", "e3", "time"]
    return frame.groupby("group_id", sort=False)[cols[1:]].first().reset_index()[cols]


def _dist(values: pd.Series) -> dict:
    v = values.to_numpy(float)
    return {"min": float(v.min()), "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
            "mean": float(v.mean()), "p75": float(np.percentile(v, 75)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


def group_summary(frame: pd.DataFrame, top: int = 5) -> dict:
    """Summarise groups: count, size and pairs-per-group distributions, pair concentration.

    Args:
        frame: Output of ``build_ranking_frame`` (or a concatenation of split frames).
        top: How many groups / targets count as "top" for the pair-share figures.
    """
    groups = group_table(frame)
    total = int(groups.n_pairs.sum())
    by_target = groups.groupby("gene").n_pairs.sum().sort_values(ascending=False)
    return {
        "n_groups": int(len(groups)), "n_rows": int(groups.n.sum()), "n_pairs": total,
        "size": _dist(groups.n), "pairs_per_group": _dist(groups.n_pairs),
        "top_groups_pair_share": float(groups.n_pairs.nlargest(top).sum() / total) if total else np.nan,
        "top_targets_pair_share": float(by_target.head(top).sum() / total) if total else np.nan,
        "top_targets": by_target.head(top).to_dict(),
        "n_targets": int(by_target.size),
    }


def group_report(dev_df: pd.DataFrame, folds, cfg, tasks=None) -> dict:
    """Group diagnostics per task, with and without the fallback merge.

    ``pool`` forms groups over the whole development pool (an upper bound: nothing is held
    out). ``folds`` forms them the way the experiment does -- inside each fold's train and
    validation rows separately -- so those are the numbers that matter.

    Args:
        dev_df: Development rows with the grade/key columns (see ``build_ranking_frame``).
        folds: ``[(train_positions, val_positions), ...]``.
        cfg: ``RankingConfig``; its ``fallback_merge`` is overridden for the two variants.
        tasks: Tasks to report (default: all).

    Returns:
        ``{task: {"no_fallback"|"fallback": {"pool": {...}, "folds": [...]}}}`` where every
        leaf holds ``summary`` (``group_summary``), ``report`` (drops/collapses/merges) and
        the group ``table``.
    """
    import dataclasses

    from tackai.ranking.config import TASKS
    from tackai.ranking.grades import relevance_grades
    from tackai.ranking.groups import build_ranking_frame, build_split_frames, task_time

    def leaf(frame, report):
        return {"summary": group_summary(frame) if len(frame) else None, "report": report,
                "table": group_table(frame) if len(frame) else None}

    out = {}
    for task in tasks or TASKS:
        grade, time = relevance_grades(dev_df, task, cfg), task_time(dev_df, task)
        out[task] = {}
        for name, merge in (("no_fallback", False), ("fallback", True)):
            variant = dataclasses.replace(cfg, fallback_merge=merge)
            entry = {"pool": leaf(*build_ranking_frame(dev_df, grade, variant, time=time)), "folds": []}
            for k, (train, val) in enumerate(folds):
                frames, reports = build_split_frames(dev_df, grade, variant, {"train": train, "val": val}, time=time)
                entry["folds"].append({"fold": k, **{s: leaf(frames[s], reports[s]) for s in frames}})
            out[task][name] = entry
    return out


def render_group_report(report: dict) -> str:
    """Markdown rendering of ``group_report`` output."""
    f = lambda x: "-" if x is None else f"{x:.1f}" if isinstance(x, float) else str(x)
    lines = []
    for task, variants in report.items():
        lines += [f"### {task}", "",
                  "| variant | scope | groups | rows | informative pairs | size median / p90 / max | pairs/group median / max "
                  "| top 5 groups' share of pairs | top 5 targets' share of pairs |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, entry in variants.items():
            scopes = [("pool", entry["pool"])] + [
                (f"fold {e['fold']} val", e["val"]) for e in entry["folds"]]
            for scope, leaf in scopes:
                s = leaf["summary"]
                if s is None:
                    lines.append(f"| {name} | {scope} | 0 | 0 | 0 | - | - | - | - |")
                    continue
                lines.append(
                    f"| {name} | {scope} | {s['n_groups']} | {s['n_rows']} | {s['n_pairs']} | "
                    f"{f(s['size']['median'])} / {f(s['size']['p90'])} / {f(s['size']['max'])} | "
                    f"{f(s['pairs_per_group']['median'])} / {f(s['pairs_per_group']['max'])} | "
                    f"{s['top_groups_pair_share']:.1%} | {s['top_targets_pair_share']:.1%} |")
        fb = variants["fallback"]["pool"]["report"]["fallback"]
        lines += ["", f"Fallback merge on the pool: groups with pairs {fb['groups_kept_before']} -> "
                      f"{fb['groups_kept_after']}, informative pairs {fb['pairs_before']} -> {fb['pairs_after']}, "
                      f"{fb.get('rows_merged', 0)} rows from {fb.get('groups_merged_away', 0)} sparse groups merged.", ""]
    return "\n".join(lines)
