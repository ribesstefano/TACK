"""Sensitivity summaries: concordance per stratum, and leave-one-stratum-out differences.

A pooled gain can come from a single target or assay type (a few groups carry most of the
pairs); these tables make that visible instead of averaging it away.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from tackai.ranking.metrics import cluster_bootstrap, summarize_concordance


def stratum_table(per_group: pd.DataFrame, by: List[str], n_boot: int = 2000, seed: int = 0,
                  suffix: str = "") -> pd.DataFrame:
    """Pooled/macro concordance with group-bootstrap CIs for every (stratum..., model) cell.

    Args:
        per_group: Per-group metric rows (``n_pairs``, ``concordant`` [+ ``*_delta``], ``model``
            and the stratum columns).
        by: Columns defining the strata, e.g. ``["task", "gene"]``; ``model`` is added.
        suffix: ``"_delta"`` for the pDC50-gap-restricted pairs.
    """
    rows = []
    for keys, g in per_group.groupby(by + ["model"], sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        if (g[f"n_pairs{suffix}"] > 0).sum() < 1:
            continue
        est = cluster_bootstrap(g, n_boot=n_boot, seed=seed, suffix=suffix)
        rows.append({**dict(zip(by + ["model"], keys)), **est})
    return pd.DataFrame(rows)


def leave_one_out(per_group: pd.DataFrame, stratum: str, model: str, baseline: str,
                  suffix: str = "") -> pd.DataFrame:
    """Pooled concordance difference ``model - baseline`` after dropping each stratum in turn.

    The first row (``excluded == "(none)"``) is the full-sample difference. Both models must
    be scored on identical groups.

    Returns:
        Columns ``excluded, pooled_diff, macro_diff, n_groups, n_groups_removed, n_pairs_removed``.
    """
    a = per_group[per_group.model == model].sort_values("group_id").reset_index(drop=True)
    b = per_group[per_group.model == baseline].sort_values("group_id").reset_index(drop=True)
    if len(a) != len(b) or not (a.group_id.to_numpy() == b.group_id.to_numpy()).all():
        raise ValueError("model and baseline must be scored on identical groups")

    def diff(mask):
        ea, eb = summarize_concordance(a[mask], suffix), summarize_concordance(b[mask], suffix)
        return ea["pooled"] - eb["pooled"], ea["macro"] - eb["macro"]

    keep_all = np.ones(len(a), bool)
    rows = [{"excluded": "(none)", **dict(zip(("pooled_diff", "macro_diff"), diff(keep_all))),
             "n_groups": int(len(a)), "n_groups_removed": 0, "n_pairs_removed": 0}]
    for value in a[stratum].dropna().unique():
        drop = (a[stratum] == value).to_numpy()
        pooled, macro = diff(~drop)
        rows.append({"excluded": value, "pooled_diff": pooled, "macro_diff": macro,
                     "n_groups": int((~drop).sum()), "n_groups_removed": int(drop.sum()),
                     "n_pairs_removed": int(a.loc[drop, f"n_pairs{suffix}"].sum())})
    return pd.DataFrame(rows)
