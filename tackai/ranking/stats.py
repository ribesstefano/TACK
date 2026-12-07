"""Model comparison: Friedman omnibus + Wilcoxon signed-rank vs a reference, BH-corrected.

Blocks are the unit that is resampled by the bootstrap too. With groups as blocks there
are hundreds; with the five outer CV folds as blocks a two-sided Wilcoxon test cannot go
below p = 2/2^5 = 0.0625 whatever the effect, which is why ``min_possible_p`` is reported.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def min_wilcoxon_p(n_blocks: int) -> float:
    """Smallest attainable exact two-sided Wilcoxon signed-rank p with ``n_blocks`` non-zero differences."""
    return 2.0 / 2 ** n_blocks


def concordance_matrix(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Groups x models matrix of per-group concordance, restricted to groups with pairs.

    Every model must have been scored on identical groups.
    """
    names = list(tables)
    keyed = {n: t.set_index("group_id").sort_index() for n, t in tables.items()}
    ref = keyed[names[0]].index
    for n in names[1:]:
        if not keyed[n].index.equals(ref):
            raise ValueError(f"model {n!r} was scored on different groups than {names[0]!r}")
    pairs = keyed[names[0]]["n_pairs"]
    keep = pairs > 0
    return pd.DataFrame({n: (keyed[n]["concordant"] / pairs.where(keep))[keep] for n in names})


def friedman_wilcoxon(values: pd.DataFrame, reference: str) -> dict:
    """Friedman test across all columns, then Wilcoxon of ``reference`` vs each other column.

    Args:
        values: Blocks x models matrix of a higher-is-better metric.
        reference: Column compared against every other column.

    Returns:
        ``{"friedman_stat", "friedman_p", "n_blocks", "table"}``; the table has, per other
        model, the mean/median paired difference (reference - model), the fraction of blocks
        the reference wins, the Wilcoxon p, its BH-adjusted p, and the smallest attainable p.
    """
    if values.shape[1] >= 3:
        stat, p = stats.friedmanchisquare(*[values[c].to_numpy() for c in values])
    else:
        stat, p = np.nan, np.nan
    rows = []
    for name in [c for c in values if c != reference]:
        diff = (values[reference] - values[name]).to_numpy()
        nonzero = int((diff != 0).sum())
        try:
            wp = float(stats.wilcoxon(diff).pvalue) if nonzero else 1.0
        except ValueError:
            wp = 1.0
        rows.append({"model": name, "mean_diff": float(diff.mean()), "median_diff": float(np.median(diff)),
                     "frac_ref_wins": float((diff > 0).mean()), "frac_ties": float((diff == 0).mean()),
                     "wilcoxon_p": wp, "n_nonzero": nonzero,
                     "min_possible_p": min_wilcoxon_p(nonzero) if nonzero else 1.0})
    table = pd.DataFrame(rows)
    table["p_bh"] = benjamini_hochberg(table["wilcoxon_p"].to_numpy()) if len(table) else []
    return {"friedman_stat": float(stat), "friedman_p": float(p), "n_blocks": int(len(values)), "table": table}
