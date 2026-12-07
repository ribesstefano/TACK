"""Ranking metrics, all computed *within* groups.

Primary metric -- pairwise concordance: over every informative pair (two rows of one
group with different grades) the fraction where the more active compound scores higher;
a score tie counts 0.5. It is reported pair-pooled (large groups weigh more) and as a
macro mean over groups, with 95% CIs from a **cluster bootstrap that resamples groups**,
because pairs inside a group share compounds and context and are not independent.

Secondary metrics (NDCG@k, Spearman, top-k enrichment) are computed only on groups with
at least ``cfg.min_group_size`` compounds.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tackai.ranking.config import RankingConfig


def _segments(qid: np.ndarray):
    order = np.argsort(qid, kind="stable")
    ids, starts = np.unique(qid[order], return_index=True)
    ends = np.append(starts[1:], len(qid))
    return order, ids, starts, ends


def pair_concordance(score, grade, qid, pdc50=None, delta: Optional[float] = None) -> pd.DataFrame:
    """Per-group informative-pair count and concordant count (ties = 0.5).

    Args:
        score: Model score per row (higher = predicted more active).
        grade: Integer relevance grade per row.
        qid: Group id per row (rows need not be contiguous).
        pdc50: Optional point pDC50 per row (NaN = unknown or censored).
        delta: With ``pdc50``, also count only pairs where both pDC50 are known and differ
            by more than ``delta`` log units (``*_delta`` columns).

    Returns:
        One row per group: ``qid, n, n_pairs, concordant`` (+ ``n_pairs_delta,
        concordant_delta``).
    """
    score, grade, qid = np.asarray(score, float), np.asarray(grade), np.asarray(qid)
    use_delta = pdc50 is not None and delta is not None
    pdc50 = np.asarray(pdc50, float) if use_delta else None
    order, ids, starts, ends = _segments(qid)
    rows = []
    for gid, a, b in zip(ids, starts, ends):
        idx = order[a:b]
        s, g = score[idx], grade[idx]
        more_active = (g[:, None] - g[None, :]) > 0               # [i, j]: i strictly more active than j
        diff = s[:, None] - s[None, :]
        credit = (diff > 0) + 0.5 * (diff == 0)
        row = {"qid": gid, "n": len(idx), "n_pairs": int(more_active.sum()),
               "concordant": float(credit[more_active].sum())}
        if use_delta:
            p = pdc50[idx]
            far = more_active & (np.abs(p[:, None] - p[None, :]) > delta)  # NaN compares False
            row.update(n_pairs_delta=int(far.sum()), concordant_delta=float(credit[far].sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def ndcg_at_k(score, grade, k: int) -> float:
    """NDCG@k with linear gain, log2 discount, and ties averaged over their positions."""
    score, grade = np.asarray(score, float), np.asarray(grade, float)
    order = np.argsort(-score, kind="stable")
    s, g = score[order], grade[order]
    discount = 1.0 / np.log2(np.arange(len(g)) + 2)
    dcg, start = 0.0, 0
    while start < len(g):
        stop = start
        while stop < len(g) and s[stop] == s[start]:
            stop += 1
        top = min(stop, k)
        if top > start:
            dcg += g[start:stop].mean() * discount[start:top].sum()
        start = stop
    ideal = np.sort(grade)[::-1][:k]
    idcg = float((ideal * discount[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def group_spearman(score, grade) -> float:
    """Spearman rho of score vs grade; 0 when either is constant (no ordering information)."""
    score, grade = np.asarray(score, float), np.asarray(grade, float)
    if np.ptp(score) == 0 or np.ptp(grade) == 0:
        return 0.0
    return float(spearmanr(score, grade).statistic)


def topk_enrichment(score, active, frac: float) -> dict:
    """Hits among the top ``ceil(frac * n)`` scores, with ties at the cut-off split fractionally.

    Enrichment = (hits / k) / (n_active / n); NaN unless the group has actives *and* inactives.
    """
    score, active = np.asarray(score, float), np.asarray(active, bool)
    n = len(score)
    k = max(1, int(np.ceil(frac * n - 1e-9)))
    cutoff = np.sort(score)[::-1][k - 1]
    above = score > cutoff
    tied = score == cutoff
    hits = float(active[above].sum() + (k - above.sum()) * active[tied].mean())
    n_active = int(active.sum())
    enrichment = (hits / k) / (n_active / n) if 0 < n_active < n else float("nan")
    return {"k": k, "hits": hits, "n_active": n_active, "enrichment": enrichment}


_META = ("group_id", "gene", "assay", "paper_source", "cell", "e3")


def per_group_metrics(frame: pd.DataFrame, score, cfg: RankingConfig, task: str) -> pd.DataFrame:
    """All per-group metrics for one model's scores on one ranking frame.

    Args:
        frame: ``build_ranking_frame`` output (``qid``, ``grade``, ``pdc50``, metadata).
        score: Model score per frame row (same order).
        cfg: Metric options (group-size floor, k, top fraction, pDC50 delta, active grade).
        task: Selects the active-grade threshold for top-k enrichment.
    """
    score = np.asarray(score, float)
    if len(score) != len(frame) or not np.isfinite(score).all():
        raise ValueError("scores must be finite and aligned with the frame")
    table = pair_concordance(score, frame.grade, frame.qid, pdc50=frame.pdc50, delta=cfg.delta_pdc50)
    meta = frame.groupby("qid", sort=True)[[c for c in _META if c in frame]].first()
    table = table.set_index("qid").join(meta).reset_index()
    active_from = cfg.active_grade[task]
    extra = {}
    for qid, g in frame.assign(_score=score).groupby("qid", sort=True):
        row = {"ndcg": np.nan, "spearman": np.nan, "topk_k": np.nan, "topk_hits": np.nan,
               "n_active": int((g.grade >= active_from).sum()), "enrichment": np.nan}
        if len(g) >= cfg.min_group_size:
            row["ndcg"] = ndcg_at_k(g._score, g.grade, cfg.ndcg_k)
            row["spearman"] = group_spearman(g._score, g.grade)
            top = topk_enrichment(g._score, (g.grade >= active_from).to_numpy(), cfg.topk_frac)
            row.update(topk_k=top["k"], topk_hits=top["hits"], enrichment=top["enrichment"])
        extra[qid] = row
    return table.join(pd.DataFrame.from_dict(extra, orient="index"), on="qid")


def summarize_concordance(table: pd.DataFrame, suffix: str = "") -> dict:
    """Pair-pooled and group-macro concordance (``suffix="_delta"`` for the delta-restricted pairs)."""
    pairs, conc = table[f"n_pairs{suffix}"].to_numpy(float), table[f"concordant{suffix}"].to_numpy(float)
    valid = pairs > 0
    return {"pooled": float(conc.sum() / pairs.sum()) if pairs.sum() else float("nan"),
            "macro": float((conc[valid] / pairs[valid]).mean()) if valid.any() else float("nan"),
            "n_groups": int(valid.sum()), "n_pairs": int(pairs.sum())}


def _counts(g: int, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap multiplicities: how often each of ``g`` groups is drawn in each resample."""
    return np.random.default_rng(seed).multinomial(g, np.full(g, 1.0 / g), size=n_boot)


def _boot_stats(counts, pairs, conc):
    valid = pairs > 0
    ratio = np.where(valid, conc / np.where(valid, pairs, 1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = (counts @ conc) / (counts @ pairs)
        macro = (counts @ ratio) / (counts @ valid.astype(float))
    return pooled, macro


def _interval(values, alpha):
    return (float(np.nanpercentile(values, 100 * alpha / 2)), float(np.nanpercentile(values, 100 * (1 - alpha / 2))))


def cluster_bootstrap(table: pd.DataFrame, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
                      suffix: str = "") -> dict:
    """Percentile CI for pooled and macro concordance, resampling GROUPS with replacement."""
    pairs, conc = table[f"n_pairs{suffix}"].to_numpy(float), table[f"concordant{suffix}"].to_numpy(float)
    pooled, macro = _boot_stats(_counts(len(table), n_boot, seed), pairs, conc)
    est = summarize_concordance(table, suffix)
    (p_lo, p_hi), (m_lo, m_hi) = _interval(pooled, alpha), _interval(macro, alpha)
    return {"pooled": est["pooled"], "pooled_lo": p_lo, "pooled_hi": p_hi,
            "macro": est["macro"], "macro_lo": m_lo, "macro_hi": m_hi,
            "n_groups": est["n_groups"], "n_pairs": est["n_pairs"]}


def _aligned(a: pd.DataFrame, b: pd.DataFrame):
    key = "group_id" if "group_id" in a and "group_id" in b else "qid"
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    if len(a) != len(b) or not (a[key].to_numpy() == b[key].to_numpy()).all():
        raise ValueError("paired bootstrap needs both models scored on identical groups")
    return a, b


def paired_cluster_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                             alpha: float = 0.05, suffix: str = "") -> dict:
    """Bootstrap the concordance difference ``a - b`` with the SAME group resamples for both.

    ``p_value`` is the two-sided bootstrap p on the pooled difference, with add-one smoothing
    (it cannot be exactly 0).
    """
    a, b = _aligned(a, b)
    counts = _counts(len(a), n_boot, seed)
    pa, ma = _boot_stats(counts, a[f"n_pairs{suffix}"].to_numpy(float), a[f"concordant{suffix}"].to_numpy(float))
    pb, mb = _boot_stats(counts, b[f"n_pairs{suffix}"].to_numpy(float), b[f"concordant{suffix}"].to_numpy(float))
    d_pool, d_macro = pa - pb, ma - mb
    (p_lo, p_hi), (m_lo, m_hi) = _interval(d_pool, alpha), _interval(d_macro, alpha)
    ea, eb = summarize_concordance(a, suffix), summarize_concordance(b, suffix)
    le, ge = (np.nansum(d_pool <= 0) + 1) / (n_boot + 1), (np.nansum(d_pool >= 0) + 1) / (n_boot + 1)
    return {"pooled_diff": ea["pooled"] - eb["pooled"], "pooled_lo": p_lo, "pooled_hi": p_hi,
            "macro_diff": ea["macro"] - eb["macro"], "macro_lo": m_lo, "macro_hi": m_hi,
            "p_value": float(min(1.0, 2 * min(le, ge)))}


def cluster_bootstrap_mean(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean of per-group values (NaN groups ignored) with a percentile CI over resampled groups."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    means = (_counts(len(v), n_boot, seed) @ v) / len(v)
    lo, hi = _interval(means, alpha)
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n": int(len(v))}
