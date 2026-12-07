"""Fixed-threshold relevance grades (non-negative integers; NaN = excluded).

Thresholds come from ``RankingConfig`` and are the same for every fold, never
per-fold quantiles. Bounds are handled by *direction*: a DC50 ">X" or Dmax "<X" says the
compound is at most as active as recorded (*adverse*); DC50 "<X" or Dmax ">X" says at least
as active (*favourable*). The boundary rules mirror v6's ``passes_ge``/``passes_le``:
an inclusive bound ("<=", ">=") never certifies a strict inequality at its own value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tackai.ranking.config import TASKS, RankingConfig

_POINT = ("=", "~")
_DC50_ADVERSE, _DC50_FAVOURABLE = (">", ">="), ("<", "<=")
_DMAX_ADVERSE, _DMAX_FAVOURABLE = ("<", "<="), (">", ">=")


def _dmax_certainly_below(value, op, threshold):
    """True where the recorded Dmax proves the true value is strictly below ``threshold``."""
    point = np.isin(op, _POINT)
    return np.where(point, value < threshold,
                    np.where(op == "<", value <= threshold,
                             np.where(op == "<=", value < threshold, False)))


def _bin(values, edges, base):
    return base + (np.asarray(values)[:, None] >= np.asarray(edges)[None, :]).sum(axis=1)


def _pdc50_grades(df, cfg):
    p = df["pDC50"].to_numpy(float)
    d = df["Dmax"].to_numpy(float)
    dc_op = df["DC50_operator"].to_numpy(object)
    dm_op = df["Dmax_operator"].to_numpy(object)
    has_p, has_d = np.isfinite(p), np.isfinite(d)
    adverse = has_p & np.isin(dc_op, _DC50_ADVERSE)
    favourable = has_p & np.isin(dc_op, _DC50_FAVOURABLE)

    dmax_below = lambda t: has_d & _dmax_certainly_below(np.nan_to_num(d), dm_op, t)
    dmax_inactive = dmax_below(cfg.inactive_dmax)
    dmax_weak = dmax_below(cfg.demote_dmax)

    potency = _bin(np.nan_to_num(p), cfg.pdc50_edges, base=1).astype(float)
    grade = np.where(dmax_weak, np.maximum(potency - 1, 1), potency)
    grade = np.where(has_p & (p < cfg.inactive_pdc50) & ~adverse, 0.0, grade)
    grade = np.where(dmax_inactive, 0.0, grade)
    grade = np.where(~has_p, np.where(dmax_inactive, 0.0, np.nan), grade)

    grade = np.where(adverse, 0.0 if cfg.censored_adverse == "lowest" else np.nan, grade)
    if cfg.censored_favourable == "exclude":
        grade = np.where(favourable, np.nan, grade)
    return grade


def _dmax_grades(df, cfg):
    d = df["Dmax"].to_numpy(float)
    op = df["Dmax_operator"].to_numpy(object)
    has = np.isfinite(d)
    grade = _bin(np.nan_to_num(d), cfg.dmax_edges, base=0).astype(float)
    adverse = has & np.isin(op, _DMAX_ADVERSE)
    favourable = has & np.isin(op, _DMAX_FAVOURABLE)
    grade = np.where(adverse, 0.0 if cfg.censored_adverse == "lowest" else np.nan, grade)
    if cfg.censored_favourable == "exclude":
        grade = np.where(favourable, np.nan, grade)
    return np.where(has, grade, np.nan)


def relevance_grades(df: pd.DataFrame, task: str, cfg: RankingConfig) -> pd.Series:
    """Map each row to a non-negative integer relevance grade for ``task``.

    Args:
        df: Rows with ``pDC50``, ``DC50_operator``, ``Dmax``, ``Dmax_operator`` and (for
            ``activity``) the v6 binary ``activity`` label. Operators must be normalised.
        task: ``"pdc50"`` (composite: 0 inactive, pDC50 bins, Dmax demotion),
            ``"dmax"`` (Dmax bins) or ``"activity"`` (v6 0/1 label, unchanged).
        cfg: Thresholds and censoring flags.

    Returns:
        Float series aligned to ``df.index``: grade, or NaN where the row is excluded.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
    if task == "activity":
        values = df["activity"].to_numpy(float)
    elif task == "dmax":
        values = _dmax_grades(df, cfg)
    else:
        values = _pdc50_grades(df, cfg)
    return pd.Series(values, index=df.index, name=f"grade_{task}", dtype=float)
