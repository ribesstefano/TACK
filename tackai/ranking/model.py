"""XGBRanker training with group-aware early stopping on pairwise concordance.

XGBoost's ranking objectives need rows sorted contiguously by group, a ``qid`` per row, and
*per-group* (not per-row) sample weights in ascending qid order. ``prepare_xgb_inputs``
enforces the first two and builds the third; ``fit_ranker`` early-stops on the pooled
concordance of a held-out set of *whole groups*, the same quantity the experiment reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from tackai.ranking.config import RankingConfig
from tackai.ranking.groups import group_weights
from tackai.ranking.metrics import _segments


def prepare_xgb_inputs(frame: pd.DataFrame, X_all: np.ndarray, cfg: RankingConfig):
    """Features, labels, qid and per-group weights for one ranking frame.

    Args:
        frame: ``build_ranking_frame`` output; must be sorted with ``qid`` non-decreasing.
        X_all: Feature matrix indexed by ``row_id`` (``X_all[row_id]`` is that row's features).
        cfg: Weighting option.

    Returns:
        ``(X, y, qid, group_weights)`` with weights in ascending ``qid`` order.
    """
    qid = frame["qid"].to_numpy()
    if len(qid) and (np.diff(qid) < 0).any():
        raise ValueError("frame must be sorted so every group is contiguous with qid non-decreasing")
    X = X_all[frame["row_id"].to_numpy()]
    return X, frame["grade"].to_numpy(), qid, group_weights(frame, cfg)


def make_concordance_metric(grade, qid) -> Callable[[np.ndarray], float]:
    """Pooled concordance (ties 0.5) of a score vector over fixed groups; pair masks precomputed."""
    grade, qid = np.asarray(grade), np.asarray(qid)
    order, _, starts, ends = _segments(qid)
    groups = []
    for a, b in zip(starts, ends):
        idx = order[a:b]
        groups.append((idx, (grade[idx][:, None] - grade[idx][None, :]) > 0))
    total = sum(int(m.sum()) for _, m in groups)

    def metric(score) -> float:
        score = np.asarray(score, float)
        credit = 0.0
        for idx, more_active in groups:
            diff = score[idx][:, None] - score[idx][None, :]
            credit += float(((diff > 0) + 0.5 * (diff == 0))[more_active].sum())
        return credit / total if total else float("nan")

    return metric


@dataclass
class RankerModel:
    """A trained booster plus its validation concordance per boosting round."""

    booster: object
    best_iteration: int
    history: List[float] = field(default_factory=list)

    def predict(self, X: np.ndarray, n_threads: int = 8) -> np.ndarray:
        """Score rows (higher = predicted more active) using trees up to the best round only."""
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(X, nthread=n_threads),
                                    iteration_range=(0, self.best_iteration + 1))


def _objective_params(cfg: RankingConfig) -> dict:
    if cfg.objective == "rank:ndcg":
        return dict(objective="rank:ndcg", lambdarank_pair_method="topk",
                    lambdarank_num_pair_per_sample=cfg.ndcg_k)
    return dict(objective="rank:pairwise", lambdarank_pair_method="mean",
                lambdarank_num_pair_per_sample=8)


def fit_ranker(frame_train: pd.DataFrame, X_train_all: np.ndarray,
               frame_stop: pd.DataFrame, X_stop_all: np.ndarray,
               cfg: RankingConfig, seed: int, group_w_train: Optional[np.ndarray] = None,
               device: str = "cpu", n_threads: int = 8) -> RankerModel:
    """Train an XGBRanker, early-stopping on pooled concordance of ``frame_stop``.

    Args:
        frame_train, X_train_all: Training groups and their features (indexed by ``row_id``).
        frame_stop, X_stop_all: Held-out *whole groups* used only to pick the boosting round.
        cfg: Objective, weighting, boosting rounds, early-stopping patience, tree parameters.
        seed: XGBoost seed.
        group_w_train: Optional per-group weights overriding ``cfg.group_weight``.
        device: ``"cpu"`` or ``"cuda"``.
        n_threads: XGBoost threads.
    """
    import xgboost as xgb
    X, y, qid, weights = prepare_xgb_inputs(frame_train, X_train_all, cfg)
    if group_w_train is not None:
        weights = np.asarray(group_w_train, float)
        if len(weights) != len(np.unique(qid)):
            raise ValueError("group_w_train needs one weight per group")
    Xs, ys, qs, _ = prepare_xgb_inputs(frame_stop, X_stop_all, cfg)
    dtrain = xgb.DMatrix(X, label=y, qid=qid, weight=weights, nthread=n_threads)
    dstop = xgb.DMatrix(Xs, label=ys, qid=qs, nthread=n_threads)
    concordance = make_concordance_metric(ys, qs)
    params = dict(tree_method="hist", device=device, seed=seed, nthread=n_threads,
                  disable_default_eval_metric=1, **_objective_params(cfg), **cfg.xgb_params)
    evals = {}
    booster = xgb.train(
        params, dtrain, num_boost_round=cfg.n_estimators, evals=[(dstop, "stop")], evals_result=evals,
        custom_metric=lambda predt, _dm: ("concordance", concordance(predt)), maximize=True,
        early_stopping_rounds=cfg.early_stopping_rounds, verbose_eval=False)
    return RankerModel(booster, int(booster.best_iteration), list(evals["stop"]["concordance"]))


def inner_group_split(cv_group, frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split rows into fit / early-stop parts by whole ``cv_group`` components.

    Splitting by the same scaffold-paper component id as the outer folds keeps the
    early-stopping set as unlike the fit set as the validation fold is unlike training.

    Returns:
        ``(fit_positions, stop_positions)`` into ``cv_group``.
    """
    cv_group = np.asarray(cv_group)
    splitter = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    fit, stop = next(splitter.split(np.zeros(len(cv_group)), groups=cv_group))
    return np.sort(fit), np.sort(stop)
