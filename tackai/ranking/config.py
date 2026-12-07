"""Frozen configuration for the ranking experiment.

Every judgment call that could move a result (grouping, grade thresholds, censoring,
weights) lives here so it can be fixed, hashed, and recorded *before* any test-set
evaluation. ``configs/ranking/fast_tack_v7.yaml`` holds the values used for the run.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import yaml

TASKS = ("dmax", "pdc50", "activity")
GROUP_FIELDS = ("paper", "assay", "cell", "gene", "e3", "time")
_TUPLE_FIELDS = ("group_fields", "fallback_fields", "pdc50_edges", "dmax_edges")


def _default_active_grade() -> Dict[str, int]:
    return {"activity": 1, "pdc50": 3, "dmax": 3}


@dataclass(frozen=True)
class RankingConfig:
    """All tunable choices of the ranking experiment.

    Grouping:
        group_fields: Components of the fine group key (subset of ``GROUP_FIELDS``).
            Fields whose source column is absent are skipped.
        paper_fallback: ``"reference"`` keys papers by DOI, then by the free-text
            ``Reference`` column (the only paper identifier TACKv2 carries);
            ``"none"`` uses DOI only.
        fallback_merge: Merge groups without an informative pair into a coarser key.
        fallback_fields: Coarse key used by the merge (never includes the paper).

    Relevance grades:
        pdc50_edges: Ascending pDC50 edges. Grade is ``1 + #edges <= pDC50`` for compounds
            that are not inactive, i.e. grades 1..len(edges)+1.
        inactive_pdc50: pDC50 below this is inactive (grade 0).
        dmax_edges: Ascending Dmax (%) edges for the ``dmax`` task (grades 0..len(edges)).
        inactive_dmax: Dmax (%) below this is inactive (grade 0) in every task.
        demote_dmax: Dmax (%) below this demotes a pDC50 grade by one (floor: grade 1).
        censored_adverse: DC50 ">X" / Dmax "<X" bounds -> ``"lowest"`` grade or ``"exclude"``.
        censored_favourable: DC50 "<X" / Dmax ">X" bounds -> ``"value"`` (bound taken as a
            point) or ``"exclude"``.
        active_grade: Minimum grade counted as a true active, per task (top-k enrichment).

    Model:
        objective: ``rank:pairwise`` (default) or ``rank:ndcg``.
        group_weight: ``inv_sqrt_pairs`` (per-group weight 1/sqrt(pairs)) or ``none``.

    Metrics:
        min_group_size: Groups smaller than this are skipped for NDCG/Spearman/enrichment.
        ndcg_k, topk_frac: NDCG cut-off and top fraction for enrichment.
        delta_pdc50: Sensitivity check keeps pairs with |pDC50 difference| above this.
    """

    group_fields: Tuple[str, ...] = GROUP_FIELDS
    paper_fallback: str = "reference"
    unknown_paper: str = "bucket"
    fallback_merge: bool = False
    fallback_fields: Tuple[str, ...] = ("assay", "cell", "gene", "e3")

    pdc50_edges: Tuple[float, ...] = (6.0, 7.0, 8.0)
    inactive_pdc50: float = 5.0
    dmax_edges: Tuple[float, ...] = (20.0, 50.0, 80.0)
    inactive_dmax: float = 20.0
    demote_dmax: float = 50.0
    censored_adverse: str = "lowest"
    censored_favourable: str = "value"
    active_grade: Dict[str, int] = field(default_factory=_default_active_grade)

    objective: str = "rank:pairwise"
    group_weight: str = "inv_sqrt_pairs"
    n_estimators: int = 600
    early_stopping_rounds: int = 30
    inner_val_frac: float = 0.2
    xgb_params: Dict[str, Any] = field(default_factory=lambda: dict(
        max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=1.0, reg_lambda=1.0))

    min_group_size: int = 5
    ndcg_k: int = 5
    topk_frac: float = 0.10
    delta_pdc50: float = 0.5
    n_boot: int = 2000
    seed: int = 42

    def __post_init__(self):
        for name in _TUPLE_FIELDS:  # YAML/JSON hand back lists
            object.__setattr__(self, name, tuple(getattr(self, name)))
        checks = {
            "objective": (self.objective, ("rank:pairwise", "rank:ndcg")),
            "group_weight": (self.group_weight, ("inv_sqrt_pairs", "none")),
            "censored_adverse": (self.censored_adverse, ("lowest", "exclude")),
            "censored_favourable": (self.censored_favourable, ("value", "exclude")),
            "paper_fallback": (self.paper_fallback, ("reference", "none")),
            "unknown_paper": (self.unknown_paper, ("bucket", "singleton")),
        }
        for name, (value, allowed) in checks.items():
            if value not in allowed:
                raise ValueError(f"{name}={value!r}; expected one of {allowed}")
        for name in ("group_fields", "fallback_fields"):
            bad = set(getattr(self, name)) - set(GROUP_FIELDS)
            if bad:
                raise ValueError(f"{name} has unknown fields {sorted(bad)}")
        if "paper" in self.fallback_fields:
            raise ValueError("the fallback key must not include the paper: it exists to pool papers")
        for name in ("pdc50_edges", "dmax_edges"):
            edges = getattr(self, name)
            if any(b <= a for a, b in zip(edges, edges[1:])):
                raise ValueError(f"{name} must be strictly increasing, got {edges}")
        if set(self.active_grade) != set(TASKS):
            raise ValueError(f"active_grade needs exactly the tasks {TASKS}")

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in out.items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RankingConfig":
        unknown = set(values) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        return cls(**values)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, path) -> "RankingConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
