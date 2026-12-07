"""Request and response models for the inference server.

Field names match :data:`tackai.fast.model.TACKPredictor.CONTEXT_KEYS` exactly, so a
JSON body is the same shape as a record handed to
:meth:`~tackai.fast.model.TACKPredictor.predict`. A client that already builds
predictor records can post them unchanged.

**This is not the pre-TACKPredictor wire format.** The server used to take
``poi_seq``/``e3_seq``/``cell_id``/``assay_time`` and serve
``XGBStackedEnsemble`` bundles. Two of those fields changed meaning rather than
just name: ``e3`` is now the recruiter **gene symbol** (``CRBN``, ``VHL``,
``DCAF15``, …) one-hot encoded against a closed 15-entry vocabulary, not a full
amino-acid sequence. Posting a sequence there silently encodes as the unseen
category and degrades every prediction, so the field was renamed rather than
widened.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Every task returns the same keys, because one TACKPredictor pools the same
# member statistics whatever the task type. That removes the trap the fusion
# server had, where `activity` returned `proba` and never `mean`, so a client
# that pinned a key worked for two tasks and failed on the third.
OUTPUT_KEYS = ['raw', 'calibrated', 'mean', 'median', 'std',
               'weighted_mean', 'weighted_median', 'weighted_std']


class ContextSpec(BaseModel):
    """One experimental context, shared by every molecule in a request.

    Mirrors the context half of a predictor record: everything except ``smiles``.
    Unseen categories do not raise -- the fitted one-hot encoders ignore them --
    so a value outside the training vocabulary degrades the prediction silently.
    Check ``/info`` for what the loaded bundle actually knows.
    """

    model_config = ConfigDict(extra="forbid")

    # The POI sequence is ~450-1300 residues, so it carries no inline example: a
    # truncated one would be invalid if copied. `reinvent/example_context.json`
    # holds a complete, working context instead.
    poi: Optional[str] = Field(
        None, description="Full POI amino-acid sequence; character n-grams are "
                          "TF-IDF encoded. See reinvent/example_context.json.")
    e3: Optional[str] = Field(
        None, description="Recruiter gene symbol, NOT a sequence. One-hot against a "
                          "closed vocabulary; see /info for the loaded one.",
        examples=["CRBN"])
    cell: Optional[str] = Field(
        None, description="Cellosaurus accession. Looked up in the embedding table "
                          "carried inside the bundle, so no local cache is needed.",
        examples=["CVCL_0030"])
    assay: Optional[str] = Field(
        None, description="Assay type, lower-cased and one-hot encoded.",
        examples=["western blot"])
    time: Optional[float] = Field(
        None, description="Treatment time in hours.", examples=[24.0])

    def cache_key(self) -> str:
        """Stable key for memoising this context's encoded blocks."""
        return self.model_dump_json()


class Record(ContextSpec):
    """A full inference record: one molecule together with its own context."""

    smiles: Optional[str] = Field(None, description="SMILES string.")


class PredictRequest(BaseModel):
    """Many molecules under one shared context -- the generative-loop path.

    ``context`` may be omitted when the server was started with a default context,
    which is the usual arrangement for a REINVENT run: the context is fixed for the
    whole run, so repeating it in every request is noise.
    """

    # `context: null` in the example so "Try it out" at /docs works as-is against a
    # server started with --context, which is the arrangement the README recommends.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "smiles": ["Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)Nc1ccc(OCCOCCOCCOCCNc3cccc4"
                   "c3C(=O)N(C3CCC(=O)NC3=O)C4=O)cc1)c1nnc(C)n1-2"],
        "context": None,
    }})

    smiles: List[str] = Field(..., description="SMILES to score, in order.")
    context: Optional[ContextSpec] = Field(
        None, description="Overrides the server's --context default. Omit (or send "
                          "null) to use that default.")


class PredictRecordsRequest(BaseModel):
    """Molecules with differing contexts -- the general path.

    Slower than :class:`PredictRequest` because the context blocks are re-encoded per
    row instead of once per batch, so prefer the shared-context form when the context
    really is shared.
    """

    model_config = ConfigDict(extra="forbid")

    records: List[Record] = Field(..., description="Records to score, in order.")

    @model_validator(mode="after")
    def _non_empty(self) -> "PredictRecordsRequest":
        # An empty list is accepted by `smiles` (a degenerate but well-defined
        # batch); here it almost always means the client built its records wrongly.
        if not self.records:
            raise ValueError("records must not be empty")
        return self


class PredictResponse(BaseModel):
    """One entry per loaded task, each holding that predictor's own output.

    ``predictions[task]`` carries the keys in :data:`OUTPUT_KEYS`: ``raw`` is the
    Caruana-weighted pooled prediction, ``calibrated`` applies the fitted map (and
    equals ``raw`` when none is stored), ``mean``/``median``/``std`` are unweighted
    across every stored member and the ``weighted_*`` trio uses the selection
    weights. ``raw`` and ``weighted_mean`` coincide by construction.

    For a classification task the values are probabilities of the positive class;
    for a regression task they are in the task's own units.

    Every list has the same length as the input, with ``None`` wherever RDKit could
    not parse the SMILES. Callers rely on that alignment: a generative loop needs
    one value per proposed molecule and cannot recover from a silently shortened
    array.
    """

    model_config = ConfigDict(json_schema_extra={"example": {
        "tasks": ["dmax", "pdc50", "activity", "dmax_bin", "pdc50_bin"],
        "predictions": {
            "dmax": {"raw": [0.771], "calibrated": [0.768], "mean": [0.742],
                     "median": [0.755], "std": [0.102], "weighted_mean": [0.771],
                     "weighted_median": [0.763], "weighted_std": [0.088]},
            "activity": {"raw": [0.872], "calibrated": [0.884], "mean": [0.861],
                         "median": [0.870], "std": [0.064], "weighted_mean": [0.872],
                         "weighted_median": [0.869], "weighted_std": [0.052]},
        },
        "n_invalid": 0,
    }})

    tasks: List[str] = Field(..., description="Tasks this response covers, in report "
                                              "order.",
                             examples=[["dmax", "pdc50", "activity"]])
    predictions: Dict[str, Dict[str, List[Optional[float]]]] = Field(
        ..., description="Per task, that predictor's own output as lists, one value "
                         "per input molecule and `null` where the SMILES did not "
                         "parse.")
    n_invalid: int = Field(0, description="How many SMILES failed to parse.",
                           examples=[0])


_TASK_INFO_EXAMPLE = {
    "dmax": {"task_type": "regression", "n_models": 25, "n_selected": 3,
             "calibrated": True, "estimator": "RandomForestRegressor",
             "output_keys": OUTPUT_KEYS},
    "activity": {"task_type": "classification", "n_models": 25, "n_selected": 8,
                 "calibrated": True, "estimator": "XGBClassifier",
                 "output_keys": OUTPUT_KEYS},
}


class TaskInfo(BaseModel):
    """What one loaded predictor is and what its entry in `predictions` will hold."""

    model_config = ConfigDict(json_schema_extra={"example": _TASK_INFO_EXAMPLE["dmax"]})

    task_type: str = Field(..., description="'regression' or 'classification'.",
                           examples=["regression"])
    n_models: int = Field(..., description="Members stored in this bundle.",
                          examples=[25])
    n_selected: int = Field(..., description="Members Caruana selection gave a nonzero "
                                             "weight. The rest still ship, because the "
                                             "unweighted mean and median are taken over "
                                             "all of them.", examples=[3])
    calibrated: bool = Field(..., description="Whether a calibration map is fitted, so "
                                              "'calibrated' differs from 'raw'.",
                             examples=[True])
    estimator: str = Field(..., description="Estimator family of the stored members.",
                           examples=["RandomForestRegressor"])
    output_keys: List[str] = Field(..., description="Keys this task's predictions carry; "
                                                    "the same for every task.",
                                   examples=[OUTPUT_KEYS])
    vocabularies: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Closed context vocabularies this bundle was fitted on. A value "
                    "outside them encodes as all-zeros instead of raising, so check "
                    "here before trusting a prediction.",
        examples=[{"e3": ["CRBN", "VHL"], "assay": ["western blot"]}])


class InfoResponse(BaseModel):
    """What this server is serving, for a client to check it reached the right one."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "tasks": _TASK_INFO_EXAMPLE,
        "model_source": "ailab-bio/TACK-Fast-Ensemble",
        "has_default_context": True,
        "n_columns": 1953,
        "tackai_version": "2.0.0",
    }})

    tasks: Dict[str, TaskInfo] = Field(
        ..., description="One entry per loaded task, keyed by task name.")
    model_source: str = Field(..., description="Directory or Hub repo the bundles came "
                                               "from.",
                              examples=["ailab-bio/TACK-Fast-Ensemble"])
    has_default_context: bool = Field(
        ..., description="Whether the server was started with --context, so requests "
                         "may omit one.", examples=[True])
    n_columns: int = Field(..., description="Width of the design matrix each predictor "
                                            "builds.", examples=[1953])
    tackai_version: str = Field(..., description="Version of tackai serving this.",
                                examples=["2.0.0"])
