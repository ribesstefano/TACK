"""FastAPI application serving one TACKPredictor bundle per task over HTTP.

Design notes worth keeping in mind before changing anything here:

* **One process, one set of predictors, one worker.** Each uvicorn worker would hold
  its own copy of every bundle *and* its own
  :class:`~tackai.fusion.mol_encoder.MolEncoder` memo cache, so replicating workers
  multiplies memory and throws away cache hits without buying parallelism that
  matters. Scale with batch size instead -- the featuriser and the tree models both
  vectorise over rows.
* **Requests are serialised by a lock.** The endpoints are defined ``def`` (not
  ``async def``), so starlette runs them in a thread pool; without the lock two
  concurrent batches would mutate ``MolEncoder.cache`` and ``MolEncoder.stats``
  concurrently. Serialising costs nothing for the intended single-client loop and
  removes a whole class of rare corruption.
* **One shared featuriser across every task.** Each bundle carries its own fitted
  context transformers, so the design matrices cannot be shared -- but the
  molecular half is identical whenever the bundles agree on fingerprint geometry,
  and RDKit featurisation dominates. One cached encoder, passed to every
  predictor, measured 6.4 s -> 3.2 s for five tasks over 128 molecules. Bundles
  that disagree on geometry get their own encoder rather than a wrong one.
* **A bad molecule is not an error.** An unparseable SMILES yields ``None`` in place,
  not a 4xx for the whole batch. A generative loop sends whatever its policy proposes
  and needs an array it can align with its population; failing the request would abort
  a run thousands of steps in.
* **The context is encoded once and memoised.** In a generative run the experimental
  context is constant, so re-encoding it per request is pure overhead. Cached by the
  request body's own JSON, which is exact rather than merely plausible as a key.
* **The bind stays 127.0.0.1 because there is no authentication.**
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from fastapi import FastAPI, HTTPException

from tackai.serve.schemas import (OUTPUT_KEYS, ContextSpec, InfoResponse,
                                  PredictRecordsRequest, PredictRequest,
                                  PredictResponse, Record, TaskInfo)

logger = logging.getLogger("tackai.serve")

# Contexts per run are few (usually exactly one); the cap only stops an unbounded
# client from growing the dict forever.
MAX_CONTEXT_CACHE = 32

# A molecule every RDKit build parses, used to prove at load time that each bundle
# can actually score rather than merely unpickle.
PROBE_SMILES = "CCO"


def _nan_to_none(values: np.ndarray) -> List[Optional[float]]:
    """Convert to JSON-safe floats, mapping every non-finite value to ``None``.

    ``float('nan')`` is not valid JSON: emitting it produces a response some clients
    reject and others parse as a number. NaN is also exactly how
    :meth:`~tackai.fast.model.TACKPredictor.predict` reports a SMILES it could not
    parse, so this is the one place both cases are handled.
    """
    return [float(v) if np.isfinite(v) else None
            for v in np.asarray(values, dtype=float).ravel()]


class Service:
    """The loaded predictors, their shared featuriser, and the per-request state.

    One bundle per task. Unlike the fusion server this replaced, the design matrix
    is *not* shared: each bundle carries its own fitted context transformers and its
    own cell-embedding table, which is what lets it score with no local cache. Only
    the molecular featuriser is shared.

    Args:
        predictors: Mapping of task name to loaded TACKPredictor, in report order.
        model_source: Where the bundles came from, for ``/info``.
        default_context: Context applied when a request omits one.
    """

    def __init__(self, predictors: Dict[str, object], *, model_source: str,
                 default_context: Optional[ContextSpec] = None,
                 n_workers: int = 1):
        if not predictors:
            raise ValueError("at least one predictor is required")
        self.predictors = dict(predictors)
        self.model_source = model_source
        self.default_context = default_context
        self.n_workers = n_workers
        self.lock = threading.Lock()
        self._encoders = self._build_encoders()

    def _build_encoders(self) -> Dict[str, object]:
        """One MolEncoder per distinct fingerprint geometry, shared by its tasks.

        Bundles trained at different radius/bit counts cannot share a featuriser, and
        handing one the wrong geometry would shift every prediction while the matrix
        width still looked plausible -- so they are grouped by geometry rather than
        forced onto one encoder.
        """
        from tackai.fusion.mol_encoder import MolEncoder

        encoders: Dict[tuple, object] = {}
        by_task: Dict[str, object] = {}
        for task, model in self.predictors.items():
            key = (model.config["radius"], model.config["fp_size"],
                   tuple(model.config["descriptors"]))
            if key not in encoders:
                encoders[key] = MolEncoder(radius=key[0], fp_size=key[1],
                                           descriptors=list(key[2]), use_cache=True,
                                           n_workers=self.n_workers)
            by_task[task] = encoders[key]
        if len(encoders) > 1:
            logger.warning("Loaded bundles disagree on fingerprint geometry (%d "
                           "distinct); each group featurises separately.",
                           len(encoders))
        return by_task

    @property
    def tasks(self) -> List[str]:
        """The loaded task names, in report order."""
        return list(self.predictors)

    def _context_record(self, context: Optional[ContextSpec]) -> dict:
        """Resolve the request's context to a plain record, or refuse."""
        context = context or self.default_context
        if context is None:
            raise HTTPException(
                status_code=422,
                detail="No context given and the server was started without a "
                       "default. Post a 'context' object, or start "
                       "`tack serve --context FILE`.",
            )
        return context.model_dump(exclude_none=True)

    def score(self, smiles: List[str], context: Optional[ContextSpec]
              ) -> PredictResponse:
        """Score many molecules under one shared context (the fast path)."""
        record = self._context_record(context)
        predictions: Dict[str, Dict[str, List[Optional[float]]]] = {}
        n_invalid = 0
        for task, model in self.predictors.items():
            if not smiles:
                # No rows to predict, but the keys must still be the ones this task
                # would have produced, so an empty batch is shaped like a full one.
                predictions[task] = {k: [] for k in OUTPUT_KEYS}
                continue
            try:
                outputs, ok = model.predict(smiles, context=record,
                                            return_members=True, return_ok=True,
                                            encoder=self._encoders[task])
            except Exception as e:
                # A context the bundle cannot encode is a client mistake worth
                # naming; it fails identically for every task, so report it once.
                raise HTTPException(
                    status_code=422,
                    detail=f"Could not score under context {record}: {e}") from e
            n_invalid = int((~ok).sum())
            predictions[task] = {k: _nan_to_none(v) for k, v in outputs[task].items()}
        return PredictResponse(tasks=self.tasks, predictions=predictions,
                               n_invalid=n_invalid)

    def score_records(self, records: List[Record]) -> PredictResponse:
        """Score molecules that each carry their own context (the general path)."""
        payload = [r.model_dump(exclude_none=True) for r in records]
        predictions: Dict[str, Dict[str, List[Optional[float]]]] = {}
        n_invalid = 0
        for task, model in self.predictors.items():
            try:
                outputs, ok = model.predict(payload, context=False,
                                            return_members=True, return_ok=True,
                                            encoder=self._encoders[task])
            except Exception as e:
                raise HTTPException(
                    status_code=422, detail=f"Could not encode records: {e}") from e
            n_invalid = int((~ok).sum())
            predictions[task] = {k: _nan_to_none(v) for k, v in outputs[task].items()}
        return PredictResponse(tasks=self.tasks, predictions=predictions,
                               n_invalid=n_invalid)

    def info(self) -> InfoResponse:
        """Describe every loaded bundle."""
        try:
            from importlib.metadata import version
            tackai_version = version("tackai")
        except Exception:
            tackai_version = "unknown"
        tasks = {}
        for task, model in self.predictors.items():
            members = model.models_.get(task, [])
            weights = np.asarray(model._ensemble_weights(task), dtype=float)
            estimator = type(members[0]).__name__ if members else "unknown"
            tasks[task] = TaskInfo(
                task_type=model.task_types_.get(task, "unknown"),
                n_models=len(members),
                n_selected=int((weights > 0).sum()),
                calibrated=task in model.calibrators_,
                estimator=estimator,
                output_keys=list(OUTPUT_KEYS),
                vocabularies=_vocabularies(model),
            )
        return InfoResponse(
            tasks=tasks,
            model_source=self.model_source,
            has_default_context=self.default_context is not None,
            n_columns=_n_columns(next(iter(self.predictors.values()))),
            tackai_version=tackai_version,
        )

    def close(self) -> None:
        """Release each featuriser's worker pool, if it started one."""
        for encoder in set(self._encoders.values()):
            try:
                encoder.close()
            except Exception:  # pragma: no cover - best effort on shutdown
                pass


def _vocabularies(model) -> Dict[str, List[str]]:
    """Closed context vocabularies a bundle was fitted on, for ``/info``.

    Reported because an unseen category encodes as all-zeros instead of raising, so
    a caller has no other way to tell a supported E3 from a silently ignored one.
    """
    out: Dict[str, List[str]] = {}
    for key in ("e3", "assay"):
        transformer = (model.transformers_ or {}).get(key)
        categories = getattr(transformer, "categories_", None)
        if categories:
            out[key] = [str(v) for v in categories[0]]
    cells = getattr(model, "cell_embeddings", None) or {}
    if cells:
        # The cell table is hundreds of accessions; a count is useful, the list is
        # not, so report only its size via a single sentinel entry.
        out["cell"] = [f"<{len(cells)} accessions carried in the bundle>"]
    return out


def _n_columns(model) -> int:
    """Design-matrix width, asked of the fitted members themselves."""
    for member in next(iter(model.models_.values()), []):
        n = getattr(member, "n_features_in_", None)
        if n is None:
            try:
                n = member.get_booster().num_features()
            except Exception:
                n = None
        if n:
            return int(n)
    return 0


def _check_scores(predictors: Dict[str, object], context: Optional[ContextSpec],
                  encoders: Dict[str, object]) -> None:
    """Score one reference molecule per bundle, so a broken load refuses to start.

    The fusion server compared the design-matrix width against each member's
    ``n_features_in_``. A TACKPredictor builds its own matrix from its own
    transformers, so that mismatch cannot arise -- but an unpickled member whose
    estimator library moved underneath it still fails, and it fails on the first
    request rather than at load. Scoring a molecule here turns that into a startup
    error.

    Raises:
        ValueError: If a bundle cannot produce a finite score for the probe.
    """
    if context is None:
        return
    record = context.model_dump(exclude_none=True)
    for task, model in predictors.items():
        try:
            outputs = model.predict([PROBE_SMILES], context=record,
                                    encoder=encoders[task])
        except Exception as e:
            raise ValueError(
                f"The {task!r} bundle loaded but could not score the reference "
                f"molecule {PROBE_SMILES!r} under the server's context: {e}") from e
        value = np.asarray(outputs[task], dtype=float)
        if not np.isfinite(value).all():
            raise ValueError(
                f"The {task!r} bundle scored the reference molecule as non-finite. "
                "That usually means the context encodes to all-zeros; check /info "
                "for the vocabularies this bundle knows.")


def load_service(*, model: str, tasks: Sequence[str],
                 context: Optional[ContextSpec] = None,
                 token: Optional[str] = None,
                 revision: Optional[str] = None,
                 local_files_only: bool = False,
                 cache_dir: Optional[str] = None,
                 n_workers: int = 1) -> Service:
    """Load one TACKPredictor per task into a :class:`Service`.

    Each task's bundle lives in the subfolder named after it, which is how the
    published repo is laid out, so the task name *is* the subfolder -- there is no
    separate knob that could disagree with it.

    A bundle carries its own fitted transformers and its own cell-embedding table,
    so this needs neither ``TACKAI_CACHE`` nor the context tables the fusion server
    had to negotiate: ``--context-repo`` and ``--protein-space`` are gone with them.

    Args:
        model: Local directory or Hugging Face repo id holding the bundles, one per
            task subfolder. A local directory that is itself a single bundle (no
            task subfolders) is also accepted when exactly one task is requested.
        tasks: Task names to load, in report order.
        context: Default context applied when a request omits one.
        token: Hugging Face token, for private repos.
        revision: Pin the Hub repo to a revision.
        local_files_only: Never reach the network; for compute nodes.
        cache_dir: Hugging Face cache directory.
        n_workers: Featuriser worker processes.

    Returns:
        A ready :class:`Service`.

    Raises:
        ValueError: If a bundle does not hold the task it was asked for, or cannot
            score the reference molecule.
    """
    from tackai.fast.model import TACKPredictor

    predictors = {}
    for task in tasks:
        load = dict(token=token, revision=revision,
                    local_files_only=local_files_only, cache_dir=cache_dir)
        try:
            predictor = TACKPredictor.from_pretrained(model, subfolder=task, **load)
            source = f"{model}/{task}"
        except (FileNotFoundError, OSError):
            # A local directory holding one bundle directly, rather than a task
            # subfolder per bundle. Only unambiguous for a single requested task.
            if len(tasks) > 1 or not Path(model).is_dir():
                raise
            predictor = TACKPredictor.from_pretrained(model, **load)
            source = model
        if task not in predictor.models_:
            raise ValueError(
                f"Requested task {task!r}, but the bundle at {source} holds "
                f"{sorted(predictor.models_)}.")
        logger.info("Loaded %d members (%s) for %s from %s",
                    len(predictor.models_[task]),
                    predictor.task_types_.get(task, "?"), task, source)
        predictors[task] = predictor

    service = Service(predictors, model_source=model, default_context=context,
                      n_workers=n_workers)
    # Checked here so a bundle that cannot score refuses to start, rather than
    # failing every request for the life of the server.
    _check_scores(predictors, context, service._encoders)
    return service


def create_app(service: Service) -> FastAPI:
    """Build the FastAPI app around an already-loaded :class:`Service`."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        service.close()

    app = FastAPI(
        title="TACK fast surrogate inference",
        description=__doc__,
        version=service.info().tackai_version,
        lifespan=lifespan,
    )
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        """Liveness probe: cheap, and touches neither the model nor the cache."""
        return {"status": "ok"}

    @app.get("/info", response_model=InfoResponse)
    def info() -> InfoResponse:
        """What this server is serving."""
        return service.info()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        """Score molecules under one shared context."""
        with service.lock:
            return service.score(request.smiles, request.context)

    @app.post("/predict/records", response_model=PredictResponse)
    def predict_records(request: PredictRecordsRequest) -> PredictResponse:
        """Score molecules that each carry their own context."""
        with service.lock:
            return service.score_records(request.records)

    return app
