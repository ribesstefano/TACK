
from __future__ import annotations

import errno
import json
import pickle
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Literal

import numpy as np
import pandas as pd
import xgboost as xgb
from huggingface_hub import CommitInfo, HfApi, snapshot_download
from rdkit import Chem
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, log_loss,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from tackai.fusion.context import normalize_assay
from tackai.fusion.data import scaffold_groups
from tackai.fusion.mol_encoder import DESCRIPTOR_NAMES, MolEncoder
from tackai.training.splitting import butina_clusters
from tackai.data.utils import get_cache_dir


class TACKPredictor:
    """Fit pickle-able fold ensembles using this notebook's feature representations.

    Args:
        fp_size: Number of Morgan fingerprint bits.
        radius: Morgan radius; chirality is included by MolEncoder.
        descriptors: RDKit descriptor names, or None for fingerprints only.
        ngram_range: Character n-gram range for POI amino-acid sequences.
        cell_embeddings: Optional precomputed cell-ID-to-vector lookup override.
            No CellEmbedding instance needs to be supplied or serialized.
        estimator: Optional cloneable, pickle-able sklearn estimator, or mapping
            from target column to estimator. Defaults to XGBoost for each target.
            Ridge, sklearn MLP and GaussianProcess estimators/pipelines work here;
            a PyTorch model needs a pickle-able sklearn-compatible wrapper.
        task_types: Optional target-to-'regression'/'classification' overrides.
            'activity' defaults to binary classification; other columns to regression,
            unless a supplied estimator identifies itself as a classifier.
        model_params: XGBoost parameter overrides, ignored for custom estimators.
        default_time: Hours used for missing time values.
        butina_cutoff: Tanimoto distance cutoff for Butina clustering.
        n_jobs: XGBoost worker threads.
        cell_encoding: 'auto' loads the local cell embedding cache when available,
            otherwise fits one-hot features. 'embedding' requires the cache or an
            explicit lookup; 'onehot' always fits one-hot features.
        cell_embedding_file: Optional NPZ cache path. Defaults to the notebook's
            cell_embeddings_model=sentence-transformer_pooling=mean.npz in
            TACKAI_CACHE. An explicit path must exist. No downloads are performed.

    Notes:
        Inputs use smiles, e3 (gene/name), poi (sequence), cell (ID), assay and time
        (hours). Targets are used as supplied; prepare dmax/pdc50/activity upstream.
        Feature order is smiles (fingerprint then descriptors), cell, poi, e3,
        assay, time. Classifier predictions are probabilities for label 1.
        All transformers are fitted on the full frame before CV as requested;
        reported CV metrics therefore use a shared, transductive representation.
        Save/load serializes state dictionaries, avoiding notebook-class references.
        Cached cell vectors are bundled with the model, so restoration and prediction
        need no external cache or live sentence-transformer. Unknown IDs get zeros.
        For post-training adjustment, run caruana(selection_df) before
        calibrate(calibration_df). Use data disjoint from training and from each
        other; keep an additional untouched test set for final evaluation.
        Calibration adjusts the pooled point prediction, not individual members
        or uncertainty intervals. Both weights and calibration persist in the bundle.

    Examples:
        >>> model = TACKPredictor()
        >>> report = model.fit(train_df, ['dmax', 'activity'], split_strategy='scaffold', verbose=1)
        >>> model.transform_context(train_df.iloc[0].to_dict())
        >>> predictions = model.predict(['CCO', 'CCN'])
        >>> # Use an absolute writable directory, mounted into your container.
        >>> model_dir = Path(get_cache_dir()) / 'protac_models' / 'example'
        >>> model.save_pretrained(model_dir)
        >>> restored = TACKPredictor.from_pretrained(model_dir)
        >>> # model.push_to_hub('username/protac-model', private=True)
    """

    CONTEXT_KEYS = ('cell', 'poi', 'e3', 'assay', 'time')
    FEATURE_KEYS = ('smiles', *CONTEXT_KEYS)
    FORMAT = 'notebook-protac-predictor/v1'

    def __init__(
        self,
        fp_size: int = 512,
        radius: int = 2,
        descriptors: Sequence[str] | None = DESCRIPTOR_NAMES,
        ngram_range: tuple[int, int] = (1, 2),
        cell_embeddings: Mapping[str, Sequence[float]] | None = None,
        estimator: BaseEstimator | dict[str, BaseEstimator] | None = None,
        task_types: dict[str, Literal['regression', 'classification']] | None = None,
        model_params: dict[str, Any] | None = None,
        default_time: float = 24.0,
        butina_cutoff: float = 0.6,
        n_jobs: int = 4,
        cell_encoding: Literal['auto', 'embedding', 'onehot'] = 'auto',
        cell_embedding_file: str | Path | None = None,
    ) -> None:
        """Store configuration without loading external embeddings or training models."""
        if fp_size < 1 or radius < 0 or not 0 <= butina_cutoff <= 1:
            raise ValueError('Require fp_size > 0, radius >= 0 and 0 <= butina_cutoff <= 1.')
        if not np.isfinite(default_time):
            raise ValueError('default_time must be finite.')
        if cell_encoding not in ('auto', 'embedding', 'onehot'):
            raise ValueError('cell_encoding must be auto, embedding or onehot.')
        if cell_encoding == 'onehot' and (cell_embeddings is not None or cell_embedding_file is not None):
            raise ValueError('Cell lookups/cache paths cannot be combined with cell_encoding="onehot".')
        # Resolve descriptor order now, but never retain RDKit function objects.
        descriptor_names = MolEncoder(radius=radius, fp_size=fp_size,
                                      descriptors=descriptors).descriptors
        self.config = dict(fp_size=fp_size, radius=radius, descriptors=descriptor_names,
                           ngram_range=tuple(ngram_range), task_types=dict(task_types or {}),
                           model_params=dict(model_params or {}), default_time=default_time,
                           butina_cutoff=butina_cutoff, n_jobs=n_jobs,
                           cell_encoding=cell_encoding,
                           cell_embedding_file=None if cell_embedding_file is None
                           else str(Path(cell_embedding_file).expanduser().resolve()))
        self.estimator = estimator
        pickle.dumps(estimator)  # Fail early for local functions/non-pickle-able wrappers.
        self.cell_embeddings = None if cell_embeddings is None else {
            str(k): np.asarray(v, dtype=np.float32).copy() for k, v in cell_embeddings.items()
        }
        self._validate_cell_embeddings()
        self.transformers_: dict[str, Any] = {}
        self.context_: dict[str, np.ndarray] | None = None
        self.models_: dict[str, list[BaseEstimator]] = {}
        self.task_types_: dict[str, str] = {}
        self.training_results_: dict[str, Any] = {}
        self.weights_: dict[str, np.ndarray] = {}
        self.calibrators_: dict[str, dict[str, Any]] = {}
        self.caruana_results_: pd.DataFrame = pd.DataFrame()
        self.calibration_results_: pd.DataFrame = pd.DataFrame()

    def _validate_cell_embeddings(self) -> None:
        """Check that cell lookup vectors are finite and have a shared width."""
        if self.cell_embeddings is None:
            return
        vectors = list(self.cell_embeddings.values())
        if (not vectors or any(v.ndim != 1 or not v.size or not np.isfinite(v).all()
                               or v.shape != vectors[0].shape for v in vectors)):
            raise ValueError('cell_embeddings must contain finite vectors of equal width.')

    def _load_cell_embeddings(self) -> None:
        """Load local numeric vectors once; keep the fitted model independent of its cache."""
        if self.cell_embeddings is not None:
            return
        # Older bundles omitted cell_encoding and used one-hot unless given a lookup.
        mode = self.config.get('cell_encoding', 'onehot')
        if mode == 'onehot':
            return
        filename = self.config.get('cell_embedding_file')
        path = (Path(filename) if filename else Path(get_cache_dir()) /
                'cell_embeddings_model=sentence-transformer_pooling=mean.npz')
        if not path.is_file():
            if mode == 'embedding' or filename is not None:
                raise FileNotFoundError(f'Cell embedding cache not found: {path}. '
                                        'Set cell_embedding_file or use cell_encoding="onehot".')
            return
        with np.load(path, allow_pickle=False) as cached:
            embeddings = {k: np.asarray(cached[k], dtype=np.float32).copy() for k in cached.files}
        self.cell_embeddings = embeddings
        try:
            self._validate_cell_embeddings()
        except ValueError:
            self.cell_embeddings = None
            raise

    @staticmethod
    def _as_lists(data: Any) -> dict[str, list[Any]]:
        """Normalize records, column dictionaries, dataframes or SMILES into lists."""
        if isinstance(data, pd.DataFrame):
            if not data.columns.is_unique:
                raise ValueError('Dataframe columns must be unique.')
            return data.to_dict(orient='list')
        if isinstance(data, Mapping):
            columns = {k: list(v) if pd.api.types.is_list_like(v) else [v]
                       for k, v in data.items()}
            lengths = {len(v) for v in columns.values()}
            if len(lengths) > 1:
                raise ValueError('Dictionary columns must have equal lengths.')
            return columns
        if isinstance(data, (list, tuple)):
            if all(isinstance(s, str) for s in data):
                return {'smiles': list(data)}
            if data and all(isinstance(row, Mapping) for row in data):
                keys = set(data[0])
                if any(set(row) != keys for row in data):
                    raise ValueError('Every record must contain the same keys.')
                return {k: [row[k] for row in data] for k in data[0]}
        raise TypeError('Expected a SMILES list, dictionary, list of dictionaries or dataframe.')

    @staticmethod
    def _require(columns: dict[str, list[Any]], keys: Sequence[str]) -> None:
        """Check required keys while allowing explicitly missing feature values."""
        missing = set(keys) - columns.keys()
        if missing:
            raise ValueError(f'Missing input keys: {sorted(missing)}.')

    def _clean_context(self, columns: dict[str, list[Any]]) -> dict[str, list[Any]]:
        """Normalize context text and fill missing assay times deterministically."""
        self._require(columns, self.CONTEXT_KEYS)
        clean = {k: pd.Series(columns[k], dtype='object').fillna('').astype(str).tolist()
                 for k in self.CONTEXT_KEYS if k != 'time'}
        clean['assay'] = [normalize_assay(s) for s in clean['assay']]
        times = pd.to_numeric(pd.Series(columns['time'], dtype='object'), errors='raise')
        times = times.fillna(self.config['default_time']).to_numpy(dtype=np.float32)
        if not np.isfinite(times).all():
            raise ValueError('time must contain finite hours or missing values.')
        clean['time'] = times.tolist()
        return clean

    def _fit_transformers(self, columns: dict[str, list[Any]]) -> None:
        """Fit full-data TF-IDF and categorical vocabularies before cross-validation."""
        self._load_cell_embeddings()
        clean = self._clean_context(columns)
        poi = TfidfVectorizer(lowercase=False, analyzer='char',
                              ngram_range=self.config['ngram_range'], dtype=np.float32)
        # A placeholder gives entirely missing sequences a stable zero representation.
        poi.fit([s for s in clean['poi'] if s.strip()] or ['UNKNOWN'])
        self.transformers_ = {'poi': poi}
        for key in ('e3', 'assay', 'cell'):
            if key == 'cell' and self.cell_embeddings is not None:
                continue
            encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                    dtype=np.float32)
            encoder.fit(np.asarray(clean[key], dtype=object).reshape(-1, 1))
            self.transformers_[key] = encoder
        self.context_ = None  # A refit invalidates the previous cached representation.

    def _context_blocks(self, columns: dict[str, list[Any]]) -> dict[str, np.ndarray]:
        """Transform each nonmolecular input using its fitted transformer."""
        if not self.transformers_:
            raise RuntimeError('Call fit or from_pretrained before transforming inputs.')
        clean = self._clean_context(columns)
        n = len(clean['time'])
        blocks = {}
        for key in self.CONTEXT_KEYS:
            if key == 'time':
                block = np.asarray(clean[key], dtype=np.float32).reshape(n, 1)
            elif key == 'cell' and self.cell_embeddings is not None:
                width = len(next(iter(self.cell_embeddings.values())))
                zero = np.zeros(width, dtype=np.float32)
                block = np.asarray([self.cell_embeddings.get(s, zero) for s in clean[key]],
                                   dtype=np.float32).reshape(n, width)
            elif key == 'poi':
                width = len(self.transformers_[key].vocabulary_)
                block = (self.transformers_[key].transform(clean[key]).toarray() if n
                         else np.empty((0, width), dtype=np.float32))
            else:
                width = len(self.transformers_[key].categories_[0])
                block = (self.transformers_[key].transform(np.asarray(clean[key], dtype=object)
                                                          .reshape(n, 1)) if n
                         else np.empty((0, width), dtype=np.float32))
            blocks[key] = np.asarray(block, dtype=np.float32)
        return blocks

    def transform_context(
        self, context: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        """Transform and cache exactly one context; return copies of its feature blocks."""
        columns = self._as_lists(context)
        self._require(columns, self.CONTEXT_KEYS)
        if len(columns['time']) != 1:
            raise ValueError('The cached context must contain exactly one row.')
        self.context_ = self._context_blocks(columns)
        return {k: v.copy() for k, v in self.context_.items()}

    @staticmethod
    def _mask_invalid(value: np.ndarray, ok: np.ndarray | None) -> np.ndarray:
        """Write NaN at the rows whose SMILES did not parse.

        Applied before any tensor conversion, so a caller asking for torch still
        gets torch. `ok` of None means nothing was masked and the value is
        returned untouched.
        """
        if ok is None or ok.all():
            return value
        masked = np.asarray(value, dtype=np.float64).copy()
        if masked.shape[0] == ok.shape[0]:
            # A zero feature row predicts a number, and that number is meaningless.
            # NaN is the caller's signal to drop the molecule, not to trust it.
            masked[~ok] = np.nan
        return masked

    @staticmethod
    def _return_tensor(value: np.ndarray, return_tensor: Literal['np', 'pt']) -> Any:
        """Return NumPy by default, importing PyTorch only when explicitly requested."""
        if return_tensor == 'np':
            return value
        if return_tensor == 'pt':
            import torch
            return torch.from_numpy(value.copy())
        raise ValueError("return_tensor must be 'np' or 'pt'.")

    def transform(
        self,
        inputs: list[str] | dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        context: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame | Literal[False] | None = None,
        return_dict: bool = False,
        return_tensor: Literal['np', 'pt'] = 'np',
        return_ok: bool = False,
        encoder: MolEncoder | None = None,
    ) -> Any:
        """Return concatenated features or a dictionary keyed by the six input fields.

        Args:
            inputs: SMILES list or records with all six feature keys.
            context: None uses cached context when available, otherwise record fields;
                False requires context in inputs; an explicit raw context overrides both.
                One context row broadcasts, or supply one context row per input.
            return_dict: Return individual blocks; 'smiles' combines bits and descriptors.
            return_tensor: 'np' for NumPy or 'pt' for CPU PyTorch tensors.
            return_ok: Also return the per-row validity mask, and do not raise on an
                unparseable or empty SMILES. Training wants the exception -- a bad
                row there is a data error -- but a server must answer a generative
                loop with a value in place, so it asks for the mask instead.
            encoder: A :class:`MolEncoder` to featurise with, instead of the private
                uncached one built per call. A server holds one cached encoder and
                passes it to every task's predictor, so a molecule is fingerprinted
                once per request rather than once per task; RDKit featurisation
                dominates the cost of scoring a batch. Its geometry must match this
                bundle's.

        Returns:
            The feature matrix (or block dictionary), and with ``return_ok`` a
            ``(result, ok)`` pair. Rows where ``ok`` is False carry the zero
            features MolEncoder returns and mean nothing.
        """
        if return_tensor not in ('np', 'pt'):
            raise ValueError("return_tensor must be 'np' or 'pt'.")
        if not self.transformers_:
            raise RuntimeError('Call fit or from_pretrained before transforming inputs.')
        columns = self._as_lists(inputs)
        self._require(columns, ('smiles',))
        smiles = columns['smiles']
        usable = np.array([isinstance(s, str) and bool(s.strip()) for s in smiles],
                          dtype=bool)
        if not usable.all():
            if not return_ok:
                raise ValueError('smiles must contain nonempty strings.')
            # Featurise a placeholder so the row count still lines up; `usable`
            # masks the result out below.
            smiles = [s if good else 'C' for s, good in zip(smiles, usable)]
        if encoder is None:
            # Rebuild the lightweight RDKit encoder so its unpickle-able callables
            # stay local.
            encoder = MolEncoder(radius=self.config['radius'],
                                 fp_size=self.config['fp_size'],
                                 descriptors=self.config['descriptors'], use_cache=False)
        elif (encoder.radius, encoder.fp_size, list(encoder.descriptors)) != (
                self.config['radius'], self.config['fp_size'],
                list(self.config['descriptors'])):
            # Silently featurising at the wrong geometry would shift every
            # prediction while the matrix width still looked plausible.
            raise ValueError(
                f'The supplied encoder is radius {encoder.radius}, {encoder.fp_size} '
                f'bits, {len(encoder.descriptors)} descriptors, but this bundle was '
                f"fitted at radius {self.config['radius']}, {self.config['fp_size']} "
                f"bits, {len(self.config['descriptors'])} descriptors.")
        fp, desc, valid = encoder.featurize(smiles)
        valid = valid & usable
        if not return_ok and not valid.all():
            raise ValueError(f'Invalid SMILES at input positions {np.flatnonzero(~valid).tolist()}.')
        if context is False:
            context_blocks = self._context_blocks(columns)
        elif context is None:
            context_blocks = (self.context_ if self.context_ is not None
                              else self._context_blocks(columns))
        elif isinstance(context, (Mapping, list, pd.DataFrame)):
            context_blocks = self._context_blocks(self._as_lists(context))
        else:
            raise TypeError('context must be None, False or raw context records.')
        blocks = {'smiles': np.concatenate((fp, desc), axis=1)}
        for key in self.CONTEXT_KEYS:
            block = context_blocks[key]
            if len(block) == 1:
                block = np.repeat(block, len(smiles), axis=0)
            elif len(block) != len(smiles):
                raise ValueError('Context must contain one row or one row per SMILES.')
            blocks[key] = block
        if return_dict:
            result = {k: self._return_tensor(v.copy(), return_tensor)
                      for k, v in blocks.items()}
            return (result, valid) if return_ok else result
        matrix = np.concatenate([blocks[k] for k in self.FEATURE_KEYS], axis=1)
        result = self._return_tensor(matrix, return_tensor)
        return (result, valid) if return_ok else result

    def _new_model(self, target: str, seed: int) -> BaseEstimator:
        """Clone a custom estimator or build the notebook's histogram XGBoost model."""
        template = (self.estimator.get(target) if isinstance(self.estimator, dict)
                    else self.estimator)
        kind = self.config['task_types'].get(target)
        if kind is None:
            kind = ('classification' if (is_classifier(template) if template is not None
                                        else target == 'activity') else 'regression')
        if kind not in ('classification', 'regression'):
            raise ValueError(f'Invalid task type for {target}: {kind!r}.')
        self.task_types_[target] = kind
        if template is not None:
            model = clone(template)
            if is_classifier(model) != (kind == 'classification'):
                raise ValueError(f'Estimator and task type disagree for {target}.')
            # Seed nested pipelines too, while preserving intentionally supplied seeds.
            seeds = {k: seed for k, v in model.get_params(deep=True).items()
                     if k.endswith('random_state') and v is None}
            model.set_params(**seeds)
        else:
            params = dict(n_estimators=250, max_depth=3, learning_rate=0.05,
                          min_child_weight=5.0, subsample=0.8, colsample_bytree=0.8,
                          reg_alpha=0.1, reg_lambda=5.0, gamma=0.0, tree_method='hist',
                          n_jobs=self.config['n_jobs'], random_state=seed)
            params.update(self.config['model_params'])
            model = (xgb.XGBClassifier(**params) if kind == 'classification'
                     else xgb.XGBRegressor(**params))
        if kind == 'classification' and not hasattr(model, 'predict_proba'):
            raise TypeError('Binary classifiers must implement predict_proba.')
        pickle.dumps(model)
        return model

    def _model_predict(self, model: BaseEstimator, matrix: np.ndarray, target: str) -> np.ndarray:
        """Return regression predictions or the probability of binary class 1."""
        if self.task_types_[target] == 'classification':
            positive = list(model.classes_).index(1)
            return np.asarray(model.predict_proba(matrix)[:, positive], dtype=np.float64)
        return np.asarray(model.predict(matrix), dtype=np.float64).reshape(-1)

    @staticmethod
    def _check_folds(
        folds: Sequence[tuple[int, Sequence[int], Sequence[int]]] | None,
        n_rows: int,
        split_strategy: str,
    ) -> dict[int, list[tuple[np.ndarray, np.ndarray]]] | None:
        """Validate explicit partitions and convert them to boolean masks per repeat.

        Masks rather than index arrays, because each partition is later intersected
        with a target's labelled rows and a boolean AND states that directly.

        Args:
            folds: Sequence of ``(repeat, train_positions, validation_positions)``.
            n_rows: Rows in the frame being fitted.
            split_strategy: Must be ``'random'``; partitions already carry grouping.

        Returns:
            None when ``folds`` is None, else repeat index to its ordered list of
            ``(train_mask, validation_mask)`` pairs.

        Raises:
            ValueError: If a partition overlaps itself, leaves a side empty, falls
                outside the frame, or if repeats hold unequal fold counts.
        """
        if folds is None:
            return None
        if split_strategy != 'random':
            raise ValueError("Explicit folds require split_strategy='random'; the "
                             'partitions already encode the grouping.')
        if not len(folds):
            raise ValueError('folds must contain at least one partition.')
        plan: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for entry in folds:
            if len(entry) != 3:
                raise ValueError('Each fold must be (repeat, train_positions, '
                                 'validation_positions).')
            repeat, train, valid = entry
            if not isinstance(repeat, (int, np.integer)) or repeat < 0:
                raise ValueError('Fold repeat must be a nonnegative integer.')
            train = np.asarray(train, dtype=np.int64).ravel()
            valid = np.asarray(valid, dtype=np.int64).ravel()
            if not train.size or not valid.size:
                raise ValueError(f'Repeat {repeat} has an empty training or validation side.')
            for name, part in (('training', train), ('validation', valid)):
                if part.min() < 0 or part.max() >= n_rows:
                    raise ValueError(f'Repeat {repeat} {name} positions fall outside the frame.')
                if np.unique(part).size != part.size:
                    raise ValueError(f'Repeat {repeat} {name} positions contain duplicates.')
            if np.intersect1d(train, valid).size:
                raise ValueError(f'Repeat {repeat} has rows in both training and validation.')
            train_mask = np.zeros(n_rows, dtype=bool)
            train_mask[train] = True
            valid_mask = np.zeros(n_rows, dtype=bool)
            valid_mask[valid] = True
            plan.setdefault(int(repeat), []).append((train_mask, valid_mask))
        sizes = {len(v) for v in plan.values()}
        if len(sizes) != 1:
            raise ValueError(f'Every repeat must hold the same number of folds; got {sorted(sizes)}.')
        if sorted(plan) != list(range(len(plan))):
            raise ValueError('Fold repeat labels must be consecutive and start at 0.')
        for repeat, pairs in plan.items():
            # Out-of-fold predictions are stored one column per repeat, so two folds
            # of one repeat validating the same row would overwrite each other and a
            # fold's reported metric could come from another fold's model.
            counts = np.sum([valid for _, valid in pairs], axis=0)
            if counts.max() > 1:
                raise ValueError(f'Repeat {repeat} validates {int((counts > 1).sum())} row(s) '
                                 'in more than one fold; validation sets within a repeat '
                                 'must be disjoint.')
        return {repeat: plan[repeat] for repeat in sorted(plan)}

    @staticmethod
    def _metrics(y: np.ndarray, pred: np.ndarray, kind: str) -> dict[str, float]:
        """Compute held-out metrics, leaving undefined AUC/correlations as NaN."""
        if kind == 'classification':
            both = len(np.unique(y)) == 2
            return dict(roc_auc=roc_auc_score(y, pred) if both else np.nan,
                        average_precision=average_precision_score(y, pred) if both else np.nan,
                        log_loss=log_loss(y, pred, labels=[0, 1]),
                        brier=brier_score_loss(y, pred), accuracy=accuracy_score(y, pred >= 0.5))
        variable = len(y) > 1 and np.ptp(y) > 0
        return dict(rmse=float(np.sqrt(mean_squared_error(y, pred))),
                    mae=mean_absolute_error(y, pred),
                    r2=r2_score(y, pred) if variable else np.nan,
                    spearman=float(spearmanr(y, pred).statistic)
                    if variable and np.ptp(pred) > 0 else np.nan)

    def fit(
        self,
        data: pd.DataFrame,
        target_columns: str | list[str],
        split_strategy: Literal['random', 'scaffold', 'butina'] = 'random',
        scaffold_smiles_column: str = 'smiles',
        n_folds: int = 5,
        n_repeats: int = 5,
        random_seed: int = 42,
        verbose: int = 0,
        folds: Sequence[tuple[int, Sequence[int], Sequence[int]]] | None = None,
        refit_transformers_per_fold: bool = False,
    ) -> dict[str, Any]:
        """Fit all transformers, then retain one model per target/repeat/fold.

        Args:
            data: Frame containing six feature keys, target columns and split SMILES.
            target_columns: One numeric target or a list; missing labels are skipped
                independently per target. Binary labels must be 0 and 1.
            split_strategy: Row-random CV, generic Murcko scaffolds, or Butina clusters.
            scaffold_smiles_column: Molecular/warhead SMILES used for grouped splits.
            n_folds: Folds per repeat; never silently reduced. Derived from ``folds``
                when that is supplied.
            n_repeats: Number of independent shuffled CV repeats. Derived from
                ``folds`` when that is supplied.
            random_seed: Seed for splitting and estimators.
            verbose: 0 for no progress, 1 for stages and fold counts, 2 to also
                print held-out fold metrics. True is equivalent to 1.
            folds: Optional explicit partitions as ``(repeat, train_positions,
                validation_positions)`` over this frame's positional index. Each
                partition is intersected with the rows that carry the target's
                label, so one fold set serves targets with different missingness.
                Supplying folds is what makes two runs over different row sets
                comparable fold by fold: generated splits depend on the row set, so
                adding rows would otherwise move every molecule to a new fold.
                Requires ``split_strategy='random'``, since the partitions already
                encode the grouping.
            refit_transformers_per_fold: Measure how much the shared, transductive
                context representation flatters the fold metrics. When true, each
                fold is additionally scored with transformers fitted on that fold's
                training rows alone, recorded as ``transformer_scope='fold'`` rows
                beside the ``'shared'`` rows. Retained members always use the shared
                representation, because members fitted on different vocabularies
                have different widths and could not be pooled.

        Returns:
            Fold metrics, descriptive mean/std/count, aligned out-of-fold predictions
            (one column per repeat), positional split indices, and training statistics.
            Fold models are kept in models_; save_pretrained persists the whole bundle.
        """
        started = perf_counter()
        if verbose not in (0, 1, 2):
            raise ValueError('verbose must be 0, 1 or 2.')

        def log(message: str, level: int = 1) -> None:
            """Emit immediate notebook progress without storing callbacks in the model."""
            if verbose >= level:
                print(f'[TACKPredictor] {message}', flush=True)

        targets = [target_columns] if isinstance(target_columns, str) else list(target_columns)
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError('data must be a nonempty dataframe.')
        if not targets or len(set(targets)) != len(targets):
            raise ValueError('Supply at least one unique target column.')
        if (not isinstance(n_folds, int) or n_folds < 2
                or not isinstance(n_repeats, int) or n_repeats < 1):
            raise ValueError('Require integer n_folds >= 2 and n_repeats >= 1.')
        if split_strategy not in ('random', 'scaffold', 'butina'):
            raise ValueError('split_strategy must be random, scaffold or butina.')
        plan = self._check_folds(folds, len(data), split_strategy)
        if plan is not None:
            n_repeats = len(plan)
            n_folds = len(next(iter(plan.values())))
            log(f'Using {sum(len(v) for v in plan.values())} supplied partitions: '
                f'{n_repeats} repeat(s) x {n_folds} folds.')
        columns = self._as_lists(data)
        self._require(columns, (*self.FEATURE_KEYS, *targets))
        log(f'Preparing {len(data):,} rows; {len(targets)} target(s); '
            f'{n_repeats} repeat(s) x {n_folds} folds ({split_strategy}).')
        groups = None
        if split_strategy != 'random' and plan is None:
            log(f'Building {split_strategy} groups from {scaffold_smiles_column}.')
            self._require(columns, (scaffold_smiles_column,))
            split_smiles = columns[scaffold_smiles_column]
            if any(not isinstance(s, str) or not s.strip() or Chem.MolFromSmiles(s) is None
                   for s in split_smiles):
                raise ValueError('The split SMILES column must contain valid, nonempty SMILES.')
            # Canonicalize first so equivalent spellings cannot form different groups.
            split_smiles = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in split_smiles]
            groups = (scaffold_groups(split_smiles)[0] if split_strategy == 'scaffold'
                      else butina_clusters(split_smiles, cutoff=self.config['butina_cutoff'],
                                           radius=self.config['radius'], n_bits=self.config['fp_size']))
            log(f'Found {len(np.unique(groups)):,} groups.')
        warnings.warn('Transformers are fitted on all rows before CV; metrics use a shared '
                      'representation. Random splits may also share compounds across folds.',
                      UserWarning, stacklevel=2)
        log('Fitting context transformers and loading cached cell features.')
        self._fit_transformers(columns)
        self.cell_encoding_ = 'embedding' if self.cell_embeddings is not None else 'onehot'
        log(f'Cell encoding: {self.cell_encoding_}. Computing fingerprints and descriptors.')
        matrix = self.transform(data, context=False)
        log(f'Feature matrix: {matrix.shape[0]:,} rows x {matrix.shape[1]:,} columns.')
        self.feature_slices_ = {}
        cursor = 0
        for key, block in self.transform(data.iloc[:1], context=False, return_dict=True).items():
            self.feature_slices_[key] = slice(cursor, cursor + block.shape[1])
            cursor += block.shape[1]
        self.models_, self.task_types_, self.training_results_ = {}, {}, {}
        # Refitting changes every member, so discard old weights and calibration.
        self.weights_, self.calibrators_ = {}, {}
        self.caruana_results_, self.calibration_results_ = pd.DataFrame(), pd.DataFrame()
        records, splits, oof = [], [], {}
        # Validate every target and split before starting any expensive fold training.
        for target in targets:
            self.models_[target] = []
            self._new_model(target, random_seed)
            y_all = pd.to_numeric(data[target], errors='raise').to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(y_all).any():
                raise ValueError(f'{target} contains infinite labels.')
            rows = np.flatnonzero(np.isfinite(y_all))
            y = y_all[rows]
            log(f'{target}: {len(rows):,} labelled rows, {self.task_types_[target]}.')
            if len(rows) < n_folds:
                raise ValueError(f'{target} has fewer labelled rows than n_folds.')
            kind = self.task_types_[target]
            if kind == 'classification' and set(np.unique(y)) != {0, 1}:
                raise ValueError(f'{target} must have both binary labels 0 and 1.')
            if plan is None:
                if groups is not None and len(np.unique(groups[rows])) < n_folds:
                    raise ValueError(f'{target} has fewer labelled groups than n_folds.')
                if (groups is None and kind == 'classification'
                        and np.bincount(y.astype(int), minlength=2).min() < n_folds):
                    raise ValueError(f'{target} needs at least n_folds examples per class.')
            oof[target] = np.full((len(data), n_repeats), np.nan)
            for repeat in range(n_repeats):
                seed = random_seed + repeat
                if plan is not None:
                    # Keep only the rows this target actually labels, so one fold set
                    # serves dmax and pdc50 despite their different missingness.
                    labelled = np.zeros(len(data), dtype=bool)
                    labelled[rows] = True
                    fold_pairs = [(np.flatnonzero(labelled & train_mask),
                                   np.flatnonzero(labelled & valid_mask))
                                  for train_mask, valid_mask in plan[repeat]]
                elif groups is not None:
                    cv = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                    fold_pairs = [(rows[tr], rows[va])
                                  for tr, va in cv.split(matrix[rows], y, groups[rows])]
                else:
                    splitter = StratifiedKFold if kind == 'classification' else KFold
                    cv = splitter(n_splits=n_folds, shuffle=True, random_state=seed)
                    fold_pairs = [(rows[tr], rows[va]) for tr, va in cv.split(matrix[rows], y)]
                for fold, (tr, va) in enumerate(fold_pairs):
                    if not len(tr) or not len(va):
                        raise ValueError(f'{target}: repeat {repeat} fold {fold} leaves one side '
                                         'empty after dropping unlabelled rows.')
                    if kind == 'classification' and len(np.unique(y_all[tr])) < 2:
                        raise ValueError(f'{target}: training fold {fold} has one class; '
                                         'use fewer folds or a different grouping.')
                    splits.append(dict(target=target, repeat=repeat, fold=fold,
                                       train_indices=tr, validation_indices=va))
        if refit_transformers_per_fold:
            # A diagnostic pass only. Members fitted on fold-local vocabularies have
            # different widths and cannot be pooled, so these models are discarded
            # and the retained ensemble still uses the shared representation.
            log('Scoring every fold a second time with fold-local transformers, to '
                'measure what the shared context representation is worth.')
            shared_transformers, shared_slices = self.transformers_, self.feature_slices_
            for index, split in enumerate(splits, start=1):
                target, repeat, fold = split['target'], split['repeat'], split['fold']
                tr, va = split['train_indices'], split['validation_indices']
                y = pd.to_numeric(data[target], errors='raise').to_numpy(dtype=float,
                                                                        na_value=np.nan)
                self._fit_transformers({k: [v[i] for i in tr] for k, v in columns.items()})
                fold_matrix = self.transform(data, context=False)
                probe = self._new_model(target, random_seed + repeat * n_folds + fold)
                probe.fit(fold_matrix[tr], y[tr])
                scores = self._metrics(y[va], self._model_predict(probe, fold_matrix[va], target),
                                       self.task_types_[target])
                records.append(dict(target=target, repeat=repeat, fold=fold, n_train=len(tr),
                                    n_valid=len(va), transformer_scope='fold',
                                    n_features=int(fold_matrix.shape[1]), **scores))
                log(f'[fold-local {index}/{len(splits)}] {target}: ' +
                    ', '.join(f'{k}={v:.4g}' for k, v in scores.items()), level=2)
            self.transformers_, self.feature_slices_ = shared_transformers, shared_slices
            self.context_ = None

        for index, split in enumerate(splits, start=1):
            target, repeat, fold = split['target'], split['repeat'], split['fold']
            tr, va = split['train_indices'], split['validation_indices']
            y = pd.to_numeric(data[target], errors='raise').to_numpy(dtype=float, na_value=np.nan)
            model = self._new_model(target, random_seed + repeat * n_folds + fold)
            log(f'[{index}/{len(splits)}] {target}: repeat {repeat + 1}/{n_repeats}, '
                f'fold {fold + 1}/{n_folds}; train={len(tr):,}, valid={len(va):,}.')
            fold_started = perf_counter()
            model.fit(matrix[tr], y[tr])
            pickle.dumps(model)  # Check fitted state as well as the unfitted template.
            self.models_[target].append(model)
            pred = self._model_predict(model, matrix[va], target)
            oof[target][va, repeat] = pred
            scores = self._metrics(y[va], pred, self.task_types_[target])
            records.append(dict(target=target, repeat=repeat, fold=fold, n_train=len(tr),
                                n_valid=len(va), transformer_scope='shared',
                                n_features=int(matrix.shape[1]), **scores))
            log(f'  {perf_counter() - fold_started:.1f}s; ' +
                ', '.join(f'{key}={value:.4g}' for key, value in scores.items()), level=2)
        fold_metrics = pd.DataFrame(records)
        metric_names = [k for k in fold_metrics if k not in
                        ('target', 'repeat', 'fold', 'n_train', 'n_valid',
                         'transformer_scope', 'n_features')]
        # Summarise only the retained representation; the fold-local rows are a
        # separate population and averaging the two together would hide the gap.
        shared = fold_metrics[fold_metrics['transformer_scope'] == 'shared']
        summary = shared.groupby('target')[metric_names].agg(['mean', 'std', 'count'])
        statistics = dict(n_rows=len(data), n_features=matrix.shape[1], n_folds=n_folds,
                          n_repeats=n_repeats, random_seed=random_seed,
                          split_strategy=split_strategy, scaffold_smiles_column=scaffold_smiles_column,
                          n_groups=None if groups is None else len(np.unique(groups)),
                          n_models={k: len(v) for k, v in self.models_.items()},
                          seconds=perf_counter() - started, transformers_fit_on_all_data=True,
                          refit_transformers_per_fold=bool(refit_transformers_per_fold),
                          explicit_folds=plan is not None,
                          cell_encoding=self.cell_encoding_)
        self.training_results_ = dict(fold_metrics=fold_metrics, summary=summary, oof_predictions=oof,
                                      splits=splits, groups=groups, statistics=statistics)
        log(f'Finished {len(splits)} fold models in {statistics["seconds"]:.1f}s.')
        return self.training_results_

    def _member_predictions(self, matrix: np.ndarray, target: str) -> np.ndarray:
        """Predict once per saved member and return a rows-by-members matrix."""
        if not self.training_results_ or not self.models_ or not self.models_.get(target):
            raise RuntimeError('Call fit or load a fitted bundle before predicting.')
        if not len(matrix):
            return np.empty((0, len(self.models_[target])), dtype=np.float64)
        predictions = np.column_stack([
            self._model_predict(model, matrix, target) for model in self.models_[target]
        ])
        if not np.isfinite(predictions).all():
            raise ValueError(f'{target}: members returned nonfinite predictions.')
        if self.task_types_[target] == 'classification' and (
                (predictions < 0).any() or (predictions > 1).any()):
            raise ValueError(f'{target}: classifier probabilities must lie in [0, 1].')
        return predictions

    def _ensemble_weights(self, target: str) -> np.ndarray:
        """Return selected member weights, defaulting to a uniform ensemble."""
        n = len(self.models_[target])
        weights = self.weights_.get(target, np.full(n, 1.0 / n))
        if (weights.shape != (n,) or not np.isfinite(weights).all()
                or (weights < 0).any() or not np.isclose(weights.sum(), 1.0)):
            raise ValueError(f'{target}: invalid ensemble weights for {n} models.')
        return weights

    def _post_training_data(
        self, data: pd.DataFrame,
    ) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Validate held-out labels before predicting; always use each row's own context."""
        if not self.training_results_ or not self.models_ or any(not m for m in self.models_.values()):
            raise RuntimeError('Call fit or load a fitted bundle before selecting or calibrating.')
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError('Provide a nonempty dedicated dataframe with features and target labels.')
        columns = self._as_lists(data)
        self._require(columns, (*self.FEATURE_KEYS, *self.models_))
        labels = {}
        for target in self.models_:
            y = pd.to_numeric(data[target], errors='raise').to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(y).any():
                raise ValueError(f'{target}: held-out labels must be finite or missing.')
            rows = np.flatnonzero(np.isfinite(y))
            if not len(rows):
                raise ValueError(f'{target}: no labelled held-out rows.')
            if self.task_types_[target] == 'classification' and not set(np.unique(y[rows])) <= {0, 1}:
                raise ValueError(f'{target}: held-out binary labels must be 0 and 1.')
            labels[target] = (rows, y[rows])
        return self.transform(data, context=False), labels

    @staticmethod
    def _apply_calibrator(predictions: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
        """Apply a saved point-prediction map without refitting or accessing data files."""
        strategy = calibration['strategy']
        if strategy == 'temperature':
            return expit(logit(np.clip(predictions, 1e-12, 1 - 1e-12)) / calibration['temperature'])
        model = calibration['model']
        if strategy == 'sigmoid':
            scores = logit(np.clip(predictions, 1e-12, 1 - 1e-12))[:, None]
            return model.predict_proba(scores)[:, list(model.classes_).index(1)]
        return model.predict(predictions if strategy == 'isotonic' else predictions[:, None])

    def calibrate(self, data: pd.DataFrame, strategy: str = 'auto') -> pd.DataFrame:
        """Fit a calibration map to each weighted ensemble on a dedicated labelled frame.

        Args:
            data: Calibration rows with all feature/target keys; missing labels are
                skipped per target. Use rows disjoint from training and selection.
                Binary calibration requires both classes; regression needs two rows.
            strategy: 'auto' uses 'linear' for regression and 'sigmoid' for binary
                probabilities. 'linear' fits an affine regression correction;
                'sigmoid' fits logistic regression on pooled probability logits;
                'temperature' scales those logits with no intercept (binary only).
                'isotonic' fits a nondecreasing map for either task type, clipping
                predictions outside the fitted score range to the boundary values.

        Returns:
            Per-target strategies and descriptive before/after calibration metrics.
            These are fit-set metrics, not independent evaluation results.

        Notes:
            Run caruana first if using selection. Repeated calls replace calibration
            using raw weighted predictions, so maps are never composed accidentally.
            Calibration alone is supported for the equal-weight ensemble, with a warning.
        """
        allowed = {'regression': {'linear', 'isotonic'},
                   'classification': {'sigmoid', 'temperature', 'isotonic'}}
        if strategy not in {'auto', 'linear', 'sigmoid', 'temperature', 'isotonic'}:
            raise ValueError('Unknown calibration strategy: ' + repr(strategy))
        matrix, labels = self._post_training_data(data)
        calibrators, records = {}, []
        # Validate every target before fitting; leave existing calibration intact on failure.
        resolved = {}
        for target, (rows, y) in labels.items():
            kind = self.task_types_[target]
            selected = ('linear' if kind == 'regression' else 'sigmoid') if strategy == 'auto' else strategy
            if selected not in allowed[kind]:
                raise ValueError(f'{target}: {selected!r} calibration does not support {kind}.')
            if len(y) < 2 or (kind == 'classification' and len(np.unique(y)) < 2):
                raise ValueError(f'{target}: calibration needs at least two labels and, '
                                 'for classification, both classes.')
            resolved[target] = selected
        if self.caruana_results_.empty:
            warnings.warn('Calibrating the equal-weight ensemble before caruana. Recommended order: '
                          'fit -> caruana(selection_df) -> calibrate(calibration_df). '
                          'Calling caruana later will clear this calibration.', UserWarning, stacklevel=2)
        for target, (rows, y) in labels.items():
            kind, selected = self.task_types_[target], resolved[target]
            raw = self._member_predictions(matrix[rows], target) @ self._ensemble_weights(target)
            if selected == 'linear':
                calibration = dict(strategy=selected, model=LinearRegression().fit(raw[:, None], y))
            elif selected == 'isotonic':
                bounds = dict(y_min=0.0, y_max=1.0) if kind == 'classification' else {}
                model = IsotonicRegression(out_of_bounds='clip', **bounds).fit(raw, y)
                calibration = dict(strategy=selected, model=model)
            elif selected == 'sigmoid':
                scores = logit(np.clip(raw, 1e-12, 1 - 1e-12))[:, None]
                model = LogisticRegression(C=1e4, solver='lbfgs', max_iter=1000).fit(scores, y.astype(int))
                calibration = dict(strategy=selected, model=model)
            else:
                scores = logit(np.clip(raw, 1e-12, 1 - 1e-12))

                def loss(log_temperature: float) -> float:
                    """Compute stable binary log loss for one log temperature."""
                    scaled = scores / np.exp(log_temperature)
                    return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

                optimum = minimize_scalar(loss, bounds=(-3.0, 3.0), method='bounded')
                if not optimum.success or not np.isfinite(optimum.fun):
                    raise RuntimeError(f'{target}: temperature calibration did not converge.')
                # Retain the identity if the bounded fit cannot improve its log loss.
                temperature = float(np.exp(optimum.x)) if optimum.fun < loss(0.0) else 1.0
                calibration = dict(strategy=selected, temperature=temperature)
            adjusted = self._apply_calibrator(raw, calibration)
            calibrators[target] = calibration
            records.append(dict(target=target, strategy=selected, n_rows=len(y),
                                **{f'before_{k}': v for k, v in self._metrics(y, raw, kind).items()},
                                **{f'after_{k}': v for k, v in self._metrics(y, adjusted, kind).items()}))
        self.calibrators_, self.calibration_results_ = calibrators, pd.DataFrame(records)
        return self.calibration_results_.copy()

    def caruana(self, data: pd.DataFrame, n_iterations: int = 100) -> pd.DataFrame:
        """Select nonnegative member weights greedily, with replacement, per target.

        Args:
            data: Dedicated selection frame with all feature/target keys, disjoint
                from training and calibration. Missing labels are skipped per target.
            n_iterations: Number of greedy additions; keep the best prefix of the
                selection trajectory. Repeated selection counts become normalized
                weights. All original fold/repeat models remain stored.

        Returns:
            Per-target selection-set MSE (regression) or log loss (classification),
            weights, chosen member indices, and loss history. Member order matches
            models_[target]: repeat first, then fold. Ties prefer the earlier member.

        Notes:
            Each member predicts once on this frame; every greedy iteration uses
            only the cached prediction matrix. Selection always uses uncalibrated
            outputs. Run this before calibrate; rerunning it clears calibration.
        """
        if isinstance(n_iterations, bool) or not isinstance(n_iterations, int) or n_iterations < 1:
            raise ValueError('n_iterations must be a positive integer.')
        matrix, labels = self._post_training_data(data)
        weights_by_target, records = {}, []
        for target, (rows, y) in labels.items():
            predictions = self._member_predictions(matrix[rows], target)
            n_models = predictions.shape[1]
            kind = self.task_types_[target]

            def losses(candidates: np.ndarray) -> np.ndarray:
                """Score all candidate columns without invoking any member again."""
                if kind == 'regression':
                    return np.mean((candidates - y[:, None]) ** 2, axis=0)
                probabilities = np.clip(candidates, 1e-12, 1 - 1e-12)
                return -np.mean(y[:, None] * np.log(probabilities) +
                                (1 - y[:, None]) * np.log1p(-probabilities), axis=0)

            counts = np.zeros(n_models, dtype=np.int64)
            pooled_sum = np.zeros(len(y), dtype=np.float64)
            best_loss, best_counts, best_iteration = np.inf, counts.copy(), 0
            chosen, history = [], []
            # Adding the same member again is allowed; retain the best complete prefix.
            for iteration in range(1, n_iterations + 1):
                candidate_losses = losses((pooled_sum[:, None] + predictions) / iteration)
                selected = int(np.argmin(candidate_losses))
                score = float(candidate_losses[selected])
                if not np.isfinite(score):
                    raise ValueError(f'{target}: nonfinite Caruana loss.')
                counts[selected] += 1
                pooled_sum += predictions[:, selected]
                chosen.append(selected)
                history.append(score)
                if score < best_loss:
                    best_loss, best_counts, best_iteration = score, counts.copy(), iteration
            weights = best_counts.astype(float) / best_iteration
            weights_by_target[target] = weights
            records.append(dict(target=target, metric='mse' if kind == 'regression' else 'log_loss',
                                n_rows=len(y), n_models=n_models, n_selected=int((weights > 0).sum()),
                                best_iteration=best_iteration, loss=best_loss,
                                uniform_loss=float(losses(predictions.mean(axis=1, keepdims=True))[0]),
                                weights=weights.copy(), selected_indices=chosen[:best_iteration],
                                loss_history=history))
        if self.calibrators_:
            warnings.warn('caruana was called after calibrate: ensemble weights changed, so '
                          'the previous calibration is cleared. Run calibrate again on a '
                          'dedicated calibration dataframe.', UserWarning, stacklevel=2)
        self.weights_, self.caruana_results_ = weights_by_target, pd.DataFrame(records)
        self.calibrators_, self.calibration_results_ = {}, pd.DataFrame()
        return self.caruana_results_.copy(deep=True)

    @staticmethod
    def _weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return the per-row weighted median of a rows-by-members matrix.

        The weighted median is the smallest member value whose cumulative weight
        reaches half the total, computed per row because members are ordered by
        value, not by index.

        Args:
            values: Rows-by-members predictions.
            weights: Nonnegative member weights summing to one.

        Returns:
            One weighted median per row.
        """
        order = np.argsort(values, axis=1)
        ordered = np.take_along_axis(values, order, axis=1)
        cumulative = np.cumsum(weights[order], axis=1)
        # searchsorted is per-row here, so locate the crossing with a comparison.
        reached = cumulative >= 0.5 * cumulative[:, -1:]
        index = np.argmax(reached, axis=1)
        return ordered[np.arange(len(values)), index]

    def _member_statistics(
        self, members: np.ndarray, weights: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Summarise member predictions both unweighted and Caruana-weighted.

        Args:
            members: Rows-by-members prediction matrix.
            weights: Ensemble weights for those members.

        Returns:
            Unweighted ``mean``/``median``/``std`` across every stored member, and
            ``weighted_mean``/``weighted_median``/``weighted_std`` under the
            selection weights. The unweighted family describes how far all members
            disagree; the weighted family describes the ensemble that predicts.
        """
        weighted_mean = members @ weights
        deviation = members - weighted_mean[:, None]
        return {
            'mean': members.mean(axis=1),
            'median': np.median(members, axis=1),
            'std': members.std(axis=1),
            'weighted_mean': weighted_mean,
            'weighted_median': self._weighted_median(members, weights),
            'weighted_std': np.sqrt(np.maximum((deviation ** 2) @ weights, 0.0)),
        }

    def predict(
        self,
        inputs: list[str] | dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        context: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame | Literal[False] | None = None,
        return_tensor: Literal['np', 'pt'] = 'np',
        return_members: bool = False,
        return_ok: bool = False,
        encoder: MolEncoder | None = None,
    ) -> dict[str, Any]:
        """Pool fold predictions with saved weights, then apply any saved calibration map.

        Args:
            inputs: SMILES list or records carrying the six feature keys.
            context: As in :meth:`transform`.
            return_tensor: ``'np'`` for NumPy or ``'pt'`` for CPU PyTorch tensors.
            return_members: Return a dictionary of ensemble statistics per target
                instead of the single calibrated point prediction.
            return_ok: Return ``(predictions, ok)`` and write NaN wherever the SMILES
                did not parse, instead of raising. A server needs an array it can
                align with the population that produced it; see :meth:`transform`.
            encoder: Shared :class:`MolEncoder`; see :meth:`transform`.

        Returns:
            With ``return_members=False``, one array per target holding the
            calibrated weighted prediction. With ``return_members=True``, one
            dictionary per target holding ``raw`` (weighted pooled prediction
            before calibration), ``calibrated`` (equal to ``raw`` when no
            calibration is stored), the unweighted ``mean``/``median``/``std`` over
            all stored members, and the ``weighted_*`` counterparts. ``raw`` and
            ``weighted_mean`` coincide by construction.
        """
        if (not self.training_results_ or not self.models_
                or any(not models for models in self.models_.values())):
            raise RuntimeError('Call fit or load a fitted bundle before predicting.')
        if return_ok:
            matrix, ok = self.transform(inputs, context=context, return_ok=True,
                                        encoder=encoder)
        else:
            matrix, ok = self.transform(inputs, context=context, encoder=encoder), None
        predictions = {}
        for target in self.models_:
            members = self._member_predictions(matrix, target)
            weights = self._ensemble_weights(target)
            raw = members @ weights
            values = raw
            if len(values) and target in self.calibrators_:
                values = self._apply_calibrator(values, self.calibrators_[target])
            if not return_members:
                predictions[target] = self._return_tensor(
                    self._mask_invalid(values, ok), return_tensor)
                continue
            stats = (self._member_statistics(members, weights) if len(members) else
                     {k: np.empty(0, dtype=np.float64) for k in
                      ('mean', 'median', 'std', 'weighted_mean', 'weighted_median', 'weighted_std')})
            predictions[target] = {
                key: self._return_tensor(
                    self._mask_invalid(np.asarray(value, dtype=np.float64), ok),
                    return_tensor)
                for key, value in (dict(raw=raw, calibrated=values) | stats).items()
            }
        return (predictions, ok) if return_ok else predictions

    @staticmethod
    def _plain_index(index: pd.Index) -> pd.Index:
        """An Index with no pandas extension dtype behind it.

        A MultiIndex needs its *levels* rebuilt: its own ``dtype`` is ``object``
        whatever the levels hold, so checking only the top-level dtype passes an
        Arrow-backed MultiIndex straight through. `summary` is exactly that -- the
        column axis of a ``.agg(['mean', 'std', 'count'])`` result.
        """
        if isinstance(index, pd.MultiIndex):
            # Rebuilt from explicit object levels, not `from_tuples`: that re-infers
            # the Arrow-backed string dtype from the Python strings it is handed,
            # exactly as a plain assignment does.
            return pd.MultiIndex(
                levels=[pd.Index(list(level), dtype=object) for level in index.levels],
                codes=[list(code) for code in index.codes],
                names=list(index.names))
        if not isinstance(index.dtype, pd.api.extensions.ExtensionDtype):
            return index
        return pd.Index(list(index), dtype=object, name=index.name)

    @classmethod
    def _portable_frame(cls, frame: pd.DataFrame) -> pd.DataFrame:
        """Rewrite pandas extension columns, and the axes, as plain NumPy ones.

        pandas 3 backs its default string dtype with Arrow and prints it as a bare
        ``str``, so a report frame pickled as-is makes ``pyarrow`` a hard import for
        everyone who loads the bundle -- including ``apptainer/serve.sif``, which
        deliberately carries the smallest dependency set that can host the reward
        endpoints, and any Colab session that installed only the inference extras.
        The reports are provenance, not model state, so they are stored in a form
        every pandas build can read.

        The *column* Index is Arrow-backed too, and converting only the values
        leaves the dependency in place -- which is exactly what one round of this
        fix missed.
        """
        out = frame.copy()
        casts = {column: (float if pd.api.types.is_numeric_dtype(out[column].dtype)
                          else object)
                 for column in out.columns
                 if isinstance(out[column].dtype, pd.api.extensions.ExtensionDtype)}
        if casts:
            # `astype`, never an assignment of a NumPy object array: pandas 3
            # re-infers an assigned array of strings straight back to the
            # Arrow-backed `str` dtype, silently undoing the conversion.
            out = out.astype(casts)
        out.columns = cls._plain_index(out.columns)
        out.index = cls._plain_index(out.index)
        return out

    @classmethod
    def _portable(cls, value: Any) -> Any:
        """Apply :meth:`_portable_frame` everywhere pandas data is reachable.

        Series and Index are handled too, not just DataFrame: the training report
        carries labels as both, and one Arrow-backed object anywhere in the state is
        enough to make `pyarrow` a hard import for the whole bundle.
        """
        if isinstance(value, pd.DataFrame):
            return cls._portable_frame(value)
        if isinstance(value, pd.Index):
            return cls._plain_index(value)
        if isinstance(value, pd.Series):
            if not isinstance(value.dtype, pd.api.extensions.ExtensionDtype):
                return value
            target = (float if pd.api.types.is_numeric_dtype(value.dtype) else object)
            out = value.astype(target)
            out.index = cls._plain_index(out.index)
            return out
        if isinstance(value, dict):
            return {k: cls._portable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            rebuilt = [cls._portable(v) for v in value]
            return type(value)(rebuilt) if isinstance(value, tuple) else rebuilt
        return value

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Save models, weights, calibration and reports to a writable local bundle."""
        path = Path(save_directory).expanduser().absolute()
        # Store state rather than self: a new process only needs to execute this cell.
        state = pickle.dumps(self._portable(self.__dict__),
                             protocol=pickle.HIGHEST_PROTOCOL)
        if b'pyarrow' in state:
            # Checked, not assumed: a single Arrow-backed label anywhere in the
            # state makes `pyarrow` a hard import for every consumer of the
            # bundle, and it is invisible in `dtypes` because pandas 3 prints the
            # Arrow-backed string dtype as a bare `str`.
            raise RuntimeError(
                'The bundle still references pyarrow after conversion, so it would '
                'not load where pyarrow is absent (apptainer/serve.sif, a minimal '
                'Colab install). Extend TACKPredictor._portable to cover whatever '
                'pandas object is carrying it.')
        config_text = json.dumps(dict(format=self.FORMAT, **self.config), indent=2)
        try:
            path.mkdir(parents=True, exist_ok=True)
            (path / 'config.json').write_text(config_text + '\n')
            (path / 'state.pkl').write_bytes(state)
        except OSError as exc:
            if exc.errno in (errno.EROFS, errno.EACCES):
                raise OSError(exc.errno, f'Cannot save model to {path}; cwd={Path.cwd()}. '
                              'Choose an absolute writable directory, such as a mounted '
                              'TACKAI_CACHE directory or a TemporaryDirectory().') from exc
            raise
        return path

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        subfolder: str = '',
    ) -> TACKPredictor:
        """Restore a local bundle or HF model repository; load trusted pickle sources only.

        Execute this cell first in a fresh kernel. Hub authentication, revision,
        cache_dir, local_files_only and subfolder follow huggingface_hub conventions.
        Use the same Python/library versions as training for pickle compatibility.
        """
        if Path(subfolder).is_absolute() or '..' in Path(subfolder).parts:
            raise ValueError('subfolder must stay within the model directory.')
        source = Path(pretrained_model_name_or_path)
        if not source.is_dir():
            prefix = subfolder.rstrip('/') + '/' if subfolder else ''
            source = Path(snapshot_download(str(pretrained_model_name_or_path), repo_type='model',
                                            revision=revision, token=token, cache_dir=cache_dir,
                                            local_files_only=local_files_only,
                                            allow_patterns=[prefix + 'config.json', prefix + 'state.pkl']))
        source = source / subfolder
        config = json.loads((source / 'config.json').read_text())
        if config.pop('format', None) != cls.FORMAT:
            raise ValueError('Unsupported TACKPredictor bundle format.')
        model = cls(**config)
        state = pickle.loads((source / 'state.pkl').read_bytes())
        if json.dumps(state['config'], sort_keys=True) != json.dumps(model.config, sort_keys=True):
            # v1 bundles created before automatic cell loading omitted these options.
            restored_config = dict(model.config)
            for key in ('cell_encoding', 'cell_embedding_file'):
                if key not in state['config'] and key not in config:
                    restored_config.pop(key, None)
            if json.dumps(state['config'], sort_keys=True) != json.dumps(restored_config, sort_keys=True):
                raise ValueError('Saved hyperparameters disagree with config.json.')
        model.__dict__.update(state)
        return model

    def push_to_hub(
        self,
        repo_id: str,
        *,
        token: str | None = None,
        private: bool | None = None,
        revision: str | None = None,
        subfolder: str = '',
        commit_message: str = 'Upload PROTAC predictor',
    ) -> CommitInfo:
        """Create an HF model repository if needed and upload the complete saved bundle."""
        if Path(subfolder).is_absolute() or '..' in Path(subfolder).parts:
            raise ValueError('subfolder must stay within the model repository.')
        with TemporaryDirectory() as directory:
            self.save_pretrained(directory)
            api = HfApi(token=token)
            api.create_repo(repo_id=repo_id, repo_type='model', private=private, exist_ok=True)
            return api.upload_folder(repo_id=repo_id, repo_type='model', folder_path=directory,
                                     path_in_repo=subfolder or None, revision=revision,
                                     commit_message=commit_message)
