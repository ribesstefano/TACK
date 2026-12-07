"""The three estimator families compared by the fast model-selection pipeline.

Hyperparameters are fixed here rather than tuned per task, so a comparison run
costs one fit per fold. Every estimator is cloneable and pickle-able, which
:class:`tackai.fast.model.TACKPredictor` requires: it clones a template per fold
and pickles both the template and the fitted member.

The Gaussian process needs more care than the tree models. Its exact
log-marginal-likelihood optimisation runs a Cholesky factorisation per L-BFGS
iteration, so letting scikit-learn optimise on a full training fold costs O(n^3)
per iteration -- measured at 21 s for 1,200 rows and extrapolating to roughly
50 minutes per fit at 6,300 rows. :class:`TunedKernelGPRegressor` and
:class:`TunedKernelGPClassifier` therefore fit the kernel on a capped random
subsample of the training rows, freeze it, and solve exactly on all of them. The
hyperparameters are still learned from data, no validation row informs them, and
one fold costs about 90 s instead of 50 minutes.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, RBF, WhiteKernel
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.validation import check_random_state

ESTIMATOR_NAMES: tuple[str, ...] = ('xgboost', 'random_forest', 'gaussian_process')

# Display names for report tables and autorank columns.
ESTIMATOR_LABELS: dict[str, str] = {
    'xgboost': 'XGBoost',
    'random_forest': 'Random forest',
    'gaussian_process': 'Gaussian process',
}

GPKernelMode = Literal['tuned_subsample', 'tuned_full', 'fixed']

# Rows used to fit the GP kernel when the training fold is larger. 1,500 keeps one
# L-BFGS optimisation near 40 s while still estimating three hyperparameters from
# ample data.
GP_KERNEL_ROWS = 1500

XGBOOST_PARAMS: dict[str, Any] = dict(
    n_estimators=400, max_depth=4, learning_rate=0.05, min_child_weight=5.0,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5.0, gamma=0.0,
    tree_method='hist',
)

RANDOM_FOREST_PARAMS: dict[str, Any] = dict(
    n_estimators=500, min_samples_leaf=2, max_features='sqrt', bootstrap=True,
)


def default_kernel(n_features: int) -> Kernel:
    """Build the GP's starting kernel for a design matrix of the given width.

    The length scale starts at sqrt(n_features), the usual heuristic for a
    quantile-normalised matrix: squared distances grow linearly with dimension, so
    a fixed length scale would drive every covariance to zero as blocks are added.

    Args:
        n_features: Columns in the design matrix.

    Returns:
        A ``Constant * RBF + White`` kernel with bounds wide enough for L-BFGS.
    """
    scale = float(np.sqrt(max(n_features, 1)))
    return (ConstantKernel(1.0, (1e-2, 1e2))
            * RBF(scale, (scale * 1e-3, scale * 1e3))
            + WhiteKernel(0.1, (1e-6, 1e1)))


class _TunedKernelGPBase(BaseEstimator):
    """Shared two-stage fit: tune the kernel on a subsample, then solve exactly.

    Scaling lives inside the estimator rather than in a surrounding pipeline so
    that ``n_quantiles`` can be sized against the fold actually being fitted. A
    pipeline would have to guess it at construction and warn on small folds.
    """

    _gp_class: type
    _gp_extra: dict[str, Any] = {}

    def __init__(
        self,
        *,
        kernel_mode: GPKernelMode = 'tuned_subsample',
        max_kernel_rows: int = GP_KERNEL_ROWS,
        n_quantiles: int = 256,
        random_state: int | None = None,
    ) -> None:
        """Store configuration verbatim, as scikit-learn's clone contract requires."""
        self.kernel_mode = kernel_mode
        self.max_kernel_rows = max_kernel_rows
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        """Rank-normalise the matrix, which bounds descriptors reaching 1e9."""
        self.scaler_ = QuantileTransformer(
            n_quantiles=int(min(self.n_quantiles, len(X))),
            output_distribution='normal', subsample=100_000,
            random_state=None if self.random_state is None else int(self.random_state),
        )
        return self.scaler_.fit_transform(X)

    def _resolve_kernel(self, X: np.ndarray, y: np.ndarray) -> tuple[Kernel, bool, int]:
        """Return the kernel to solve with, whether to keep optimising, and rows used.

        Returns:
            The starting or tuned kernel, a flag saying whether the final solve
            should still run the optimiser, and how many rows fitted the kernel.
        """
        if self.kernel_mode not in ('tuned_subsample', 'tuned_full', 'fixed'):
            raise ValueError("kernel_mode must be 'tuned_subsample', 'tuned_full' or 'fixed'.")
        start = default_kernel(X.shape[1])
        if self.kernel_mode == 'fixed':
            return start, False, 0
        if self.kernel_mode == 'tuned_full':
            return start, True, len(X)
        if len(X) <= self.max_kernel_rows:
            # Small enough to optimise directly; subsampling would only lose data.
            return start, True, len(X)
        seed = check_random_state(self.random_state)
        rows = seed.choice(len(X), int(self.max_kernel_rows), replace=False)
        probe = self._gp_class(kernel=start, optimizer='fmin_l_bfgs_b', n_restarts_optimizer=0,
                               random_state=None if self.random_state is None else int(self.random_state),
                               **self._gp_extra)
        probe.fit(X[rows], y[rows])
        return probe.kernel_, False, len(rows)

    def _fit_gp(self, X: np.ndarray, y: np.ndarray) -> None:
        """Run both stages and store the solved GP."""
        Xs = self._fit_scaler(X)
        kernel, optimise, kernel_rows = self._resolve_kernel(Xs, y)
        self.gp_ = self._gp_class(
            kernel=kernel, optimizer='fmin_l_bfgs_b' if optimise else None,
            n_restarts_optimizer=0,
            random_state=None if self.random_state is None else int(self.random_state),
            **self._gp_extra)
        self.gp_.fit(Xs, y)
        self.kernel_ = self.gp_.kernel_
        self.kernel_fit_rows_ = kernel_rows
        self.n_features_in_ = int(X.shape[1])

    def _transform(self, X: Any) -> np.ndarray:
        return self.scaler_.transform(np.asarray(X, dtype=np.float64))


class TunedKernelGPRegressor(RegressorMixin, _TunedKernelGPBase):
    """Exact GP regression with a kernel tuned on a capped subsample."""

    _gp_class = GaussianProcessRegressor
    _gp_extra = {'normalize_y': True}

    def fit(self, X: Any, y: Any) -> TunedKernelGPRegressor:
        """Tune the kernel, then solve exactly on every training row.

        Args:
            X: Design matrix.
            y: Continuous targets.

        Returns:
            The fitted estimator.
        """
        self._fit_gp(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64).ravel())
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Return posterior means."""
        return np.asarray(self.gp_.predict(self._transform(X)), dtype=np.float64).ravel()


class TunedKernelGPClassifier(ClassifierMixin, _TunedKernelGPBase):
    """Exact GP classification with a kernel tuned on a capped subsample."""

    _gp_class = GaussianProcessClassifier

    def fit(self, X: Any, y: Any) -> TunedKernelGPClassifier:
        """Tune the kernel, then solve exactly on every training row.

        Args:
            X: Design matrix.
            y: Binary labels.

        Returns:
            The fitted estimator.
        """
        y = np.asarray(y).ravel().astype(int)
        self._fit_gp(np.asarray(X, dtype=np.float64), y)
        # TACKPredictor reads classes_ to locate the positive column, so expose the
        # inner estimator's own ordering rather than re-deriving it.
        self.classes_ = self.gp_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return class probabilities, column order matching ``classes_``."""
        return np.asarray(self.gp_.predict_proba(self._transform(X)), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Return hard class labels."""
        return np.asarray(self.gp_.predict(self._transform(X)))


def build_estimator(
    name: str,
    kind: str,
    *,
    n_jobs: int = 1,
    seed: int = 42,
    gp_kernel_mode: GPKernelMode = 'tuned_subsample',
    gp_max_kernel_rows: int = GP_KERNEL_ROWS,
) -> BaseEstimator:
    """Build one estimator with this pipeline's fixed hyperparameters.

    Args:
        name: One of :data:`ESTIMATOR_NAMES`.
        kind: ``'regression'`` or ``'classification'``.
        n_jobs: Worker threads for the tree models. The GP ignores it; its cost is
            a single threaded Cholesky that BLAS already parallelises.
        seed: Random seed.
        gp_kernel_mode: ``'tuned_subsample'`` tunes the kernel on at most
            ``gp_max_kernel_rows`` training rows and then solves exactly;
            ``'tuned_full'`` optimises on the whole training fold, which is roughly
            25x slower; ``'fixed'`` skips optimisation entirely.
        gp_max_kernel_rows: Subsample cap for ``'tuned_subsample'``.

    Returns:
        A cloneable, pickle-able estimator.

    Raises:
        ValueError: If ``name`` or ``kind`` is unknown.
    """
    if kind not in ('regression', 'classification'):
        raise ValueError("kind must be 'regression' or 'classification'.")
    classify = kind == 'classification'

    if name == 'xgboost':
        import xgboost as xgb

        params = dict(XGBOOST_PARAMS, n_jobs=n_jobs, random_state=seed)
        return (xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', **params)
                if classify else
                xgb.XGBRegressor(objective='reg:squarederror', eval_metric='rmse', **params))

    if name == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        params = dict(RANDOM_FOREST_PARAMS, n_jobs=n_jobs, random_state=seed)
        return (RandomForestClassifier(**params) if classify
                else RandomForestRegressor(**params))

    if name == 'gaussian_process':
        cls = TunedKernelGPClassifier if classify else TunedKernelGPRegressor
        return cls(kernel_mode=gp_kernel_mode, max_kernel_rows=gp_max_kernel_rows,
                   random_state=seed)

    raise ValueError(f'Unknown estimator {name!r}; expected one of {ESTIMATOR_NAMES}.')


def describe_estimators(
    kind: str,
    *,
    gp_kernel_mode: GPKernelMode = 'tuned_subsample',
) -> dict[str, dict[str, Any]]:
    """Report each estimator's hyperparameters for a run's provenance record.

    Args:
        kind: ``'regression'`` or ``'classification'``.
        gp_kernel_mode: The GP kernel strategy in force.

    Returns:
        Mapping of estimator name to its constructor parameters.
    """
    return {
        name: build_estimator(name, kind, gp_kernel_mode=gp_kernel_mode).get_params(deep=False)
        for name in ESTIMATOR_NAMES
    }
