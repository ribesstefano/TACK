"""Training entry points, imported only when their public names are requested.

Importing the RDKit splitting helpers does not initialize Lightning, torch or
Optuna's global logging. Legacy ``from tackai.training import ...`` callers keep
the same public functions; each is cached after its first access.
"""

_LAZY = {
    "gradient_gaussian_nll": "xgboost_models",
    "train_xgboost": "xgboost_models",
    "tune_xgboost_hyperparameters": "xgboost_models",
    "train_lightning_model": "lightning_models",
    "tune_lightning_hyperparameters": "lightning_models",
    "create_cv_splits": "cross_validation",
    "run_cv_experiment": "cross_validation",
    "save_data_module": "persistence",
    "load_data_module_state": "persistence",
    "save_predictions": "persistence",
    "collect_predictions": "persistence",
    "combined_predictions_path": "persistence",
    "fold_predictions_exist": "persistence",
    "assign_group_column": "splitting",
    "assign_held_out_column": "splitting",
    "bemis_murcko_clusters": "splitting",
    "butina_clusters": "splitting",
    "maxmin_held_out_mask": "splitting",
}
__all__ = list(_LAZY)


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"tackai.training.{_LAZY[name]}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
