"""Learning-to-rank surrogate for PROTAC degradation (fast_tack_v7).

Pure numpy/pandas/scipy logic (xgboost only inside ``model``), kept importable in the
RetroTAC training container, where ``tackai.data.datamodule`` is not.
"""
