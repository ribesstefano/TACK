"""Fast, CPU-only degradation surrogates and the model-selection pipeline around them.

:class:`~tackai.fast.model.TACKPredictor` owns the whole contract: it fits its own
context transformers, holds one estimator per cross-validation fold, selects member
weights greedily, calibrates the pooled prediction, and serialises everything --
cached cell vectors included -- so a restored bundle predicts without the training
machine's ``TACKAI_CACHE``.

The sibling modules support the comparison that picks which estimator to publish:
:mod:`tackai.fast.data` loads and labels the curated measurements,
:mod:`tackai.fast.estimators` declares the estimator families, and
:mod:`tackai.fast.evaluate` scores, ranks and plots them.
"""

from tackai.fast.model import TACKPredictor

__all__ = ['TACKPredictor']
