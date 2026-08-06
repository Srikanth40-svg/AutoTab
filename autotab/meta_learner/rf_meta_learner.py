"""
autotab.meta_learner.rf_meta_learner
======================================
Random Forest meta-learner.

.. note::
   **NOT YET IMPLEMENTED.**
   Implementation is scheduled for Phase 3.

Why Random Forest as the default meta-learner?
-----------------------------------------------
- Handles small, noisy meta-datasets well (30–50 samples is typical).
- No feature scaling required (important: meta-features have very different
  scales — e.g. n_samples ≈ 5000 vs class_entropy ≈ 0.8).
- Natively produces feature importances (used by the explainer).
- Robust to correlated and irrelevant meta-features.
- Consistent results without hyperparameter tuning on the meta-level.

Planned implementation details
-------------------------------
class RandomForestMetaLearner(MetaLearner):
  - Wraps ``sklearn.ensemble.RandomForestClassifier``.
  - Stores a ``LabelEncoder`` to convert int predictions → algorithm names.
  - Stores ``feature_names_`` to detect schema drift at inference time.
  - ``evaluate_meta_learner(X, y)`` runs Leave-One-Out CV and returns accuracy.
  - ``feature_importances()`` returns a sorted ``pd.Series``.
  - ``save()`` / ``load()`` via ``joblib`` (our ``utils.io`` helpers).

Evaluation
----------
Leave-One-Out CV (LOO-CV) is used on the meta-dataset.
With only 30–50 datasets, LOO maximises training data per fold and gives
the least biased estimate of meta-generalisation.

Future extensibility
--------------------
- Swap RF for a gradient boosting meta-learner (LightGBM, XGBoost).
- Add Bayesian optimisation of the meta-learner's own hyperparameters
  using nested LOO-CV.
"""

from __future__ import annotations

from autotab.meta_learner.base import MetaLearner

# ── NOT YET IMPLEMENTED ───────────────────────────────────────────────
raise NotImplementedError(
    "autotab.meta_learner.rf_meta_learner is not yet implemented.\n"
    "Implementation is scheduled for Phase 3."
)
