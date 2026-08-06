"""
autotab.pipeline.inference_pipeline
======================================
Online inference pipeline: given a new dataset, produce a recommendation.

.. note::
   **NOT YET IMPLEMENTED.**
   Implementation is scheduled for Phase 3.

Planned responsibilities
------------------------
``InferencePipeline.recommend(csv_path, target_col) -> Recommendation``

Step 1 — Load new dataset
  Read the CSV into a DataFrame.  Detect the target column.
  Apply the same preprocessing as the benchmark loaders
  (imputation, label-encoding) via a ``LocalCSVLoader``.

Step 2 — Extract meta-features
  Apply the same ``CompositeExtractor`` used during training.
  This produces a 1-row DataFrame aligned to the training schema.

Step 3 — Predict
  Call ``MetaLearner.predict()`` and ``predict_proba()`` on the 1-row matrix.

Step 4 — Explain
  Pass the prediction and 1-row feature matrix to ``MetaLearnerExplainer``
  to obtain SHAP-based top-reasons.

Step 5 — (Optional) Train recommended model
  If ``--train`` flag is set, instantiate the recommended algorithm with its
  fixed hyperparameters, fit on the full dataset, and return the fitted model.

Step 6 — Return ``Recommendation`` dataclass

Design choices
--------------
- The inference pipeline loads the meta-learner lazily from disk on first call.
- Feature schema is validated against the trained meta-learner's stored
  ``feature_names_``.  Extra columns are ignored; missing columns get 0.0.

Future extensibility
--------------------
- Streaming inference for large datasets (chunked meta-feature extraction).
- REST API wrapper (FastAPI) around ``InferencePipeline.recommend()``.
"""

from __future__ import annotations

# ── NOT YET IMPLEMENTED ───────────────────────────────────────────────
raise NotImplementedError(
    "autotab.pipeline.inference_pipeline is not yet implemented.\n"
    "Implementation is scheduled for Phase 3."
)
