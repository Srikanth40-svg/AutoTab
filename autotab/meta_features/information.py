"""
autotab.meta_features.information
===================================
Information-theoretic meta-features.

.. note::
   **NOT YET IMPLEMENTED.**
   Implementation is scheduled for Phase 2.

Planned features (6 total)
--------------------------
  info_class_entropy         — H(y) in bits
  info_mean_feature_entropy  — mean H(X_j) across features (binned)
  info_mean_mutual_info      — mean MI(X_j; y) across features
  info_max_mutual_info       — max MI across features
  info_mean_normalized_mi    — mean MI / H(y)  ∈ [0, 1]
  info_equiv_num_features    — H(y) / mean_MI

Implementation notes (planned)
-------------------------------
- Use ``sklearn.feature_selection.mutual_info_classif`` for MI estimation.
  It uses k-NN estimation for continuous features (no discretisation needed).
- Use ``scipy.stats.entropy`` for class and feature entropy.
- Sub-sample to at most 3,000 rows for speed.

Why these features?
-------------------
- Class entropy captures how much information the target carries.
  Low entropy → easy problem (one dominant class).
- MI reveals which features are informative about the target.
  High mean MI → tree-based methods with feature selection may excel.
- Normalised MI ∈ [0,1] makes it comparable across datasets with
  different numbers of classes.
"""

from __future__ import annotations

from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector

# ── NOT YET IMPLEMENTED ───────────────────────────────────────────────
raise NotImplementedError(
    "autotab.meta_features.information is not yet implemented.\n"
    "Implementation is scheduled for Phase 2."
)
