"""
autotab.meta_learner.base
==========================
Abstract base class for meta-learners.

This is in the foundation layer.  No ML logic here — only the interface.

Interface contract
------------------
fit(X_meta, y_meta)         → Train on the meta-dataset.
predict(X_query)            → Predicted algorithm names (list[str]).
predict_proba(X_query)      → Per-algorithm confidence (list[dict]).
save(path)                  → Persist trained model.
load(path)   [classmethod]  → Restore trained model.

Design decisions
----------------
- ``predict`` returns *strings* (algorithm names), not integer class
  indices.  Consumers never need to maintain an index-to-name mapping.
- ``predict_proba`` returns a list of dicts for human readability.
  Plotting confidence bars is trivial from a dict.
- The ABC does NOT inherit ``sklearn.BaseEstimator`` so non-sklearn
  meta-learners (e.g. neural networks via PyTorch) can be added freely.

Future extensibility
--------------------
- ``predict_top_k(X_query, k=3)`` for a ranked list of recommendations.
- ``evaluate_loo(X_meta, y_meta)`` for self-evaluation via LOO-CV.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

import pandas as pd


class MetaLearner(ABC):
    """Abstract base class for the meta-learning model."""

    @abstractmethod
    def fit(
        self,
        X_meta: pd.DataFrame,
        y_meta: pd.Series,
    ) -> "MetaLearner":
        """Train on the meta-dataset.

        Parameters
        ----------
        X_meta:
            Meta-feature matrix (one row per benchmark dataset).
        y_meta:
            Best algorithm labels (string algorithm names).

        Returns
        -------
        MetaLearner
            ``self`` for chaining.
        """
        ...

    @abstractmethod
    def predict(self, X_query: pd.DataFrame) -> List[str]:
        """Predict the best algorithm for each query row.

        Returns
        -------
        list[str]
            One algorithm name per row.
        """
        ...

    @abstractmethod
    def predict_proba(self, X_query: pd.DataFrame) -> List[Dict[str, float]]:
        """Return per-algorithm confidence scores for each query row.

        Returns
        -------
        list of dict
            Each dict maps algorithm name → probability (sums to 1.0).
        """
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the trained model to *path*."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "MetaLearner":
        """Restore a trained model from *path*."""
        ...
