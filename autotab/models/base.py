"""
autotab.models.base
===================
Defines the base interface for all algorithm wrappers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np
import pandas as pd


class BaseModelWrapper(ABC):
    """Abstract base class for all candidate algorithm wrappers.
    
    Provides a unified interface across different ML libraries 
    (scikit-learn, xgboost, lightgbm, catboost, tabpfn).
    """

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self._is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseModelWrapper:
        """Fit the model to the training data.
        
        Parameters
        ----------
        X: pd.DataFrame
            Standardized feature matrix.
        y: pd.Series
            Target labels.
            
        Returns
        -------
        self
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels for X.
        
        Parameters
        ----------
        X: pd.DataFrame
            Standardized feature matrix.
            
        Returns
        -------
        np.ndarray
            Predicted class labels.
        """
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for X.
        
        Parameters
        ----------
        X: pd.DataFrame
            Standardized feature matrix.
            
        Returns
        -------
        np.ndarray
            Predicted class probabilities.
        """
        ...

    def evaluate(self, X: pd.DataFrame, y: pd.Series, metric: str = "accuracy") -> float:
        """Evaluate the model on the given dataset.
        
        Parameters
        ----------
        X: pd.DataFrame
            Standardized feature matrix.
        y: pd.Series
            True target labels.
        metric: str
            Scikit-learn scorer name.
            
        Returns
        -------
        float
            Evaluation score.
        """
        # We will use sklearn.metrics to compute this generally
        from sklearn.metrics import get_scorer
        try:
            scorer = get_scorer(metric)
            # Some scorers require estimator, so we wrap self if needed, 
            # but it's simpler to just use metrics directly.
            # We'll mock an estimator interface for scorer compatibility.
            return scorer(self, X, y)
        except Exception:
            raise ValueError(f"Failed to evaluate metric '{metric}'.")

    @abstractmethod
    def save(self, path: str) -> None:
        """Serialize the model to disk."""
        ...

    @abstractmethod
    def load(self, path: str) -> BaseModelWrapper:
        """Load the serialized model from disk."""
        ...

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    # Make wrapper act like an sklearn estimator for cross_val_score/scorers
    @property
    def _estimator_type(self) -> str:
        return "classifier"
        
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return self.kwargs

    def set_params(self, **params: Any) -> BaseModelWrapper:
        self.kwargs.update(params)
        return self
