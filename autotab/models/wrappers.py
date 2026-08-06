"""
autotab.models.wrappers
=======================
Concrete algorithm wrappers standardizing multiple ML libraries.
Includes rigorous baseline hyperparameters for robust benchmarking.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd

from autotab.models.base import BaseModelWrapper

log = logging.getLogger(__name__)


class SklearnWrapper(BaseModelWrapper):
    """Base wrapper for all Scikit-Learn estimators."""

    def __init__(self, estimator_class: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.estimator_class = estimator_class
        # Ensure random_state is set if supported and not provided
        if "random_state" not in self.kwargs:
            try:
                self.estimator = self.estimator_class(random_state=42, **self.kwargs)
            except TypeError:
                self.estimator = self.estimator_class(**self.kwargs)
        else:
            self.estimator = self.estimator_class(**self.kwargs)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SklearnWrapper:
        self.estimator.fit(X.values, y.values)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise ValueError("Model is not fitted yet.")
        return self.estimator.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise ValueError("Model is not fitted yet.")
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X.values)
        # Fallback for models without predict_proba
        preds = self.predict(X)
        n_classes = len(self.estimator.classes_)
        proba = np.zeros((len(preds), n_classes))
        proba[np.arange(len(preds)), preds] = 1.0
        return proba

    def save(self, path: str) -> None:
        joblib.dump(self.estimator, path)

    def load(self, path: str) -> SklearnWrapper:
        self.estimator = joblib.load(path)
        self._is_fitted = True
        return self
        
    @property
    def classes_(self) -> np.ndarray:
        return getattr(self.estimator, "classes_", np.array([]))


# Specific Sklearn Wrappers with Strong Baselines
class RandomForestWrapper(SklearnWrapper):
    def __init__(self, **kwargs: Any) -> None:
        from sklearn.ensemble import RandomForestClassifier
        kwargs.setdefault("n_estimators", 500)
        kwargs.setdefault("n_jobs", -1)
        super().__init__(RandomForestClassifier, **kwargs)


class ExtraTreesWrapper(SklearnWrapper):
    def __init__(self, **kwargs: Any) -> None:
        from sklearn.ensemble import ExtraTreesClassifier
        kwargs.setdefault("n_estimators", 500)
        kwargs.setdefault("n_jobs", -1)
        super().__init__(ExtraTreesClassifier, **kwargs)


class LogisticRegressionWrapper(SklearnWrapper):
    def __init__(self, **kwargs: Any) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        # Strong baseline for fast convergence on complex manifolds
        kwargs.setdefault("max_iter", 1000)
        kwargs.setdefault("C", 1.0)
        kwargs.setdefault("solver", "lbfgs")
        super().__init__(LogisticRegression, **kwargs)
        self.estimator = make_pipeline(StandardScaler(), self.estimator)


class MLPWrapper(SklearnWrapper):
    def __init__(self, **kwargs: Any) -> None:
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        kwargs.setdefault("hidden_layer_sizes", (100, 50))
        kwargs.setdefault("max_iter", 500)
        kwargs.setdefault("early_stopping", True)
        super().__init__(MLPClassifier, **kwargs)
        self.estimator = make_pipeline(StandardScaler(), self.estimator)


class XGBoostWrapper(BaseModelWrapper):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        from xgboost import XGBClassifier
        kwargs.setdefault("random_state", 42)
        kwargs.setdefault("n_estimators", 500)
        kwargs.setdefault("learning_rate", 0.05)
        kwargs.setdefault("max_depth", 6)
        kwargs.setdefault("verbosity", 0)
        kwargs.setdefault("use_label_encoder", False)
        kwargs.setdefault("eval_metric", "logloss")
        self.estimator = XGBClassifier(**kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> XGBoostWrapper:
        self.estimator.fit(X.values, y.values)
        self._is_fitted = True
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X.values)
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X.values)
        
    def save(self, path: str) -> None:
        self.estimator.save_model(path)
        
    def load(self, path: str) -> XGBoostWrapper:
        self.estimator.load_model(path)
        self._is_fitted = True
        return self
        
    @property
    def classes_(self) -> np.ndarray:
        return getattr(self.estimator, "classes_", np.array([]))


class LightGBMWrapper(BaseModelWrapper):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        from lightgbm import LGBMClassifier
        kwargs.setdefault("random_state", 42)
        kwargs.setdefault("n_estimators", 500)
        kwargs.setdefault("learning_rate", 0.05)
        kwargs.setdefault("num_leaves", 31)
        kwargs.setdefault("verbose", -1)
        self.estimator = LGBMClassifier(**kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMWrapper:
        self.estimator.fit(X.values, y.values)
        self._is_fitted = True
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X.values)
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X.values)
        
    def save(self, path: str) -> None:
        self.estimator.booster_.save_model(path)
        
    def load(self, path: str) -> LightGBMWrapper:
        import lightgbm as lgb
        self.estimator = lgb.Booster(model_file=path)
        self._is_fitted = True
        return self
        
    @property
    def classes_(self) -> np.ndarray:
        return getattr(self.estimator, "classes_", np.array([]))


class CatBoostWrapper(BaseModelWrapper):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        from catboost import CatBoostClassifier
        kwargs.setdefault("random_seed", 42)
        kwargs.setdefault("iterations", 500)
        kwargs.setdefault("learning_rate", 0.05)
        kwargs.setdefault("verbose", False)
        self.estimator = CatBoostClassifier(**kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> CatBoostWrapper:
        self.estimator.fit(X.values, y.values)
        self._is_fitted = True
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self.estimator.predict(X.values)
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds.flatten()
        return preds
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X.values)
        
    def save(self, path: str) -> None:
        self.estimator.save_model(path)
        
    def load(self, path: str) -> CatBoostWrapper:
        self.estimator.load_model(path)
        self._is_fitted = True
        return self
        
    @property
    def classes_(self) -> np.ndarray:
        return getattr(self.estimator, "classes_", np.array([]))


class TabPFNWrapper(BaseModelWrapper):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        from tabpfn import TabPFNClassifier
        kwargs.setdefault("device", "cpu")
        # Baseline for higher reliability
        kwargs.setdefault("N_ensemble_configurations", 3)
        self.estimator = TabPFNClassifier(**kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> TabPFNWrapper:
        X_vals, y_vals = X.values, y.values
        if len(X_vals) > 10000:
            np.random.seed(42)
            idx = np.random.choice(len(X_vals), 10000, replace=False)
            X_vals, y_vals = X_vals[idx], y_vals[idx]
            
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.estimator.fit(X_vals, y_vals)
        self._is_fitted = True
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.estimator.predict(X.values)
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.estimator.predict_proba(X.values)
        
    def save(self, path: str) -> None:
        joblib.dump(self.estimator, path)
        
    def load(self, path: str) -> TabPFNWrapper:
        self.estimator = joblib.load(path)
        self._is_fitted = True
        return self
        
    @property
    def classes_(self) -> np.ndarray:
        return getattr(self.estimator, "classes_", np.array([]))
