"""
autotab.meta_learner.model
==========================
The final Algorithm Recommender model (Multi-Regressor Architecture).

Architecture (v2):
    For each candidate algorithm, trains independent regressors predicting:
    - f1_mean, roc_auc_mean, precision_mean, recall_mean
    - train_time_sec, inference_time_sec

    Recommendation is done by selecting the algorithm with the highest
    predicted value for a configurable objective (default: MAX_F1).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from autotab.meta_features.base import MetaFeatureVector

log = logging.getLogger(__name__)

# The 6 target metrics we predict for each algorithm
PREDICTION_TARGETS: List[str] = [
    "f1_mean",
    "roc_auc_mean",
    "precision_mean",
    "recall_mean",
    "train_time_sec",
    "inference_time_sec",
]

# Column prefix mapping: meta-dataset column -> prediction target
_COL_PREFIX_MAP: Dict[str, str] = {
    "f1_mean": "score_",
    "roc_auc_mean": "roc_auc_",
    "precision_mean": "precision_",
    "recall_mean": "recall_",
    "train_time_sec": "train_time_",
    "inference_time_sec": "infer_time_",
}


class AlgorithmRecommender:
    """The production recommendation model mapping meta-features to the best algorithm.

    Uses a Multi-Regressor architecture where independent regressors predict
    multiple performance metrics for each algorithm. The recommendation is
    made according to a configurable objective.
    """

    def __init__(self, model_path: str = "artifacts/meta_learner.pkl") -> None:
        self.model_path = model_path
        # models[algo][metric] = Pipeline
        self.models: Dict[str, Dict[str, Any]] = {}
        self.is_fitted = False
        self.algorithms_: List[str] = []
        self.feature_cols_: List[str] = []
        self._version: int = 2  # Model format version

    def train(self, meta_dataset: pd.DataFrame, feature_cols: List[str]) -> None:
        """Train multi-metric regression models on a meta-dataset."""
        if meta_dataset.empty:
            raise ValueError("Cannot train meta-learner on an empty dataset.")

        X = meta_dataset[feature_cols]
        self.feature_cols_ = feature_cols

        # Discover algorithms from score columns
        score_cols = [c for c in meta_dataset.columns if c.startswith("score_")]
        if not score_cols:
            raise ValueError("No score columns found in meta-dataset. Re-run generator.")

        self.algorithms_ = [c.replace("score_", "") for c in score_cols]
        self.models = {}

        log.info(
            f"Training Multi-Metric Regressor on {len(X)} samples, "
            f"{len(feature_cols)} features, {len(self.algorithms_)} algorithms, "
            f"{len(PREDICTION_TARGETS)} targets each."
        )

        for algo in self.algorithms_:
            self.models[algo] = {}
            for target in PREDICTION_TARGETS:
                col_prefix = _COL_PREFIX_MAP[target]
                col_name = f"{col_prefix}{algo}"

                if col_name not in meta_dataset.columns:
                    # Fall back: some metrics may not be present in older datasets
                    log.debug(f"Column {col_name} not found, skipping target {target} for {algo}")
                    continue

                y = meta_dataset[col_name].fillna(0.0)

                from sklearn.ensemble import ExtraTreesRegressor
                
                regressor = Pipeline([
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("rf", ExtraTreesRegressor(
                        n_estimators=300, 
                        max_features="sqrt", 
                        min_samples_leaf=2,
                        random_state=42
                    )),
                ])
                regressor.fit(X.values, y.values)
                self.models[algo][target] = regressor

            log.info(f"Trained {len(self.models[algo])} metric regressors for {algo}")

        self.is_fitted = True
        self.save()

    def _prepare_input(self, meta_features: MetaFeatureVector) -> pd.DataFrame:
        """Align meta-features to the training schema."""
        cols = self.feature_cols_ if self.feature_cols_ else list(meta_features.keys())
        row = [meta_features.get(c, 0.0) for c in cols]
        return pd.DataFrame([row], columns=cols)

    def predict_all_metrics(self, meta_features: MetaFeatureVector) -> Dict[str, Dict[str, float]]:
        """Predict all metrics for all algorithms.

        Returns
        -------
        Dict mapping algorithm name -> {metric_name: predicted_value}
        """
        if not self.is_fitted:
            self.load()

        X_infer = self._prepare_input(meta_features)
        predictions: Dict[str, Dict[str, float]] = {}

        for algo, metric_models in self.models.items():
            predictions[algo] = {}
            for metric, model in metric_models.items():
                predictions[algo][metric] = float(model.predict(X_infer.values)[0])

        return predictions

    def recommend_top_k(
        self,
        meta_features: MetaFeatureVector,
        k: int = 3,
        objective: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Predict the top k algorithms and their scores.

        Parameters
        ----------
        meta_features : MetaFeatureVector
        k : int
        objective : str or None
            If None, uses MAX_F1. Otherwise pass an objective name string.

        Returns
        -------
        List of (Algorithm Name, Predicted Score)
        """
        predictions = self.predict_all_metrics(meta_features)

        # Default: rank by predicted F1
        if objective is None or objective == "MAX_F1":
            scored = {
                algo: metrics.get("f1_mean", 0.0)
                for algo, metrics in predictions.items()
            }
        else:
            # Delegate to ObjectiveResolver if available
            try:
                from autotab.meta_learner.objectives import RecommendationObjective, ObjectiveResolver
                obj = RecommendationObjective[objective]
                return ObjectiveResolver.rank_all(predictions, obj)[:k]
            except (ImportError, KeyError):
                scored = {
                    algo: metrics.get("f1_mean", 0.0)
                    for algo, metrics in predictions.items()
                }

        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def recommend(
        self,
        meta_features: MetaFeatureVector,
        objective: Optional[str] = None,
    ) -> Tuple[str, float]:
        """Predict the best algorithm and confidence.

        Confidence is the predicted score difference between #1 and #2.
        """
        ranked = self.recommend_top_k(meta_features, k=len(self.algorithms_), objective=objective)

        best_algo = ranked[0][0]
        best_score = ranked[0][1]

        confidence = best_score
        if len(ranked) > 1:
            second_score = ranked[1][1]
            confidence = best_score - second_score

        return best_algo, confidence

    def recommend_with_uncertainty(
        self, meta_features: MetaFeatureVector
    ) -> Dict[str, Any]:
        """Predict with bootstrap uncertainty estimation.

        Returns
        -------
        Dict mapping algorithm name -> UncertaintyResult (or dict fallback)
        """
        if not self.is_fitted:
            self.load()

        X_infer = self._prepare_input(meta_features)
        results = {}

        try:
            from autotab.meta_learner.uncertainty import UncertaintyEstimator
            estimator = UncertaintyEstimator()
        except ImportError:
            estimator = None

        for algo, metric_models in self.models.items():
            f1_model = metric_models.get("f1_mean")
            if f1_model is not None and estimator is not None:
                results[algo] = estimator.estimate(f1_model, X_infer.values)
            else:
                # Fallback
                score = metric_models.get("f1_mean")
                val = float(score.predict(X_infer.values)[0]) if score else 0.0
                results[algo] = {"prediction": val, "std": 0.0, "ci_lower": val, "ci_upper": val, "confidence": 1.0}

        return results

    def save(self) -> None:
        """Serialize the trained meta-learner."""
        if not self.is_fitted:
            log.warning("Attempted to save an unfitted AlgorithmRecommender.")
            return

        payload = {
            "version": self._version,
            "models": self.models,
            "algorithms_": self.algorithms_,
            "feature_cols_": self.feature_cols_,
        }
        joblib.dump(payload, self.model_path)
        log.info(f"Saved Multi-Metric AlgorithmRecommender (v{self._version}) to {self.model_path}")

    def load(self) -> None:
        """Load the serialized meta-learner."""
        try:
            payload = joblib.load(self.model_path)
        except FileNotFoundError:
            raise RuntimeError(f"Meta-learner model not found at {self.model_path}. Train it first.")

        # Handle backward compatibility
        if "model" in payload:
            raise RuntimeError("Old classification model found. Please retrain with run_real_benchmarks.py.")

        version = payload.get("version", 1)

        if version == 1:
            # v1: models = {algo: single_pipeline}
            # Convert to v2: models = {algo: {"f1_mean": pipeline}}
            log.info("Loading v1 model and upgrading to v2 format.")
            old_models = payload["models"]
            self.models = {algo: {"f1_mean": model} for algo, model in old_models.items()}
        else:
            self.models = payload["models"]

        self.algorithms_ = payload["algorithms_"]
        self.feature_cols_ = payload["feature_cols_"]
        self.is_fitted = True
        log.info(f"Loaded AlgorithmRecommender (v{version}) from {self.model_path}")
