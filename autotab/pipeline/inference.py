"""
autotab.pipeline.inference
==========================
The main Inference Pipeline tying together all core components.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from autotab.data.local_loader import LocalCSVLoader
from autotab.meta_features.extractor import build_default_extractor, CompositeExtractor
from autotab.meta_learner.model import AlgorithmRecommender
from autotab.meta_learner.explainer import RecommendationExplainer
from autotab.models.base import BaseModelWrapper
from autotab.models.wrappers import (
    RandomForestWrapper, XGBoostWrapper, LightGBMWrapper,
    CatBoostWrapper, LogisticRegressionWrapper, MLPWrapper, ExtraTreesWrapper
)

log = logging.getLogger(__name__)


@dataclass
class SimilarCaseResult:
    """Lightweight representation of a similar historical case."""
    dataset_name: str
    similarity_score: float
    best_algorithm: str
    best_f1: float


@dataclass
class UncertaintyInfo:
    """Uncertainty estimation for the recommended algorithm."""
    prediction: float
    std: float
    ci_lower: float
    ci_upper: float
    confidence: float


@dataclass
class RecommendationResult:
    """Structured output for the inference pipeline."""
    dataset_name: str
    n_samples: int
    n_features: int
    best_algorithm: str
    confidence: float
    top_k_ranking: List[Tuple[str, float]]
    predicted_metrics: Dict[str, Dict[str, float]]  # algo -> {metric: value}
    uncertainty: Optional[UncertaintyInfo]
    similar_cases: List[SimilarCaseResult]
    objective_used: str
    nlp_explanation: str
    shap_values: list  # Serialized for API
    feature_names: List[str]


class AutoTabService:
    """Stateless service orchestrating the AutoTab inference lifecycle."""

    def __init__(self, recommender_path: str = "artifacts/meta_learner.pkl",
                 meta_dataset_path: Optional[str] = None) -> None:
        self.extractor: CompositeExtractor = build_default_extractor()

        # Lazy load recommender and explainer
        self.recommender: Optional[AlgorithmRecommender] = None
        self.explainer: Optional[RecommendationExplainer] = None
        self.recommender_path = recommender_path
        self.meta_dataset_path = meta_dataset_path
        self._case_reasoner = None

        self.algorithm_registry: Dict[str, Any] = {
            "RandomForest": RandomForestWrapper,
            "ExtraTrees": ExtraTreesWrapper,
            "XGBoost": XGBoostWrapper,
            "LightGBM": LightGBMWrapper,
            "CatBoost": CatBoostWrapper,
            "LogisticRegression": LogisticRegressionWrapper,
            "MLP": MLPWrapper
        }

    def _init_models(self) -> None:
        if self.recommender is None:
            self.recommender = AlgorithmRecommender(model_path=self.recommender_path)
            self.recommender.load()

        if self.explainer is None:
            self.explainer = RecommendationExplainer(self.recommender)

        # Initialize case-based reasoner if meta-dataset is available
        if self._case_reasoner is None and self.meta_dataset_path is not None:
            try:
                import os
                if os.path.exists(self.meta_dataset_path):
                    meta_df = pd.read_csv(self.meta_dataset_path)
                    feature_cols = self.recommender.feature_cols_
                    from autotab.meta_learner.case_reasoning import CaseBasedReasoner
                    self._case_reasoner = CaseBasedReasoner(meta_df, feature_cols)
                    log.info("Case-Based Reasoner initialized successfully.")
            except Exception as e:
                log.warning(f"Could not initialize Case-Based Reasoner: {e}")

    def process(self, csv_path: str, target_col: str, dataset_name: str = "dataset",
                objective: Optional[str] = None) -> RecommendationResult:
        """End-to-end inference from CSV to explained recommendation.

        Parameters
        ----------
        csv_path : str
            Path to the input CSV file.
        target_col : str
            Name of the target column.
        dataset_name : str
            Human-readable name for the dataset.
        objective : str or None
            Recommendation objective (e.g. 'MAX_F1', 'BALANCED', 'MIN_TRAIN_TIME').
            Defaults to MAX_F1.
        """
        # 1. Load & Standardize
        loader = LocalCSVLoader(path=csv_path, target_col=target_col, name=dataset_name)
        dataset = loader.load()

        # 2. Extract Meta-Features
        meta_features = self.extractor.extract(dataset)

        # 3. Recommend
        self._init_models()
        assert self.recommender is not None
        assert self.explainer is not None

        # Multi-metric predictions
        predicted_metrics = self.recommender.predict_all_metrics(meta_features)
        ranked = self.recommender.recommend_top_k(meta_features, k=3, objective=objective)
        best_algo, confidence = self.recommender.recommend(meta_features, objective=objective)

        # 4. Uncertainty estimation
        uncertainty_info = None
        try:
            uncertainty_results = self.recommender.recommend_with_uncertainty(meta_features)
            if best_algo in uncertainty_results:
                unc = uncertainty_results[best_algo]
                if hasattr(unc, 'prediction'):
                    uncertainty_info = UncertaintyInfo(
                        prediction=unc.prediction, std=unc.std,
                        ci_lower=unc.ci_lower, ci_upper=unc.ci_upper,
                        confidence=unc.confidence
                    )
                elif isinstance(unc, dict):
                    uncertainty_info = UncertaintyInfo(**unc)
        except Exception as e:
            log.debug(f"Uncertainty estimation failed: {e}")

        # 5. Case-based reasoning
        similar_cases = []
        if self._case_reasoner is not None:
            try:
                raw_cases = self._case_reasoner.find_similar(meta_features, k=5)
                for case in raw_cases:
                    similar_cases.append(SimilarCaseResult(
                        dataset_name=case.dataset_name,
                        similarity_score=case.similarity_score,
                        best_algorithm=case.best_algorithm,
                        best_f1=case.best_f1,
                    ))
            except Exception as e:
                log.debug(f"Case-based reasoning failed: {e}")

        # 6. Explain
        explanation_dict = self.explainer.explain_prediction(meta_features)

        # Ensure SHAP values are JSON serializable
        shap_vals = explanation_dict["shap_values"].tolist() if hasattr(explanation_dict["shap_values"], "tolist") else explanation_dict["shap_values"]

        return RecommendationResult(
            dataset_name=dataset.name,
            n_samples=dataset.n_samples,
            n_features=dataset.n_features,
            best_algorithm=best_algo,
            confidence=confidence,
            top_k_ranking=ranked,
            predicted_metrics=predicted_metrics,
            uncertainty=uncertainty_info,
            similar_cases=similar_cases,
            objective_used=objective or "MAX_F1",
            nlp_explanation=explanation_dict["nlp_explanation"],
            shap_values=shap_vals,
            feature_names=self.recommender.feature_cols_
        )

    def train_model(self, csv_path: str, target_col: str, algorithm_name: str, save_path: str) -> str:
        """Train a specific algorithm on the dataset and save it."""
        if algorithm_name not in self.algorithm_registry:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")

        loader = LocalCSVLoader(path=csv_path, target_col=target_col)
        dataset = loader.load()

        wrapper_class = self.algorithm_registry[algorithm_name]
        model: BaseModelWrapper = wrapper_class()

        log.info(f"Training {algorithm_name} on {dataset.name}...")
        model.fit(dataset.X, dataset.y)

        model.save(save_path)
        log.info(f"Saved {algorithm_name} to {save_path}")

        return save_path
