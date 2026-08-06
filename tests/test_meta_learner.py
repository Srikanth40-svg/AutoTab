import os
import numpy as np
import pandas as pd
import pytest

from autotab.meta_learner.evaluator import MetaLearnerEvaluator
from autotab.meta_learner.model import AlgorithmRecommender
from autotab.meta_learner.explainer import RecommendationExplainer
from sklearn.ensemble import RandomForestClassifier


def test_top_k_accuracy():
    evaluator = MetaLearnerEvaluator(candidates={})
    
    # 3 classes: 0, 1, 2
    # True classes for 4 samples
    y_true = np.array([0, 1, 2, 0])
    
    # Probabilities
    y_proba = np.array([
        [0.8, 0.1, 0.1], # Top 1 correct (0)
        [0.1, 0.3, 0.6], # Top 2 correct (2 then 1)
        [0.2, 0.3, 0.5], # Top 1 correct (2)
        [0.1, 0.2, 0.7], # Top 3 correct (2 then 1 then 0)
    ])
    
    top1, top2, top3 = evaluator._top_k_accuracy(y_true, y_proba)
    assert top1 == 2.0 / 4.0
    assert top2 == 3.0 / 4.0
    assert top3 == 4.0 / 4.0


def test_algorithm_recommender(tmp_path):
    # Create fake meta dataset
    df = pd.DataFrame({
        "feat1": np.random.rand(100),
        "feat2": np.random.rand(100),
        "best_algorithm": ["RandomForest", "XGBoost"] * 50
    })
    
    model_path = tmp_path / "meta_learner.pkl"
    recommender = AlgorithmRecommender(model_path=str(model_path))
    
    recommender.train(df, feature_cols=["feat1", "feat2"], target_col="best_algorithm")
    
    assert recommender.is_fitted
    assert os.path.exists(model_path)
    
    # Test recommendation
    best_algo, conf = recommender.recommend({"feat1": 0.5, "feat2": 0.5})
    assert best_algo in ["RandomForest", "XGBoost"]
    assert 0.0 <= conf <= 1.0
    
    # Test loading
    recommender2 = AlgorithmRecommender(model_path=str(model_path))
    recommender2.load()
    assert recommender2.is_fitted
    assert recommender2.classes_ == ["RandomForest", "XGBoost"]


def test_recommendation_explainer(tmp_path):
    df = pd.DataFrame({
        "feat1": np.random.rand(20),
        "best_algorithm": ["RandomForest", "XGBoost"] * 10
    })
    model_path = tmp_path / "meta_learner_explain.pkl"
    recommender = AlgorithmRecommender(model_path=str(model_path))
    recommender.model = RandomForestClassifier(n_estimators=10, random_state=42)
    recommender.train(df, feature_cols=["feat1"], target_col="best_algorithm")
    
    explainer = RecommendationExplainer(recommender)
    explanation = explainer.explain_prediction({"feat1": 0.5})
    
    assert "nlp_explanation" in explanation
    assert "shap_values" in explanation
    assert isinstance(explanation["nlp_explanation"], str)
