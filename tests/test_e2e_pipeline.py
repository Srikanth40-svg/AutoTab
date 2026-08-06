import os
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotab.api.main import app
from autotab.pipeline.inference import AutoTabService

client = TestClient(app)


def test_api_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_inference_pipeline_e2e(tmp_path, monkeypatch):
    # 1. Create a mock dataset CSV
    csv_path = tmp_path / "test_data.csv"
    df = pd.DataFrame({
        "num1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "cat1": ["A", "B", "A", "C", "B", "A", "B", "C", "A", "B"],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    df.to_csv(csv_path, index=False)
    
    # 2. Train a mock Meta-Learner so Inference has something to load
    from autotab.meta_learner.model import AlgorithmRecommender
    from sklearn.ensemble import RandomForestClassifier
    
    model_path = tmp_path / "meta_learner.pkl"
    meta_df = pd.DataFrame({
        "basic_n_samples": [10, 20],
        "basic_n_features": [3, 4],
        "basic_dimensionality": [0.3, 0.2],
        "basic_missing_pct": [0.0, 0.0],
        "basic_duplicate_pct": [0.0, 0.0],
        "basic_numeric_ratio": [0.5, 0.5],
        "basic_categorical_ratio": [0.5, 0.5],
        "basic_n_classes": [2, 2],
        "basic_class_imbalance": [1.0, 1.0],
        "stat_mean_of_means": [1.0, 1.0],
        "stat_mean_of_variances": [1.0, 1.0],
        "stat_mean_of_skewness": [0.0, 0.0],
        "stat_mean_of_kurtosis": [0.0, 0.0],
        "stat_mean_abs_correlation": [0.0, 0.0],
        "stat_mean_abs_covariance": [0.0, 0.0],
        "stat_mean_entropy": [0.0, 0.0],
        "quality_feature_redundancy": [0.0, 0.0],
        "quality_zero_variance_ratio": [0.0, 0.0],
        "quality_intrinsic_dimensionality": [1.0, 1.0],
        "best_algorithm": ["RandomForest", "XGBoost"]
    })
    
    recommender = AlgorithmRecommender(model_path=str(model_path))
    recommender.model = RandomForestClassifier(n_estimators=10, random_state=42)
    feature_cols = [c for c in meta_df.columns if c != "best_algorithm"]
    recommender.train(meta_df, feature_cols=feature_cols, target_col="best_algorithm")
    
    # Override Dependency Injection for API
    def mock_get_service():
        return AutoTabService(recommender_path=str(model_path))
        
    app.dependency_overrides[AutoTabService] = mock_get_service
    
    # Test /analyze
    with open(csv_path, "rb") as f:
        # Note: we don't use file upload for analyze directly in our implementation, 
        # it expects file_path and target_column as Form data (assuming /upload was called first)
        pass
        
    # Test /analyze endpoint
    response = client.post(
        "/api/v1/analyze", 
        data={"file_path": str(csv_path), "target_column": "target"}
    )
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["n_samples"] == 10
    
    # Test /recommend endpoint
    response = client.post(
        "/api/v1/recommend", 
        data={"file_path": str(csv_path), "target_column": "target"}
    )
    assert response.status_code == 200
    rec_data = response.json()
    assert "best_algorithm" in rec_data
    assert "nlp_explanation" in rec_data
    
    # Test /train endpoint
    response = client.post(
        "/api/v1/train",
        data={
            "file_path": str(csv_path), 
            "target_column": "target",
            "algorithm_name": "RandomForest"
        }
    )
    assert response.status_code == 200
    train_data = response.json()
    assert os.path.exists(train_data["model_path"])
    
    # Clean up
    app.dependency_overrides.clear()
