"""
autotab.api.schemas
===================
Pydantic schemas for the FastAPI backend.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DatasetAnalysisResponse(BaseModel):
    dataset_name: str
    n_samples: int
    n_features: int
    missing_pct: float
    numeric_columns: List[str]
    categorical_columns: List[str]


class RecommendationRequest(BaseModel):
    target_column: str = Field(..., description="Name of the target column in the uploaded CSV.")


class RecommendationResponse(BaseModel):
    dataset_name: str
    best_algorithm: str
    confidence: float
    nlp_explanation: str
    shap_values: List[float]
    feature_names: List[str]


class TrainRequest(BaseModel):
    target_column: str
    algorithm_name: str


class TrainResponse(BaseModel):
    status: str
    model_path: str
    message: str


class ErrorResponse(BaseModel):
    detail: str
