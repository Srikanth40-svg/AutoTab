"""
autotab.api.routes
==================
FastAPI route definitions.
"""

import os
import shutil
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, Form, UploadFile, HTTPException

from autotab.api.dependencies import get_autotab_service
from autotab.api.schemas import (
    DatasetAnalysisResponse,
    RecommendationRequest,
    RecommendationResponse,
    TrainRequest,
    TrainResponse,
)
from autotab.pipeline.inference import AutoTabService
from autotab.data.loaders import LocalCSVLoader

router = APIRouter()

# Temporary upload directory
UPLOAD_DIR = Path("artifacts/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload", response_model=Dict[str, str])
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, str]:
    """Upload a CSV dataset."""
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return {"message": "File uploaded successfully", "file_path": str(file_path)}


@router.post("/analyze", response_model=DatasetAnalysisResponse)
async def analyze_dataset(
    file_path: str = Form(...),
    target_column: str = Form(...)
) -> DatasetAnalysisResponse:
    """Analyze the uploaded dataset and return its schema."""
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found. Upload it first.")
        
    loader = LocalCSVLoader(path=file_path, target_col=target_column)
    try:
        dataset = loader.load()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Dataset processing error: {e}")
        
    return DatasetAnalysisResponse(
        dataset_name=dataset.name,
        n_samples=dataset.n_samples,
        n_features=dataset.n_features,
        missing_pct=0.0, # Simplified for API demo
        numeric_columns=dataset.numeric_columns,
        categorical_columns=dataset.categorical_columns,
    )


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_algorithm(
    file_path: str = Form(...),
    target_column: str = Form(...),
    service: AutoTabService = Depends(get_autotab_service)
) -> RecommendationResponse:
    """Extract features, recommend best algorithm, and provide SHAP explanation."""
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found.")
        
    try:
        result = service.process(file_path, target_column)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {e}")
        
    return RecommendationResponse(
        dataset_name=result.dataset_name,
        best_algorithm=result.best_algorithm,
        confidence=result.confidence,
        nlp_explanation=result.nlp_explanation,
        shap_values=result.shap_values,
        feature_names=result.feature_names
    )


@router.post("/train", response_model=TrainResponse)
async def train_model(
    file_path: str = Form(...),
    target_column: str = Form(...),
    algorithm_name: str = Form(...),
    service: AutoTabService = Depends(get_autotab_service)
) -> TrainResponse:
    """Train the specified algorithm on the dataset."""
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found.")
        
    save_path = f"artifacts/{algorithm_name}_model.pkl"
    try:
        service.train_model(file_path, target_column, algorithm_name, save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")
        
    return TrainResponse(
        status="success",
        model_path=save_path,
        message=f"Model successfully trained and saved to {save_path}"
    )
