from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
import shap
from autotab.meta_learner.model import AlgorithmRecommender

logger = logging.getLogger(__name__)

@dataclass
class SelectedFeatures:
    selected_cols: List[str]
    importance_scores: Dict[str, float]
    n_original: int
    n_selected: int

class MetaFeatureSelector:
    def __init__(self, method: str = 'shap'):
        if method != 'shap':
            raise ValueError("Only 'shap' method is supported.")
        self.method = method

    def select(self, recommender: AlgorithmRecommender, meta_dataset: pd.DataFrame, 
               feature_cols: List[str], threshold: float = 0.90) -> SelectedFeatures:
        if not recommender.models:
            raise ValueError("Recommender has no models trained.")
            
        X = meta_dataset[feature_cols].copy()
        
        # Accumulate absolute SHAP values across all algorithm models
        global_importances = np.zeros(len(feature_cols))
        n_models = len(recommender.models)
        
        for algo, pipeline in recommender.models.items():
            imputer = pipeline.named_steps['imputer']
            rf_model = pipeline.named_steps['rf']
            
            X_imputed = imputer.transform(X)
            explainer = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(X_imputed)
            
            # For tree explainer, shap_values is typically (n_samples, n_features) for regression
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            global_importances += mean_abs_shap
            
        global_importances /= n_models
        
        importance_dict = {col: float(imp) for col, imp in zip(feature_cols, global_importances)}
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        total_importance = sum(imp for _, imp in sorted_features)
        
        if total_importance == 0:
            return SelectedFeatures(
                selected_cols=feature_cols,
                importance_scores=importance_dict,
                n_original=len(feature_cols),
                n_selected=len(feature_cols)
            )
            
        cumulative_importance = 0.0
        selected_cols = []
        
        for col, imp in sorted_features:
            selected_cols.append(col)
            cumulative_importance += imp
            if cumulative_importance / total_importance >= threshold:
                break
                
        return SelectedFeatures(
            selected_cols=selected_cols,
            importance_scores=importance_dict,
            n_original=len(feature_cols),
            n_selected=len(selected_cols)
        )
