from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class UncertaintyResult:
    prediction: float
    std: float
    ci_lower: float
    ci_upper: float
    confidence: float

class UncertaintyEstimator:
    """Estimates uncertainty for predictions using bootstrap/tree ensemble variance."""
    
    def estimate(self, model: Any, X: np.ndarray) -> UncertaintyResult:
        """Estimate uncertainty for a single input X (must be 2D array with 1 row)."""
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(1, -1)
            
        try:
            # Check if model has named_steps
            if hasattr(model, 'named_steps') and 'rf' in model.named_steps:
                # Transform through imputer if it exists
                if 'imputer' in model.named_steps:
                    X_processed = model.named_steps['imputer'].transform(X)
                else:
                    X_processed = X
                    
                rf_model = model.named_steps['rf']
                
                # Get predictions from individual trees
                tree_preds = []
                for estimator in rf_model.estimators_:
                    tree_preds.append(estimator.predict(X_processed)[0])
                    
                tree_preds = np.array(tree_preds)
                prediction = float(np.mean(tree_preds))
                std = float(np.std(tree_preds))
                ci_lower = float(prediction - 2 * std)
                ci_upper = float(prediction + 2 * std)
            else:
                # Fallback for models without named_steps/rf or not a pipeline
                # Just get the basic prediction and return dummy uncertainty
                pred = model.predict(X)[0]
                prediction = float(pred)
                std = 0.0
                ci_lower = prediction
                ci_upper = prediction
                
        except Exception as e:
            logger.warning(f"Failed to estimate uncertainty: {e}. Using fallback.")
            # Absolute fallback
            try:
                prediction = float(model.predict(X)[0])
            except Exception:
                prediction = 0.0
            std = 0.0
            ci_lower = prediction
            ci_upper = prediction
            
        # Calculate confidence as a percentage (0-100%)
        cv = std / (abs(prediction) + 1e-8)
        confidence = 100.0 * (1.0 - cv)
        confidence = max(0.0, min(100.0, confidence))
        
        return UncertaintyResult(
            prediction=prediction,
            std=std,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence=confidence
        )
