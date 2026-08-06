"""
autotab.meta_learner.evaluator
==============================
Evaluates meta-learner candidates.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)


class MetaLearnerEvaluator:
    """Evaluates candidate models (RF, XGB, LGBM, MLP) for the recommendation task."""

    def __init__(self, candidates: Dict[str, Any], test_size: float = 0.2) -> None:
        self.candidates = candidates
        self.test_size = test_size

    def evaluate(self, meta_dataset: pd.DataFrame, feature_cols: List[str], target_col: str) -> Dict[str, Any]:
        """Evaluate candidate meta-learners.
        
        Returns a dictionary of reports for each candidate.
        """
        if meta_dataset.empty:
            raise ValueError("Meta dataset is empty.")
            
        X = meta_dataset[feature_cols]
        y = meta_dataset[target_col]
        
        # Label encode targets since we need strict index matching for Top-K
        classes = sorted(y.unique())
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_encoded = y.map(class_to_idx)
        
        # We need stratified splitting ideally, but some classes might have 1 sample
        # We'll use simple train_test_split for robustness in edge cases
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=self.test_size, random_state=42
        )
        
        reports = {}
        for name, model in self.candidates.items():
            try:
                # Need to convert string column names to numpy for some estimators like sklearn MLP
                model.fit(X_train.values, y_train.values)
                
                # Predict
                preds = model.predict(X_test.values)
                probas = model.predict_proba(X_test.values)
                
                # Top-K accuracy
                top1, top2, top3 = self._top_k_accuracy(y_test.values, probas)
                
                # Other metrics
                acc = accuracy_score(y_test.values, preds)
                f1 = f1_score(y_test.values, preds, average="macro", zero_division=0)
                cm = confusion_matrix(y_test.values, preds).tolist()
                
                reports[name] = {
                    "accuracy": float(acc),
                    "f1_macro": float(f1),
                    "top1_accuracy": float(top1),
                    "top2_accuracy": float(top2),
                    "top3_accuracy": float(top3),
                    "confusion_matrix": cm,
                }
                log.info(f"Meta-Learner {name}: Top-1={top1:.2f}, Top-2={top2:.2f}")
            except Exception as e:
                log.error(f"Failed to evaluate meta-learner {name}: {e}")
                reports[name] = {"error": str(e)}
                
        return reports

    def _top_k_accuracy(self, y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float, float]:
        """Calculates Top-1, Top-2, and Top-3 accuracy."""
        if len(y_true) == 0:
            return 0.0, 0.0, 0.0
            
        # Get sorted class indices (descending probability)
        # argsort sorts ascending, so we take [:, ::-1]
        sorted_preds = np.argsort(y_proba, axis=1)[:, ::-1]
        
        top1_correct = 0
        top2_correct = 0
        top3_correct = 0
        
        for i, true_class in enumerate(y_true):
            # Check if true class is in top K predictions
            row_preds = sorted_preds[i]
            
            if len(row_preds) > 0 and true_class == row_preds[0]:
                top1_correct += 1
            
            if len(row_preds) > 1 and true_class in row_preds[:2]:
                top2_correct += 1
            elif len(row_preds) == 1 and true_class == row_preds[0]:
                top2_correct += 1 # Top 2 is technically correct if it's the only option
                
            if len(row_preds) > 2 and true_class in row_preds[:3]:
                top3_correct += 1
            elif len(row_preds) <= 2 and true_class in row_preds:
                top3_correct += 1

        n = len(y_true)
        return top1_correct/n, top2_correct/n, top3_correct/n
