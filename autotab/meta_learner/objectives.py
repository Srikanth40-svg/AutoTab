from __future__ import annotations

import logging
from enum import Enum
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

class RecommendationObjective(Enum):
    MAX_F1 = "max_f1"
    MAX_ACCURACY = "max_accuracy"
    MAX_ROC_AUC = "max_roc_auc"
    MIN_TRAIN_TIME = "min_train_time"
    MIN_INFER_TIME = "min_infer_time"
    MIN_MEMORY = "min_memory"
    BALANCED = "balanced"


class ObjectiveResolver:
    """Resolves algorithm recommendations based on specified objectives."""
    
    @staticmethod
    def _normalize(values: List[float]) -> List[float]:
        """Min-max normalize a list of values."""
        if not values:
            return values
        min_v = min(values)
        max_v = max(values)
        if max_v == min_v:
            return [0.0] * len(values)
        return [(v - min_v) / (max_v - min_v) for v in values]

    def select_best(self, predictions: Dict[str, Dict[str, float]], objective: RecommendationObjective) -> Tuple[str, float]:
        """Selects the best algorithm according to the objective."""
        ranked = self.rank_all(predictions, objective)
        if not ranked:
            raise ValueError("No valid predictions available for selection.")
        return ranked[0]

    def rank_all(self, predictions: Dict[str, Dict[str, float]], objective: RecommendationObjective) -> List[Tuple[str, float]]:
        """Ranks all algorithms according to the objective."""
        if not predictions:
            return []
            
        scores: Dict[str, float] = {}
        
        if objective == RecommendationObjective.BALANCED:
            # Need to compute normalized times for balanced objective
            algos = list(predictions.keys())
            train_times = [predictions[algo].get('train_time_sec', 0.0) for algo in algos]
            infer_times = [predictions[algo].get('inference_time_sec', 0.0) for algo in algos]
            
            norm_train = self._normalize(train_times)
            norm_infer = self._normalize(infer_times)
            
            for i, algo in enumerate(algos):
                preds = predictions[algo]
                f1 = preds.get('f1_mean', 0.0)
                roc_auc = preds.get('roc_auc_mean', 0.0)
                precision = preds.get('precision_mean', 0.0)
                recall = preds.get('recall_mean', 0.0)
                
                score = (0.4 * f1) + (0.2 * roc_auc) + (0.15 * precision) + (0.15 * recall) \
                        - (0.05 * norm_train[i]) - (0.05 * norm_infer[i])
                scores[algo] = score
        else:
            for algo, preds in predictions.items():
                if objective == RecommendationObjective.MAX_F1:
                    scores[algo] = preds.get('f1_mean', 0.0)
                elif objective == RecommendationObjective.MAX_ACCURACY:
                    scores[algo] = preds.get('accuracy_mean', 0.0)
                elif objective == RecommendationObjective.MAX_ROC_AUC:
                    scores[algo] = preds.get('roc_auc_mean', 0.0)
                elif objective == RecommendationObjective.MIN_TRAIN_TIME:
                    scores[algo] = -preds.get('train_time_sec', float('inf'))
                elif objective == RecommendationObjective.MIN_INFER_TIME:
                    scores[algo] = -preds.get('inference_time_sec', float('inf'))
                elif objective == RecommendationObjective.MIN_MEMORY:
                    scores[algo] = -preds.get('memory_mb', float('inf'))
                else:
                    raise ValueError(f"Unknown objective: {objective}")
                    
        # Sort by score descending (since MIN objectives were negated)
        sorted_algos = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # Un-negate scores for MIN objectives so they return the actual predicted value in the tuple
        if objective in [RecommendationObjective.MIN_TRAIN_TIME, RecommendationObjective.MIN_INFER_TIME, RecommendationObjective.MIN_MEMORY]:
            sorted_algos = [(algo, -score) for algo, score in sorted_algos]
            
        return sorted_algos
