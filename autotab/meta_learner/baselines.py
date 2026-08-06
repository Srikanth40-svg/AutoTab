from __future__ import annotations

import collections
from typing import Dict, List, Tuple, Protocol
from collections import Counter
from autotab.meta_features.base import MetaFeatureVector

class BaseRecommender(Protocol):
    def recommend(self, meta_features: MetaFeatureVector) -> Tuple[str, float]:
        ...

class AlwaysRandomForest:
    def recommend(self, meta_features: MetaFeatureVector) -> Tuple[str, float]:
        return ('RandomForest', 1.0)

class AlwaysXGBoost:
    def recommend(self, meta_features: MetaFeatureVector) -> Tuple[str, float]:
        return ('XGBoost', 1.0)

class MajorityWinner:
    def __init__(self, training_labels: List[str]):
        if not training_labels:
            self.majority_label = 'RandomForest'
        else:
            counter = Counter(training_labels)
            self.majority_label = counter.most_common(1)[0][0]

    def recommend(self, meta_features: MetaFeatureVector) -> Tuple[str, float]:
        return (self.majority_label, 1.0)

class RuleBasedRecommender:
    def recommend(self, meta_features: MetaFeatureVector) -> Tuple[str, float]:
        n_samples = meta_features.get('basic_n_samples', 0)
        n_features = meta_features.get('basic_n_features', 0)
        class_imbalance = meta_features.get('basic_class_imbalance', 0)
        numeric_ratio = meta_features.get('basic_numeric_ratio', 0.0)

        if n_samples < 500 and n_features < 20:
            return ('LogisticRegression', 1.0)
        elif n_features > 100:
            return ('XGBoost', 1.0)
        elif class_imbalance > 3:
            return ('CatBoost', 1.0)
        elif numeric_ratio > 0.8:
            return ('LightGBM', 1.0)
        else:
            return ('RandomForest', 1.0)

