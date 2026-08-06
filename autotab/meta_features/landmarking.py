"""
autotab.meta_features.landmarking
=================================
Extracts landmarking meta-features from the standardized dataset.

Landmarking features are performance metrics of simple, fast algorithms 
(e.g., 1-NN, Decision Tree, Naive Bayes, Linear models). They probe the
learning difficulty and structure of the dataset.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector


class LandmarkingExtractor(MetaFeatureExtractor):
    """Extracts landmarking features using fast ML algorithms."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "land_decision_tree_acc",
            "land_1nn_acc",
            "land_naive_bayes_acc",
            "land_logreg_acc",
            "land_stump_acc",
            "land_dt_minus_nb",
            "land_dt_minus_lr",
            "land_dt_minus_knn",
            "land_dt_minus_stump",
            "land_nb_minus_lr",
            "land_nb_minus_knn",
            "land_nb_minus_stump",
            "land_lr_minus_knn",
            "land_lr_minus_stump",
            "land_knn_minus_stump"
        ]

    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        X = dataset.X
        y = dataset.y

        if X is None or X.empty or X.shape[1] == 0:
            return {name: 0.0 for name in self.feature_names}

        # For landmarking, we want speed. Subsample if dataset is too large.
        max_samples = 2000
        if len(X) > max_samples:
            # We try to keep class distribution
            try:
                sampled = dataset._raw_data.groupby(dataset.target_column, group_keys=False).apply(
                    lambda x: x.sample(frac=max_samples / len(X), random_state=42)
                )
                idx = sampled.index
                X_sub = X.loc[idx]
                y_sub = y.loc[idx]
            except Exception:
                # Fallback to random sample
                idx = np.random.choice(X.index, size=max_samples, replace=False)
                X_sub = X.loc[idx]
                y_sub = y.loc[idx]
        else:
            X_sub = X
            y_sub = y

        # Ensure we have enough samples for CV
        class_counts = y_sub.value_counts()
        min_class = class_counts.min() if not class_counts.empty else 0
        folds = min(3, min_class)
        
        if folds < 2:
            # Not enough data for meaningful CV
            return {name: 0.0 for name in self.feature_names}

        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        
        X_vals = X_sub.values
        y_vals = y_sub.values

        # Scale data for distance-based and linear models
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_vals)

        # Landmarkers
        models = {
            "land_decision_tree_acc": DecisionTreeClassifier(random_state=42, max_depth=None),
            "land_1nn_acc": KNeighborsClassifier(n_neighbors=1),
            "land_naive_bayes_acc": GaussianNB(),
            "land_logreg_acc": LogisticRegression(max_iter=100, random_state=42, solver='lbfgs', multi_class='auto'),
            "land_stump_acc": DecisionTreeClassifier(max_depth=1, random_state=42)
        }

        results = {}
        for feat_name, model in models.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # Use scaled data for all except tree (tree doesn't care, but for consistency)
                    scores = cross_val_score(model, X_scaled, y_vals, cv=cv, scoring='accuracy', n_jobs=1)
                    results[feat_name] = float(np.mean(scores))
            except Exception:
                results[feat_name] = 0.0
                
        # Relative differences
        dt = results.get("land_decision_tree_acc", 0.0)
        knn = results.get("land_1nn_acc", 0.0)
        nb = results.get("land_naive_bayes_acc", 0.0)
        lr = results.get("land_logreg_acc", 0.0)
        stump = results.get("land_stump_acc", 0.0)
        
        results["land_dt_minus_nb"] = dt - nb
        results["land_dt_minus_lr"] = dt - lr
        results["land_dt_minus_knn"] = dt - knn
        results["land_dt_minus_stump"] = dt - stump
        
        results["land_nb_minus_lr"] = nb - lr
        results["land_nb_minus_knn"] = nb - knn
        results["land_nb_minus_stump"] = nb - stump
        
        results["land_lr_minus_knn"] = lr - knn
        results["land_lr_minus_stump"] = lr - stump
        
        results["land_knn_minus_stump"] = knn - stump

        return results
