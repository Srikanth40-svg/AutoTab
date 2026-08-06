"""
autotab.meta_features.basic
===========================
Extracts basic, foundational meta-features from a dataset.

These features describe the dataset's architecture and general properties:
- Dimensions (samples, features, ratio)
- Missing values proportion
- Duplicate rows proportion
- Feature type distribution
- Target statistics (imbalance, class count)
"""

from __future__ import annotations

import pandas as pd

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector


class BasicExtractor(MetaFeatureExtractor):
    """Extracts fundamental descriptive statistics about the dataset structure."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "basic_n_samples",
            "basic_n_features",
            "basic_dimensionality",
            "basic_missing_pct",
            "basic_duplicate_pct",
            "basic_numeric_ratio",
            "basic_categorical_ratio",
            "basic_n_classes",
            "basic_class_imbalance",
        ]

    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        # N and M
        n_samples = dataset.n_samples
        n_features = dataset.n_features
        
        # Guard against zero samples/features (shouldn't happen in standard dataset but good practice)
        if n_samples == 0 or n_features == 0:
            return {name: 0.0 for name in self.feature_names}

        # Dimensionality
        dimensionality = float(n_features) / float(n_samples)

        # Missing % (from original dataset report)
        total_cells = float(n_samples * n_features)
        missing_pct = (
            float(dataset.report.total_missing_before) / total_cells
            if total_cells > 0 else 0.0
        )

        # Duplicate % (computed on original X_raw if available, else X)
        # Using X_raw to catch true conceptual duplicates before encoding
        if dataset.X_raw is not None and not dataset.X_raw.empty:
            duplicate_pct = float(dataset.X_raw.duplicated().mean())
        else:
            duplicate_pct = float(dataset.X.duplicated().mean())

        # Feature type ratios
        num_ratio = float(len(dataset.numeric_columns)) / float(n_features)
        cat_ratio = float(len(dataset.categorical_columns)) / float(n_features)

        # Target class statistics
        n_classes = float(dataset.n_classes)
        
        # Imbalance: majority class count / minority class count
        class_counts = dataset.y.value_counts()
        if len(class_counts) > 0:
            majority = float(class_counts.max())
            minority = float(class_counts.min())
            # Add epsilon to prevent division by zero in extreme edge cases
            class_imbalance = majority / (minority + 1e-9)
        else:
            class_imbalance = 1.0

        return {
            "basic_n_samples": float(n_samples),
            "basic_n_features": float(n_features),
            "basic_dimensionality": dimensionality,
            "basic_missing_pct": missing_pct,
            "basic_duplicate_pct": duplicate_pct,
            "basic_numeric_ratio": num_ratio,
            "basic_categorical_ratio": cat_ratio,
            "basic_n_classes": n_classes,
            "basic_class_imbalance": class_imbalance,
        }
