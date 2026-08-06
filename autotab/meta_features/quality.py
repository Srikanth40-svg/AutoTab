"""
autotab.meta_features.quality
=============================
Extracts data quality and complexity meta-features.

These features describe:
- Feature redundancy (highly correlated features)
- Difficulty indicators (zero-variance features)
- Complexity indicators (intrinsic dimensionality via PCA)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector


class QualityExtractor(MetaFeatureExtractor):
    """Extracts data quality and complexity metrics from the feature matrix."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "quality_feature_redundancy",
            "quality_zero_variance_ratio",
            "quality_intrinsic_dimensionality",
        ]

    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        X = dataset.X
        n_features = dataset.n_features
        
        if X is None or X.empty or n_features == 0:
            return {name: 0.0 for name in self.feature_names}

        # 1. Feature redundancy
        # Proportion of highly correlated feature pairs (|rho| > 0.9)
        if n_features > 1:
            corr_matrix = np.corrcoef(X.values, rowvar=False)
            iu = np.triu_indices(n_features, k=1)
            upper_tri = np.abs(corr_matrix[iu])
            redundant_pairs = np.sum(upper_tri > 0.9)
            total_pairs = len(upper_tri)
            feature_redundancy = float(redundant_pairs) / float(total_pairs) if total_pairs > 0 else 0.0
        else:
            feature_redundancy = 0.0

        # 2. Zero variance ratio
        # Proportion of features with zero variance (constant features)
        variances = X.var(axis=0).values
        zero_var_count = np.sum(np.isclose(variances, 0.0, atol=1e-8))
        zero_variance_ratio = float(zero_var_count) / float(n_features)

        # 3. Intrinsic Dimensionality (PCA 95% variance)
        # Ratio of components needed to explain 95% of variance to total features
        if n_features > 1 and dataset.n_samples > 1:
            try:
                # Limit components to min(n_samples, n_features)
                n_components = min(dataset.n_samples, n_features)
                pca = PCA(n_components=n_components)
                pca.fit(X.values)
                
                explained_var = np.cumsum(pca.explained_variance_ratio_)
                # Find number of components to reach 0.95 variance
                components_95 = np.argmax(explained_var >= 0.95) + 1
                intrinsic_dimensionality = float(components_95) / float(n_features)
            except Exception:
                # Fallback if PCA fails (e.g. ill-conditioned)
                intrinsic_dimensionality = 1.0
        else:
            intrinsic_dimensionality = 1.0

        return {
            "quality_feature_redundancy": feature_redundancy,
            "quality_zero_variance_ratio": zero_variance_ratio,
            "quality_intrinsic_dimensionality": intrinsic_dimensionality,
        }
