"""
autotab.meta_features.statistical
===================================
Extracts statistical meta-features from the standardized dataset.

These features describe the distribution and relationships of the features:
- Aggregated Mean, Variance, Skewness, Kurtosis
- Aggregated Correlation and Covariance
- Entropy (Feature, Target, Categorical Cardinality)
- PCA Explained Variance Ratio, Intrinsic Dimensionality
- Condition Number, Outlier Ratio
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, entropy
from sklearn.decomposition import PCA

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector


class StatisticalExtractor(MetaFeatureExtractor):
    """Extracts aggregate statistical properties from the feature matrix."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "stat_mean_of_means",
            "stat_mean_of_variances",
            "stat_mean_of_skewness",
            "stat_mean_of_kurtosis",
            "stat_mean_abs_correlation",
            "stat_mean_abs_covariance",
            "stat_mean_feature_entropy",
            "stat_target_entropy",
            "stat_avg_categorical_cardinality",
            "stat_pca_first_pc_variance",
            "stat_pca_intrinsic_dimensionality",
            "stat_outlier_ratio",
            "stat_condition_number",
        ]

    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        X = dataset.X
        y = dataset.y
        
        if X is None or X.empty or X.shape[1] == 0:
            return {name: 0.0 for name in self.feature_names}

        # Per-feature moments
        means = X.mean(axis=0).values
        variances = X.var(axis=0).values
        variances = np.nan_to_num(variances, nan=0.0)

        # Skewness and kurtosis
        with np.errstate(invalid="ignore", divide="ignore"):
            skewnesses = skew(X.values, axis=0, nan_policy='omit')
            kurtosises = kurtosis(X.values, axis=0, nan_policy='omit')
            
        skewnesses = np.nan_to_num(skewnesses, nan=0.0)
        kurtosises = np.nan_to_num(kurtosises, nan=0.0)
        skewnesses = np.clip(skewnesses, -50.0, 50.0)
        kurtosises = np.clip(kurtosises, -50.0, 50.0)

        # Correlation and Covariance
        if X.shape[1] > 1:
            cov_matrix = np.cov(X.values, rowvar=False)
            corr_matrix = np.corrcoef(X.values, rowvar=False)
            
            iu = np.triu_indices(X.shape[1], k=1)
            mean_abs_cov = float(np.nanmean(np.abs(cov_matrix[iu])))
            mean_abs_corr = float(np.nanmean(np.abs(corr_matrix[iu])))
            
            if np.isnan(mean_abs_cov):
                mean_abs_cov = 0.0
            if np.isnan(mean_abs_corr):
                mean_abs_corr = 0.0
                
            # Condition Number
            eigenvalues = np.linalg.eigvalsh(cov_matrix)
            eigenvalues = np.abs(eigenvalues)
            max_eig = np.max(eigenvalues)
            min_eig = np.min(eigenvalues)
            condition_number = float(max_eig / min_eig) if min_eig > 1e-10 else 1e10
        else:
            mean_abs_cov = 0.0
            mean_abs_corr = 0.0
            condition_number = 1.0

        # Feature Entropy & Categorical Cardinality
        entropies = []
        cardinalities = []
        
        if dataset.X_raw is not None and dataset.categorical_columns:
            for col in dataset.categorical_columns:
                if col in dataset.X_raw.columns:
                    counts = dataset.X_raw[col].value_counts(normalize=True).values
                    entropies.append(entropy(counts, base=2))
                    cardinalities.append(len(counts))
        else:
            for col in X.columns:
                if X[col].nunique() < 50:
                    counts = X[col].value_counts(normalize=True).values
                    entropies.append(entropy(counts, base=2))
        
        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        avg_cardinality = float(np.mean(cardinalities)) if cardinalities else 0.0

        # Target Entropy
        target_counts = y.value_counts(normalize=True).values
        target_entropy = float(entropy(target_counts, base=2))

        # PCA Features
        if X.shape[1] > 1:
            pca = PCA()
            try:
                pca.fit(X.values)
                explained_var = pca.explained_variance_ratio_
                first_pc_variance = float(explained_var[0])
                # Number of components needed to explain 95% variance
                cumulative_var = np.cumsum(explained_var)
                intrinsic_dimensionality = float(np.argmax(cumulative_var >= 0.95) + 1)
            except Exception:
                first_pc_variance = 0.0
                intrinsic_dimensionality = 1.0
        else:
            first_pc_variance = 1.0
            intrinsic_dimensionality = 1.0
            
        # Outlier Ratio (z-score > 3)
        z_scores = np.abs((X.values - means) / (np.sqrt(variances) + 1e-8))
        outlier_ratio = float(np.mean(z_scores > 3))

        return {
            "stat_mean_of_means": float(np.nanmean(means)),
            "stat_mean_of_variances": float(np.nanmean(variances)),
            "stat_mean_of_skewness": float(np.nanmean(skewnesses)),
            "stat_mean_of_kurtosis": float(np.nanmean(kurtosises)),
            "stat_mean_abs_correlation": mean_abs_corr,
            "stat_mean_abs_covariance": mean_abs_cov,
            "stat_mean_feature_entropy": mean_entropy,
            "stat_target_entropy": target_entropy,
            "stat_avg_categorical_cardinality": avg_cardinality,
            "stat_pca_first_pc_variance": first_pc_variance,
            "stat_pca_intrinsic_dimensionality": intrinsic_dimensionality,
            "stat_outlier_ratio": outlier_ratio,
            "stat_condition_number": condition_number,
        }
