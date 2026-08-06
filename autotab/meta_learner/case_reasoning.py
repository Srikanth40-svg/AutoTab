from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from autotab.meta_features.base import MetaFeatureVector

logger = logging.getLogger(__name__)

@dataclass
class SimilarCase:
    dataset_name: str
    similarity_score: float
    best_algorithm: str
    best_f1: float
    all_scores: Dict[str, float]

class CaseBasedReasoner:
    """Performs case-based reasoning to find similar historical datasets."""
    
    def __init__(self, meta_dataset: pd.DataFrame, feature_cols: List[str]):
        self.meta_dataset = meta_dataset
        self.feature_cols = feature_cols
        
        # Prepare feature matrix
        try:
            X = self.meta_dataset[self.feature_cols].values
        except KeyError as e:
            missing = set(self.feature_cols) - set(self.meta_dataset.columns)
            logger.warning(f"Missing feature columns in meta_dataset: {missing}")
            # Filter feature_cols to only those present
            self.feature_cols = [col for col in self.feature_cols if col in self.meta_dataset.columns]
            X = self.meta_dataset[self.feature_cols].values
            
        # Impute and scale
        self.imputer = SimpleImputer(strategy='mean')
        self.scaler = StandardScaler()
        
        if len(X) > 0:
            X_imputed = self.imputer.fit_transform(X)
            self.X_scaled = self.scaler.fit_transform(X_imputed)
            
            # Build NearestNeighbors index with cosine distance
            self.nn = NearestNeighbors(metric='cosine')
            self.nn.fit(self.X_scaled)
        else:
            self.X_scaled = np.array([])
            self.nn = None
            
    def find_similar(self, meta_features: MetaFeatureVector, k: int = 5) -> List[SimilarCase]:
        """Finds k most similar datasets to the given meta-features."""
        if self.nn is None or len(self.X_scaled) == 0:
            logger.warning("No cases available in the reasoner index.")
            return []
            
        # Align features
        feature_dict = meta_features.to_dict()
        query_vector = np.array([[feature_dict.get(col, np.nan) for col in self.feature_cols]])
        
        # Impute and scale
        query_imputed = self.imputer.transform(query_vector)
        query_scaled = self.scaler.transform(query_imputed)
        
        # Find k nearest neighbors (or fewer if we don't have k cases)
        n_neighbors = min(k, len(self.X_scaled))
        distances, indices = self.nn.kneighbors(query_scaled, n_neighbors=n_neighbors)
        
        similar_cases = []
        for i in range(n_neighbors):
            idx = indices[0, i]
            dist = distances[0, i]
            
            row = self.meta_dataset.iloc[idx]
            
            dataset_name = str(row.get('dataset_name', f"Dataset_{idx}"))
            best_algorithm = str(row.get('best_algorithm', "unknown"))
            best_f1 = float(row.get('best_f1', 0.0))
            
            # Try to build all_scores
            all_scores: Dict[str, float] = {}
            if 'all_scores' in row and isinstance(row['all_scores'], dict):
                all_scores = row['all_scores']
            else:
                # Fallback: look for columns like {algo}_f1
                for col in self.meta_dataset.columns:
                    if col.endswith('_f1') and col != 'best_f1':
                        algo = col[:-3]
                        val = row[col]
                        if pd.notna(val):
                            all_scores[algo] = float(val)
                            
            # Convert cosine distance to similarity
            similarity_score = 1.0 - float(dist)
            
            similar_cases.append(SimilarCase(
                dataset_name=dataset_name,
                similarity_score=similarity_score,
                best_algorithm=best_algorithm,
                best_f1=best_f1,
                all_scores=all_scores
            ))
            
        return similar_cases

    def plot_similarity_space(self, meta_features: MetaFeatureVector, similar_cases: List[SimilarCase], output_path: str = "similarity_space.png") -> None:
        """Plots the historical training datasets and highlights the new dataset with connections to its top neighbors."""
        if len(self.X_scaled) == 0:
            logger.warning("No cases available to plot.")
            return

        # Prepare query vector
        feature_dict = meta_features.to_dict()
        query_vector = np.array([[feature_dict.get(col, np.nan) for col in self.feature_cols]])
        query_imputed = self.imputer.transform(query_vector)
        query_scaled = self.scaler.transform(query_imputed)

        # Combine historical data and query for dimensionality reduction
        all_data = np.vstack([self.X_scaled, query_scaled])

        # Try t-SNE if enough samples, otherwise PCA
        if len(all_data) > 30:
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_data) - 1))
        else:
            reducer = PCA(n_components=2, random_state=42)
            
        reduced_data = reducer.fit_transform(all_data)
        
        hist_coords = reduced_data[:-1]
        query_coord = reduced_data[-1]

        plt.figure(figsize=(10, 8))
        
        # Plot historical datasets
        plt.scatter(hist_coords[:, 0], hist_coords[:, 1], c='lightgray', label='Historical Datasets', alpha=0.6, s=50)
        
        # Highlight similar cases
        similar_indices = []
        for case in similar_cases:
            # Find the index in the original dataset matching the case dataset_name
            idx_matches = self.meta_dataset.index[self.meta_dataset['dataset_name'] == case.dataset_name].tolist()
            if idx_matches:
                idx = idx_matches[0]
                # Assuming index matches the order in self.X_scaled (which it does if reset_index or not modified)
                # If meta_dataset was modified, we should ideally get the exact row index.
                # Here we assume the row positional index.
                loc_idx = self.meta_dataset.index.get_loc(idx)
                similar_indices.append(loc_idx)
                
        for loc_idx in similar_indices:
            plt.scatter(hist_coords[loc_idx, 0], hist_coords[loc_idx, 1], c='blue', s=80, edgecolors='k')
            # Connect to query
            plt.plot([query_coord[0], hist_coords[loc_idx, 0]], 
                     [query_coord[1], hist_coords[loc_idx, 1]], 'b--', alpha=0.5)

        # Plot new dataset
        plt.scatter(query_coord[0], query_coord[1], c='red', marker='*', s=200, label='New Dataset', edgecolors='k')
        
        plt.title('Dataset Similarity Space')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_path)
        plt.close()
