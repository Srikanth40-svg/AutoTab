"""
autotab.pipeline.meta_dataset
==============================
Generates the final meta-dataset used to train the recommendation model.
"""

from __future__ import annotations

import logging
from typing import Optional, List, Dict, Any

import pandas as pd

from autotab.benchmark.database import BenchmarkDatabase

log = logging.getLogger(__name__)


class MetaDatasetGenerator:
    """Combines Meta-Features and Benchmark Results into a training dataset."""

    def __init__(self, db: BenchmarkDatabase) -> None:
        self.db = db

    def generate(self, min_confidence: float = 0.0, tie_tolerance: float = 0.01) -> pd.DataFrame:
        """Generate the meta dataset.

        Parameters
        ----------
        min_confidence: float
            Minimum confidence (score gap between 1st and 2nd best) to include a dataset.
        tie_tolerance: float
            Tolerance to group algorithms as near-ties.

        Returns
        -------
        pd.DataFrame
            The meta dataset with all metric columns for multi-metric prediction.
        """
        rows = []
        for dataset_name, mf in self.db.meta_features.items():
            if dataset_name not in self.db.benchmarks:
                continue

            result = self.db.benchmarks[dataset_name]
            ranked = result.ranked_algorithms()

            if not ranked:
                continue

            best_algo = ranked[0][0]
            best_score = ranked[0][1]

            if len(ranked) > 1:
                second_best_score = ranked[1][1]
                confidence = best_score - second_best_score
            else:
                confidence = 1.0

            if confidence < min_confidence:
                log.debug(f"Skipping {dataset_name} due to low confidence ({confidence:.4f})")
                continue

            # Determine near ties
            tied_winners = [a for a, s in ranked if (best_score - s) <= tie_tolerance]

            row: Dict[str, Any] = {
                "dataset_name": dataset_name,
                "best_algorithm": best_algo,
                "tied_winners": tied_winners,
                "confidence": confidence,
                "algorithm_ranking": [a for a, s in ranked],
            }

            # Store ALL performance metrics for EVERY algorithm
            # This supports multi-metric prediction (Improvement 1)
            for algo, metrics in result.metrics.items():
                # Primary score (F1)
                row[f"score_{algo}"] = getattr(metrics, result.primary_metric)

                # Additional classification metrics
                row[f"roc_auc_{algo}"] = metrics.roc_auc_mean
                row[f"precision_{algo}"] = metrics.precision_mean
                row[f"recall_{algo}"] = metrics.recall_mean
                row[f"accuracy_{algo}"] = metrics.accuracy_mean

                # Resource metrics
                row[f"train_time_{algo}"] = metrics.train_time_sec
                row[f"infer_time_{algo}"] = metrics.inference_time_sec
                row[f"memory_mb_{algo}"] = metrics.memory_usage_mb

                # CV statistics
                row[f"cv_mean_{algo}"] = getattr(metrics, result.primary_metric)
                metric_std_attr = result.primary_metric.replace("_mean", "_std")
                if hasattr(metrics, metric_std_attr):
                    row[f"cv_std_{algo}"] = getattr(metrics, metric_std_attr)

            # Add all meta-features
            row.update(mf)

            rows.append(row)

        df = pd.DataFrame(rows)
        log.info(f"Generated meta dataset with {len(df)} rows.")
        return df

    def export_csv(self, path: str, min_confidence: float = 0.0, tie_tolerance: float = 0.01) -> None:
        """Export the generated meta dataset to CSV."""
        df = self.generate(min_confidence, tie_tolerance)
        df.to_csv(path, index=False)
        log.info(f"Exported meta dataset to {path}")
