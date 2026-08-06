"""
autotab.benchmark.database
===========================
Storage engine for benchmark results and meta-features.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from autotab.benchmark.result import BenchmarkResult, ModelBenchmarkMetrics
from autotab.meta_features.base import MetaFeatureVector

log = logging.getLogger(__name__)


class BenchmarkDatabase:
    """Stores and queries benchmark results and dataset meta-features."""

    def __init__(self, db_path: str | Path = "artifacts/benchmark_db") -> None:
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Internal state
        # dataset_name -> MetaFeatureVector
        self.meta_features: Dict[str, MetaFeatureVector] = {}
        # dataset_name -> BenchmarkResult
        self.benchmarks: Dict[str, BenchmarkResult] = {}
        
        self.load()

    def add_result(
        self, 
        dataset_name: str, 
        meta_features: MetaFeatureVector, 
        benchmark_result: BenchmarkResult
    ) -> None:
        self.meta_features[dataset_name] = meta_features
        self.benchmarks[dataset_name] = benchmark_result
        self.save()

    def save(self) -> None:
        """Save the database to disk in JSON format."""
        meta_path = self.db_path / "meta_features.json"
        bench_path = self.db_path / "benchmarks.json"
        
        with open(meta_path, "w") as f:
            json.dump(self.meta_features, f, indent=2)
            
        # Serialize benchmarks
        bench_data = {}
        for name, result in self.benchmarks.items():
            metrics_dict = {
                algo: vars(metrics) 
                for algo, metrics in result.metrics.items()
            }
            bench_data[name] = {
                "dataset_name": result.dataset_name,
                "primary_metric": result.primary_metric,
                "metrics": metrics_dict,
                "errors": result.errors
            }
            
        with open(bench_path, "w") as f:
            json.dump(bench_data, f, indent=2)

    def load(self) -> None:
        """Load the database from disk."""
        meta_path = self.db_path / "meta_features.json"
        bench_path = self.db_path / "benchmarks.json"
        
        if meta_path.exists():
            with open(meta_path, "r") as f:
                self.meta_features = json.load(f)
                
        if bench_path.exists():
            with open(bench_path, "r") as f:
                bench_data = json.load(f)
                
            self.benchmarks = {}
            for name, data in bench_data.items():
                metrics_dict = {
                    algo: ModelBenchmarkMetrics(**m_data)
                    for algo, m_data in data["metrics"].items()
                }
                self.benchmarks[name] = BenchmarkResult(
                    dataset_name=data["dataset_name"],
                    primary_metric=data["primary_metric"],
                    metrics=metrics_dict,
                    errors=data["errors"]
                )

    def export_csv(self, path: str | Path) -> None:
        """Export the flat meta-dataset to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        
    def export_parquet(self, path: str | Path) -> None:
        """Export the flat meta-dataset to Parquet."""
        df = self.to_dataframe()
        df.to_parquet(path, index=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Join meta-features and benchmark results into a single flat DataFrame."""
        rows = []
        for dataset_name, mf in self.meta_features.items():
            if dataset_name not in self.benchmarks:
                continue
                
            result = self.benchmarks[dataset_name]
            best_algo = result.best_algorithm
            
            if not best_algo:
                continue
                
            row = {"dataset_name": dataset_name, "best_algorithm": best_algo}
            row.update(mf)
            
            # Add performance metrics of the best algorithm
            best_metrics = result.metrics[best_algo]
            row.update({
                f"best_{k}": v for k, v in vars(best_metrics).items()
            })
            
            rows.append(row)
            
        return pd.DataFrame(rows)
