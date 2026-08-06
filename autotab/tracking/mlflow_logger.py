"""
autotab.tracking.mlflow_logger
==============================
MLflow integration for experiment tracking.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import mlflow

from autotab.benchmark.result import BenchmarkResult
import numpy as np
import subprocess
import sys
import pkg_resources

log = logging.getLogger(__name__)

def get_env_tags() -> Dict[str, str]:
    tags = {}
    tags["python_version"] = sys.version.split()[0]
    
    # Try to get git commit hash
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.STDOUT).decode("utf-8").strip()
        tags["git_commit"] = git_hash
    except Exception:
        tags["git_commit"] = "unknown"
        
    # Log some key dependencies
    deps = ["scikit-learn", "pandas", "numpy", "mlflow"]
    for dep in deps:
        try:
            version = pkg_resources.get_distribution(dep).version
            tags[f"dependency_{dep}"] = version
        except pkg_resources.DistributionNotFound:
            pass
            
    # explicitly log random seed if set in numpy
    # Instead of reading from np, we'll log what is passed or a default.
    return tags

class MLflowTracker:
    """Centralized logger for MLflow experiments."""

    def __init__(self, tracking_uri: str = "sqlite:///artifacts/mlflow.db", random_seed: Optional[int] = 42) -> None:
        self.tracking_uri = tracking_uri
        self.random_seed = random_seed
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            log.info(f"Connected to MLflow at {self.tracking_uri}")
        except Exception as e:
            log.warning(f"Could not connect to MLflow: {e}")

    def log_benchmark_result(
        self, 
        dataset_name: str, 
        meta_features: Dict[str, float], 
        result: BenchmarkResult,
        experiment_name: str = "AutoTab-Benchmarks"
    ) -> None:
        """Log a complete dataset benchmarking run."""
        try:
            mlflow.set_experiment(experiment_name)
            
            # Start a parent run for the dataset
            with mlflow.start_run(run_name=f"Dataset_{dataset_name}") as parent_run:
                
                # Log environment tags
                tags = get_env_tags()
                tags["random_seed"] = str(self.random_seed)
                mlflow.set_tags(tags)
                
                # Log dataset meta-features as tags/params
                mlflow.log_params({f"meta_{k}": v for k, v in meta_features.items()})
                
                # Nested runs for each evaluated algorithm
                for algo_name, metrics in result.metrics.items():
                    with mlflow.start_run(run_name=f"{dataset_name}_{algo_name}", nested=True):
                        # Log metrics
                        mlflow.log_metrics({
                            "accuracy_mean": metrics.accuracy_mean,
                            "f1_mean": metrics.f1_mean,
                            "roc_auc_mean": metrics.roc_auc_mean,
                            "train_time_sec": metrics.train_time_sec,
                            "inference_time_sec": metrics.inference_time_sec
                        })
                        
                log.info(f"Logged benchmark for {dataset_name} to MLflow")
        except Exception as e:
            log.warning(f"Failed to log benchmark to MLflow: {e}")

    def log_meta_learner_training(
        self, 
        reports: Dict[str, Any], 
        experiment_name: str = "AutoTab-MetaLearning"
    ) -> None:
        """Log the evaluation of candidate meta-learners."""
        try:
            mlflow.set_experiment(experiment_name)
            
            for model_name, report in reports.items():
                if "error" in report:
                    continue
                    
                with mlflow.start_run(run_name=f"MetaLearner_{model_name}"):
                    tags = get_env_tags()
                    tags["random_seed"] = str(self.random_seed)
                    mlflow.set_tags(tags)
                    mlflow.log_metrics({
                        "accuracy": report["accuracy"],
                        "f1_macro": report["f1_macro"],
                        "top1_accuracy": report["top1_accuracy"],
                        "top2_accuracy": report["top2_accuracy"],
                        "top3_accuracy": report["top3_accuracy"],
                    })
                    
            log.info("Logged meta-learner training to MLflow")
        except Exception as e:
            log.warning(f"Failed to log meta-learner training to MLflow: {e}")
