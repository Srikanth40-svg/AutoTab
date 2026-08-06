"""
autotab.benchmark.evaluator
============================
``BenchmarkEvaluator`` — cross-validation evaluator for the offline phase.
"""

from __future__ import annotations

import logging
import time
import tracemalloc
from typing import Dict, List, Type

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from autotab.benchmark.result import BenchmarkResult, ModelBenchmarkMetrics
from autotab.data.dataset import StandardDataset
from autotab.models.base import BaseModelWrapper

log = logging.getLogger(__name__)


class BenchmarkEvaluator:
    """Evaluates candidate models using cross-validation and multiprocessing."""

    def __init__(self, cv_folds: int = 5, primary_metric: str = "f1_mean") -> None:
        self.cv_folds = cv_folds
        self.primary_metric = primary_metric

    def evaluate(
        self, 
        dataset: StandardDataset, 
        candidate_wrappers: Dict[str, Type[BaseModelWrapper]]
    ) -> BenchmarkResult:
        """Evaluate a dictionary of candidate models on a dataset.
        
        Parameters
        ----------
        dataset: StandardDataset
            The dataset to benchmark on.
        candidate_wrappers: Dict[str, Type[BaseModelWrapper]]
            Mapping of algorithm names to BaseModelWrapper classes.
            
        Returns
        -------
        BenchmarkResult
        """
        metrics_dict: Dict[str, ModelBenchmarkMetrics] = {}
        errors_dict: Dict[str, str] = {}
        
        X = dataset.X
        y = dataset.y
        is_multiclass = dataset.is_multiclass
        n_classes = dataset.n_classes

        # Determine effective folds (guard against classes with too few samples)
        class_counts = y.value_counts()
        min_class_count = class_counts.min() if not class_counts.empty else 0
        effective_folds = min(self.cv_folds, min_class_count)
        
        if effective_folds < 2:
            log.warning(f"Dataset {dataset.name} has too few samples for CV. Skipping.")
            return BenchmarkResult(dataset.name, self.primary_metric, {}, {"all": "Too few samples for CV"})

        skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=42)
        
        # Parallelism could be done here with concurrent.futures, 
        # but for simplicity and stability, we execute sequentially inside the evaluator.
        # Outer parallelism (across datasets) is preferred.
        for algo_name, wrapper_class in tqdm(candidate_wrappers.items(), desc=f"Evaluating {dataset.name}", leave=False):
            try:
                metrics = self._evaluate_single_model(
                    algo_name, wrapper_class, X, y, skf, is_multiclass, n_classes
                )
                metrics_dict[algo_name] = metrics
                log.info(f"Successfully evaluated {algo_name} on {dataset.name}")
            except Exception as e:
                log.error(f"Algorithm {algo_name} failed on {dataset.name}: {e}")
                errors_dict[algo_name] = str(e)
                
        return BenchmarkResult(
            dataset_name=dataset.name,
            primary_metric=self.primary_metric,
            metrics=metrics_dict,
            errors=errors_dict
        )

    def _evaluate_single_model(
        self, 
        algo_name: str, 
        wrapper_class: Type[BaseModelWrapper], 
        X: pd.DataFrame, 
        y: pd.Series, 
        skf: StratifiedKFold,
        is_multiclass: bool,
        n_classes: int
    ) -> ModelBenchmarkMetrics:
        
        fold_metrics = {
            "accuracy": [], "precision": [], "recall": [], "f1": [], "roc_auc": [],
            "train_time": [], "infer_time": [], "memory": []
        }
        
        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            model = wrapper_class()
            
            # Trace memory & training time
            tracemalloc.start()
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            t1 = time.perf_counter()
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            
            train_time = t1 - t0
            memory_mb = peak_mem / (1024 * 1024)
            
            # Inference time
            t0 = time.perf_counter()
            y_pred = model.predict(X_test)
            t1 = time.perf_counter()
            infer_time = t1 - t0
            
            y_proba = model.predict_proba(X_test)
            
            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            
            if is_multiclass:
                prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
                rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
                try:
                    y_test_bin = label_binarize(y_test, classes=range(n_classes))
                    roc = roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr")
                except ValueError:
                    roc = 0.0
            else:
                prec = precision_score(y_test, y_pred, zero_division=0)
                rec = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                try:
                    roc = roc_auc_score(y_test, y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba)
                except ValueError:
                    roc = 0.0
                    
            fold_metrics["accuracy"].append(acc)
            fold_metrics["precision"].append(prec)
            fold_metrics["recall"].append(rec)
            fold_metrics["f1"].append(f1)
            fold_metrics["roc_auc"].append(roc)
            fold_metrics["train_time"].append(train_time)
            fold_metrics["infer_time"].append(infer_time)
            fold_metrics["memory"].append(memory_mb)

        return ModelBenchmarkMetrics(
            accuracy_mean=float(np.mean(fold_metrics["accuracy"])),
            accuracy_std=float(np.std(fold_metrics["accuracy"])),
            precision_mean=float(np.mean(fold_metrics["precision"])),
            precision_std=float(np.std(fold_metrics["precision"])),
            recall_mean=float(np.mean(fold_metrics["recall"])),
            recall_std=float(np.std(fold_metrics["recall"])),
            f1_mean=float(np.mean(fold_metrics["f1"])),
            f1_std=float(np.std(fold_metrics["f1"])),
            roc_auc_mean=float(np.mean(fold_metrics["roc_auc"])),
            roc_auc_std=float(np.std(fold_metrics["roc_auc"])),
            train_time_sec=float(np.mean(fold_metrics["train_time"])),
            inference_time_sec=float(np.mean(fold_metrics["infer_time"])),
            memory_usage_mb=float(np.mean(fold_metrics["memory"]))
        )
