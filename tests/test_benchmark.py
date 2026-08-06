import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotab.benchmark.evaluator import BenchmarkEvaluator
from autotab.benchmark.database import BenchmarkDatabase
from autotab.benchmark.result import BenchmarkResult, ModelBenchmarkMetrics
from autotab.models.base import BaseModelWrapper
from autotab.meta_features.extractor import build_default_extractor


class DummyModel(BaseModelWrapper):
    """Fast dummy model for testing."""
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._is_fitted = True
        return self

    def predict(self, X):
        return np.zeros(len(X))

    def predict_proba(self, X):
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, 0] = 1.0
        return proba
        
    def save(self, path): pass
    def load(self, path): return self


class FailingModel(BaseModelWrapper):
    """Model that intentionally fails to test error isolation."""
    def fit(self, X, y):
        raise ValueError("Intentional crash")
        
    def predict(self, X): pass
    def predict_proba(self, X): pass
    def save(self, path): pass
    def load(self, path): pass


def test_benchmark_evaluator(mock_dataset):
    evaluator = BenchmarkEvaluator(cv_folds=2)
    wrappers = {
        "Dummy": DummyModel,
        "Failing": FailingModel
    }
    
    # We must use at least 2 samples per class for cv_folds=2. mock_dataset has target=[0,1,0,1,0]
    result = evaluator.evaluate(mock_dataset, wrappers)
    
    assert result.dataset_name == "test_dataset"
    assert "Dummy" in result.metrics
    assert "Failing" not in result.metrics
    assert "Failing" in result.errors
    
    # Check metrics
    dummy_metrics = result.metrics["Dummy"]
    assert dummy_metrics.train_time_sec >= 0
    assert dummy_metrics.inference_time_sec >= 0


def test_benchmark_database(tmp_path, mock_dataset):
    db_path = tmp_path / "db"
    db = BenchmarkDatabase(db_path)
    
    # Generate some fake data
    ext = build_default_extractor()
    mf = ext.extract(mock_dataset)
    
    metrics = ModelBenchmarkMetrics(
        accuracy_mean=0.9, accuracy_std=0.1,
        precision_mean=0.9, precision_std=0.1,
        recall_mean=0.9, recall_std=0.1,
        f1_mean=0.9, f1_std=0.1,
        roc_auc_mean=0.9, roc_auc_std=0.1,
        train_time_sec=1.0, inference_time_sec=0.1, memory_usage_mb=10.0
    )
    result = BenchmarkResult(
        dataset_name="test_dataset",
        primary_metric="f1_mean",
        metrics={"Dummy": metrics},
        errors={}
    )
    
    db.add_result("test_dataset", mf, result)
    
    # Reload
    db2 = BenchmarkDatabase(db_path)
    assert "test_dataset" in db2.benchmarks
    assert db2.benchmarks["test_dataset"].best_algorithm == "Dummy"
    
    # Test Export
    csv_path = tmp_path / "meta.csv"
    db2.export_csv(csv_path)
    assert os.path.exists(csv_path)
    
    df = pd.read_csv(csv_path)
    assert len(df) == 1
    assert "best_algorithm" in df.columns
