import numpy as np
import pandas as pd
import pytest

from autotab.data.dataset import StandardDataset


@pytest.fixture
def mock_dataset() -> StandardDataset:
    """Fixture providing a deterministic, multi-type synthetic dataset."""
    df = pd.DataFrame({
        "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "num2": [10, 20, 30, 40, 50],
        "cat1": ["A", "B", "A", "C", "A"],
        "target": [0, 1, 0, 1, 0]
    })
    
    # Normally StandardDataset is produced by Standardizer, 
    # but we can construct it directly for testing.
    # Note: We simulate that categorical 'cat1' has been label-encoded in X.
    X = pd.DataFrame({
        "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "num2": [10.0, 20.0, 30.0, 40.0, 50.0],
        "cat1": [0.0, 1.0, 0.0, 2.0, 0.0]
    })
    y = df["target"]
    
    # Mock report
    class MockReport:
        total_missing_before = 0
        
    return StandardDataset(
        name="test_dataset",
        X_raw=df.drop(columns=["target"]),
        y_raw=df["target"],
        X=X,
        y=y,
        numeric_columns=["num1", "num2"],
        categorical_columns=["cat1"],
        datetime_columns=[],
        boolean_columns=[],
        is_multiclass=False,
        n_classes=2,
        report=MockReport()
    )


@pytest.fixture
def mock_imbalanced_dataset() -> StandardDataset:
    """Fixture providing a heavily imbalanced dataset."""
    X = pd.DataFrame({
        "num1": np.random.randn(100),
        "num2": np.random.randn(100)
    })
    # 99 vs 1
    y = pd.Series([0] * 99 + [1])
    
    class MockReport:
        total_missing_before = 0
        
    return StandardDataset(
        name="imbalanced_dataset",
        X_raw=X.copy(),
        y_raw=y.copy(),
        X=X,
        y=y,
        numeric_columns=["num1", "num2"],
        categorical_columns=[],
        datetime_columns=[],
        boolean_columns=[],
        is_multiclass=False,
        n_classes=2,
        report=MockReport()
    )
