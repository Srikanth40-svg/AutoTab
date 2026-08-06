"""
tests/test_utils.py
====================
Unit tests for the foundation utility modules.

These tests cover the only code that IS implemented in Phase 1:
  - autotab.constants
  - autotab.utils.config
  - autotab.utils.logging_setup
  - autotab.utils.io
  - autotab.benchmark.result (pure dataclass, no ML)
  - autotab.data.base (ABCs and DatasetInfo)
  - autotab.meta_features.base (ABC)
  - autotab.meta_learner.base (ABC)

Tests are structured as:
  TestClassName::test_method_name
following pytest conventions.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import pandas as pd
import pytest

# ── Foundation imports (should always work) ───────────────────────────
from autotab import __version__
from autotab.constants import (
    ALL_ALGORITHMS,
    DEFAULT_METRIC,
    DEFAULT_TASK,
    GLOBAL_RANDOM_SEED,
    META_DATASET_TARGET_COL,
    SUPPORTED_METRICS,
    SUPPORTED_SOURCES,
    SUPPORTED_TASKS,
    TABPFN_ABSOLUTE_MAX_SAMPLES,
)
from autotab.utils.logging_setup import configure_logging, get_logger, reset_logging
from autotab.utils.io import (
    ensure_dir,
    load_dataframe,
    load_json,
    load_model,
    save_dataframe,
    save_json,
    save_model,
)
from autotab.benchmark.result import BenchmarkResult
from autotab.data.base import DatasetInfo


# ══════════════════════════════════════════════════════════════════════
# autotab package
# ══════════════════════════════════════════════════════════════════════

class TestPackage:
    def test_version_is_string(self) -> None:
        assert isinstance(__version__, str)
        assert len(__version__) > 0


# ══════════════════════════════════════════════════════════════════════
# constants
# ══════════════════════════════════════════════════════════════════════

class TestConstants:
    def test_supported_tasks_contains_classification(self) -> None:
        assert "classification" in SUPPORTED_TASKS

    def test_all_algorithms_is_non_empty_tuple(self) -> None:
        assert isinstance(ALL_ALGORITHMS, tuple)
        assert len(ALL_ALGORITHMS) == 8

    def test_default_metric_in_supported_metrics(self) -> None:
        assert DEFAULT_METRIC in SUPPORTED_METRICS

    def test_global_random_seed_is_int(self) -> None:
        assert isinstance(GLOBAL_RANDOM_SEED, int)

    def test_tabpfn_cap_is_positive(self) -> None:
        assert TABPFN_ABSOLUTE_MAX_SAMPLES > 0

    def test_meta_dataset_target_col_is_str(self) -> None:
        assert isinstance(META_DATASET_TARGET_COL, str)

    def test_supported_sources_contains_openml(self) -> None:
        assert "openml" in SUPPORTED_SOURCES


# ══════════════════════════════════════════════════════════════════════
# utils.logging_setup
# ══════════════════════════════════════════════════════════════════════

class TestLoggingSetup:
    def setup_method(self) -> None:
        reset_logging()

    def test_configure_logging_is_idempotent(self) -> None:
        configure_logging()
        configure_logging()  # Should not raise or add duplicate handlers
        root = logging.getLogger("autotab")
        assert len(root.handlers) == 1  # Only one RichHandler

    def test_get_logger_returns_logger(self) -> None:
        log = get_logger("autotab.test.module")
        assert isinstance(log, logging.Logger)
        assert log.name == "autotab.test.module"

    def test_configure_logging_with_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        configure_logging(log_file=log_file)
        assert log_file.exists()

    def teardown_method(self) -> None:
        reset_logging()


# ══════════════════════════════════════════════════════════════════════
# utils.io
# ══════════════════════════════════════════════════════════════════════

class TestIO:
    def test_save_and_load_json(self, tmp_path: Path) -> None:
        data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded == data

    def test_load_json_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="JSON file not found"):
            load_json(tmp_path / "nonexistent.json")

    def test_save_and_load_dataframe(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        path = tmp_path / "test.csv"
        save_dataframe(df, path)
        loaded = load_dataframe(path)
        assert list(loaded.columns) == ["a", "b"]
        assert len(loaded) == 3

    def test_load_dataframe_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_dataframe(tmp_path / "nonexistent.csv")

    def test_save_and_load_model(self, tmp_path: Path) -> None:
        obj = {"weights": [1.0, 2.0], "bias": 0.5}
        path = tmp_path / "model.joblib"
        save_model(obj, path)
        loaded = load_model(path)
        assert loaded == obj

    def test_load_model_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_model(tmp_path / "nonexistent.joblib")

    def test_save_json_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "dir" / "test.json"
        save_json({"x": 1}, path)
        assert path.exists()

    def test_ensure_dir_creates_directory(self, tmp_path: Path) -> None:
        new_dir = tmp_path / "a" / "b" / "c"
        result = ensure_dir(new_dir)
        assert result.is_dir()
        assert result == new_dir


# ══════════════════════════════════════════════════════════════════════
# benchmark.result  (pure dataclass — no ML)
# ══════════════════════════════════════════════════════════════════════

class TestBenchmarkResult:
    def _make_result(self) -> BenchmarkResult:
        return BenchmarkResult(
            dataset_name="test-dataset",
            metric="balanced_accuracy",
            scores={
                "XGBoost": 0.90,
                "RandomForest": 0.85,
                "LogisticRegression": 0.72,
            },
        )

    def test_best_algorithm_returns_max(self) -> None:
        result = self._make_result()
        assert result.best_algorithm == "XGBoost"

    def test_best_score_matches_best_algorithm(self) -> None:
        result = self._make_result()
        assert result.best_score == pytest.approx(0.90)

    def test_ranked_algorithms_descending(self) -> None:
        result = self._make_result()
        ranked = result.ranked_algorithms()
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_empty_scores_returns_none(self) -> None:
        result = BenchmarkResult(
            dataset_name="empty",
            metric="balanced_accuracy",
            scores={},
        )
        assert result.best_algorithm is None
        assert result.best_score is None

    def test_errors_field_defaults_to_empty(self) -> None:
        result = self._make_result()
        assert result.errors == {}

    def test_is_frozen(self) -> None:
        result = self._make_result()
        with pytest.raises(Exception):  # FrozenInstanceError
            result.dataset_name = "mutated"  # type: ignore[misc]


# ══════════════════════════════════════════════════════════════════════
# data.base  (DatasetInfo dataclass)
# ══════════════════════════════════════════════════════════════════════

class TestDatasetInfo:
    def _make_info(self) -> DatasetInfo:
        return DatasetInfo(
            name="credit-g",
            source="openml",
            dataset_id=31,
            task="classification",
            n_samples=1000,
            n_features=20,
            n_classes=2,
            target_name="class",
        )

    def test_str_representation(self) -> None:
        info = self._make_info()
        s = str(info)
        assert "credit-g" in s
        assert "openml" in s

    def test_default_categorical_columns_empty(self) -> None:
        info = self._make_info()
        assert info.categorical_columns == []

    def test_default_missing_values_false(self) -> None:
        info = self._make_info()
        assert info.missing_values is False

    def test_openml_url_optional(self) -> None:
        info = self._make_info()
        assert info.openml_url is None
