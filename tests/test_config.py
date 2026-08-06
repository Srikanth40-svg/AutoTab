"""
tests/test_config.py
=====================
Tests for the YAML configuration loader.

These tests use a temporary config directory with minimal YAML files
to isolate tests from the real project configuration.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autotab.utils.config import (
    AppConfig,
    load_config,
    reset_config_cache,
)


@pytest.fixture
def minimal_config_dir(tmp_path: Path) -> Path:
    """Create a minimal, valid config directory for testing."""

    datasets_yaml = {
        "datasets": [
            {"id": 31, "source": "openml", "task": "classification", "name": "credit-g"},
        ]
    }
    algorithms_yaml = {
        "algorithms": [
            {
                "name": "RandomForest",
                "class_path": "sklearn.ensemble.RandomForestClassifier",
                "fixed_params": {"n_estimators": 10, "random_state": 42},
            }
        ]
    }
    meta_yaml = {
        "meta_learner": {
            "type": "RandomForestMetaLearner",
            "params": {"n_estimators": 50, "random_state": 42},
            "cv_folds": 3,
            "metric": "balanced_accuracy",
            "max_samples_per_dataset": 1000,
            "tabpfn_max_samples": 500,
            "benchmark_cv_folds": 3,
        },
        "landmarking": {"max_samples": 500, "cv_folds": 2},
        "paths": {
            "meta_dataset": "artifacts/meta_dataset.csv",
            "meta_learner_model": "artifacts/meta_learner.joblib",
            "benchmark_cache": "artifacts/benchmark_cache/",
            "logs": "artifacts/logs/",
        },
    }

    (tmp_path / "datasets.yaml").write_text(yaml.dump(datasets_yaml), encoding="utf-8")
    (tmp_path / "algorithms.yaml").write_text(yaml.dump(algorithms_yaml), encoding="utf-8")
    (tmp_path / "meta_learner.yaml").write_text(yaml.dump(meta_yaml), encoding="utf-8")
    return tmp_path


class TestLoadConfig:
    def setup_method(self) -> None:
        reset_config_cache()

    def teardown_method(self) -> None:
        reset_config_cache()

    def test_returns_appconfig(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert isinstance(cfg, AppConfig)

    def test_datasets_parsed(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert len(cfg.datasets) == 1
        assert cfg.datasets[0].name == "credit-g"

    def test_algorithms_parsed(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert len(cfg.algorithms) == 1
        assert cfg.algorithms[0].name == "RandomForest"

    def test_metric_parsed(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert cfg.meta_learner.metric == "balanced_accuracy"

    def test_paths_are_absolute(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert cfg.paths.meta_dataset.is_absolute()
        assert cfg.paths.meta_learner_model.is_absolute()

    def test_singleton_returns_same_object(self, minimal_config_dir: Path) -> None:
        cfg1 = load_config(config_dir=minimal_config_dir)
        cfg2 = load_config(config_dir=minimal_config_dir)
        assert cfg1 is cfg2

    def test_dataset_names_property(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert "credit-g" in cfg.dataset_names

    def test_algorithm_names_property(self, minimal_config_dir: Path) -> None:
        cfg = load_config(config_dir=minimal_config_dir)
        assert "RandomForest" in cfg.algorithm_names

    def test_missing_yaml_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(config_dir=tmp_path)  # tmp_path has no YAML files

    def test_invalid_metric_raises_value_error(self, tmp_path: Path) -> None:
        """An unsupported metric name should raise ValueError at parse time."""
        datasets_yaml = {
            "datasets": [
                {"id": 31, "source": "openml", "task": "classification", "name": "test"},
            ]
        }
        algorithms_yaml = {"algorithms": []}
        meta_yaml = {
            "meta_learner": {
                "type": "RandomForestMetaLearner",
                "params": {},
                "cv_folds": 3,
                "metric": "INVALID_METRIC",  # ← bad value
                "max_samples_per_dataset": 1000,
                "tabpfn_max_samples": 500,
                "benchmark_cv_folds": 3,
            },
            "landmarking": {},
            "paths": {
                "meta_dataset": "artifacts/meta_dataset.csv",
                "meta_learner_model": "artifacts/meta_learner.joblib",
                "benchmark_cache": "artifacts/cache/",
                "logs": "artifacts/logs/",
            },
        }
        (tmp_path / "datasets.yaml").write_text(yaml.dump(datasets_yaml))
        (tmp_path / "algorithms.yaml").write_text(yaml.dump(algorithms_yaml))
        (tmp_path / "meta_learner.yaml").write_text(yaml.dump(meta_yaml))

        with pytest.raises(ValueError, match="Unsupported metric"):
            load_config(config_dir=tmp_path)
