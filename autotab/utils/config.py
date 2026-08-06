"""
autotab.utils.config
=====================
YAML configuration loader — parses all three config files and exposes
them as a single, typed ``AppConfig`` dataclass.

Architecture
------------
A **singleton cache** (``_config_cache``) ensures each YAML file is parsed
at most once per process.  This is thread-safe in CPython because dict
writes are GIL-protected, and config is always read before any threading
starts.

Project-root resolution
-----------------------
The project root is the directory that contains ``config/``.  It is resolved
as the *grandparent* of this file's location:

    autotab/utils/config.py
        → autotab/utils/          (_MODULE_DIR)
        → autotab/                (one level up)
        → <project-root>/         (PROJECT_ROOT)

This means the package must live in its own directory (which is always the
case when installed via ``pip install -e .``).

Design choices
--------------
- We use standard-library ``dataclasses`` not Pydantic.  Pydantic can be
  swapped in later by changing only this file.
- ``yaml.safe_load`` is used — no arbitrary Python code execution from YAML.
- Config can be overridden via the ``AUTOTAB_CONFIG_DIR`` environment
  variable, which is useful for integration tests.
- ``reset_config_cache()`` allows tests to reload config between runs.

Future extensibility
--------------------
- Accept a ``--config-override`` YAML file for CLI-level overrides.
- Use ``omegaconf`` for variable interpolation between config sections.

Usage
-----
>>> from autotab.utils.config import load_config
>>> cfg = load_config()
>>> print(cfg.meta_learner.metric)
'balanced_accuracy'
>>> print(cfg.paths.meta_dataset)
PosixPath('/path/to/autotab/artifacts/meta_dataset.csv')
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from autotab.constants import (
    DEFAULT_METRIC,
    DEFAULT_TASK,
    ENV_CONFIG_DIR,
    GLOBAL_RANDOM_SEED,
    MIN_DATASET_SAMPLES,
    SUPPORTED_METRICS,
    SUPPORTED_SOURCES,
    SUPPORTED_TASKS,
    TABPFN_ABSOLUTE_MAX_SAMPLES,
)

log = logging.getLogger(__name__)

# ── Project root resolution ───────────────────────────────────────────
_MODULE_DIR: Path = Path(__file__).resolve().parent   # autotab/utils/
_PACKAGE_DIR: Path = _MODULE_DIR.parent               # autotab/
PROJECT_ROOT: Path = _PACKAGE_DIR.parent              # <project-root>/
_DEFAULT_CONFIG_DIR: Path = PROJECT_ROOT / "config"


# ══════════════════════════════════════════════════════════════════════
# Typed dataclasses — mirror the YAML schema exactly
# ══════════════════════════════════════════════════════════════════════

@dataclass
class DatasetEntry:
    """A single dataset registration from ``datasets.yaml``.

    Attributes
    ----------
    id:
        Source-specific identifier (OpenML int ID, UCI slug, or local path).
    source:
        One of ``"openml"``, ``"uci"``, ``"local"``.
    task:
        ML task — currently only ``"classification"`` is supported.
    name:
        Human-readable name used in logs, reports, and cache keys.
    """

    id: int | str
    source: str
    task: str
    name: str

    def __post_init__(self) -> None:
        if self.source not in SUPPORTED_SOURCES:
            raise ValueError(
                f"Dataset {self.name!r}: unknown source {self.source!r}. "
                f"Must be one of {SUPPORTED_SOURCES}."
            )
        if self.task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Dataset {self.name!r}: unsupported task {self.task!r}. "
                f"Must be one of {SUPPORTED_TASKS}."
            )


@dataclass
class AlgorithmEntry:
    """A single candidate algorithm from ``algorithms.yaml``.

    Attributes
    ----------
    name:
        Unique algorithm identifier (must match a key in ``constants.py``).
    class_path:
        Dotted import path, e.g. ``"xgboost.XGBClassifier"``.
    fixed_params:
        Hyperparameters applied verbatim to the estimator constructor.
        Not tuned — see project philosophy.
    """

    name: str
    class_path: str
    fixed_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetaLearnerParams:
    """Hyperparameters forwarded to the underlying sklearn estimator."""

    n_estimators: int = 200
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    random_state: int = GLOBAL_RANDOM_SEED
    n_jobs: int = -1


@dataclass
class MetaLearnerConfig:
    """Full ``[meta_learner]`` configuration block.

    Attributes
    ----------
    type:
        Meta-learner class name (e.g. ``"RandomForestMetaLearner"``).
    params:
        Hyperparameters for the meta-learner estimator.
    cv_folds:
        K-fold CV for evaluating the meta-learner itself.
    metric:
        sklearn scorer name used as ground-truth label selector.
    max_samples_per_dataset:
        Global sub-sampling cap for benchmark CV (speed control).
    tabpfn_max_samples:
        Hard cap for TabPFN (never exceeds ``TABPFN_ABSOLUTE_MAX_SAMPLES``).
    benchmark_cv_folds:
        K-fold CV used when running the algorithm benchmark.
    """

    type: str
    params: MetaLearnerParams
    cv_folds: int = 5
    metric: str = DEFAULT_METRIC
    max_samples_per_dataset: int = 5_000
    tabpfn_max_samples: int = 1_000
    benchmark_cv_folds: int = 5

    def __post_init__(self) -> None:
        if self.metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric {self.metric!r}. "
                f"Must be one of {SUPPORTED_METRICS}."
            )
        if self.tabpfn_max_samples > TABPFN_ABSOLUTE_MAX_SAMPLES:
            log.warning(
                "tabpfn_max_samples=%d exceeds the absolute cap of %d. "
                "Capping automatically.",
                self.tabpfn_max_samples,
                TABPFN_ABSOLUTE_MAX_SAMPLES,
            )
            self.tabpfn_max_samples = TABPFN_ABSOLUTE_MAX_SAMPLES


@dataclass
class LandmarkingConfig:
    """Configuration for the landmarking meta-feature extractor."""

    max_samples: int = 2_000
    cv_folds: int = 3


@dataclass
class PathsConfig:
    """Resolved filesystem paths (all absolute ``Path`` objects)."""

    meta_dataset: Path
    meta_learner_model: Path
    benchmark_cache: Path
    logs: Path


@dataclass
class AppConfig:
    """Top-level configuration container.

    This is the single object that the rest of the codebase depends on.
    Obtain it via ``load_config()``.

    Attributes
    ----------
    datasets:
        All registered datasets.
    algorithms:
        All candidate algorithm definitions.
    meta_learner:
        Meta-learner training configuration.
    landmarking:
        Landmarking extractor settings.
    paths:
        Resolved output paths.
    project_root:
        Absolute path to the project root directory.
    """

    datasets: List[DatasetEntry]
    algorithms: List[AlgorithmEntry]
    meta_learner: MetaLearnerConfig
    landmarking: LandmarkingConfig
    paths: PathsConfig
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)

    @property
    def dataset_names(self) -> List[str]:
        """Convenience: list of all registered dataset names."""
        return [d.name for d in self.datasets]

    @property
    def algorithm_names(self) -> List[str]:
        """Convenience: list of all registered algorithm names."""
        return [a.name for a in self.algorithms]


# ══════════════════════════════════════════════════════════════════════
# Singleton cache & public API
# ══════════════════════════════════════════════════════════════════════

_config_cache: Optional[AppConfig] = None


def load_config(config_dir: Optional[Path] = None) -> AppConfig:
    """Parse all YAML configuration files and return an ``AppConfig``.

    Parameters
    ----------
    config_dir:
        Override the config directory.  Defaults to ``<project_root>/config/``
        or the ``AUTOTAB_CONFIG_DIR`` environment variable if set.

    Returns
    -------
    AppConfig
        Fully validated configuration object.

    Raises
    ------
    FileNotFoundError
        If any required YAML file is missing.
    ValueError
        If any config value fails validation.
    yaml.YAMLError
        If any YAML file is malformed.
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    resolved_dir = _resolve_config_dir(config_dir)
    log.debug("Loading configuration from: %s", resolved_dir)

    raw_datasets   = _read_yaml(resolved_dir / "datasets.yaml")
    raw_algorithms = _read_yaml(resolved_dir / "algorithms.yaml")
    raw_meta       = _read_yaml(resolved_dir / "meta_learner.yaml")

    datasets   = _parse_datasets(raw_datasets)
    algorithms = _parse_algorithms(raw_algorithms)
    ml_cfg     = _parse_meta_learner(raw_meta["meta_learner"])
    land_cfg   = _parse_landmarking(raw_meta.get("landmarking", {}))
    paths_cfg  = _parse_paths(raw_meta["paths"], base=PROJECT_ROOT)

    _config_cache = AppConfig(
        datasets=datasets,
        algorithms=algorithms,
        meta_learner=ml_cfg,
        landmarking=land_cfg,
        paths=paths_cfg,
    )

    log.info(
        "Configuration loaded: %d datasets, %d algorithms, metric=%r.",
        len(datasets),
        len(algorithms),
        ml_cfg.metric,
    )
    return _config_cache


def reset_config_cache() -> None:
    """Clear the singleton cache (use in tests to reload config).

    Warning
    -------
    Do not call this in production code.
    """
    global _config_cache
    _config_cache = None


# ══════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════

def _resolve_config_dir(override: Optional[Path]) -> Path:
    """Resolve the config directory from argument, env var, or default."""
    if override is not None:
        return Path(override)
    env_val = os.environ.get(ENV_CONFIG_DIR)
    if env_val:
        return Path(env_val)
    return _DEFAULT_CONFIG_DIR


def _read_yaml(path: Path) -> Any:
    """Read and safely parse a YAML file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required config file not found: {path}\n"
            f"Make sure you are running from the project root."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        raise ValueError(f"Config file is empty: {path}")
    return data


def _parse_datasets(raw: Dict[str, Any]) -> List[DatasetEntry]:
    entries = []
    for item in raw.get("datasets", []):
        entry = DatasetEntry(
            id=item["id"],
            source=item["source"],
            task=item.get("task", DEFAULT_TASK),
            name=item["name"],
        )
        if int(str(entry.id)) < MIN_DATASET_SAMPLES:
            pass  # ID is not sample count — no filtering here
        entries.append(entry)
    return entries


def _parse_algorithms(raw: Dict[str, Any]) -> List[AlgorithmEntry]:
    return [
        AlgorithmEntry(
            name=item["name"],
            class_path=item["class_path"],
            fixed_params=item.get("fixed_params", {}),
        )
        for item in raw.get("algorithms", [])
    ]


def _parse_meta_learner(raw: Dict[str, Any]) -> MetaLearnerConfig:
    params_raw = raw.get("params", {})
    params = MetaLearnerParams(
        n_estimators=params_raw.get("n_estimators", 200),
        max_depth=params_raw.get("max_depth"),
        min_samples_split=params_raw.get("min_samples_split", 2),
        random_state=params_raw.get("random_state", GLOBAL_RANDOM_SEED),
        n_jobs=params_raw.get("n_jobs", -1),
    )
    return MetaLearnerConfig(
        type=raw["type"],
        params=params,
        cv_folds=raw.get("cv_folds", 5),
        metric=raw.get("metric", DEFAULT_METRIC),
        max_samples_per_dataset=raw.get("max_samples_per_dataset", 5_000),
        tabpfn_max_samples=raw.get("tabpfn_max_samples", 1_000),
        benchmark_cv_folds=raw.get("benchmark_cv_folds", 5),
    )


def _parse_landmarking(raw: Dict[str, Any]) -> LandmarkingConfig:
    return LandmarkingConfig(
        max_samples=raw.get("max_samples", 2_000),
        cv_folds=raw.get("cv_folds", 3),
    )


def _parse_paths(raw: Dict[str, Any], base: Path) -> PathsConfig:
    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else base / path

    return PathsConfig(
        meta_dataset=resolve(raw["meta_dataset"]),
        meta_learner_model=resolve(raw["meta_learner_model"]),
        benchmark_cache=resolve(raw["benchmark_cache"]),
        logs=resolve(raw["logs"]),
    )
