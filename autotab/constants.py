"""
autotab.constants
==================
Project-wide constants for AutoTab.

Architecture
------------
All magic strings, numeric limits, and enumeration-style values that are
*not* user-configurable (i.e., they are architectural invariants, not
tunables) live here.

Tunables (CV folds, sample caps, metric names, etc.) belong in
``config/meta_learner.yaml``.  Constants here are things that would require
code changes to alter, not config changes.

Design choices
--------------
- We use module-level ``Final`` constants rather than an ``Enum`` to keep
  usage simple (``from autotab.constants import SUPPORTED_TASKS``).
- No computation happens at import time — all values are literals.
- Grouped with comment blocks for readability.

Usage
-----
>>> from autotab.constants import SUPPORTED_TASKS, MetricName
>>> assert "classification" in SUPPORTED_TASKS
"""

from __future__ import annotations

from typing import Final, FrozenSet


# ══════════════════════════════════════════════════════════════════════
# Task types
# ══════════════════════════════════════════════════════════════════════

#: Task types that AutoTab currently supports.
#: Regression is planned but not yet implemented.
SUPPORTED_TASKS: Final[FrozenSet[str]] = frozenset({"classification"})

#: Default task type assumed when not specified.
DEFAULT_TASK: Final[str] = "classification"


# ══════════════════════════════════════════════════════════════════════
# Data sources
# ══════════════════════════════════════════════════════════════════════

#: All recognised dataset source identifiers.
SUPPORTED_SOURCES: Final[FrozenSet[str]] = frozenset({"openml", "uci", "local"})

#: Source identifier for OpenML.
SOURCE_OPENML: Final[str] = "openml"

#: Source identifier for UCI ML Repository.
SOURCE_UCI: Final[str] = "uci"

#: Source identifier for local CSV files.
SOURCE_LOCAL: Final[str] = "local"


# ══════════════════════════════════════════════════════════════════════
# Candidate algorithm names
# These must exactly match the ``name`` field in algorithms.yaml.
# ══════════════════════════════════════════════════════════════════════

#: All supported candidate algorithm identifiers.
ALGORITHM_XGBOOST: Final[str] = "XGBoost"
ALGORITHM_CATBOOST: Final[str] = "CatBoost"
ALGORITHM_LIGHTGBM: Final[str] = "LightGBM"
ALGORITHM_RANDOM_FOREST: Final[str] = "RandomForest"
ALGORITHM_EXTRA_TREES: Final[str] = "ExtraTrees"
ALGORITHM_LOGISTIC_REGRESSION: Final[str] = "LogisticRegression"
ALGORITHM_MLP: Final[str] = "MLP"
ALGORITHM_TABPFN: Final[str] = "TabPFN"

#: Ordered list of all candidate algorithm names (matches algorithms.yaml order).
ALL_ALGORITHMS: Final[tuple[str, ...]] = (
    ALGORITHM_XGBOOST,
    ALGORITHM_CATBOOST,
    ALGORITHM_LIGHTGBM,
    ALGORITHM_RANDOM_FOREST,
    ALGORITHM_EXTRA_TREES,
    ALGORITHM_LOGISTIC_REGRESSION,
    ALGORITHM_MLP,
    ALGORITHM_TABPFN,
)


# ══════════════════════════════════════════════════════════════════════
# Evaluation metrics
# ══════════════════════════════════════════════════════════════════════

#: sklearn scorer names that are valid choices for ``meta_learner.metric``.
SUPPORTED_METRICS: Final[FrozenSet[str]] = frozenset({
    "balanced_accuracy",
    "roc_auc",
    "f1_macro",
    "accuracy",
})

#: Default metric used if none is specified in config.
DEFAULT_METRIC: Final[str] = "balanced_accuracy"


# ══════════════════════════════════════════════════════════════════════
# Meta-learner types
# ══════════════════════════════════════════════════════════════════════

#: Identifier for the Random Forest meta-learner implementation.
META_LEARNER_RF: Final[str] = "RandomForestMetaLearner"

#: Identifier for the Neural Network meta-learner implementation (future).
META_LEARNER_NN: Final[str] = "NeuralNetMetaLearner"

#: All valid meta-learner type identifiers.
SUPPORTED_META_LEARNERS: Final[FrozenSet[str]] = frozenset({
    META_LEARNER_RF,
    META_LEARNER_NN,
})


# ══════════════════════════════════════════════════════════════════════
# Meta-feature group prefixes
# Used to namespace feature names and avoid collisions.
# ══════════════════════════════════════════════════════════════════════

#: Prefix for statistical meta-features (e.g. ``stat_n_samples``).
PREFIX_STATISTICAL: Final[str] = "stat_"

#: Prefix for information-theoretic meta-features (e.g. ``info_class_entropy``).
PREFIX_INFORMATION: Final[str] = "info_"

#: Prefix for landmarking meta-features (e.g. ``land_dt1_acc``).
PREFIX_LANDMARKING: Final[str] = "land_"


# ══════════════════════════════════════════════════════════════════════
# Serialisation
# ══════════════════════════════════════════════════════════════════════

#: File suffix used for joblib model artifacts.
ARTIFACT_SUFFIX_JOBLIB: Final[str] = ".joblib"

#: File suffix for meta-dataset.
ARTIFACT_SUFFIX_CSV: Final[str] = ".csv"

#: File suffix for JSON cache files.
ARTIFACT_SUFFIX_JSON: Final[str] = ".json"

#: Name of the target column in the meta-dataset CSV.
META_DATASET_TARGET_COL: Final[str] = "best_algorithm"

#: Name of the dataset identifier column in the meta-dataset CSV.
META_DATASET_NAME_COL: Final[str] = "dataset_name"


# ══════════════════════════════════════════════════════════════════════
# Numeric limits (architectural, not tunable)
# ══════════════════════════════════════════════════════════════════════

#: TabPFN's absolute hard cap on training samples (upstream library limit).
TABPFN_ABSOLUTE_MAX_SAMPLES: Final[int] = 3_000

#: Minimum number of datasets required to train the meta-learner.
#: Below this, results are unreliable.
MIN_META_TRAINING_DATASETS: Final[int] = 10

#: Minimum number of samples a dataset must have to be included.
MIN_DATASET_SAMPLES: Final[int] = 50

#: Minimum number of features a dataset must have to be included.
MIN_DATASET_FEATURES: Final[int] = 2

#: Random seed used across the entire project for reproducibility.
GLOBAL_RANDOM_SEED: Final[int] = 42


# ══════════════════════════════════════════════════════════════════════
# Environment variable keys
# ══════════════════════════════════════════════════════════════════════

#: Environment variable to override logging level (e.g. ``DEBUG``).
ENV_LOG_LEVEL: Final[str] = "AUTOTAB_LOG_LEVEL"

#: Environment variable to override the config directory path.
ENV_CONFIG_DIR: Final[str] = "AUTOTAB_CONFIG_DIR"
