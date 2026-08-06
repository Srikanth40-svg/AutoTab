"""
autotab.data.base
==================
Core type hierarchy and abstract base class for the data loading layer.

Architecture
------------
This module defines the complete type hierarchy for the data loading subsystem:

  FeatureType (enum)       → Classifies each column: NUMERIC, CATEGORICAL,
                             BOOLEAN, BINARY, DATETIME, CONSTANT
  TargetType  (enum)       → Classifies the target: BINARY, MULTICLASS

  FeatureInfo  (dataclass) → Per-column metadata (type, cardinality, missingness)
  FeatureSchema (dataclass) → Collection of FeatureInfo objects with
                             convenience properties
  TargetInfo   (dataclass) → Target distribution, class names, imbalance stats
  DatasetInfo  (dataclass) → Lightweight source-level metadata (name, IDs, URLs)
  LoadedDataset (dataclass) → The primary output of any DatasetLoader:
                              bundles X, y, raw data, and all metadata

  FeatureSchemaBuilder     → Builds a FeatureSchema from a raw DataFrame
  TargetInfoBuilder        → Builds a TargetInfo from a raw target Series

  DatasetLoader (ABC)      → Interface every loader must implement

Design choices
--------------
- ``LoadedDataset`` is the single output contract for all loaders.
  Downstream modules (meta-feature extractor, benchmark evaluator) always
  consume a ``LoadedDataset`` — never a raw ``(X, y)`` tuple.
- ``DatasetInfo`` is kept lightweight (source metadata only).
  Rich type information lives in ``FeatureSchema`` and ``TargetInfo``.
- ``FeatureType`` classification order: CONSTANT → BINARY → CATEGORICAL →
  NUMERIC.  More specific types take priority.
- All dataclasses use ``frozen=False`` (mutable) because some fields are
  computed post-construction. Use ``@property`` for derived values.
- ``FeatureSchemaBuilder`` and ``TargetInfoBuilder`` are stateless — they
  are pure functions wrapped in a class for namespace clarity.

Preprocessing contract (enforced by DataPreprocessor, not here)
---------------------------------------------------------------
  - ``X`` in LoadedDataset: float64 DataFrame, no NaN, no object columns.
    Categoricals are label-encoded to int64.
  - ``y`` in LoadedDataset: int64 Series, 0-indexed contiguous labels.
  - ``X_raw`` / ``y_raw``: original data before any transformation.

Future extensibility
--------------------
- Add ``FeatureType.ORDINAL`` for ordered categoricals.
- Add ``TargetType.MULTILABEL`` for multi-label problems.
- Add ``DatasetLoader.validate()`` to assert the preprocessing contract.
- Add ``LoadedDataset.to_numpy()`` for performance-critical consumers.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# Enumerations
# ══════════════════════════════════════════════════════════════════════

class FeatureType(Enum):
    """Classification of a single feature column.

    Values
    ------
    NUMERIC:
        Continuous numerical (float64 or high-cardinality integer).
        Standardisation: impute missing with median/mean, keep as float64.
    CATEGORICAL:
        Nominal categorical (string, category dtype, or low-cardinality int).
        Standardisation: impute with mode, label-encode to int64 → float64.
    BOOLEAN:
        Explicitly boolean dtype OR boolean-like string values
        (True/False, yes/no, t/f, 1/0).
        Standardisation: map True-like → 1.0, False-like → 0.0.
    BINARY:
        Exactly 2 unique non-null values that are not boolean-like.
        Standardisation: label-encode like CATEGORICAL.
    DATETIME:
        datetime64 dtype OR column whose values parse as datetimes.
        Standardisation: convert to Unix timestamp (float64 seconds).
        This is lossless and does NOT create new columns.
    CONSTANT:
        0 or 1 unique non-null value.  Carries no predictive information.
        Standardisation: fill missing with 0, keep as 0.0.
    """

    NUMERIC     = auto()
    CATEGORICAL = auto()
    BOOLEAN     = auto()
    BINARY      = auto()
    DATETIME    = auto()
    CONSTANT    = auto()


class TargetType(Enum):
    """Classification of the target variable.

    Values
    ------
    BINARY:
        Exactly 2 distinct class labels.
    MULTICLASS:
        3 or more distinct class labels.
    """

    BINARY     = auto()
    MULTICLASS = auto()


# ══════════════════════════════════════════════════════════════════════
# Per-column metadata
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FeatureInfo:
    """Metadata for a single feature column.

    This object is constructed from the *raw* (pre-preprocessing) column
    so it reflects the true nature of the original data.

    Attributes
    ----------
    name:
        Column name.
    feature_type:
        Detected feature type (NUMERIC, CATEGORICAL, BINARY, CONSTANT).
    dtype_original:
        String representation of the original pandas dtype (e.g. ``"float64"``).
    n_unique:
        Number of distinct non-null values.
    n_missing:
        Number of NaN / null cells.
    n_total:
        Total number of rows (including missing).
    categories:
        Sorted list of unique string values for CATEGORICAL / BINARY features.
        ``None`` for NUMERIC features.
    mean:
        Column mean for NUMERIC features.  ``None`` otherwise.
    std:
        Column standard deviation for NUMERIC features.  ``None`` otherwise.
    """

    name: str
    feature_type: FeatureType
    dtype_original: str
    n_unique: int
    n_missing: int
    n_total: int
    categories: Optional[list[str]] = None
    mean: Optional[float] = None
    std: Optional[float] = None

    @property
    def missing_rate(self) -> float:
        """Fraction of missing values ∈ [0.0, 1.0]."""
        return self.n_missing / max(self.n_total, 1)

    @property
    def is_numeric(self) -> bool:
        return self.feature_type == FeatureType.NUMERIC

    @property
    def is_categorical(self) -> bool:
        return self.feature_type in (FeatureType.CATEGORICAL, FeatureType.BINARY)

    @property
    def is_binary(self) -> bool:
        return self.feature_type == FeatureType.BINARY

    @property
    def is_constant(self) -> bool:
        return self.feature_type == FeatureType.CONSTANT

    @property
    def has_missing(self) -> bool:
        return self.n_missing > 0

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"FeatureInfo({self.name!r}, type={self.feature_type.name}, "
            f"unique={self.n_unique}, missing={self.missing_rate:.1%})"
        )


# ══════════════════════════════════════════════════════════════════════
# Feature schema (collection)
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FeatureSchema:
    """Metadata for all feature columns in a dataset.

    Built from the raw (pre-preprocessing) DataFrame by
    ``FeatureSchemaBuilder.build()``.

    Attributes
    ----------
    features:
        Ordered list of ``FeatureInfo`` objects (one per column).

    Notes
    -----
    All ``list[str]`` properties are computed from ``features`` and are
    consistent with it by construction.
    """

    features: list[FeatureInfo]

    # ── Convenience properties ─────────────────────────────────────────

    @property
    def numeric_cols(self) -> list[str]:
        """Column names classified as NUMERIC."""
        return [f.name for f in self.features if f.feature_type == FeatureType.NUMERIC]

    @property
    def categorical_cols(self) -> list[str]:
        """Column names classified as CATEGORICAL or BINARY."""
        return [
            f.name for f in self.features
            if f.feature_type in (FeatureType.CATEGORICAL, FeatureType.BINARY)
        ]

    @property
    def binary_cols(self) -> list[str]:
        """Column names classified as BINARY (subset of categorical_cols)."""
        return [f.name for f in self.features if f.feature_type == FeatureType.BINARY]

    @property
    def constant_cols(self) -> list[str]:
        """Column names classified as CONSTANT (zero-variance)."""
        return [f.name for f in self.features if f.feature_type == FeatureType.CONSTANT]

    @property
    def high_missing_cols(self) -> list[str]:
        """Column names with more than 50% missing values."""
        return [f.name for f in self.features if f.missing_rate > 0.5]

    @property
    def any_missing_cols(self) -> list[str]:
        """Column names with any missing values."""
        return [f.name for f in self.features if f.has_missing]

    @property
    def n_numeric(self) -> int:
        return len(self.numeric_cols)

    @property
    def n_categorical(self) -> int:
        return len(self.categorical_cols)

    @property
    def n_constant(self) -> int:
        return len(self.constant_cols)

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def has_missing(self) -> bool:
        return any(f.has_missing for f in self.features)

    def get(self, name: str) -> Optional[FeatureInfo]:
        """Return the ``FeatureInfo`` for column *name*, or ``None``."""
        for f in self.features:
            if f.name == name:
                return f
        return None

    def summary(self) -> str:  # pragma: no cover
        """Human-readable schema summary."""
        lines = [
            f"FeatureSchema: {self.n_features} features",
            f"  Numeric:     {self.n_numeric}",
            f"  Categorical: {self.n_categorical}",
            f"  Binary:      {len(self.binary_cols)}",
            f"  Constant:    {self.n_constant}",
            f"  High missing (>50%): {len(self.high_missing_cols)}",
        ]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
# Target metadata
# ══════════════════════════════════════════════════════════════════════

@dataclass
class TargetInfo:
    """Metadata about the target variable.

    Built from the *raw* (pre-encoding) target Series by
    ``TargetInfoBuilder.build()``.

    Attributes
    ----------
    target_name:
        Column name of the target in the original DataFrame.
    target_type:
        ``BINARY`` (2 classes) or ``MULTICLASS`` (3+ classes).
    n_classes:
        Number of distinct class labels.
    class_names:
        Sorted list of original class label strings.
    class_counts:
        Dict mapping class label → absolute count.
    class_distribution:
        Dict mapping class label → proportion ∈ (0, 1].
    majority_class:
        Class label with the highest count.
    minority_class:
        Class label with the lowest count.
    imbalance_ratio:
        ``majority_count / minority_count``.
        Equal to 1.0 for a perfectly balanced dataset.
    is_balanced:
        True if ``imbalance_ratio < 3.0``.
        This threshold is a common heuristic in the literature.
    """

    target_name: str
    target_type: TargetType
    n_classes: int
    class_names: list[str]
    class_counts: dict[str, int]
    class_distribution: dict[str, float]
    majority_class: str
    minority_class: str
    imbalance_ratio: float
    is_balanced: bool

    def __str__(self) -> str:  # pragma: no cover
        dist = ", ".join(
            f"{c}={p:.1%}" for c, p in self.class_distribution.items()
        )
        return (
            f"TargetInfo({self.target_name!r}, "
            f"type={self.target_type.name}, k={self.n_classes}, "
            f"imbalance={self.imbalance_ratio:.2f}x, [{dist}])"
        )


# ══════════════════════════════════════════════════════════════════════
# Source-level metadata
# ══════════════════════════════════════════════════════════════════════

@dataclass
class DatasetInfo:
    """Lightweight source-level metadata for a dataset.

    This is kept minimal intentionally.  Rich type information lives in
    ``FeatureSchema`` and ``TargetInfo``.

    Attributes
    ----------
    name:
        Human-readable identifier (matches ``datasets.yaml``).
    source:
        ``"openml"``, ``"uci"``, or ``"local"``.
    dataset_id:
        Source-specific identifier (OpenML int, UCI slug, or file path).
    task:
        ML task type.  Currently ``"classification"`` only.
    n_samples:
        Row count of the raw dataset (before any sub-sampling).
    n_features:
        Feature column count (excluding the target).
    n_classes:
        Number of distinct target classes.
    target_name:
        Name of the target column in the original data.
    categorical_columns:
        Names of columns that were originally categorical.
        Populated from ``FeatureSchema.categorical_cols``.
    missing_values:
        True if any raw cell was NaN.
    openml_url:
        Optional direct link to the OpenML dataset page.
    """

    name: str
    source: str
    dataset_id: int | str
    task: str
    n_samples: int
    n_features: int
    n_classes: int
    target_name: str
    categorical_columns: list[str] = field(default_factory=list)
    missing_values: bool = False
    openml_url: Optional[str] = None

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"DatasetInfo({self.name!r}, {self.source}, "
            f"n={self.n_samples}, p={self.n_features}, k={self.n_classes})"
        )


# ══════════════════════════════════════════════════════════════════════
# Primary output container
# ══════════════════════════════════════════════════════════════════════

@dataclass
class LoadedDataset:
    """The primary output of any ``DatasetLoader.load()`` call.

    Every downstream module (meta-feature extractor, benchmark evaluator,
    inference pipeline) consumes ``LoadedDataset`` objects — never raw
    ``(X, y)`` tuples.

    Attributes
    ----------
    X:
        Clean feature matrix.  float64 dtype, no NaN, no object columns.
        Categoricals are label-encoded to int64 (cast to float64).
        Shape: ``(n_samples, n_features)``.
    y:
        Integer-encoded target.  Contiguous labels starting at 0.
        Shape: ``(n_samples,)``.
    X_raw:
        Raw feature matrix before preprocessing.  May contain NaN and
        object columns.  Useful for CatBoost-native categorical handling
        and for diagnostic purposes.
    y_raw:
        Raw target Series before label encoding.  Original string/int values.
    info:
        Source-level metadata (name, ID, URLs, sample count).
    feature_schema:
        Per-column type classification and statistics.
    target_info:
        Target variable statistics (class distribution, imbalance, etc.).

    Notes
    -----
    ``X`` and ``y`` are the *only* arrays that should be passed to ML
    estimators.  ``X_raw`` and ``y_raw`` are for reference only.
    """

    X: pd.DataFrame
    y: pd.Series
    X_raw: pd.DataFrame
    y_raw: pd.Series
    info: DatasetInfo
    feature_schema: FeatureSchema
    target_info: TargetInfo

    # ── Convenience pass-throughs ──────────────────────────────────────

    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return self.target_info.n_classes

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def categorical_columns(self) -> list[str]:
        """Categorical column names (from FeatureSchema)."""
        return self.feature_schema.categorical_cols

    @property
    def numeric_columns(self) -> list[str]:
        """Numeric column names (from FeatureSchema)."""
        return self.feature_schema.numeric_cols

    @property
    def is_binary(self) -> bool:
        return self.target_info.target_type == TargetType.BINARY

    @property
    def is_multiclass(self) -> bool:
        return self.target_info.target_type == TargetType.MULTICLASS

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"LoadedDataset({self.name!r}, "
            f"n={self.n_samples}, p={self.n_features}, "
            f"k={self.n_classes}, "
            f"target={self.target_info.target_type.name})"
        )


# ══════════════════════════════════════════════════════════════════════
# Builder utilities
# ══════════════════════════════════════════════════════════════════════

class FeatureSchemaBuilder:
    """Builds a ``FeatureSchema`` from a raw (pre-preprocessing) DataFrame.

    The actual type classification is delegated to an injected
    ``classifier`` callable — by default the lightweight heuristic below,
    but replaced with ``ColumnTypeDetector`` when the full standardizer
    is in use.  This keeps ``base.py`` free of heavy imports.

    Parameters
    ----------
    classifier:
        Callable ``(series, n_rows) -> FeatureType``.  If ``None``, the
        built-in heuristic (NUMERIC / CATEGORICAL / BINARY / CONSTANT only)
        is used.
    categorical_cardinality_threshold:
        Used by the built-in heuristic when no external classifier is given.
    """

    def __init__(
        self,
        classifier: Optional[Callable[[pd.Series, int], FeatureType]] = None,
        categorical_cardinality_threshold: float = 0.05,
    ) -> None:
        self._classifier = classifier
        self._cat_threshold = categorical_cardinality_threshold

    def build(self, X_raw: pd.DataFrame) -> FeatureSchema:
        """Build a ``FeatureSchema`` from *X_raw*.

        Parameters
        ----------
        X_raw:
            Raw feature DataFrame (may contain NaN and object columns).

        Returns
        -------
        FeatureSchema
            Complete schema with one ``FeatureInfo`` per column.
        """
        n_rows = len(X_raw)
        features: list[FeatureInfo] = []

        for col in X_raw.columns:
            series = X_raw[col]
            info = self._build_feature_info(col, series, n_rows)
            features.append(info)

        return FeatureSchema(features=features)

    def _build_feature_info(
        self,
        name: str,
        series: pd.Series,
        n_rows: int,
    ) -> FeatureInfo:
        """Build a ``FeatureInfo`` for a single column."""
        n_missing = int(series.isnull().sum())
        non_null = series.dropna()
        n_unique = int(non_null.nunique())
        dtype_str = str(series.dtype)

        # ── Delegate classification ────────────────────────────────────
        if self._classifier is not None:
            feature_type = self._classifier(series, n_rows)
        else:
            feature_type = self._classify(series, n_unique, n_rows)

        # ── Type-specific stats ────────────────────────────────────────
        categories: Optional[list[str]] = None
        mean: Optional[float] = None
        std: Optional[float] = None

        if feature_type in (
            FeatureType.CATEGORICAL,
            FeatureType.BINARY,
            FeatureType.BOOLEAN,
        ):
            categories = sorted(non_null.astype(str).unique().tolist())

        elif feature_type == FeatureType.NUMERIC:
            try:
                numeric = pd.to_numeric(non_null, errors="coerce").dropna()
                mean = float(numeric.mean()) if len(numeric) > 0 else None
                std  = float(numeric.std())  if len(numeric) > 1 else 0.0
            except Exception:
                pass

        return FeatureInfo(
            name=name,
            feature_type=feature_type,
            dtype_original=dtype_str,
            n_unique=n_unique,
            n_missing=n_missing,
            n_total=n_rows,
            categories=categories,
            mean=mean,
            std=std,
        )

    def _classify(
        self,
        series: pd.Series,
        n_unique: int,
        n_rows: int,
    ) -> FeatureType:
        """Apply classification rules in priority order."""
        # Rule 1: constant (zero or one unique value)
        if n_unique <= 1:
            return FeatureType.CONSTANT

        # Rule 2: binary (exactly 2 unique values)
        if n_unique == 2:
            return FeatureType.BINARY

        # Rule 3: string / category dtype → categorical
        if series.dtype == object or str(series.dtype) == "category":
            return FeatureType.CATEGORICAL

        # Rule 4: low-cardinality integer → categorical
        if str(series.dtype).startswith("int") or str(series.dtype).startswith("uint"):
            ratio = n_unique / max(n_rows, 1)
            if ratio < self._cat_threshold:
                return FeatureType.CATEGORICAL

        # Rule 5: everything else → numeric
        return FeatureType.NUMERIC


class TargetInfoBuilder:
    """Builds a ``TargetInfo`` from a raw (pre-encoding) target Series.

    Parameters
    ----------
    balance_threshold:
        ``imbalance_ratio`` below this value is considered balanced.
        Default: ``3.0`` (majority class is at most 3× minority class).
    """

    def __init__(self, balance_threshold: float = 3.0) -> None:
        self._balance_threshold = balance_threshold

    def build(self, y_raw: pd.Series, target_name: str = "target") -> TargetInfo:
        """Build a ``TargetInfo`` from *y_raw*.

        Parameters
        ----------
        y_raw:
            Raw target Series (original string or numeric values).
        target_name:
            Column name of the target for display purposes.

        Returns
        -------
        TargetInfo
        """
        if y_raw.isnull().any():
            log.warning(
                "Target column %r contains %d null values — dropping them.",
                target_name,
                int(y_raw.isnull().sum()),
            )
            y_raw = y_raw.dropna()

        # Build distribution from string representation for uniform handling
        y_str = y_raw.astype(str)
        value_counts = y_str.value_counts().sort_index()
        class_names = sorted(value_counts.index.tolist())
        n_classes = len(class_names)  # number of distinct classes, not distinct counts

        counts = value_counts.to_dict()
        total = sum(counts.values())
        distribution = {cls: count / total for cls, count in counts.items()}

        majority = value_counts.idxmax()
        minority = value_counts.idxmin()
        imbalance_ratio = (
            float(counts[majority]) / float(counts[minority])
            if counts[minority] > 0
            else float("inf")
        )

        target_type = TargetType.BINARY if n_classes == 2 else TargetType.MULTICLASS

        return TargetInfo(
            target_name=target_name,
            target_type=target_type,
            n_classes=n_classes,
            class_names=class_names,
            class_counts={k: int(v) for k, v in counts.items()},
            class_distribution=distribution,
            majority_class=majority,
            minority_class=minority,
            imbalance_ratio=imbalance_ratio,
            is_balanced=imbalance_ratio < self._balance_threshold,
        )


# ══════════════════════════════════════════════════════════════════════
# Abstract base class
# ══════════════════════════════════════════════════════════════════════

class DatasetLoader(ABC):
    """Abstract base class for loading a tabular dataset.

    Subclasses must implement ``load()`` and return a ``LoadedDataset``.

    Concrete implementations
    ------------------------
    - ``OpenMLLoader``   — ``autotab/data/openml_loader.py``
    - ``LocalCSVLoader`` — ``autotab/data/local_loader.py``
    """

    @abstractmethod
    def load(self) -> LoadedDataset:
        """Load, preprocess, and return the dataset.

        Returns
        -------
        LoadedDataset
            Fully populated output container with X, y, raw data,
            feature schema, and target info.

        Raises
        ------
        RuntimeError
            On any unrecoverable loading or preprocessing failure.
        FileNotFoundError
            If the data source is unavailable.
        """
        ...
