"""
autotab.data.dataset
=====================
``StandardDataset`` — the universal output object for all dataset loaders.

Architecture
------------
``StandardDataset`` is the single, standardized representation of any
tabular classification dataset after passing through ``DatasetStandardizer``.

Every downstream module — meta-feature extractor, benchmark evaluator,
inference pipeline — consumes ``StandardDataset`` objects.

Contents
--------
The object bundles six distinct pieces of information:

  1. ``X``              — Standardized float64 feature matrix (no NaN, no object).
  2. ``y``              — Integer-encoded target (0-indexed contiguous labels).
  3. ``X_raw``          — Original raw features (before any transformation).
  4. ``y_raw``          — Original raw target (before label encoding).
  5. ``info``           — Source-level metadata (name, ID, source, URL).
  6. ``feature_schema`` — Per-column type classification and statistics.
  7. ``target_info``    — Class distribution, imbalance, majority/minority.
  8. ``report``         — Per-column standardization audit trail.

Standardization contract (enforced by DatasetStandardizer)
-----------------------------------------------------------
  - ``X``:   float64 dtype, shape (n_samples, n_features), no NaN, no object.
  - ``y``:   int64 dtype, shape (n_samples,), labels ∈ [0, n_classes-1].
  - Column order in ``X`` matches the order of ``feature_schema.features``.
  - ``X_raw`` and ``y_raw`` are always the unmodified originals.

Design choices
--------------
- ``StandardDataset`` is NOT frozen — it is too large to be hashable and
  the ``X`` DataFrame itself is mutable.
- All heavy state (X, X_raw) is stored as references — no copies are made
  at construction time.
- All ``list[str]`` convenience properties are computed from ``feature_schema``
  for consistency — they cannot get out of sync.

Relationship to ``LoadedDataset``
----------------------------------
``StandardDataset`` supersedes ``LoadedDataset`` by adding:
  - Detection and standardization of BOOLEAN and DATETIME columns.
  - A ``StandardizationReport`` audit trail.
``LoadedDataset`` is retained for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from autotab.data.base import (
    DatasetInfo,
    FeatureSchema,
    FeatureType,
    TargetInfo,
    TargetType,
)


# ══════════════════════════════════════════════════════════════════════
# Per-column audit record
# ══════════════════════════════════════════════════════════════════════

@dataclass
class ColumnReport:
    """Audit record for a single feature column's standardization.

    Attributes
    ----------
    name:
        Column name.
    detected_type:
        Type assigned by ``ColumnTypeDetector``.
    action_taken:
        Human-readable description of what was done, e.g.
        ``"imputed_median → float64"``,
        ``"label_encoded (5 categories) → float64"``,
        ``"bool_mapped {True→1, False→0} → float64"``,
        ``"datetime_to_unix_timestamp → float64"``.
    n_missing_before:
        Number of NaN cells before standardization.
    n_missing_after:
        Number of NaN cells after standardization (should always be 0).
    encoding_map:
        For CATEGORICAL, BINARY, and BOOLEAN columns: mapping from the
        original value (as string) to the encoded integer.
        ``None`` for NUMERIC, DATETIME, and CONSTANT columns.
    """

    name: str
    detected_type: FeatureType
    action_taken: str
    n_missing_before: int
    n_missing_after: int
    encoding_map: Optional[Dict[str, int]] = None

    @property
    def was_imputed(self) -> bool:
        """True if any missing values were filled."""
        return self.n_missing_before > 0


# ══════════════════════════════════════════════════════════════════════
# Full standardization report
# ══════════════════════════════════════════════════════════════════════

@dataclass
class StandardizationReport:
    """Summary of what ``DatasetStandardizer`` did to a dataset.

    Attributes
    ----------
    n_samples:
        Number of rows in the standardized dataset.
    columns:
        One ``ColumnReport`` per feature column, in column order.
    target_action:
        Description of how the target was encoded
        (e.g. ``"label_encoded: {0: 'bad', 1: 'good'}"``).
    """

    n_samples: int
    columns: List[ColumnReport]
    target_action: str = ""

    # ── Convenience aggregates ─────────────────────────────────────────

    @property
    def n_features(self) -> int:
        return len(self.columns)

    @property
    def total_missing_before(self) -> int:
        return sum(c.n_missing_before for c in self.columns)

    @property
    def total_missing_after(self) -> int:
        return sum(c.n_missing_after for c in self.columns)

    @property
    def columns_by_type(self) -> Dict[FeatureType, List[str]]:
        """Group column names by their detected type."""
        result: Dict[FeatureType, List[str]] = {}
        for col in self.columns:
            result.setdefault(col.detected_type, []).append(col.name)
        return result

    @property
    def boolean_columns(self) -> List[str]:
        return self.columns_by_type.get(FeatureType.BOOLEAN, [])

    @property
    def datetime_columns(self) -> List[str]:
        return self.columns_by_type.get(FeatureType.DATETIME, [])

    @property
    def numeric_columns(self) -> List[str]:
        return self.columns_by_type.get(FeatureType.NUMERIC, [])

    @property
    def categorical_columns(self) -> List[str]:
        return (
            self.columns_by_type.get(FeatureType.CATEGORICAL, [])
            + self.columns_by_type.get(FeatureType.BINARY, [])
        )

    @property
    def constant_columns(self) -> List[str]:
        return self.columns_by_type.get(FeatureType.CONSTANT, [])

    @property
    def imputed_columns(self) -> List[str]:
        """Columns where at least one missing value was imputed."""
        return [c.name for c in self.columns if c.was_imputed]

    def get_encoding_map(self, col: str) -> Optional[Dict[str, int]]:
        """Return the encoding map for column *col*, or ``None``."""
        for c in self.columns:
            if c.name == col:
                return c.encoding_map
        return None

    def summary(self) -> str:
        """Human-readable one-page summary."""
        type_counts = {
            ft.name: len(cols)
            for ft, cols in self.columns_by_type.items()
        }
        lines = [
            "StandardizationReport",
            f"  Samples  : {self.n_samples:,}",
            f"  Features : {self.n_features}",
        ]
        for type_name, count in sorted(type_counts.items()):
            lines.append(f"    {type_name:<12}: {count}")
        lines += [
            f"  Missing before : {self.total_missing_before:,}",
            f"  Missing after  : {self.total_missing_after:,}",
            f"  Imputed cols   : {len(self.imputed_columns)}",
            f"  Target action  : {self.target_action}",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# ══════════════════════════════════════════════════════════════════════
# Primary output container
# ══════════════════════════════════════════════════════════════════════

@dataclass
class StandardDataset:
    """Universal standardized dataset container.

    The primary output of any ``DatasetLoader.load()`` call after the
    ``DatasetStandardizer`` pipeline.

    Attributes
    ----------
    X:
        Standardized feature matrix.
        dtype: float64, shape: (n_samples, n_features), no NaN, no object.
    y:
        Integer-encoded target labels.
        dtype: int64, shape: (n_samples,), labels ∈ [0, n_classes - 1].
    X_raw:
        Original raw feature DataFrame before any standardization.
        May contain NaN, object columns, datetimes, booleans.
    y_raw:
        Original raw target Series before label encoding.
    info:
        Source-level metadata: name, dataset_id, source, task, counts.
    feature_schema:
        Per-column type classification and statistics.
        Types include: NUMERIC, CATEGORICAL, BOOLEAN, BINARY, DATETIME, CONSTANT.
    target_info:
        Target variable statistics: class distribution, imbalance, type.
    report:
        Full per-column standardization audit trail.
        Documents exactly what was done to every column.
    """

    X: pd.DataFrame
    y: pd.Series
    X_raw: pd.DataFrame
    y_raw: pd.Series
    info: DatasetInfo
    feature_schema: FeatureSchema
    target_info: TargetInfo
    report: StandardizationReport

    # ── Convenience pass-throughs ──────────────────────────────────────

    @property
    def n_samples(self) -> int:
        """Number of rows in ``X``."""
        return len(self.X)

    @property
    def n_features(self) -> int:
        """Number of feature columns in ``X``."""
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        """Number of distinct target classes."""
        return self.target_info.n_classes

    @property
    def name(self) -> str:
        """Dataset name from ``info``."""
        return self.info.name

    # ── Column lists by type ───────────────────────────────────────────

    @property
    def numeric_columns(self) -> List[str]:
        """NUMERIC feature column names."""
        return self.feature_schema.numeric_cols

    @property
    def categorical_columns(self) -> List[str]:
        """CATEGORICAL and BINARY feature column names."""
        return self.feature_schema.categorical_cols

    @property
    def boolean_columns(self) -> List[str]:
        """BOOLEAN feature column names."""
        return [
            f.name for f in self.feature_schema.features
            if f.feature_type == FeatureType.BOOLEAN
        ]

    @property
    def datetime_columns(self) -> List[str]:
        """DATETIME feature column names (standardized to Unix timestamps)."""
        return [
            f.name for f in self.feature_schema.features
            if f.feature_type == FeatureType.DATETIME
        ]

    @property
    def constant_columns(self) -> List[str]:
        """CONSTANT feature column names (zero-variance)."""
        return self.feature_schema.constant_cols

    # ── Target type shortcuts ──────────────────────────────────────────

    @property
    def is_binary(self) -> bool:
        """True if the target has exactly 2 classes."""
        return self.target_info.target_type == TargetType.BINARY

    @property
    def is_multiclass(self) -> bool:
        """True if the target has 3 or more classes."""
        return self.target_info.target_type == TargetType.MULTICLASS

    @property
    def is_balanced(self) -> bool:
        """True if the class distribution is approximately balanced."""
        return self.target_info.is_balanced

    # ── Summary ───────────────────────────────────────────────────────

    def describe(self) -> str:
        """Multi-line human-readable description."""
        lines = [
            f"StandardDataset: {self.name!r}",
            f"  Source    : {self.info.source} (id={self.info.dataset_id})",
            f"  Samples   : {self.n_samples:,}",
            f"  Features  : {self.n_features}",
            f"    Numeric   : {len(self.numeric_columns)}",
            f"    Categorical: {len(self.categorical_columns)}",
            f"    Boolean   : {len(self.boolean_columns)}",
            f"    Datetime  : {len(self.datetime_columns)}",
            f"    Constant  : {len(self.constant_columns)}",
            f"  Target    : {self.info.target_name!r}",
            f"    Type      : {self.target_info.target_type.name}",
            f"    Classes   : {self.n_classes} → {self.target_info.class_names}",
            f"    Balanced  : {self.is_balanced} "
            f"(ratio={self.target_info.imbalance_ratio:.2f}x)",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"StandardDataset({self.name!r}, "
            f"n={self.n_samples}, p={self.n_features}, k={self.n_classes})"
        )
