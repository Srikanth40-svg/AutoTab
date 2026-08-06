"""
autotab.data.standardizer
==========================
``DatasetStandardizer`` — converts any raw tabular DataFrame into a
``StandardDataset`` with consistent float64 representation.

Architecture
------------

                    ┌─────────────────────────┐
  raw (X, y)  ──▶   │   DatasetStandardizer   │  ──▶  StandardDataset
                    └─────────────────────────┘
                             │
                ┌────────────┴──────────────┐
                │                           │
        ColumnTypeDetector         Per-type handlers:
        (detect all 6 types)         • _handle_numeric()
                                     • _handle_categorical()
                                     • _handle_boolean()
                                     • _handle_datetime()
                                     • _handle_binary()
                                     • _handle_constant()

Pipeline (inside ``standardize()``)
------------------------------------
1. ``ColumnTypeDetector.detect_all(X_raw)``
   → dict[col_name → FeatureType]

2. ``FeatureSchemaBuilder.build(X_raw)`` with injected detector
   → FeatureSchema (rich per-column metadata)

3. For each column, apply the matching per-type handler:
   • NUMERIC   → impute median/mean → float64
   • BOOLEAN   → map True-like→1, False-like→0 → float64
   • DATETIME  → convert to Unix timestamp (seconds) → float64
   • CATEGORICAL / BINARY → impute mode + LabelEncode → float64
   • CONSTANT  → fill with 0 → float64

4. ``TargetInfoBuilder.build(y_raw)``
   → TargetInfo

5. ``_encode_target(y_raw)``
   → y (int64 Series)

6. Assemble ``StandardizationReport`` and ``StandardDataset``

Standardization is NOT feature engineering
-------------------------------------------
Every input column maps to EXACTLY ONE output column.
No new columns are created. No columns are dropped (unless
``StandardizerConfig.drop_constant_cols`` is True).

Datetime handling
------------------
Datetime columns are converted to Unix timestamps (float64 seconds
since 1970-01-01 00:00:00 UTC).  This is a lossless, reversible
transformation.  It does NOT extract year/month/day as new columns.

Boolean handling
-----------------
Recognises: bool dtype, True/False objects, and string variants
(yes/no, t/f, y/n, on/off, 1/0 — case-insensitive).
Maps all True-like values to 1.0, all False-like values to 0.0.

fit / transform pattern
------------------------
``DatasetStandardizer`` supports a ``fit`` / ``transform`` split so that
the same transformation (same encodings, same impute values) can be
applied to a test set or to a new dataset at inference time.

Usage
-----
>>> from autotab.data.standardizer import DatasetStandardizer, StandardizerConfig
>>> from autotab.data.base import DatasetInfo
>>> std = DatasetStandardizer()
>>> dataset = std.standardize(X_raw, y_raw, info)
>>> print(dataset.describe())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from autotab.data.base import (
    DatasetInfo,
    FeatureSchema,
    FeatureSchemaBuilder,
    FeatureType,
    TargetInfoBuilder,
)
from autotab.data.dataset import (
    ColumnReport,
    StandardDataset,
    StandardizationReport,
)
from autotab.data.type_detector import (
    BOOLEAN_FALSE_STRINGS,
    BOOLEAN_TRUE_STRINGS,
    ColumnTypeDetector,
)

log = logging.getLogger(__name__)

# Sentinel for unknown categories at transform time
_UNKNOWN_CAT_CODE: int = -1


# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

@dataclass
class StandardizerConfig:
    """Configuration for ``DatasetStandardizer``.

    Attributes
    ----------
    numeric_impute_strategy:
        Strategy for filling missing numeric values.
        ``"median"`` (default), ``"mean"``, or ``"zero"``.
    categorical_impute_strategy:
        Strategy for filling missing categorical values.
        ``"mode"`` (default) or ``"constant"``.
    cat_missing_placeholder:
        String used to fill missing categoricals when strategy is
        ``"constant"``.
    datetime_strategy:
        How to convert datetime columns to float64.
        ``"unix"`` (default): seconds since 1970-01-01T00:00:00Z.
        ``"ordinal"``: days since 0001-01-01 (pandas Timestamp.toordinal).
    drop_constant_cols:
        If True, constant columns are dropped from ``X``.
        Default: False (retain them, flag in schema).
    cat_cardinality_threshold:
        Forwarded to ``ColumnTypeDetector``.
    datetime_sample_size:
        Forwarded to ``ColumnTypeDetector``.
    datetime_parse_threshold:
        Forwarded to ``ColumnTypeDetector``.
    """

    numeric_impute_strategy: str = "median"    # "median" | "mean" | "zero"
    categorical_impute_strategy: str = "mode"  # "mode" | "constant"
    cat_missing_placeholder: str = "__MISSING__"
    datetime_strategy: str = "unix"            # "unix" | "ordinal"
    drop_constant_cols: bool = False
    cat_cardinality_threshold: float = 0.05
    datetime_sample_size: int = 200
    datetime_parse_threshold: float = 0.80


# ══════════════════════════════════════════════════════════════════════
# Main standardizer
# ══════════════════════════════════════════════════════════════════════

class DatasetStandardizer:
    """Converts any raw tabular DataFrame into a ``StandardDataset``.

    Supports fit / fit_transform / transform for train–test consistency.

    Parameters
    ----------
    config:
        Standardization configuration.  Defaults to ``StandardizerConfig()``.
    """

    def __init__(self, config: Optional[StandardizerConfig] = None) -> None:
        self._config = config or StandardizerConfig()
        self._detector = ColumnTypeDetector(
            cat_cardinality_threshold=self._config.cat_cardinality_threshold,
            datetime_sample_size=self._config.datetime_sample_size,
            datetime_parse_threshold=self._config.datetime_parse_threshold,
        )
        self._is_fitted: bool = False

        # ── Fitted state (populated by fit()) ─────────────────────────
        self._type_map: Dict[str, FeatureType] = {}
        self._impute_values: Dict[str, float] = {}
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._bool_maps: Dict[str, Dict[str, int]] = {}
        self._datetime_origins: Dict[str, float] = {}   # col → median unix ts
        self._feature_order: List[str] = []
        self._feature_schema: Optional[FeatureSchema] = None

    # ------------------------------------------------------------------
    # Main entry-points
    # ------------------------------------------------------------------

    def standardize(
        self,
        X_raw: pd.DataFrame,
        y_raw: pd.Series,
        info: DatasetInfo,
    ) -> StandardDataset:
        """Full pipeline: fit + transform + assemble ``StandardDataset``.

        Parameters
        ----------
        X_raw:
            Raw feature DataFrame (any dtypes, may contain NaN).
        y_raw:
            Raw target Series (any dtype).
        info:
            Source-level metadata (name, dataset_id, source, task, ...).

        Returns
        -------
        StandardDataset
            Fully standardized dataset with audit trail.
        """
        log.info("Standardizing dataset %r (%d rows, %d cols)...",
                 info.name, len(X_raw), X_raw.shape[1])

        X_clean, col_reports = self.fit_transform(X_raw)

        # ── Target ────────────────────────────────────────────────────
        target_builder = TargetInfoBuilder()
        target_info = target_builder.build(y_raw, target_name=info.target_name)

        y_clean, target_action = _encode_target(y_raw, target_info.class_names)

        # ── Assemble report ───────────────────────────────────────────
        report = StandardizationReport(
            n_samples=len(X_clean),
            columns=col_reports,
            target_action=target_action,
        )

        # ── Sync info fields ──────────────────────────────────────────
        info.n_samples = len(X_clean)
        info.n_features = X_clean.shape[1]
        info.n_classes = target_info.n_classes
        info.categorical_columns = self.feature_schema.categorical_cols
        info.missing_values = any(c.n_missing_before > 0 for c in col_reports)

        log.info(
            "Standardized %r: numeric=%d, categorical=%d, "
            "boolean=%d, datetime=%d, constant=%d, "
            "missing_imputed=%d cols.",
            info.name,
            len(report.numeric_columns),
            len(report.categorical_columns),
            len(report.boolean_columns),
            len(report.datetime_columns),
            len(report.constant_columns),
            len(report.imputed_columns),
        )

        return StandardDataset(
            X=X_clean,
            y=y_clean,
            X_raw=X_raw.copy(),
            y_raw=y_raw.copy(),
            info=info,
            feature_schema=self._feature_schema,
            target_info=target_info,
            report=report,
        )

    def fit(self, X_raw: pd.DataFrame) -> "DatasetStandardizer":
        """Fit all transformation parameters on *X_raw*.

        Parameters
        ----------
        X_raw:
            Raw feature DataFrame.

        Returns
        -------
        DatasetStandardizer
            ``self`` for chaining.
        """
        n_rows = len(X_raw)
        self._feature_order = list(X_raw.columns)
        self._type_map = self._detector.detect_all(X_raw)

        # ── Build feature schema using the detector ────────────────────
        builder = FeatureSchemaBuilder(
            classifier=self._detector.as_classifier(),
            categorical_cardinality_threshold=self._config.cat_cardinality_threshold,
        )
        self._feature_schema = builder.build(X_raw)

        # ── Fit per-column transformations ────────────────────────────
        for col in self._feature_order:
            series = X_raw[col]
            ftype = self._type_map[col]

            if ftype == FeatureType.NUMERIC:
                self._impute_values[col] = self._compute_numeric_fill(series)

            elif ftype in (FeatureType.CATEGORICAL, FeatureType.BINARY):
                fill = self._compute_categorical_fill(series)
                self._impute_values[col] = fill
                filled = series.astype(str).fillna(str(fill))
                le = LabelEncoder()
                le.fit(filled)
                self._label_encoders[col] = le

            elif ftype == FeatureType.BOOLEAN:
                self._bool_maps[col] = _build_bool_map(series)

            elif ftype == FeatureType.DATETIME:
                ts = _to_unix(series, self._config.datetime_strategy)
                self._datetime_origins[col] = float(ts.median()) if ts.notna().any() else 0.0
                self._impute_values[col] = self._datetime_origins[col]

            elif ftype == FeatureType.CONSTANT:
                self._impute_values[col] = 0.0

        self._is_fitted = True
        log.debug(
            "Standardizer fitted: %d cols (%s).",
            len(self._feature_order),
            {ft.name: len([c for c, t in self._type_map.items() if t == ft])
             for ft in FeatureType},
        )
        return self

    def transform(
        self,
        X_raw: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, List[ColumnReport]]:
        """Apply fitted transformations to *X_raw*.

        Parameters
        ----------
        X_raw:
            Raw feature DataFrame.  Must have the same columns as the
            training data (extra columns are dropped; missing filled with 0).

        Returns
        -------
        X_clean : pd.DataFrame
            Standardized float64 DataFrame, no NaN.
        col_reports : list[ColumnReport]
            Per-column audit records.
        """
        self._assert_fitted()
        X_raw = self._align_columns(X_raw)
        X_raw = X_raw.copy()

        result_cols: Dict[str, pd.Series] = {}
        col_reports: List[ColumnReport] = []

        for col in self._feature_order:
            series = X_raw[col]
            ftype = self._type_map[col]
            n_miss_before = int(series.isnull().sum())

            clean_series, report = self._transform_column(col, series, ftype)

            result_cols[col] = clean_series
            report.n_missing_before = n_miss_before
            report.n_missing_after = int(clean_series.isnull().sum())
            col_reports.append(report)

        X_clean = pd.DataFrame(result_cols, columns=self._feature_order)

        # ── Drop constant columns if configured ───────────────────────
        if self._config.drop_constant_cols:
            const_cols = [
                c for c, t in self._type_map.items()
                if t == FeatureType.CONSTANT and c in X_clean.columns
            ]
            if const_cols:
                X_clean = X_clean.drop(columns=const_cols)
                log.debug("Dropped %d constant columns.", len(const_cols))

        return X_clean.astype(float), col_reports

    def fit_transform(
        self,
        X_raw: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, List[ColumnReport]]:
        """Fit and immediately transform *X_raw*.

        Parameters
        ----------
        X_raw:
            Raw feature DataFrame.

        Returns
        -------
        X_clean : pd.DataFrame
        col_reports : list[ColumnReport]
        """
        return self.fit(X_raw).transform(X_raw)

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def feature_schema(self) -> FeatureSchema:
        """The ``FeatureSchema`` built from the training data."""
        self._assert_fitted()
        return self._feature_schema

    @property
    def type_map(self) -> Dict[str, FeatureType]:
        """Column name → detected ``FeatureType`` mapping."""
        self._assert_fitted()
        return dict(self._type_map)

    # ------------------------------------------------------------------
    # Per-type column transformers
    # ------------------------------------------------------------------

    def _transform_column(
        self,
        col: str,
        series: pd.Series,
        ftype: FeatureType,
    ) -> Tuple[pd.Series, ColumnReport]:
        """Dispatch to the correct per-type handler."""
        if ftype == FeatureType.NUMERIC:
            return self._handle_numeric(col, series)
        elif ftype in (FeatureType.CATEGORICAL, FeatureType.BINARY):
            return self._handle_categorical(col, series)
        elif ftype == FeatureType.BOOLEAN:
            return self._handle_boolean(col, series)
        elif ftype == FeatureType.DATETIME:
            return self._handle_datetime(col, series)
        elif ftype == FeatureType.CONSTANT:
            return self._handle_constant(col, series)
        else:
            # Should never happen — defensive fallback
            log.warning("Unknown FeatureType %s for column %r — treating as NUMERIC.", ftype, col)
            return self._handle_numeric(col, series)

    def _handle_numeric(
        self, col: str, series: pd.Series
    ) -> Tuple[pd.Series, ColumnReport]:
        """Impute missing numerics with fitted median/mean/zero."""
        fill_val = self._impute_values[col]
        numeric = pd.to_numeric(series, errors="coerce")
        clean = numeric.fillna(fill_val)
        strategy = self._config.numeric_impute_strategy
        report = ColumnReport(
            name=col,
            detected_type=FeatureType.NUMERIC,
            action_taken=f"imputed_{strategy}({fill_val:.4g}) → float64",
            n_missing_before=0,   # filled by caller
            n_missing_after=0,
        )
        return clean.astype(float), report

    def _handle_categorical(
        self, col: str, series: pd.Series
    ) -> Tuple[pd.Series, ColumnReport]:
        """Impute missing + label-encode categoricals/binary."""
        fill_val = str(self._impute_values[col])
        le = self._label_encoders[col]
        filled = series.astype(str).fillna(fill_val)
        known = set(le.classes_)
        encoded = filled.map(
            lambda v: int(le.transform([v])[0]) if v in known else _UNKNOWN_CAT_CODE
        )
        mapping = {str(cls): int(le.transform([cls])[0]) for cls in le.classes_}
        n_cats = len(le.classes_)
        ftype = self._type_map[col]
        report = ColumnReport(
            name=col,
            detected_type=ftype,
            action_taken=f"label_encoded ({n_cats} categories) → float64",
            n_missing_before=0,
            n_missing_after=0,
            encoding_map=mapping,
        )
        return encoded.astype(float), report

    def _handle_boolean(
        self, col: str, series: pd.Series
    ) -> Tuple[pd.Series, ColumnReport]:
        """Map boolean values to 1.0 (True-like) / 0.0 (False-like)."""
        bool_map = self._bool_maps.get(col, {})
        # Missing → impute as 0 (False) for booleans
        clean = series.map(lambda v: _map_bool_value(v, bool_map)).fillna(0.0)
        report = ColumnReport(
            name=col,
            detected_type=FeatureType.BOOLEAN,
            action_taken=f"bool_mapped {bool_map} → float64",
            n_missing_before=0,
            n_missing_after=0,
            encoding_map={str(k): v for k, v in bool_map.items()},
        )
        return clean.astype(float), report

    def _handle_datetime(
        self, col: str, series: pd.Series
    ) -> Tuple[pd.Series, ColumnReport]:
        """Convert datetimes to Unix timestamps (or ordinals); impute with median."""
        fill_val = self._impute_values.get(col, 0.0)
        ts = _to_unix(series, self._config.datetime_strategy)
        clean = ts.fillna(fill_val)
        strategy = self._config.datetime_strategy
        report = ColumnReport(
            name=col,
            detected_type=FeatureType.DATETIME,
            action_taken=f"datetime_to_{strategy}_timestamp → float64",
            n_missing_before=0,
            n_missing_after=0,
        )
        return clean.astype(float), report

    def _handle_constant(
        self, col: str, series: pd.Series
    ) -> Tuple[pd.Series, ColumnReport]:
        """Fill constant columns with 0.0."""
        try:
            fill_val = float(pd.to_numeric(series.dropna().iloc[0], errors="coerce") or 0.0)
        except (IndexError, TypeError, ValueError):
            fill_val = 0.0
        clean = pd.to_numeric(series, errors="coerce").fillna(fill_val)
        report = ColumnReport(
            name=col,
            detected_type=FeatureType.CONSTANT,
            action_taken="constant_fill → float64",
            n_missing_before=0,
            n_missing_after=0,
        )
        return clean.astype(float), report

    # ------------------------------------------------------------------
    # Fit helpers
    # ------------------------------------------------------------------

    def _compute_numeric_fill(self, series: pd.Series) -> float:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if len(numeric) == 0:
            return 0.0
        strategy = self._config.numeric_impute_strategy
        if strategy == "median":
            return float(numeric.median())
        elif strategy == "mean":
            return float(numeric.mean())
        elif strategy == "zero":
            return 0.0
        raise ValueError(f"Unknown numeric_impute_strategy: {strategy!r}")

    def _compute_categorical_fill(self, series: pd.Series) -> str:
        strategy = self._config.categorical_impute_strategy
        if strategy == "mode":
            non_null = series.dropna()
            if len(non_null) == 0:
                return self._config.cat_missing_placeholder
            mode = non_null.mode()
            return str(mode.iloc[0]) if len(mode) > 0 else self._config.cat_missing_placeholder
        elif strategy == "constant":
            return self._config.cat_missing_placeholder
        raise ValueError(f"Unknown categorical_impute_strategy: {strategy!r}")

    # ------------------------------------------------------------------
    # Private utilities
    # ------------------------------------------------------------------

    def _align_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Align X to the training column schema."""
        missing = set(self._feature_order) - set(X.columns)
        if missing:
            log.warning(
                "Transform: %d columns missing from training (filled with 0): %s",
                len(missing), sorted(missing),
            )
            X = X.copy()
            for col in missing:
                X[col] = 0.0
        return X[self._feature_order]

    def _assert_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "DatasetStandardizer has not been fitted. "
                "Call fit() or fit_transform() or standardize() first."
            )


# ══════════════════════════════════════════════════════════════════════
# Module-level helpers
# ══════════════════════════════════════════════════════════════════════

def _encode_target(
    y_raw: pd.Series,
    class_names: List[str],
) -> Tuple[pd.Series, str]:
    """Label-encode the target to 0-indexed integers.

    Returns
    -------
    y_clean : pd.Series
        int64, labels ∈ [0, n_classes - 1].
    action : str
        Human-readable description of the encoding.
    """
    le = LabelEncoder()
    encoded = le.fit_transform(y_raw.astype(str))
    mapping = {i: cls for i, cls in enumerate(le.classes_)}
    action = f"label_encoded: {mapping}"
    return (
        pd.Series(encoded, index=y_raw.index, name=y_raw.name, dtype=np.int64),
        action,
    )


def _to_unix(series: pd.Series, strategy: str) -> pd.Series:
    """Convert a datetime-like Series to float64 numeric timestamps.

    Parameters
    ----------
    series:
        A Series with datetime64 dtype or parseable datetime strings.
    strategy:
        ``"unix"`` — seconds since 1970-01-01T00:00:00Z.
        ``"ordinal"`` — days since 0001-01-01 (slower, more human-readable).

    Returns
    -------
    pd.Series
        float64, NaT → NaN.
    """
    # Normalize to pd.Series so we have a consistent interface
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    try:
        dt = pd.to_datetime(series, errors="coerce")
    except Exception:
        return pd.Series(np.nan, index=series.index, dtype=float)

    if strategy == "unix":
        # Build the NaT mask before converting (isnull works reliably on the dt Series)
        nat_mask = pd.isnull(dt)
        # Convert to int64 nanoseconds; NaT becomes iNaT (very large negative int)
        int_ns = pd.to_numeric(dt, errors="coerce")
        # nanoseconds → seconds; use np.where to replace NaT positions with NaN
        seconds = np.where(nat_mask, np.nan, int_ns.values.astype(float) / 1e9)
        return pd.Series(seconds, index=series.index, name=series.name, dtype=float)
    elif strategy == "ordinal":
        result = dt.map(lambda t: float(t.toordinal()) if pd.notna(t) else np.nan)
        return result.rename(series.name)
    else:
        raise ValueError(f"Unknown datetime_strategy: {strategy!r}")


def _build_bool_map(series: pd.Series) -> Dict[str, int]:
    """Build a value → int mapping for a boolean column.

    Maps True-like values → 1, False-like values → 0.
    Unknown values (at transform time) will be mapped to 0.
    """
    unique_vals = series.dropna().unique()
    mapping: Dict[str, int] = {}
    for v in unique_vals:
        lower = str(v).strip().lower()
        if lower in BOOLEAN_TRUE_STRINGS:
            mapping[str(v)] = 1
        elif lower in BOOLEAN_FALSE_STRINGS:
            mapping[str(v)] = 0
        elif isinstance(v, bool) or (hasattr(v, '__bool__') and not isinstance(v, str)):
            mapping[str(v)] = int(bool(v))
        else:
            mapping[str(v)] = 0  # unknown → False
    return mapping


def _map_bool_value(v, bool_map: Dict[str, int]) -> float:
    """Map a single value using the bool_map; return NaN for NaT/None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    key = str(v)
    if key in bool_map:
        return float(bool_map[key])
    # Try native bool
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if v else 0.0
    # Try lowercase lookup
    lower = key.strip().lower()
    if lower in BOOLEAN_TRUE_STRINGS:
        return 1.0
    if lower in BOOLEAN_FALSE_STRINGS:
        return 0.0
    return np.nan
