"""
autotab.data.preprocessor
==========================
Dataset preprocessing: missing-value imputation and categorical encoding.

Architecture
------------
``DataPreprocessor`` is the single class responsible for transforming a
raw DataFrame into a clean, ML-ready feature matrix.  It is deliberately
**separate** from the loaders so that:

  1. It can be tested independently with synthetic data.
  2. It can be reused by both ``OpenMLLoader`` and ``LocalCSVLoader``.
  3. The ``fit / transform`` split allows applying the same transformation
     to train and test sets consistently.

Design choices
--------------
- We use a **fit / fit_transform / transform** pattern (sklearn-compatible
  interface) so the preprocessor can be pickled and reapplied.
- Imputation statistics (medians, modes) are computed on the *training*
  data only and stored as ``_impute_values``.
- Categorical encoding uses ``sklearn.preprocessing.LabelEncoder`` per
  column.  Each encoder is stored in ``_label_encoders``.
- Unknown categories at transform time (not seen during fit) are mapped
  to a special integer value (``len(known_categories)``).
- Constants (columns with 1 unique value) are not dropped here — that is
  a user decision.  They are left as-is.

Imputation strategies
---------------------
Numeric columns:
  - ``"median"`` (default) — robust to outliers
  - ``"mean"``
  - ``"zero"`` — fill with 0

Categorical columns:
  - ``"mode"`` (default) — most frequent value
  - ``"constant"`` — fill with ``PreprocessorConfig.cat_missing_placeholder``

Future extensibility
--------------------
- Add ``"knn"`` and ``"iterative"`` numeric imputation strategies.
- Add ``"target_encoding"`` for high-cardinality categoricals.
- Add a ``drop_constant_cols`` flag.
- Add ``"ordinal"`` encoding strategy.

Usage
-----
>>> from autotab.data.preprocessor import DataPreprocessor, PreprocessorConfig
>>> cfg = PreprocessorConfig(numeric_strategy="median")
>>> prep = DataPreprocessor(cfg)
>>> X_clean = prep.fit_transform(X_raw, cat_cols=["colour", "size"])
>>> X_test_clean = prep.transform(X_test_raw)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

log = logging.getLogger(__name__)

# Sentinel value used for unknown categories at transform time
_UNKNOWN_CATEGORY_IDX: int = -1


# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

@dataclass
class PreprocessorConfig:
    """Configuration for ``DataPreprocessor``.

    Attributes
    ----------
    numeric_strategy:
        Imputation strategy for numeric columns.
        One of ``"median"`` (default), ``"mean"``, ``"zero"``.
    categorical_strategy:
        Imputation strategy for categorical columns.
        One of ``"mode"`` (default), ``"constant"``.
    cat_missing_placeholder:
        String used to fill NaN in categorical columns when
        ``categorical_strategy == "constant"``.
    """

    numeric_strategy: Literal["median", "mean", "zero"] = "median"
    categorical_strategy: Literal["mode", "constant"] = "mode"
    cat_missing_placeholder: str = "__MISSING__"


# ══════════════════════════════════════════════════════════════════════
# Main preprocessor
# ══════════════════════════════════════════════════════════════════════

class DataPreprocessor:
    """Fit-and-transform preprocessor for tabular feature matrices.

    Handles missing-value imputation and categorical label encoding.
    Produces a float64 DataFrame with no NaN and no object columns.

    Parameters
    ----------
    config:
        Preprocessing configuration.  Defaults to ``PreprocessorConfig()``.

    State after ``fit()``
    ---------------------
    _is_fitted: bool
    _cat_cols: list[str]          — columns treated as categorical
    _num_cols: list[str]          — columns treated as numeric
    _impute_values: dict[str, any] — column → impute value
    _label_encoders: dict[str, LabelEncoder]  — column → fitted encoder
    _feature_order: list[str]     — column order from training data
    """

    def __init__(self, config: Optional[PreprocessorConfig] = None) -> None:
        self._config = config or PreprocessorConfig()
        self._is_fitted: bool = False
        self._cat_cols: List[str] = []
        self._num_cols: List[str] = []
        self._impute_values: Dict[str, object] = {}
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._feature_order: List[str] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, cat_cols: List[str]) -> "DataPreprocessor":
        """Fit imputation statistics and category encoders on *X*.

        Parameters
        ----------
        X:
            Raw feature DataFrame (may contain NaN and object columns).
        cat_cols:
            Column names to treat as categorical (will be label-encoded).
            All other columns are treated as numeric.

        Returns
        -------
        DataPreprocessor
            ``self`` for chaining.
        """
        self._feature_order = list(X.columns)
        self._cat_cols = [c for c in cat_cols if c in X.columns]
        self._num_cols = [c for c in X.columns if c not in self._cat_cols]

        log.debug(
            "Fitting preprocessor: %d numeric, %d categorical columns.",
            len(self._num_cols),
            len(self._cat_cols),
        )

        # ── Fit numeric imputation ─────────────────────────────────────
        for col in self._num_cols:
            self._impute_values[col] = self._compute_numeric_fill(X[col])

        # ── Fit categorical imputation + encoding ──────────────────────
        for col in self._cat_cols:
            fill_val = self._compute_categorical_fill(X[col])
            self._impute_values[col] = fill_val

            filled = X[col].astype(str).fillna(fill_val)
            le = LabelEncoder()
            le.fit(filled)
            self._label_encoders[col] = le

        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to *X*.

        Parameters
        ----------
        X:
            Raw feature DataFrame.  Columns missing from training are added
            as zeros; extra columns are dropped.

        Returns
        -------
        pd.DataFrame
            Float64 DataFrame, no NaN, no object columns, columns in
            training order.

        Raises
        ------
        RuntimeError
            If called before ``fit()``.
        """
        self._assert_fitted()
        X = self._align_columns(X)
        X = X.copy()

        # ── Numeric imputation ─────────────────────────────────────────
        for col in self._num_cols:
            if col not in X.columns:
                continue
            if X[col].isnull().any():
                X[col] = X[col].fillna(self._impute_values[col])
            # Coerce to numeric in case of mixed types
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(
                self._impute_values[col]
            )

        # ── Categorical imputation + encoding ──────────────────────────
        for col in self._cat_cols:
            if col not in X.columns:
                continue
            fill_val = str(self._impute_values[col])
            encoded = self._encode_categorical(X[col], col, fill_val)
            X[col] = encoded

        # ── Final coercion to float64 ──────────────────────────────────
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        return X.astype(float)[self._feature_order]

    def fit_transform(
        self,
        X: pd.DataFrame,
        cat_cols: List[str],
    ) -> pd.DataFrame:
        """Fit and immediately transform *X*.

        Equivalent to ``self.fit(X, cat_cols).transform(X)`` but avoids
        storing a redundant intermediate copy.

        Parameters
        ----------
        X:
            Raw feature DataFrame.
        cat_cols:
            Column names to treat as categorical.

        Returns
        -------
        pd.DataFrame
            Cleaned float64 DataFrame.
        """
        return self.fit(X, cat_cols).transform(X)

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def categorical_columns(self) -> List[str]:
        """Categorical column names (set at fit time)."""
        self._assert_fitted()
        return list(self._cat_cols)

    @property
    def numeric_columns(self) -> List[str]:
        """Numeric column names (set at fit time)."""
        self._assert_fitted()
        return list(self._num_cols)

    def get_category_mapping(self, col: str) -> Dict[str, int]:
        """Return the label → integer mapping for a categorical column.

        Parameters
        ----------
        col:
            Column name (must be in ``categorical_columns``).

        Returns
        -------
        dict[str, int]
            Mapping from original string category → encoded integer.

        Raises
        ------
        KeyError
            If *col* is not a categorical column.
        """
        if col not in self._label_encoders:
            raise KeyError(
                f"{col!r} is not a categorical column. "
                f"Categorical columns: {self._cat_cols}"
            )
        le = self._label_encoders[col]
        return dict(zip(le.classes_, le.transform(le.classes_).tolist()))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_numeric_fill(self, series: pd.Series) -> float:
        """Compute the fill value for a numeric column."""
        non_null = pd.to_numeric(series, errors="coerce").dropna()
        if len(non_null) == 0:
            return 0.0
        strategy = self._config.numeric_strategy
        if strategy == "median":
            return float(non_null.median())
        elif strategy == "mean":
            return float(non_null.mean())
        elif strategy == "zero":
            return 0.0
        else:
            raise ValueError(f"Unknown numeric_strategy: {strategy!r}")

    def _compute_categorical_fill(self, series: pd.Series) -> str:
        """Compute the fill value for a categorical column."""
        strategy = self._config.categorical_strategy
        if strategy == "mode":
            non_null = series.dropna()
            if len(non_null) == 0:
                return self._config.cat_missing_placeholder
            mode = non_null.mode()
            return str(mode.iloc[0]) if len(mode) > 0 else self._config.cat_missing_placeholder
        elif strategy == "constant":
            return self._config.cat_missing_placeholder
        else:
            raise ValueError(f"Unknown categorical_strategy: {strategy!r}")

    def _encode_categorical(
        self,
        series: pd.Series,
        col: str,
        fill_val: str,
    ) -> pd.Series:
        """Label-encode a categorical column, handling unknown categories.

        Unknown categories (not seen during fit) are encoded as
        ``_UNKNOWN_CATEGORY_IDX`` (-1), which downstream models may
        handle as they see fit (most tree models handle -1 gracefully).
        """
        le = self._label_encoders[col]
        filled = series.astype(str).fillna(fill_val)

        known = set(le.classes_)
        encoded = filled.map(
            lambda v: int(le.transform([v])[0]) if v in known else _UNKNOWN_CATEGORY_IDX
        )
        return encoded.astype(np.int64)

    def _align_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Align columns to training schema.

        - Extra columns are dropped.
        - Missing columns are added as 0.
        """
        missing_cols = set(self._feature_order) - set(X.columns)
        extra_cols = set(X.columns) - set(self._feature_order)

        if missing_cols:
            log.warning(
                "Transform: %d columns missing from training schema "
                "(filled with 0): %s",
                len(missing_cols),
                sorted(missing_cols),
            )
            X = X.copy()
            for col in missing_cols:
                X[col] = 0.0

        if extra_cols:
            log.debug(
                "Transform: dropping %d columns not in training schema: %s",
                len(extra_cols),
                sorted(extra_cols),
            )

        return X[self._feature_order]

    def _assert_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "DataPreprocessor has not been fitted. "
                "Call fit() or fit_transform() first."
            )
