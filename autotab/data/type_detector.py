"""
autotab.data.type_detector
============================
Advanced column type detector: classifies every column as one of
NUMERIC | CATEGORICAL | BOOLEAN | BINARY | DATETIME | CONSTANT.

Architecture
------------
``ColumnTypeDetector`` is the single authoritative authority on column types.
It is used by ``DatasetStandardizer`` and injected into ``FeatureSchemaBuilder``
so that the schema accurately reflects all six types, not just the four
that the built-in heuristic handles.

Detection order (most-specific first)
--------------------------------------
The detector applies rules sequentially and returns on the first match:

 Priority  Rule                                              Result
 --------  ------------------------------------------------  ----------
    1      dtype is bool                                     BOOLEAN
    2      dtype is datetime64                               DATETIME
    3      n_unique == 0 or 1                                CONSTANT
    4      Object column whose unique values are boolean-    BOOLEAN
           like strings (true/false/yes/no/t/f/y/n/1/0)
           with at most 2 distinct values
    5      Object column where ≥ DATETIME_THRESHOLD of a    DATETIME
           random sample parse successfully as datetimes
    6      n_unique == 2                                     BINARY
    7      dtype is object or category                       CATEGORICAL
    8      Integer column with low cardinality               CATEGORICAL
           (n_unique / n_rows < cat_cardinality_threshold)
    9      Everything else                                   NUMERIC

Why this order?
---------------
- Bool dtype is checked before unique-count rules to prevent True/False
  being misclassified as BINARY.
- Datetime64 dtype is checked early because datetime columns often have
  high cardinality and would otherwise fall through to NUMERIC.
- Boolean string detection happens before general string handling so that
  "yes"/"no" columns are not mis-classified as CATEGORICAL.
- Datetime string detection uses a *sample* (not the whole column) for
  speed on large datasets.

What is NOT a datetime string
------------------------------
- Pure integer strings ("2020", "1990") are NOT classified as DATETIME.
  They are years-as-strings, which are low-cardinality CATEGORICAL.
- Mixed columns where <80% of values parse are NOT classified as DATETIME.

Usage
-----
>>> from autotab.data.type_detector import ColumnTypeDetector
>>> detector = ColumnTypeDetector()
>>> ftype = detector.detect(series, n_rows=len(df))
>>> all_types = detector.detect_all(df)
"""

from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

from autotab.data.base import FeatureType

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# Boolean-like string constants
# ══════════════════════════════════════════════════════════════════════

#: String values (lowercase) that map to True (1)
BOOLEAN_TRUE_STRINGS: frozenset[str] = frozenset({
    "true", "yes", "t", "y", "on", "1",
})

#: String values (lowercase) that map to False (0)
BOOLEAN_FALSE_STRINGS: frozenset[str] = frozenset({
    "false", "no", "f", "n", "off", "0",
})

#: All recognised boolean-like strings
BOOLEAN_ALL_STRINGS: frozenset[str] = BOOLEAN_TRUE_STRINGS | BOOLEAN_FALSE_STRINGS


class ColumnTypeDetector:
    """Classifies a pandas Series into one of six ``FeatureType`` values.

    Parameters
    ----------
    cat_cardinality_threshold:
        Integer columns with ``n_unique / n_rows < threshold`` are treated
        as CATEGORICAL.  Default: ``0.05``.
    datetime_sample_size:
        Maximum number of non-null values to sample when attempting to parse
        an object column as datetimes.  Default: ``200``.
    datetime_parse_threshold:
        Fraction of sampled values that must parse as datetimes for the
        column to be classified as DATETIME.  Default: ``0.80``.
    """

    def __init__(
        self,
        cat_cardinality_threshold: float = 0.05,
        datetime_sample_size: int = 200,
        datetime_parse_threshold: float = 0.80,
    ) -> None:
        self._cat_threshold = cat_cardinality_threshold
        self._dt_sample_size = datetime_sample_size
        self._dt_parse_threshold = datetime_parse_threshold

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, series: pd.Series, n_rows: int) -> FeatureType:
        """Classify a single Series.

        Parameters
        ----------
        series:
            The column to classify (may contain NaN).
        n_rows:
            Total number of rows in the originating DataFrame.
            Used to compute cardinality ratios.

        Returns
        -------
        FeatureType
        """
        non_null = series.dropna()
        n_unique = int(non_null.nunique())

        # ── Rule 1: bool dtype ────────────────────────────────────────
        if self._is_bool_dtype(series):
            return FeatureType.BOOLEAN

        # ── Rule 2: datetime64 dtype ──────────────────────────────────
        if self._is_datetime_dtype(series):
            return FeatureType.DATETIME

        # ── Rule 3: constant ──────────────────────────────────────────
        if n_unique <= 1:
            return FeatureType.CONSTANT

        # ── Rule 4: boolean-like strings ──────────────────────────────
        if self._is_bool_dtype(series) or self._is_boolean_strings(non_null):
            return FeatureType.BOOLEAN

        # ── Rule 5: datetime strings ──────────────────────────────────
        if series.dtype == object and self._is_datetime_strings(non_null):
            return FeatureType.DATETIME

        # ── Rule 6: binary (2 unique, not boolean) ─────────────────
        if n_unique == 2:
            return FeatureType.BINARY

        # ── Rule 7: string or category dtype → categorical ────────────
        if series.dtype == object or str(series.dtype) == "category":
            return FeatureType.CATEGORICAL

        # ── Rule 8: low-cardinality integer → categorical ─────────────
        dtype_str = str(series.dtype)
        if dtype_str.startswith("int") or dtype_str.startswith("uint"):
            if n_unique / max(n_rows, 1) < self._cat_threshold:
                return FeatureType.CATEGORICAL

        # ── Rule 9: default → numeric ─────────────────────────────────
        return FeatureType.NUMERIC

    def detect_all(self, df: pd.DataFrame) -> Dict[str, FeatureType]:
        """Classify every column in *df*.

        Parameters
        ----------
        df:
            Raw DataFrame (may contain NaN and mixed types).

        Returns
        -------
        dict[str, FeatureType]
            Mapping from column name → detected type.
        """
        n_rows = len(df)
        return {col: self.detect(df[col], n_rows) for col in df.columns}

    def as_classifier(self):
        """Return ``self.detect`` as a two-argument callable.

        This is the callable injected into ``FeatureSchemaBuilder``::

            builder = FeatureSchemaBuilder(classifier=detector.as_classifier())
        """
        return lambda series, n_rows: self.detect(series, n_rows)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_bool_dtype(series: pd.Series) -> bool:
        """True if the Series has a native boolean dtype."""
        return pd.api.types.is_bool_dtype(series)

    @staticmethod
    def _is_datetime_dtype(series: pd.Series) -> bool:
        """True if the Series has any datetime64 dtype."""
        return pd.api.types.is_datetime64_any_dtype(series)

    def _is_boolean_strings(self, non_null: pd.Series) -> bool:
        """True if all unique non-null values are boolean-like strings.

        Checks (case-insensitive) against ``BOOLEAN_ALL_STRINGS``.
        The column must have at most 2 distinct values (after stripping
        whitespace and lowercasing).
        """
        if len(non_null) == 0:
            return False
        unique_lower = {str(v).strip().lower() for v in non_null.unique()}
        return (
            len(unique_lower) <= 2
            and unique_lower.issubset(BOOLEAN_ALL_STRINGS)
            # Must contain at least one true-like AND one false-like value
            # (or be a single boolean value, which is CONSTANT-or-BOOLEAN)
            and bool(unique_lower & BOOLEAN_TRUE_STRINGS)
            and bool(unique_lower & BOOLEAN_FALSE_STRINGS)
        )

    def _is_datetime_strings(self, non_null: pd.Series) -> bool:
        """True if most of the non-null values parse as datetimes.

        Samples up to ``self._dt_sample_size`` values and tries
        ``pd.to_datetime(..., infer_datetime_format=True, errors='coerce')``.
        Returns True if at least ``self._dt_parse_threshold`` fraction
        of sampled values are not NaT after parsing.

        Intentionally rejects pure integer strings (e.g. "2020", "1980")
        since these are likely year labels, not timestamps.
        """
        if len(non_null) == 0:
            return False

        # Quick sanity check: reject if all values look like 4-digit integers
        sample = non_null if len(non_null) <= self._dt_sample_size else non_null.sample(
            self._dt_sample_size, random_state=42
        )

        # Reject pure-integer strings (years, IDs)
        try:
            numeric_check = pd.to_numeric(sample, errors="coerce")
            if numeric_check.notna().mean() > 0.8:
                return False
        except Exception:
            pass

        try:
            parsed = pd.to_datetime(sample, errors="coerce")
            parse_rate = parsed.notna().mean()
            return float(parse_rate) >= self._dt_parse_threshold
        except Exception:
            return False
