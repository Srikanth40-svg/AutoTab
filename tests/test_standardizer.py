"""
tests/test_standardizer.py
===========================
Comprehensive unit tests for the dataset standardization pipeline.

Coverage
--------
  TestColumnTypeDetector   — all 6 types, edge cases, datetime strings, bool strings
  TestFeatureSchemaBuilder — schema with injected detector
  TestDatasetStandardizer  — all per-type handlers, fit/transform split, edge cases
  TestStandardDataset      — properties, convenience lists, describe()
  TestStandardizationReport — aggregates, columns_by_type, summary
  TestLocalCSVLoader        — end-to-end with a temp CSV, error cases

All tests use synthetic DataFrames — no internet connection required.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotab.data.base import (
    DatasetInfo,
    FeatureSchemaBuilder,
    FeatureType,
    TargetType,
)
from autotab.data.dataset import (
    ColumnReport,
    StandardDataset,
    StandardizationReport,
)
from autotab.data.local_loader import LocalCSVLoader
from autotab.data.standardizer import (
    DatasetStandardizer,
    StandardizerConfig,
    _build_bool_map,
    _to_unix,
)
from autotab.data.type_detector import (
    BOOLEAN_ALL_STRINGS,
    BOOLEAN_FALSE_STRINGS,
    BOOLEAN_TRUE_STRINGS,
    ColumnTypeDetector,
)


# ══════════════════════════════════════════════════════════════════════
# Shared fixtures
# ══════════════════════════════════════════════════════════════════════

@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """A synthetic DataFrame with all 6 column types."""
    return pd.DataFrame({
        # NUMERIC
        "age":        [25.0, 32.0, np.nan, 45.0, 28.0],
        "salary":     [50000.0, 80000.0, 60000.0, np.nan, 70000.0],
        # CATEGORICAL
        "city":       ["London", "Paris", "London", "Berlin", "Paris"],
        "education":  ["BSc", "MSc", "PhD", "BSc", np.nan],
        # BOOLEAN — bool dtype
        "is_member":  [True, False, True, False, True],
        # BOOLEAN — boolean-like strings
        "has_loan":   ["yes", "no", "yes", np.nan, "no"],
        # DATETIME
        "signup_date": pd.to_datetime([
            "2021-01-15", "2020-06-20", "2022-03-01",
            "2019-11-10", "2023-07-04"
        ]),
        # CONSTANT
        "version":    [1, 1, 1, 1, 1],
        # BINARY (non-boolean)
        "tier":       ["gold", "silver", "gold", "silver", "gold"],
    })


@pytest.fixture
def binary_target() -> pd.Series:
    return pd.Series(["good", "bad", "good", "bad", "good"], name="target")


@pytest.fixture
def multiclass_target() -> pd.Series:
    return pd.Series(["A", "B", "C", "A", "B"], name="target")


@pytest.fixture
def simple_info() -> DatasetInfo:
    return DatasetInfo(
        name="test-dataset",
        source="local",
        dataset_id="test.csv",
        task="classification",
        n_samples=5,
        n_features=9,
        n_classes=2,
        target_name="target",
    )


# ══════════════════════════════════════════════════════════════════════
# ColumnTypeDetector
# ══════════════════════════════════════════════════════════════════════

class TestColumnTypeDetector:
    def setup_method(self) -> None:
        self.detector = ColumnTypeDetector()

    # NUMERIC
    def test_numeric_float_col(self) -> None:
        s = pd.Series([1.1, 2.2, 3.3, 4.4, 5.5])
        assert self.detector.detect(s, len(s)) == FeatureType.NUMERIC

    def test_numeric_high_cardinality_int(self) -> None:
        # 100 unique values → above cat_threshold → NUMERIC
        s = pd.Series(range(100))
        assert self.detector.detect(s, len(s)) == FeatureType.NUMERIC

    # CATEGORICAL
    def test_categorical_string(self) -> None:
        s = pd.Series(["red", "green", "blue", "red", "green"])
        assert self.detector.detect(s, len(s)) == FeatureType.CATEGORICAL

    def test_categorical_low_cardinality_int(self) -> None:
        # 3 unique values in 100 rows → ratio=0.03 < 0.05 → CATEGORICAL
        s = pd.Series([1, 2, 3] * 33 + [1])
        assert self.detector.detect(s, len(s)) == FeatureType.CATEGORICAL

    # BOOLEAN — native dtype
    def test_boolean_bool_dtype(self) -> None:
        s = pd.Series([True, False, True, False, True])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    def test_boolean_true_false_strings(self) -> None:
        s = pd.Series(["True", "False", "true", "false", "True"])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    def test_boolean_yes_no_strings(self) -> None:
        s = pd.Series(["yes", "no", "Yes", "NO", "yes"])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    def test_boolean_t_f_strings(self) -> None:
        s = pd.Series(["t", "f", "T", "F", "t"])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    def test_boolean_one_zero_strings(self) -> None:
        s = pd.Series(["1", "0", "1", "0", "1"])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    def test_boolean_with_missing(self) -> None:
        # NaN should not affect boolean detection
        s = pd.Series(["yes", "no", np.nan, "yes", "no"])
        assert self.detector.detect(s, len(s)) == FeatureType.BOOLEAN

    # BINARY
    def test_binary_two_non_bool_values(self) -> None:
        s = pd.Series(["gold", "silver", "gold", "silver", "gold"])
        assert self.detector.detect(s, len(s)) == FeatureType.BINARY

    def test_binary_two_numeric_values(self) -> None:
        # 10.5 and 20.5 are definitely not booleans
        s = pd.Series([10.5, 20.5, 10.5, 20.5])
        assert self.detector.detect(s, len(s)) == FeatureType.BINARY

    # DATETIME — native dtype
    def test_datetime_dtype(self) -> None:
        s = pd.to_datetime(["2021-01-01", "2022-06-15", "2023-12-31"])
        assert self.detector.detect(s, len(s)) == FeatureType.DATETIME

    def test_datetime_strings(self) -> None:
        s = pd.Series(["2021-01-15", "2020-06-20", "2022-03-01",
                        "2019-11-10", "2023-07-04"])
        assert self.detector.detect(s, len(s)) == FeatureType.DATETIME

    def test_pure_integer_strings_not_datetime(self) -> None:
        # "2020", "2021" look like years, not datetimes
        s = pd.Series(["2020", "2021", "2022", "2019", "2018"])
        result = self.detector.detect(s, len(s))
        # Should be CATEGORICAL (low cardinality) or BINARY, NOT DATETIME
        assert result != FeatureType.DATETIME

    # CONSTANT
    def test_constant_single_value(self) -> None:
        s = pd.Series([1, 1, 1, 1, 1])
        assert self.detector.detect(s, len(s)) == FeatureType.CONSTANT

    def test_constant_all_same_string(self) -> None:
        s = pd.Series(["v1", "v1", "v1", "v1"])
        assert self.detector.detect(s, len(s)) == FeatureType.CONSTANT

    def test_constant_all_missing(self) -> None:
        s = pd.Series([np.nan, np.nan, np.nan])
        assert self.detector.detect(s, len(s)) == FeatureType.CONSTANT

    # detect_all
    def test_detect_all_returns_dict(self, mixed_df: pd.DataFrame) -> None:
        result = self.detector.detect_all(mixed_df)
        assert isinstance(result, dict)
        assert set(result.keys()) == set(mixed_df.columns)

    def test_detect_all_mixed_df(self, mixed_df: pd.DataFrame) -> None:
        result = self.detector.detect_all(mixed_df)
        assert result["age"]         == FeatureType.NUMERIC
        assert result["salary"]      == FeatureType.NUMERIC
        assert result["city"]        == FeatureType.CATEGORICAL
        assert result["is_member"]   == FeatureType.BOOLEAN
        assert result["has_loan"]    == FeatureType.BOOLEAN
        assert result["signup_date"] == FeatureType.DATETIME
        assert result["version"]     == FeatureType.CONSTANT

    # Boolean string constants
    def test_boolean_true_strings_non_empty(self) -> None:
        assert len(BOOLEAN_TRUE_STRINGS) > 0
        assert "true" in BOOLEAN_TRUE_STRINGS
        assert "yes" in BOOLEAN_TRUE_STRINGS

    def test_boolean_false_strings_non_empty(self) -> None:
        assert "false" in BOOLEAN_FALSE_STRINGS
        assert "no" in BOOLEAN_FALSE_STRINGS

    def test_boolean_sets_disjoint(self) -> None:
        assert BOOLEAN_TRUE_STRINGS.isdisjoint(BOOLEAN_FALSE_STRINGS)


# ══════════════════════════════════════════════════════════════════════
# FeatureSchemaBuilder with injected detector
# ══════════════════════════════════════════════════════════════════════

class TestFeatureSchemaBuilderWithDetector:
    def test_schema_detects_all_types(self, mixed_df: pd.DataFrame) -> None:
        detector = ColumnTypeDetector()
        builder = FeatureSchemaBuilder(classifier=detector.as_classifier())
        schema = builder.build(mixed_df)

        type_map = {f.name: f.feature_type for f in schema.features}
        assert type_map["age"]         == FeatureType.NUMERIC
        assert type_map["is_member"]   == FeatureType.BOOLEAN
        assert type_map["has_loan"]    == FeatureType.BOOLEAN
        assert type_map["signup_date"] == FeatureType.DATETIME
        assert type_map["version"]     == FeatureType.CONSTANT

    def test_schema_boolean_cols_in_categories(self, mixed_df: pd.DataFrame) -> None:
        detector = ColumnTypeDetector()
        builder = FeatureSchemaBuilder(classifier=detector.as_classifier())
        schema = builder.build(mixed_df)
        bool_info = schema.get("is_member")
        assert bool_info is not None
        assert bool_info.feature_type == FeatureType.BOOLEAN
        # categories should be populated for boolean (True, False)
        assert bool_info.categories is not None

    def test_schema_numeric_has_mean_std(self, mixed_df: pd.DataFrame) -> None:
        detector = ColumnTypeDetector()
        builder = FeatureSchemaBuilder(classifier=detector.as_classifier())
        schema = builder.build(mixed_df)
        age_info = schema.get("age")
        assert age_info is not None
        assert age_info.mean is not None
        assert age_info.std is not None


# ══════════════════════════════════════════════════════════════════════
# _to_unix helper
# ══════════════════════════════════════════════════════════════════════

class TestToUnix:
    def test_datetime_dtype_to_unix(self) -> None:
        dates = pd.to_datetime(["1970-01-01", "1970-01-02"])
        result = _to_unix(dates, "unix")
        assert not result.isnull().any()
        # 1970-01-01 → 0 seconds, 1970-01-02 → 86400 seconds
        assert abs(float(result.iloc[0])) < 1e-3   # ~0
        assert abs(float(result.iloc[1]) - 86400.0) < 1.0

    def test_datetime_strings_to_unix(self) -> None:
        dates = pd.Series(["2000-01-01", "2001-01-01"])
        result = _to_unix(dates, "unix")
        assert not result.isnull().any()
        assert result.iloc[0] < result.iloc[1]  # chronological order

    def test_nat_becomes_nan(self) -> None:
        dates = pd.to_datetime(["2020-01-01", pd.NaT])
        result = _to_unix(dates, "unix")
        assert not result.isnull().iloc[0]
        assert result.isnull().iloc[1]

    def test_ordinal_strategy(self) -> None:
        dates = pd.to_datetime(["2000-01-01"])
        result_unix = _to_unix(dates, "unix")
        result_ord  = _to_unix(dates, "ordinal")
        # Different scales, both should be non-null positive numbers
        assert result_unix.iloc[0] > 0
        assert result_ord.iloc[0] > 0
        assert result_unix.iloc[0] != result_ord.iloc[0]

    def test_invalid_strategy_raises(self) -> None:
        dates = pd.to_datetime(["2020-01-01"])
        with pytest.raises(ValueError, match="Unknown datetime_strategy"):
            _to_unix(dates, "bad_strategy")


# ══════════════════════════════════════════════════════════════════════
# _build_bool_map
# ══════════════════════════════════════════════════════════════════════

class TestBuildBoolMap:
    def test_native_bool(self) -> None:
        s = pd.Series([True, False, True])
        m = _build_bool_map(s)
        assert m.get("True") == 1 or m.get("True", None) == 1
        assert m.get("False") == 0 or m.get("False", None) == 0

    def test_yes_no_strings(self) -> None:
        s = pd.Series(["yes", "no"])
        m = _build_bool_map(s)
        assert m["yes"] == 1
        assert m["no"] == 0

    def test_case_insensitive(self) -> None:
        s = pd.Series(["YES", "NO"])
        m = _build_bool_map(s)
        assert m["YES"] == 1
        assert m["NO"] == 0


# ══════════════════════════════════════════════════════════════════════
# DatasetStandardizer
# ══════════════════════════════════════════════════════════════════════

class TestDatasetStandardizer:

    # ── fit_transform ─────────────────────────────────────────────────

    def test_output_is_float64(self, mixed_df: pd.DataFrame) -> None:
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(mixed_df)
        assert X_clean.dtypes.unique().tolist() == [np.dtype("float64")]

    def test_no_nan_after_standardization(self, mixed_df: pd.DataFrame) -> None:
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(mixed_df)
        assert not X_clean.isnull().any().any()

    def test_column_count_preserved(self, mixed_df: pd.DataFrame) -> None:
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(mixed_df)
        assert X_clean.shape[1] == mixed_df.shape[1]

    def test_column_order_preserved(self, mixed_df: pd.DataFrame) -> None:
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(mixed_df)
        assert list(X_clean.columns) == list(mixed_df.columns)

    # ── Numeric handling ──────────────────────────────────────────────

    def test_numeric_missing_imputed_with_median(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0]})
        std = DatasetStandardizer(StandardizerConfig(numeric_impute_strategy="median"))
        X_clean, reports = std.fit_transform(df)
        # median of [1, 2, 4, 5] = 3.0
        assert X_clean["x"].iloc[2] == pytest.approx(3.0)
        assert reports[0].n_missing_before == 1
        assert reports[0].n_missing_after == 0

    def test_numeric_missing_imputed_with_mean(self) -> None:
        # Use 4+ unique values so detector classifies as NUMERIC not BINARY
        df = pd.DataFrame({"x": [0.0, 5.0, 10.0, np.nan, 15.0]})
        std = DatasetStandardizer(StandardizerConfig(numeric_impute_strategy="mean"))
        X_clean, _ = std.fit_transform(df)
        # mean of [0, 5, 10, 15] = 7.5
        assert X_clean["x"].iloc[3] == pytest.approx(7.5)

    def test_numeric_missing_imputed_with_zero(self) -> None:
        # Use 4+ unique values so detector classifies as NUMERIC
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan, 4.0]})
        std = DatasetStandardizer(StandardizerConfig(numeric_impute_strategy="zero"))
        X_clean, _ = std.fit_transform(df)
        assert X_clean["x"].iloc[3] == pytest.approx(0.0)

    # ── Categorical handling ──────────────────────────────────────────

    def test_categorical_encoded_as_ints(self) -> None:
        df = pd.DataFrame({"city": ["London", "Paris", "Berlin"]})
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(df)
        # Must be integers (as float64)
        vals = sorted(X_clean["city"].unique())
        assert all(v == int(v) for v in vals)

    def test_categorical_missing_imputed_with_mode(self) -> None:
        df = pd.DataFrame({"cat": ["A", "A", "B", np.nan, "A"]})
        std = DatasetStandardizer(
            StandardizerConfig(categorical_impute_strategy="mode")
        )
        X_clean, reports = std.fit_transform(df)
        assert reports[0].n_missing_before == 1
        assert reports[0].n_missing_after == 0

    def test_categorical_encoding_map_in_report(self) -> None:
        df = pd.DataFrame({"city": ["London", "Paris", "Berlin"]})
        std = DatasetStandardizer()
        _, reports = std.fit_transform(df)
        assert reports[0].encoding_map is not None
        assert set(reports[0].encoding_map.keys()) == {"London", "Paris", "Berlin"}

    # ── Boolean handling ──────────────────────────────────────────────

    def test_boolean_bool_dtype_to_0_1(self) -> None:
        df = pd.DataFrame({"flag": [True, False, True, False]})
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert set(X_clean["flag"].unique()) <= {0.0, 1.0}
        assert reports[0].detected_type == FeatureType.BOOLEAN

    def test_boolean_yes_no_strings_to_0_1(self) -> None:
        df = pd.DataFrame({"has_loan": ["yes", "no", "yes", "no"]})
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert set(X_clean["has_loan"].unique()) <= {0.0, 1.0}
        assert reports[0].detected_type == FeatureType.BOOLEAN

    def test_boolean_encoding_map_correct(self) -> None:
        df = pd.DataFrame({"flag": ["yes", "no"]})
        std = DatasetStandardizer()
        _, reports = std.fit_transform(df)
        enc = reports[0].encoding_map
        assert enc is not None
        assert enc.get("yes") == 1
        assert enc.get("no") == 0

    def test_boolean_missing_imputed_with_0(self) -> None:
        df = pd.DataFrame({"flag": [True, np.nan, False]})
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert not X_clean.isnull().any().any()
        # NaN bool should become 0.0 (False)
        assert X_clean["flag"].iloc[1] == pytest.approx(0.0)

    # ── Datetime handling ─────────────────────────────────────────────

    def test_datetime_dtype_to_numeric(self) -> None:
        df = pd.DataFrame({
            "dt": pd.to_datetime(["2021-01-01", "2022-06-15", "2023-12-31"])
        })
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert X_clean["dt"].dtype == np.float64
        assert not X_clean["dt"].isnull().any()
        assert reports[0].detected_type == FeatureType.DATETIME

    def test_datetime_strings_to_numeric(self) -> None:
        df = pd.DataFrame({
            "signup": ["2021-01-15", "2020-06-20", "2022-03-01"]
        })
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert reports[0].detected_type == FeatureType.DATETIME
        assert not X_clean.isnull().any().any()

    def test_datetime_chronological_order_preserved(self) -> None:
        """Earlier dates → smaller Unix timestamps."""
        df = pd.DataFrame({
            "dt": pd.to_datetime(["2000-01-01", "2010-01-01", "2020-01-01"])
        })
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(df)
        vals = X_clean["dt"].tolist()
        assert vals[0] < vals[1] < vals[2]

    def test_datetime_no_new_columns_created(self) -> None:
        """Datetime standardization must NOT create new columns."""
        df = pd.DataFrame({
            "dt": pd.to_datetime(["2021-01-01", "2022-06-15"]),
            "x": [1.0, 2.0],
        })
        std = DatasetStandardizer()
        X_clean, _ = std.fit_transform(df)
        assert X_clean.shape[1] == 2  # same as input

    def test_datetime_missing_imputed_with_median(self) -> None:
        df = pd.DataFrame({
            "dt": pd.to_datetime(["2020-01-01", None, "2022-01-01"])
        })
        std = DatasetStandardizer()
        X_clean, reports = std.fit_transform(df)
        assert not X_clean.isnull().any().any()
        assert reports[0].n_missing_before == 1
        assert reports[0].n_missing_after == 0

    # ── Constant handling ─────────────────────────────────────────────

    def test_constant_col_retained_by_default(self) -> None:
        df = pd.DataFrame({"const": [1, 1, 1, 1], "x": [1.0, 2.0, 3.0, 4.0]})
        std = DatasetStandardizer(StandardizerConfig(drop_constant_cols=False))
        X_clean, _ = std.fit_transform(df)
        assert "const" in X_clean.columns

    def test_constant_col_dropped_when_configured(self) -> None:
        df = pd.DataFrame({"const": [1, 1, 1, 1], "x": [1.0, 2.0, 3.0, 4.0]})
        std = DatasetStandardizer(StandardizerConfig(drop_constant_cols=True))
        X_clean, _ = std.fit_transform(df)
        assert "const" not in X_clean.columns
        assert "x" in X_clean.columns

    # ── fit / transform split ─────────────────────────────────────────

    def test_transform_uses_fitted_encoders(self) -> None:
        """transform() should apply the same encoding as fit()."""
        df_train = pd.DataFrame({"city": ["London", "Paris", "Berlin"]})
        df_test  = pd.DataFrame({"city": ["Paris", "London"]})
        std = DatasetStandardizer()
        X_train, _ = std.fit_transform(df_train)
        X_test, _  = std.transform(df_test)
        # Paris encoding should be consistent
        paris_train = float(X_train.loc[df_train["city"] == "Paris", "city"].iloc[0])
        paris_test  = float(X_test["city"].iloc[0])
        assert paris_train == paris_test

    def test_transform_before_fit_raises(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        std = DatasetStandardizer()
        with pytest.raises(RuntimeError, match="not been fitted"):
            std.transform(df)

    def test_is_fitted_flag(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        std = DatasetStandardizer()
        assert not std.is_fitted
        std.fit(df)
        assert std.is_fitted

    # ── standardize() end-to-end ──────────────────────────────────────

    def test_standardize_returns_standard_dataset(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert isinstance(result, StandardDataset)

    def test_standardize_X_is_float64(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert result.X.dtypes.unique().tolist() == [np.dtype("float64")]

    def test_standardize_no_nan_in_X(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert not result.X.isnull().any().any()

    def test_standardize_y_is_int64(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert result.y.dtype == np.int64

    def test_standardize_y_is_0_indexed(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert set(result.y.unique()) == {0, 1}

    def test_standardize_x_raw_unchanged(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        original_values = mixed_df["city"].tolist()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert result.X_raw["city"].tolist() == original_values

    def test_standardize_multiclass_target(
        self, mixed_df: pd.DataFrame, multiclass_target: pd.Series
    ) -> None:
        """Multiclass target must be detected as MULTICLASS with n_classes=3."""
        info = DatasetInfo(
            name="multi-test",
            source="local",
            dataset_id="test.csv",
            task="classification",
            n_samples=5,
            n_features=9,
            n_classes=0,    # will be filled by standardizer
            target_name="target",
        )
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, multiclass_target, info)
        assert result.n_classes == 3
        assert result.is_multiclass

    def test_standardize_binary_target(
        self, mixed_df: pd.DataFrame, binary_target: pd.Series, simple_info: DatasetInfo
    ) -> None:
        std = DatasetStandardizer()
        result = std.standardize(mixed_df, binary_target, simple_info)
        assert result.n_classes == 2
        assert result.is_binary


# ══════════════════════════════════════════════════════════════════════
# StandardDataset properties
# ══════════════════════════════════════════════════════════════════════

class TestStandardDataset:
    @pytest.fixture
    def dataset(
        self,
        mixed_df: pd.DataFrame,
        binary_target: pd.Series,
        simple_info: DatasetInfo,
    ) -> StandardDataset:
        std = DatasetStandardizer()
        return std.standardize(mixed_df, binary_target, simple_info)

    def test_n_samples(self, dataset: StandardDataset) -> None:
        assert dataset.n_samples == 5

    def test_n_features(self, dataset: StandardDataset) -> None:
        assert dataset.n_features == 9

    def test_name(self, dataset: StandardDataset) -> None:
        assert dataset.name == "test-dataset"

    def test_numeric_columns(self, dataset: StandardDataset) -> None:
        assert "age" in dataset.numeric_columns
        assert "salary" in dataset.numeric_columns

    def test_categorical_columns(self, dataset: StandardDataset) -> None:
        assert "city" in dataset.categorical_columns
        assert "education" in dataset.categorical_columns

    def test_boolean_columns(self, dataset: StandardDataset) -> None:
        assert "is_member" in dataset.boolean_columns
        assert "has_loan" in dataset.boolean_columns

    def test_datetime_columns(self, dataset: StandardDataset) -> None:
        assert "signup_date" in dataset.datetime_columns

    def test_constant_columns(self, dataset: StandardDataset) -> None:
        assert "version" in dataset.constant_columns

    def test_is_binary(self, dataset: StandardDataset) -> None:
        assert dataset.is_binary

    def test_is_not_multiclass(self, dataset: StandardDataset) -> None:
        assert not dataset.is_multiclass

    def test_describe_returns_string(self, dataset: StandardDataset) -> None:
        desc = dataset.describe()
        assert isinstance(desc, str)
        assert "test-dataset" in desc
        assert "Numeric" in desc
        assert "Boolean" in desc
        assert "Datetime" in desc


# ══════════════════════════════════════════════════════════════════════
# StandardizationReport
# ══════════════════════════════════════════════════════════════════════

class TestStandardizationReport:
    @pytest.fixture
    def report(
        self,
        mixed_df: pd.DataFrame,
        binary_target: pd.Series,
        simple_info: DatasetInfo,
    ) -> StandardizationReport:
        std = DatasetStandardizer()
        return std.standardize(mixed_df, binary_target, simple_info).report

    def test_n_samples(self, report: StandardizationReport) -> None:
        assert report.n_samples == 5

    def test_n_features_matches_input(self, report: StandardizationReport) -> None:
        assert report.n_features == 9

    def test_columns_by_type_contains_all_types(self, report: StandardizationReport) -> None:
        cbt = report.columns_by_type
        assert FeatureType.NUMERIC in cbt
        assert FeatureType.CATEGORICAL in cbt
        assert FeatureType.BOOLEAN in cbt
        assert FeatureType.DATETIME in cbt
        assert FeatureType.CONSTANT in cbt

    def test_total_missing_before_positive(self, report: StandardizationReport) -> None:
        # mixed_df has NaN in age, salary, education, has_loan → ≥ 4
        assert report.total_missing_before >= 4

    def test_total_missing_after_zero(self, report: StandardizationReport) -> None:
        assert report.total_missing_after == 0

    def test_imputed_columns_non_empty(self, report: StandardizationReport) -> None:
        assert len(report.imputed_columns) > 0

    def test_summary_is_string(self, report: StandardizationReport) -> None:
        s = report.summary()
        assert isinstance(s, str)
        assert "StandardizationReport" in s

    def test_get_encoding_map_categorical(self, report: StandardizationReport) -> None:
        enc = report.get_encoding_map("city")
        assert enc is not None
        assert "London" in enc

    def test_get_encoding_map_numeric_is_none(self, report: StandardizationReport) -> None:
        enc = report.get_encoding_map("age")
        assert enc is None


# ══════════════════════════════════════════════════════════════════════
# LocalCSVLoader — end-to-end
# ══════════════════════════════════════════════════════════════════════

class TestLocalCSVLoader:
    @pytest.fixture
    def csv_file(self, tmp_path: Path) -> Path:
        """Write a mixed-type CSV to a temp file."""
        df = pd.DataFrame({
            "age":      [25, 32, 45, 28, 50],
            "city":     ["London", "Paris", "London", "Berlin", "Paris"],
            "is_member":["yes", "no", "yes", "no", "yes"],
            "joined":   ["2020-01-01", "2021-06-15", "2019-03-01",
                         "2022-11-10", "2018-07-04"],
            "const":    [1, 1, 1, 1, 1],
            "label":    ["good", "bad", "good", "bad", "good"],
        })
        path = tmp_path / "test.csv"
        df.to_csv(path, index=False)
        return path

    def test_returns_standard_dataset(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert isinstance(result, StandardDataset)

    def test_x_is_float64_no_nan(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert result.X.dtypes.unique().tolist() == [np.dtype("float64")]
        assert not result.X.isnull().any().any()

    def test_y_is_int64(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert result.y.dtype == np.int64

    def test_name_defaults_to_file_stem(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert result.name == "test"

    def test_custom_name(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label", name="my-dataset")
        result = loader.load()
        assert result.name == "my-dataset"

    def test_boolean_col_detected(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert "is_member" in result.boolean_columns

    def test_datetime_col_detected(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert "joined" in result.datetime_columns

    def test_constant_col_detected(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert "const" in result.constant_columns

    def test_source_is_local(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert result.info.source == "local"

    def test_target_not_in_X(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        assert "label" not in result.X.columns

    def test_x_raw_has_original_values(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="label")
        result = loader.load()
        # city should still be a string in X_raw
        assert result.X_raw["city"].dtype == object

    def test_file_not_found_raises(self) -> None:
        loader = LocalCSVLoader("/nonexistent/path.csv", target_col="label")
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_missing_target_col_raises(self, csv_file: Path) -> None:
        loader = LocalCSVLoader(csv_file, target_col="NONEXISTENT")
        with pytest.raises(ValueError, match="not found"):
            loader.load()

    def test_single_class_target_raises(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0], "y": ["A", "A"]})
        path = tmp_path / "single_class.csv"
        df.to_csv(path, index=False)
        loader = LocalCSVLoader(path, target_col="y")
        with pytest.raises(ValueError):
            loader.load()

    def test_standardizer_config_forwarded(self, csv_file: Path) -> None:
        cfg = StandardizerConfig(numeric_impute_strategy="mean")
        loader = LocalCSVLoader(csv_file, target_col="label",
                                standardizer_config=cfg)
        result = loader.load()
        assert isinstance(result, StandardDataset)


# ══════════════════════════════════════════════════════════════════════
# ColumnReport
# ══════════════════════════════════════════════════════════════════════

class TestColumnReport:
    def test_was_imputed_true_when_missing(self) -> None:
        r = ColumnReport(
            name="x",
            detected_type=FeatureType.NUMERIC,
            action_taken="imputed_median → float64",
            n_missing_before=3,
            n_missing_after=0,
        )
        assert r.was_imputed

    def test_was_imputed_false_when_no_missing(self) -> None:
        r = ColumnReport(
            name="x",
            detected_type=FeatureType.NUMERIC,
            action_taken="imputed_median → float64",
            n_missing_before=0,
            n_missing_after=0,
        )
        assert not r.was_imputed

    def test_encoding_map_optional(self) -> None:
        r = ColumnReport(
            name="age",
            detected_type=FeatureType.NUMERIC,
            action_taken="imputed_median → float64",
            n_missing_before=0,
            n_missing_after=0,
        )
        assert r.encoding_map is None
