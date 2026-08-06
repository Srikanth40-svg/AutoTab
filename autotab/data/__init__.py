"""autotab.data — data loading and standardization sub-package.

Complete Public API
-------------------

Core types:
  DatasetLoader         : Abstract base class for all loaders.
  DatasetInfo           : Source-level metadata (name, ID, source, URL).
  FeatureType           : Enum — NUMERIC, CATEGORICAL, BOOLEAN, BINARY, DATETIME, CONSTANT.
  TargetType            : Enum — BINARY, MULTICLASS.
  FeatureInfo           : Per-column metadata (type, cardinality, missingness).
  FeatureSchema         : Collection of FeatureInfo with convenience properties.
  TargetInfo            : Target distribution, imbalance, class names.
  FeatureSchemaBuilder  : Builds FeatureSchema from a raw DataFrame.
  TargetInfoBuilder     : Builds TargetInfo from a raw target Series.

  [Legacy: LoadedDataset is retained for backward compatibility]

Type detection:
  ColumnTypeDetector    : Classifies every column into one of 6 FeatureTypes.
  BOOLEAN_TRUE_STRINGS  : Set of string values treated as True.
  BOOLEAN_FALSE_STRINGS : Set of string values treated as False.

Standardization:
  StandardizerConfig    : Configuration for DatasetStandardizer.
  DatasetStandardizer   : fit/transform pipeline for all 6 column types.
  StandardDataset       : Universal output container.
  StandardizationReport : Per-column audit trail.
  ColumnReport          : Single-column audit record.

Concrete loaders:
  OpenMLLoader          : Load from OpenML by integer dataset ID.
  LocalCSVLoader        : Load from a local CSV file.

Registry:
  DatasetRegistry       : Factory and access layer for registered datasets.
  build_registry        : Build a DatasetRegistry from config.
  get_loader_by_name    : Get a single loader by dataset name.
  get_all_loaders       : Get loaders for all registered datasets.
  load_local_csv        : One-shot convenience for loading a CSV file.
"""

# ── Core types ─────────────────────────────────────────────────────────
from autotab.data.base import (
    DatasetInfo,
    DatasetLoader,
    FeatureInfo,
    FeatureSchema,
    FeatureSchemaBuilder,
    FeatureType,
    LoadedDataset,        # retained for backward compat
    TargetInfo,
    TargetInfoBuilder,
    TargetType,
)

# ── Type detection ─────────────────────────────────────────────────────
from autotab.data.type_detector import (
    BOOLEAN_FALSE_STRINGS,
    BOOLEAN_TRUE_STRINGS,
    ColumnTypeDetector,
)

# ── Standardization ────────────────────────────────────────────────────
from autotab.data.standardizer import DatasetStandardizer, StandardizerConfig
from autotab.data.dataset import (
    ColumnReport,
    StandardDataset,
    StandardizationReport,
)

# ── Concrete loaders ───────────────────────────────────────────────────
from autotab.data.openml_loader import OpenMLLoader
from autotab.data.local_loader import LocalCSVLoader

# ── Registry ───────────────────────────────────────────────────────────
from autotab.data.registry import (
    DatasetRegistry,
    build_registry,
    get_all_loaders,
    get_loader_by_name,
    load_local_csv,
)

__all__ = [
    # Core types
    "DatasetLoader",
    "DatasetInfo",
    "FeatureType",
    "TargetType",
    "FeatureInfo",
    "FeatureSchema",
    "FeatureSchemaBuilder",
    "TargetInfo",
    "TargetInfoBuilder",
    "LoadedDataset",
    # Type detection
    "ColumnTypeDetector",
    "BOOLEAN_TRUE_STRINGS",
    "BOOLEAN_FALSE_STRINGS",
    # Standardization
    "StandardizerConfig",
    "DatasetStandardizer",
    "StandardDataset",
    "StandardizationReport",
    "ColumnReport",
    # Concrete loaders
    "OpenMLLoader",
    "LocalCSVLoader",
    # Registry
    "DatasetRegistry",
    "build_registry",
    "get_all_loaders",
    "get_loader_by_name",
    "load_local_csv",
]
