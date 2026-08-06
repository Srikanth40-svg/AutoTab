"""autotab.utils — utility sub-package.

Public API
----------
configure_logging : Set up Rich console + optional file logging.
get_logger        : Get a namespaced logger for any module.
reset_logging     : Reset handlers (test use only).
load_config       : Parse YAML config files → AppConfig.
reset_config_cache: Clear the config singleton (test use only).
save_model        : Serialise an object with joblib.
load_model        : Deserialise a joblib artefact.
save_dataframe    : Write a DataFrame to CSV.
load_dataframe    : Read a CSV into a DataFrame.
save_json         : Write a dict/list to JSON.
load_json         : Read a JSON file.
ensure_dir        : Create a directory tree.
"""

from autotab.utils.logging_setup import (
    configure_logging,
    get_logger,
    reset_logging,
)
from autotab.utils.config import (
    load_config,
    reset_config_cache,
    AppConfig,
    DatasetEntry,
    AlgorithmEntry,
    MetaLearnerConfig,
    LandmarkingConfig,
    PathsConfig,
    PROJECT_ROOT,
)
from autotab.utils.io import (
    save_model,
    load_model,
    save_dataframe,
    load_dataframe,
    save_json,
    load_json,
    ensure_dir,
)

__all__ = [
    # Logging
    "configure_logging",
    "get_logger",
    "reset_logging",
    # Config
    "load_config",
    "reset_config_cache",
    "AppConfig",
    "DatasetEntry",
    "AlgorithmEntry",
    "MetaLearnerConfig",
    "LandmarkingConfig",
    "PathsConfig",
    "PROJECT_ROOT",
    # I/O
    "save_model",
    "load_model",
    "save_dataframe",
    "load_dataframe",
    "save_json",
    "load_json",
    "ensure_dir",
]
