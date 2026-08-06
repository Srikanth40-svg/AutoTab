"""
autotab.utils.io
=================
I/O helpers for serialising and deserialising AutoTab artefacts.

Architecture
------------
All persistence operations are centralised here.  No other module needs to
know *how* objects are stored; they simply call ``save_model`` / ``load_model``
or the DataFrame/JSON equivalents.

Currently we use:
- ``joblib`` for sklearn-compatible objects (handles numpy arrays efficiently).
- ``pandas.to_csv`` / ``read_csv`` for human-readable tabular data.
- ``json.dump`` / ``json.load`` for lightweight structured data (cache files).

Design choices
--------------
- Every save function creates parent directories automatically.
- Every load function raises a descriptive ``FileNotFoundError`` rather than
  an opaque traceback from deep inside ``joblib`` or the filesystem.
- Functions are **pure and stateless** — no global state, trivially testable.
- We never catch broad ``Exception`` here; callers handle errors in context.

Future extensibility
--------------------
- Add ``save_dataframe_parquet`` / ``load_dataframe_parquet`` for large files.
- Add ``save_onnx`` for cross-language model export.
- Add content-hash checking for cache invalidation.

Usage
-----
>>> from autotab.utils.io import save_model, load_model
>>> save_model(fitted_rf, cfg.paths.meta_learner_model)
>>> model = load_model(cfg.paths.meta_learner_model)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# Model serialisation (joblib)
# ══════════════════════════════════════════════════════════════════════

def save_model(obj: Any, path: Path) -> None:
    """Serialise *obj* to *path* with joblib.

    Parameters
    ----------
    obj:
        Any joblib-serialisable object (sklearn estimator, dict, numpy array).
    path:
        Destination file path.  Parent directories are created if absent.

    Raises
    ------
    TypeError
        If *obj* is not serialisable by joblib.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    log.info("Saved artefact → %s  (%.1f KB)", path, path.stat().st_size / 1024)


def load_model(path: Path) -> Any:
    """Deserialise a joblib artefact from *path*.

    Parameters
    ----------
    path:
        Source file path.

    Returns
    -------
    Any
        The deserialised object.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artefact not found: {path}\n"
            f"Run the training pipeline first."
        )
    log.info("Loading artefact ← %s", path)
    return joblib.load(path)


# ══════════════════════════════════════════════════════════════════════
# DataFrame serialisation (CSV)
# ══════════════════════════════════════════════════════════════════════

def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Write *df* to a CSV file.

    Parameters
    ----------
    df:
        DataFrame to write.
    path:
        Destination CSV path.  Parent directories are created if absent.
    index:
        Whether to write the row index (default ``False``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    log.info(
        "Saved DataFrame (%d rows × %d cols) → %s",
        len(df),
        df.shape[1],
        path,
    )


def load_dataframe(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Parameters
    ----------
    path:
        Source CSV path.
    **kwargs:
        Extra keyword arguments forwarded to ``pandas.read_csv``.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"DataFrame CSV not found: {path}\n"
            f"Run ``autotab-build`` to generate the meta-dataset first."
        )
    df = pd.read_csv(path, **kwargs)
    log.info(
        "Loaded DataFrame (%d rows × %d cols) ← %s",
        len(df),
        df.shape[1],
        path,
    )
    return df


# ══════════════════════════════════════════════════════════════════════
# JSON serialisation
# ══════════════════════════════════════════════════════════════════════

def save_json(data: Any, path: Path) -> None:
    """Write *data* to a JSON file.

    Parameters
    ----------
    data:
        JSON-serialisable Python object (dict, list, scalar).
    path:
        Destination file path.  Parent directories are created if absent.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    log.debug("Saved JSON → %s", path)


def load_json(path: Path) -> Any:
    """Read a JSON file.

    Parameters
    ----------
    path:
        Source JSON file path.

    Returns
    -------
    Any
        Deserialised Python object.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ══════════════════════════════════════════════════════════════════════
# Directory utilities
# ══════════════════════════════════════════════════════════════════════

def ensure_dir(path: Path) -> Path:
    """Create *path* and all parents if they do not exist.

    Parameters
    ----------
    path:
        Directory path to create.

    Returns
    -------
    Path
        The same *path* (for chaining).
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
