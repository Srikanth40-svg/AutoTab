"""
autotab.data.local_loader
==========================
Local CSV dataset loader.

``LocalCSVLoader`` reads any CSV file, splits off the target column,
and delegates ALL standardization to ``DatasetStandardizer``.  This is
the primary entry-point for the inference pipeline.

Design choices
--------------
- The target column name is required — we do not auto-detect it.
- Standardization mirrors the OpenML path exactly (same types, same
  preprocessing), so meta-features are consistent between sources.
- Accepts any pandas-readable CSV (``sep``, ``encoding`` configurable).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from autotab.data.base import DatasetInfo, DatasetLoader
from autotab.data.dataset import StandardDataset
from autotab.data.standardizer import DatasetStandardizer, StandardizerConfig

log = logging.getLogger(__name__)


class LocalCSVLoader(DatasetLoader):
    """Load a dataset from a local CSV file.

    Parameters
    ----------
    path:
        Absolute or relative path to the CSV file.
    target_col:
        Name of the target column in the CSV.
    name:
        Human-readable label for logging and reporting.
        Defaults to the file stem (e.g. ``"iris"`` for ``"iris.csv"``).
    task:
        ML task type.  Only ``"classification"`` is supported.
    sep:
        CSV field separator.  Defaults to ``","``.
    encoding:
        File encoding.  Defaults to ``"utf-8"``.
    standardizer_config:
        Configuration forwarded to ``DatasetStandardizer``.
    """

    def __init__(
        self,
        path: Path | str,
        target_col: str,
        name: Optional[str] = None,
        task: str = "classification",
        sep: str = ",",
        encoding: str = "utf-8",
        standardizer_config: Optional[StandardizerConfig] = None,
    ) -> None:
        if task != "classification":
            raise ValueError(
                f"LocalCSVLoader only supports 'classification', got: {task!r}."
            )
        self.path = Path(path)
        self.target_col = target_col
        self.name = name or self.path.stem
        self.task = task
        self.sep = sep
        self.encoding = encoding
        self._std_config = standardizer_config or StandardizerConfig()

    # ------------------------------------------------------------------
    # DatasetLoader interface
    # ------------------------------------------------------------------

    def load(self) -> StandardDataset:
        """Read, standardize, and return the CSV dataset.

        Returns
        -------
        StandardDataset

        Raises
        ------
        FileNotFoundError
            If the CSV file does not exist.
        ValueError
            If the target column is absent or has fewer than 2 classes.
        """
        log.info("Loading local CSV: %s (target=%r)...", self.path, self.target_col)

        X_raw, y_raw = self._read_csv()

        if y_raw.nunique() < 2:
            raise ValueError(
                f"Target column {self.target_col!r} has fewer than 2 classes. "
                f"Classification requires ≥ 2."
            )

        info = DatasetInfo(
            name=self.name,
            source="local",
            dataset_id=str(self.path),
            task=self.task,
            n_samples=len(X_raw),
            n_features=X_raw.shape[1],
            n_classes=0,          # filled by standardizer
            target_name=self.target_col,
        )

        standardizer = DatasetStandardizer(self._std_config)
        return standardizer.standardize(X_raw, y_raw, info)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_csv(self) -> tuple[pd.DataFrame, pd.Series]:
        """Read the CSV and split into (X_raw, y_raw)."""
        if not self.path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {self.path}\n"
                f"Provide an absolute path or run from the project root."
            )
        df = pd.read_csv(self.path, sep=self.sep, encoding=self.encoding)
        if self.target_col not in df.columns:
            raise ValueError(
                f"Target column {self.target_col!r} not found in CSV.\n"
                f"Available columns: {list(df.columns)}"
            )
        y_raw = df[self.target_col].copy()
        X_raw = df.drop(columns=[self.target_col])
        return X_raw, y_raw
