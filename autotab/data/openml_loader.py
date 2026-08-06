"""
autotab.data.openml_loader
===========================
OpenML-specific dataset loader.

Architecture
------------
``OpenMLLoader`` fetches a dataset by its integer OpenML ID using the
``openml`` Python client, then delegates ALL preprocessing and
standardization to ``DatasetStandardizer``.

Data flow inside ``load()``
---------------------------
1. ``_fetch_raw()`` — download the dataset via the OpenML client.
   OpenML's own cache (``~/.openml/cache``) prevents re-downloads.
2. ``DatasetStandardizer.standardize(X_raw, y_raw, info)``
   → Detects column types (NUMERIC/CATEGORICAL/BOOLEAN/DATETIME/BINARY/CONSTANT)
   → Applies per-type standardization
   → Returns a ``StandardDataset``

Error handling
--------------
- Network / API failures are caught and re-raised as ``RuntimeError``
  with the original exception chained.
- Datasets that return no data raise ``ValueError``.

Design choices
--------------
- We do NOT write our own disk cache on top of OpenML's.
- The loader is stateless: calling ``load()`` twice returns fresh copies.
- ALL preprocessing lives in ``DatasetStandardizer`` — not here.

Future extensibility
--------------------
- Add ``OpenMLTaskLoader`` to load by task ID so that the canonical
  train/test split is preserved.
- Support regression tasks once ``TargetType.REGRESSION`` is added.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from autotab.data.base import DatasetInfo, DatasetLoader
from autotab.data.dataset import StandardDataset
from autotab.data.standardizer import DatasetStandardizer, StandardizerConfig

log = logging.getLogger(__name__)


class OpenMLLoader(DatasetLoader):
    """Load a classification dataset from OpenML by its integer dataset ID.

    Parameters
    ----------
    dataset_id:
        OpenML dataset identifier (e.g. ``31`` for *credit-g*).
    name:
        Human-readable label used for logging and reporting.
    task:
        ML task type.  Only ``"classification"`` is supported.
    standardizer_config:
        Configuration forwarded to ``DatasetStandardizer``.
        If ``None``, defaults apply (median imputation, mode categorical).
    """

    def __init__(
        self,
        dataset_id: int,
        name: str,
        task: str = "classification",
        standardizer_config: Optional[StandardizerConfig] = None,
    ) -> None:
        if task != "classification":
            raise ValueError(
                f"OpenMLLoader only supports 'classification', got: {task!r}."
            )
        self.dataset_id = dataset_id
        self.name = name
        self.task = task
        self._std_config = standardizer_config or StandardizerConfig()

    # ------------------------------------------------------------------
    # DatasetLoader interface
    # ------------------------------------------------------------------

    def load(self) -> StandardDataset:
        """Fetch and standardize the OpenML dataset.

        Returns
        -------
        StandardDataset
            Fully standardized dataset with X, y, raw data, schema,
            target info, and standardization report.

        Raises
        ------
        RuntimeError
            If the OpenML API call fails.
        ValueError
            If the dataset has no data.
        """
        log.info("Loading OpenML dataset id=%d (%s)...", self.dataset_id, self.name)

        X_raw, y_raw, target_name = self._fetch_raw()

        info = DatasetInfo(
            name=self.name,
            source="openml",
            dataset_id=self.dataset_id,
            task=self.task,
            n_samples=len(X_raw),
            n_features=X_raw.shape[1],
            n_classes=0,          # filled by standardizer
            target_name=target_name,
            openml_url=f"https://www.openml.org/d/{self.dataset_id}",
        )

        standardizer = DatasetStandardizer(self._std_config)
        return standardizer.standardize(X_raw, y_raw, info)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fetch_raw(self) -> tuple[pd.DataFrame, pd.Series, str]:
        """Fetch raw (X, y, target_name) from OpenML."""
        try:
            import openml  # type: ignore[import]

            oml_dataset = openml.datasets.get_dataset(
                self.dataset_id,
                download_data=True,
                download_qualities=True,
                download_features_meta_data=False,
            )
        except ImportError as exc:
            raise ImportError(
                "The 'openml' package is required for OpenMLLoader. "
                "Install with: pip install openml"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch OpenML dataset id={self.dataset_id} "
                f"({self.name!r}): {exc}"
            ) from exc

        target_name = oml_dataset.default_target_attribute

        try:
            X_raw, y_raw, _, _ = oml_dataset.get_data(
                dataset_format="dataframe",
                target=target_name,
            )
        except Exception as exc:
            raise RuntimeError(
                f"OpenML dataset id={self.dataset_id} failed in get_data(): {exc}"
            ) from exc

        if X_raw is None or y_raw is None:
            raise ValueError(
                f"OpenML dataset id={self.dataset_id} ({self.name!r}) "
                f"returned no data."
            )

        log.debug("Fetched raw: shape=%s, target=%r.", X_raw.shape, target_name)
        return X_raw, y_raw, target_name
