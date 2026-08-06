"""
autotab.data.registry
======================
Dataset registry: maps configuration entries to concrete ``DatasetLoader``
instances and provides convenience methods to load datasets by name.

Architecture
------------
``DatasetRegistry`` is the single point of access for all registered datasets.
It reads from ``AppConfig`` (which was parsed from ``datasets.yaml``) and
provides:

  - ``get_loader(name)`` → returns the appropriate ``DatasetLoader`` for
    a given dataset name.
  - ``load_dataset(name)`` → loads and returns a ``LoadedDataset`` directly.
  - ``get_all_loaders()`` → returns loaders for all registered datasets.
  - ``load_all()`` → generator that loads datasets one by one.
  - ``available_datasets()`` → list of all registered dataset names.

The factory function ``_build_loader(entry)`` maps a ``DatasetEntry`` to
a concrete loader:
  - ``source == "openml"`` → ``OpenMLLoader``
  - ``source == "local"``  → ``LocalCSVLoader``
  - ``source == "uci"``    → ``NotImplementedError`` (planned)

Design choices
--------------
- Loaders are instantiated **lazily** — no network calls at ``__init__``.
- Failing to build one loader (e.g. missing library) is logged as a
  warning and skipped.  Other loaders continue to work.
- The registry is **not a singleton** — it is instantiated with a config
  object so tests can inject a minimal config without affecting global state.
- Module-level convenience functions (``get_all_loaders``, ``get_loader_by_name``,
  ``load_dataset``) use the default config for simple scripting use cases.

Future extensibility
--------------------
- Add ``UCILoader`` by implementing it and adding a branch in ``_build_loader``.
- Add a ``LocalCSVLoader`` branch (already supported via ``source == "local"``).
- Add parallel loading via ``load_all(n_jobs=4)``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator, Iterator, Optional

from autotab.data.base import DatasetLoader, LoadedDataset
from autotab.data.local_loader import LocalCSVLoader
from autotab.data.openml_loader import OpenMLLoader
from autotab.data.preprocessor import PreprocessorConfig
from autotab.utils.config import AppConfig, DatasetEntry, load_config

log = logging.getLogger(__name__)


class DatasetRegistry:
    """Factory and access layer for all registered datasets.

    Parameters
    ----------
    cfg:
        Application configuration.  If ``None``, ``load_config()`` is called.
    preprocessor_config:
        Preprocessing configuration forwarded to each loader.
    """

    def __init__(
        self,
        cfg: Optional[AppConfig] = None,
        preprocessor_config: Optional[PreprocessorConfig] = None,
    ) -> None:
        self._cfg = cfg or load_config()
        self._prep_config = preprocessor_config or PreprocessorConfig()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def available_datasets(self) -> list[str]:
        """Return the names of all registered datasets.

        Returns
        -------
        list[str]
            Dataset names from ``datasets.yaml``, in registration order.
        """
        return [entry.name for entry in self._cfg.datasets]

    def get_loader(self, name: str) -> DatasetLoader:
        """Return the ``DatasetLoader`` for the dataset with *name*.

        Parameters
        ----------
        name:
            Dataset name (must match an entry in ``datasets.yaml``).

        Returns
        -------
        DatasetLoader
            Concrete loader ready to call ``.load()``.

        Raises
        ------
        KeyError
            If *name* is not found in the registry.
        NotImplementedError
            If the dataset's source is not yet supported.
        """
        for entry in self._cfg.datasets:
            if entry.name == name:
                return self._build_loader(entry)
        raise KeyError(
            f"Dataset {name!r} not found in registry. "
            f"Available: {self.available_datasets()}"
        )

    def get_all_loaders(self) -> list[DatasetLoader]:
        """Return loaders for all registered datasets.

        Datasets whose loader cannot be constructed (e.g. unsupported source)
        are skipped with a warning.

        Returns
        -------
        list[DatasetLoader]
            Successfully constructed loaders.
        """
        loaders: list[DatasetLoader] = []
        for entry in self._cfg.datasets:
            try:
                loaders.append(self._build_loader(entry))
            except NotImplementedError as exc:
                log.warning("Skipping %r: %s", entry.name, exc)
        return loaders

    def load_dataset(self, name: str) -> LoadedDataset:
        """Load a single dataset by name.

        Convenience wrapper around ``get_loader(name).load()``.

        Parameters
        ----------
        name:
            Dataset name.

        Returns
        -------
        LoadedDataset
        """
        loader = self.get_loader(name)
        log.info("Loading dataset: %r", name)
        return loader.load()

    def load_all(self) -> Generator[LoadedDataset, None, None]:
        """Iterate over all datasets, loading them one by one.

        Datasets that fail to load (network error, bad data) are logged as
        errors and skipped — the generator continues with the next dataset.

        Yields
        ------
        LoadedDataset
            One per successfully loaded dataset.

        Example
        -------
        >>> for dataset in registry.load_all():
        ...     print(dataset.name, dataset.n_samples)
        """
        loaders = self.get_all_loaders()
        total = len(loaders)
        for i, loader in enumerate(loaders, start=1):
            try:
                log.info("Loading dataset %d/%d...", i, total)
                yield loader.load()
            except Exception as exc:
                log.error(
                    "Failed to load dataset (loader=%r): %s — skipping.",
                    type(loader).__name__,
                    exc,
                )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_loader(self, entry: DatasetEntry) -> DatasetLoader:
        """Instantiate the correct loader for *entry*.

        Parameters
        ----------
        entry:
            A single registered dataset entry from config.

        Returns
        -------
        DatasetLoader

        Raises
        ------
        NotImplementedError
            If ``entry.source`` is not yet supported.
        """
        if entry.source == "openml":
            return OpenMLLoader(
                dataset_id=int(entry.id),
                name=entry.name,
                task=entry.task,
                preprocessor_config=self._prep_config,
            )

        elif entry.source == "local":
            # For local datasets, ``entry.id`` is interpreted as the file path
            # and ``entry.name`` as the target column name requires an
            # additional convention.  We use ``entry.id`` as the path.
            # NOTE: The target column must be the last column by convention
            # for local entries — or a future ``target_col`` YAML field.
            raise NotImplementedError(
                f"Local CSV loading via registry is not yet fully configured "
                f"for {entry.name!r}.  Use ``LocalCSVLoader`` directly instead: "
                f"  LocalCSVLoader(path=..., target_col=..., name={entry.name!r})"
            )

        elif entry.source == "uci":
            raise NotImplementedError(
                f"UCI loader is not yet implemented for {entry.name!r}. "
                "Implement UCILoader in autotab/data/uci_loader.py."
            )

        else:
            raise NotImplementedError(
                f"Unknown source {entry.source!r} for dataset {entry.name!r}. "
                f"Supported: 'openml', 'local'."
            )


# ══════════════════════════════════════════════════════════════════════
# Module-level convenience API
# ══════════════════════════════════════════════════════════════════════

def build_registry(
    cfg: Optional[AppConfig] = None,
    preprocessor_config: Optional[PreprocessorConfig] = None,
) -> DatasetRegistry:
    """Build a ``DatasetRegistry`` from configuration.

    Parameters
    ----------
    cfg:
        Application config.  If ``None``, ``load_config()`` is called.
    preprocessor_config:
        Preprocessing config forwarded to each loader.

    Returns
    -------
    DatasetRegistry
    """
    return DatasetRegistry(cfg=cfg, preprocessor_config=preprocessor_config)


def get_loader_by_name(
    name: str,
    cfg: Optional[AppConfig] = None,
) -> DatasetLoader:
    """Return a loader for the dataset with *name* using the default config.

    Parameters
    ----------
    name:
        Dataset name.
    cfg:
        Application config.  If ``None``, ``load_config()`` is called.

    Returns
    -------
    DatasetLoader
    """
    return DatasetRegistry(cfg=cfg).get_loader(name)


def get_all_loaders(cfg: Optional[AppConfig] = None) -> list[DatasetLoader]:
    """Return loaders for all registered datasets using the default config.

    Parameters
    ----------
    cfg:
        Application config.

    Returns
    -------
    list[DatasetLoader]
    """
    return DatasetRegistry(cfg=cfg).get_all_loaders()


def load_local_csv(
    path: Path | str,
    target_col: str,
    name: Optional[str] = None,
    preprocessor_config: Optional[PreprocessorConfig] = None,
) -> LoadedDataset:
    """Load any local CSV file as a ``LoadedDataset``.

    This is the primary entry-point for the inference pipeline where a
    user provides their own dataset.

    Parameters
    ----------
    path:
        Path to the CSV file.
    target_col:
        Name of the target column.
    name:
        Human-readable dataset name (defaults to the file stem).
    preprocessor_config:
        Preprocessing configuration.

    Returns
    -------
    LoadedDataset
    """
    loader = LocalCSVLoader(
        path=path,
        target_col=target_col,
        name=name,
        preprocessor_config=preprocessor_config,
    )
    return loader.load()
