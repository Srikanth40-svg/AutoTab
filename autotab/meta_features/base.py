"""
autotab.meta_features.base
===========================
Abstract base class for meta-feature extractors.

Architecture
------------
Each feature group (statistical, information-theoretic, landmarking)
implements this ABC.  The composite extractor in ``extractor.py`` calls
all registered extractors in order and merges their outputs.

Contract
--------
- ``extract(dataset)`` receives a *clean* ``StandardDataset`` (as produced by
  any ``DatasetLoader``) and returns a flat ``MetaFeatureVector``.
- All values in the returned dict must be Python ``float`` scalars.
  This is required for downstream sklearn compatibility.
- The dict **must** contain exactly the keys listed in ``feature_names``.
  Any deviation is a bug in the concrete extractor.
- Extractors must be **stateless**: the same instance must be safely
  usable on multiple datasets without interference.

Future extensibility
--------------------
- Add a ``MetaFeatureGroup`` enum tag for ablation studies.
- Add a ``validate()`` method that checks the returned vector against
  ``feature_names`` at runtime (useful in CI).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
import pandas as pd

from autotab.data.dataset import StandardDataset


log = logging.getLogger(__name__)

#: All meta-feature values are scalar floats.
#: This alias is used as the return type throughout the feature extraction layer.
MetaFeatureVector = Dict[str, float]


class MetaFeatureExtractor(ABC):
    """Abstract base class for a group of meta-features.

    Concrete subclasses
    --------------------
    - ``StatisticalExtractor``        — ``autotab/meta_features/statistical.py``
    - ``InformationTheoreticExtractor`` — ``autotab/meta_features/information.py``
    - ``LandmarkingExtractor``        — ``autotab/meta_features/landmarking.py``
    """

    @abstractmethod
    def extract(
        self,
        dataset: StandardDataset,
    ) -> MetaFeatureVector:
        """Compute this group's meta-features.

        Parameters
        ----------
        dataset:
            The fully standardized StandardDataset.

        Returns
        -------
        MetaFeatureVector
            Dict mapping feature name → scalar float.
            Keys must match ``self.feature_names`` exactly.
        """
        ...

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Return the ordered list of feature names this extractor produces.

        Used by the composite extractor to:
        1. Build the global feature schema.
        2. Detect naming collisions between groups at construction time.
        3. Fill NaN for features from a failing extractor.
        """
        ...

    @property
    def group_name(self) -> str:
        """Human-readable group label (defaults to the class name)."""
        return self.__class__.__name__

class EmbeddingExtractor(MetaFeatureExtractor):
    """Abstract base for extractors that produce fixed-length embedding vectors.
    
    Subclasses implement extract_embedding() returning a numpy array.
    The base class auto-converts this to a MetaFeatureVector with keys emb_0, emb_1, ...
    """
    
    def __init__(self, embedding_dim: int, prefix: str = "emb") -> None:
        self._embedding_dim = embedding_dim
        self._prefix = prefix
    
    @property
    def feature_names(self) -> list[str]:
        return [f"{self._prefix}_{i}" for i in range(self._embedding_dim)]
    
    @abstractmethod
    def extract_embedding(self, dataset: StandardDataset) -> np.ndarray:
        """Return a 1-D numpy array of length embedding_dim."""
        ...
    
    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        embedding = self.extract_embedding(dataset)
        return {f"{self._prefix}_{i}": float(v) for i, v in enumerate(embedding)}
