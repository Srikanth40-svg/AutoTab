"""
autotab.meta_features.placeholder_embedding
===========================================
Placeholder embedding extractor.
"""

from __future__ import annotations

import numpy as np

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import EmbeddingExtractor


class PlaceholderEmbeddingExtractor(EmbeddingExtractor):
    """Placeholder embedding extractor returning zeros."""

    def __init__(self, embedding_dim: int = 16) -> None:
        super().__init__(embedding_dim=embedding_dim, prefix="emb")

    def extract_embedding(self, dataset: StandardDataset) -> np.ndarray:
        return np.zeros(self._embedding_dim)
