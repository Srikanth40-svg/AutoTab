"""
autotab.meta_features.extractor
==================================
Composite meta-feature extractor that orchestrates all sub-extractors.

Architecture
---------------------
``CompositeExtractor`` holds an ordered list of ``MetaFeatureExtractor``
instances and:

1. Calls them sequentially on a ``StandardDataset``.
2. Merges outputs into a single flat ``MetaFeatureVector``.
3. Detects naming collisions at construction time.
4. Isolates failures: if one extractor raises, its features are filled
   with ``NaN`` and a warning is logged. Other extractors continue.
5. Exposes ``to_dict()``, ``to_dataframe()``, and ``to_json()``.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from autotab.data.dataset import StandardDataset
from autotab.meta_features.base import MetaFeatureExtractor, MetaFeatureVector
from autotab.meta_features.basic import BasicExtractor
from autotab.meta_features.statistical import StatisticalExtractor
from autotab.meta_features.quality import QualityExtractor
from autotab.meta_features.landmarking import LandmarkingExtractor
from autotab.meta_features.placeholder_embedding import PlaceholderEmbeddingExtractor

log = logging.getLogger(__name__)


class CompositeExtractor:
    """Facade orchestrating a collection of MetaFeatureExtractors."""

    def __init__(self, extractors: List[MetaFeatureExtractor] | None = None) -> None:
        if extractors is None:
            self.extractors = [
                BasicExtractor(),
                StatisticalExtractor(),
                QualityExtractor(),
                LandmarkingExtractor(),
            ]
        else:
            self.extractors = extractors

        # Validate no naming collisions
        self.feature_names: List[str] = []
        seen = set()
        for ext in self.extractors:
            for name in ext.feature_names:
                if name in seen:
                    raise ValueError(f"Feature name collision detected: {name}")
                seen.add(name)
                self.feature_names.append(name)

    def extract(self, dataset: StandardDataset) -> MetaFeatureVector:
        """Run all extractors and merge results."""
        result: MetaFeatureVector = {}
        for ext in self.extractors:
            try:
                features = ext.extract(dataset)
                # Ensure all declared features are present
                for name in ext.feature_names:
                    if name not in features:
                        log.warning(f"{ext.group_name} failed to produce feature: {name}")
                        result[name] = np.nan
                    else:
                        result[name] = features[name]
            except Exception as e:
                log.warning(f"{ext.group_name} raised an exception during extraction: {e}")
                # Fill with NaN on failure
                for name in ext.feature_names:
                    result[name] = np.nan
                    
        return result

    def to_dict(self, dataset: StandardDataset) -> Dict[str, float]:
        """Extract and return as a Python dictionary."""
        return self.extract(dataset)

    def to_dataframe(self, dataset: StandardDataset) -> pd.DataFrame:
        """Extract and return as a single-row DataFrame."""
        features = self.extract(dataset)
        return pd.DataFrame([features], columns=self.feature_names)

    def to_json(self, dataset: StandardDataset) -> str:
        """Extract and return as a JSON string."""
        features = self.extract(dataset)
        # Handle NaN values for JSON standard (replace with null/None)
        clean_features = {
            k: (None if pd.isna(v) else v) 
            for k, v in features.items()
        }
        return json.dumps(clean_features)


def build_default_extractor(include_embeddings: bool = False) -> CompositeExtractor:
    """Constructs the default composite extractor."""
    extractors: List[MetaFeatureExtractor] = [
        BasicExtractor(),
        StatisticalExtractor(),
        QualityExtractor(),
        LandmarkingExtractor(),
    ]
    if include_embeddings:
        extractors.append(PlaceholderEmbeddingExtractor())
    return CompositeExtractor(extractors)
