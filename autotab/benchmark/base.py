"""
autotab.benchmark.base
=======================
Abstract base class for algorithm runners.

This is in the foundation layer — it defines the interface only.
Concrete runners live in ``runners.py`` (Phase 2).

Interface contract
------------------
- ``name``              → str matching an entry in ``algorithms.yaml``
- ``get_estimator()``   → fresh, untrained sklearn-compatible estimator
- ``max_training_samples`` → optional hard cap (used by TabPFN)

Why ``get_estimator()`` returns a *new* instance each call
----------------------------------------------------------
The benchmark evaluator calls ``get_estimator()`` inside a CV loop.
If the same estimator object were reused across folds, fitted state from
fold *k* would leak into fold *k+1*, invalidating the evaluation.
Returning a new instance on every call avoids this class of bug entirely.

Future extensibility
--------------------
- ``supports_categorical_features() -> bool`` — allows CatBoost runners
  to receive raw categorical columns without integer encoding.
- ``max_training_samples: int | None`` — already included; TabPFN needs it.
- ``OnnxRunner`` — a future wrapper for model export.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class AlgorithmRunner(ABC):
    """Abstract base class for a candidate algorithm runner."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Algorithm name matching its entry in ``algorithms.yaml``."""
        ...

    @abstractmethod
    def get_estimator(self) -> Any:
        """Return a *fresh*, untrained sklearn-compatible estimator instance.

        Called once per CV fold by the benchmark evaluator.
        Must return a new object on every invocation.
        """
        ...

    @property
    def max_training_samples(self) -> Optional[int]:
        """Hard cap on training samples (``None`` = no cap).

        Override in subclasses with hard upstream constraints (TabPFN ≤ 3000).
        """
        return None
