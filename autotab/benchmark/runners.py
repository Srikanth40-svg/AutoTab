"""
autotab.benchmark.runners
==========================
Concrete ``AlgorithmRunner`` implementations.

.. note::
   **NOT YET IMPLEMENTED.**
   Implementation is scheduled for Phase 2.

Planned design
--------------
A single ``GenericRunner`` class handles all 8 candidate algorithms via
dynamic import of their ``class_path``.  This avoids hard-coded imports —
if ``catboost`` is not installed, only the CatBoost runner fails to
construct; other runners still work.

``build_all_runners(cfg) -> list[AlgorithmRunner]``
  Iterates over ``cfg.algorithms``, constructs a ``GenericRunner`` for each,
  and skips any whose library is not installed (logs a warning).

``build_runner_by_name(name, cfg) -> AlgorithmRunner``
  Returns a single runner by algorithm name.

Dynamic import rationale
-------------------------
``class_path: "xgboost.XGBClassifier"`` is split at the last ``.``:
  → ``module = importlib.import_module("xgboost")``
  → ``cls = getattr(module, "XGBClassifier")``
This keeps ``runners.py`` free of hard-coded ``import xgboost`` statements.

TabPFN special case
--------------------
TabPFN has a hard upstream limit on training samples (~3,000).
``GenericRunner`` will accept a ``max_train_samples`` constructor argument
and expose it via ``AlgorithmRunner.max_training_samples``.
The evaluator reads this property before sub-sampling.
"""

from __future__ import annotations

from autotab.benchmark.base import AlgorithmRunner

# ── NOT YET IMPLEMENTED ───────────────────────────────────────────────
raise NotImplementedError(
    "autotab.benchmark.runners is not yet implemented.\n"
    "Implementation is scheduled for Phase 2."
)
