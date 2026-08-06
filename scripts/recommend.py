"""
scripts/recommend.py
=====================
CLI entry-point: Step 3 — Recommend an algorithm for a new dataset.

Planned usage
-------------
    python scripts/recommend.py --csv path/to/dataset.csv --target label_col
    python scripts/recommend.py --csv data.csv --target y --train

Planned behaviour
-----------------
1. Parse CLI arguments (``--csv``, ``--target``, optional ``--train``).
2. Configure logging.
3. Load the trained meta-learner from ``artifacts/meta_learner.joblib``.
4. Run the inference pipeline:
   a. Load + preprocess the CSV.
   b. Extract meta-features.
   c. Predict best algorithm + confidence scores.
   d. Generate SHAP explanation.
5. Print the ``Recommendation`` object (rich formatted).
6. If ``--train``: fit and save the recommended model.

.. note::
   NOT YET IMPLEMENTED — scheduled for Phase 3.
"""

from __future__ import annotations


def main() -> None:
    """CLI entry-point for algorithm recommendation."""
    raise NotImplementedError(
        "recommend is not yet implemented (Phase 3).\n"
        "Run this script after Steps 1 and 2 are complete."
    )


if __name__ == "__main__":
    main()
