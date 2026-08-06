"""
scripts/build_meta_dataset.py
==============================
CLI entry-point: Step 1 — Build the meta-dataset.

Planned usage
-------------
    python scripts/build_meta_dataset.py
    python scripts/build_meta_dataset.py --n-jobs 4
    python scripts/build_meta_dataset.py --dataset credit-g  # single dataset

Planned behaviour
-----------------
1. Parse CLI arguments.
2. Configure logging (console + file).
3. Load configuration from ``config/``.
4. For each registered dataset (in parallel):
   a. Load via ``DatasetRegistry``.
   b. Extract meta-features.
   c. Run benchmark evaluation.
   d. Combine into a row.
5. Save meta-dataset to ``artifacts/meta_dataset.csv``.

.. note::
   NOT YET IMPLEMENTED — scheduled for Phase 3.
"""

from __future__ import annotations


def main() -> None:
    """CLI entry-point for building the meta-dataset."""
    raise NotImplementedError(
        "build_meta_dataset is not yet implemented (Phase 3).\n"
        "Run this script after Phases 1–2 are complete."
    )


if __name__ == "__main__":
    main()
