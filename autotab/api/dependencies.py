"""
autotab.api.dependencies
========================
Dependency injection for FastAPI.
"""

from functools import lru_cache

from autotab.pipeline.inference import AutoTabService


@lru_cache()
def get_autotab_service() -> AutoTabService:
    """Returns a singleton instance of the AutoTabService."""
    # Note: In a real deployment, we'd ensure the path to the model is absolute or configurable via env
    return AutoTabService(recommender_path="artifacts/meta_learner.pkl")
