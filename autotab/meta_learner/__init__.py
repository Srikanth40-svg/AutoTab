"""autotab.meta_learner — meta-learning sub-package.

Only the abstract base is importable right now.
"""

from autotab.meta_learner.base import MetaLearner

__all__ = ["MetaLearner"]

# ── NOT YET AVAILABLE ─────────────────────────────────────────────────
# from autotab.meta_learner.rf_meta_learner import RandomForestMetaLearner
# from autotab.meta_learner.explainer import MetaLearnerExplainer, Recommendation
