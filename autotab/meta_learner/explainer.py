"""
autotab.meta_learner.explainer
==============================
Explainability engine using SHAP for the recommendation model.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from autotab.meta_features.base import MetaFeatureVector
from autotab.meta_learner.model import AlgorithmRecommender

log = logging.getLogger(__name__)


class RecommendationExplainer:
    """SHAP-based explainer for the Multi-Regressor AlgorithmRecommender."""

    def __init__(self, recommender: AlgorithmRecommender, background_data: Optional[pd.DataFrame] = None) -> None:
        if not recommender.is_fitted:
            raise ValueError("Cannot explain an unfitted recommender.")

        self.recommender = recommender
        self.feature_cols = recommender.feature_cols_
        self.background_data = background_data

    def _get_f1_model(self, algo: str) -> Any:
        """Get the F1 regressor model for a given algorithm.
        
        Handles both v1 (flat dict) and v2 (nested dict) model formats.
        """
        model_entry = self.recommender.models.get(algo)
        if model_entry is None:
            return None
        
        # v2 format: models[algo] is a dict of {metric: pipeline}
        if isinstance(model_entry, dict):
            return model_entry.get("f1_mean")
        
        # v1 format: models[algo] is a pipeline directly
        return model_entry

    def _get_tree_model(self, pipeline: Any) -> Any:
        """Extract the tree-based model from a pipeline."""
        if hasattr(pipeline, 'named_steps'):
            # Pipeline with named steps
            if 'rf' in pipeline.named_steps:
                return pipeline.named_steps['rf']
            if 'estimator' in pipeline.named_steps:
                return pipeline.named_steps['estimator']
        
        # Check if it has estimators_ directly (bare RF)
        if hasattr(pipeline, 'estimators_'):
            return pipeline
            
        return None

    def _transform_input(self, pipeline: Any, X: pd.DataFrame) -> np.ndarray:
        """Transform input through the pipeline's imputer step."""
        if hasattr(pipeline, 'named_steps') and 'imputer' in pipeline.named_steps:
            return pipeline.named_steps['imputer'].transform(X.values)
        return X.values

    def explain_prediction(self, meta_features: MetaFeatureVector) -> Dict[str, Any]:
        """Explain a single dataset's recommendation."""
        # Prepare input
        row = [meta_features.get(c, 0.0) for c in self.feature_cols]
        X_infer = pd.DataFrame([row], columns=self.feature_cols)

        # Get raw prediction to know which algorithm's regressor we are explaining
        ranked = self.recommender.recommend_top_k(meta_features, k=len(self.recommender.algorithms_))
        best_algo = ranked[0][0]

        if len(ranked) > 1:
            confidence = ranked[0][1] - ranked[1][1]
        else:
            confidence = ranked[0][1]

        # Get the specific regressor for the winning algorithm
        winning_pipeline = self._get_f1_model(best_algo)
        
        if winning_pipeline is None:
            # Fallback: return empty explanation
            return {
                "best_algorithm": best_algo,
                "confidence": confidence,
                "shap_explanation_object": None,
                "nlp_explanation": f"{best_algo} is the recommended algorithm.",
                "shap_values": np.zeros(len(self.feature_cols)),
                "base_value": 0.0
            }

        tree_model = self._get_tree_model(winning_pipeline)
        X_transformed = self._transform_input(winning_pipeline, X_infer)
        X_transformed_df = pd.DataFrame(X_transformed, columns=self.feature_cols)

        if tree_model is not None and hasattr(tree_model, 'estimators_'):
            explainer = shap.TreeExplainer(tree_model)
        else:
            bg_data = self.background_data if self.background_data is not None else pd.DataFrame(0, index=[0], columns=self.feature_cols)
            explainer = shap.KernelExplainer(winning_pipeline.predict, bg_data.values if hasattr(bg_data, 'values') else bg_data)

        # Calculate SHAP values
        shap_values = explainer.shap_values(X_transformed_df)

        # Format SHAP values
        if isinstance(shap_values, list):
            class_shap_values = shap_values[0][0]
            expected_value = explainer.expected_value[0]
        elif len(shap_values.shape) == 2:
            class_shap_values = shap_values[0]
            expected_value = explainer.expected_value
        else:
            class_shap_values = shap_values
            expected_value = explainer.expected_value

        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[0]

        # Create an Explanation object for plotting
        explanation_obj = shap.Explanation(
            values=class_shap_values,
            base_values=expected_value,
            data=X_transformed_df.iloc[0].values,
            feature_names=self.feature_cols
        )

        # Generate Natural Language Explanation
        nlp_explanation = self._generate_nlp_explanation(best_algo, class_shap_values, X_infer.iloc[0])

        return {
            "best_algorithm": best_algo,
            "confidence": confidence,
            "shap_explanation_object": explanation_obj,
            "nlp_explanation": nlp_explanation,
            "shap_values": class_shap_values,
            "base_value": expected_value
        }

    def _generate_nlp_explanation(self, best_algo: str, shap_values: np.ndarray, feature_values: pd.Series) -> str:
        """Translates SHAP values into a human-readable string."""
        feature_importance = [(self.feature_cols[i], shap_values[i], feature_values.iloc[i]) for i in range(len(self.feature_cols))]
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)

        positives = [f for f in feature_importance if f[1] > 0][:3]
        negatives = [f for f in feature_importance if f[1] < 0][:2]

        explanation = f"Based on historical benchmarks of similar datasets, {best_algo} is expected to achieve the highest F1 score.\n\n"
        explanation += "Key dataset characteristics driving this recommendation:\n"

        for name, impact, val in positives:
            clean_name = name.replace("basic_", "").replace("stat_", "").replace("quality_", "").replace("land_", "").replace("_", " ")
            explanation += f"  * The {clean_name} is {val:.4g}, which strongly favors {best_algo} (+{impact:.3f} impact).\n"

        if negatives:
            explanation += "\nHowever, the following factors slightly penalized its expected performance:\n"
            for name, impact, val in negatives:
                clean_name = name.replace("basic_", "").replace("stat_", "").replace("quality_", "").replace("land_", "").replace("_", " ")
                explanation += f"  * The {clean_name} is {val:.4g} ({impact:.3f} impact).\n"

        return explanation

    def plot_waterfall(self, explanation_obj: shap.Explanation, show: bool = False, save_path: Optional[str] = None) -> plt.Figure:
        """Generate a SHAP waterfall plot."""
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(explanation_obj, show=False)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            log.info(f"Saved waterfall plot to {save_path}")

        if show:
            plt.show()
        
        plt.close(fig)
        return fig

    def plot_global_importance(self, algo_name: str, meta_dataset: pd.DataFrame, show: bool = False, save_path: Optional[str] = None) -> plt.Figure:
        """Plot Global SHAP summary for a specific algorithm's regressor."""
        pipeline = self._get_f1_model(algo_name)
        if pipeline is None:
            raise ValueError(f"Algorithm {algo_name} not found in trained models.")

        X = meta_dataset[self.feature_cols]
        tree_model = self._get_tree_model(pipeline)
        X_transformed = self._transform_input(pipeline, X)

        if tree_model is not None and hasattr(tree_model, 'estimators_'):
            explainer = shap.TreeExplainer(tree_model)
        else:
            explainer = shap.KernelExplainer(pipeline.predict, shap.sample(pd.DataFrame(X_transformed, columns=self.feature_cols), 100))

        shap_values = explainer.shap_values(pd.DataFrame(X_transformed, columns=self.feature_cols))

        fig = plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, pd.DataFrame(X_transformed, columns=self.feature_cols), feature_names=self.feature_cols, show=False)
        plt.title(f"Global Feature Importance for {algo_name}")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            log.info(f"Saved global importance plot to {save_path}")

        if show:
            plt.show()

        plt.close(fig)
        return fig
