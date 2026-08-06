from __future__ import annotations

import os
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from autotab.meta_learner.model import AlgorithmRecommender
from autotab.meta_features.base import MetaFeatureVector

logger = logging.getLogger(__name__)

class ExplainabilityReportGenerator:
    def __init__(self, output_dir: str = 'artifacts/reports'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.switch_backend('Agg')
        
    def generate(self, recommender: AlgorithmRecommender, meta_dataset: pd.DataFrame,
                 feature_cols: List[str], meta_features: Optional[MetaFeatureVector] = None) -> Tuple[str, str]:
        logger.info("Generating explainability report...")
        
        X = meta_dataset[feature_cols].copy()
        
        global_importances = np.zeros(len(feature_cols))
        n_models = len(recommender.models)
        
        markdown_lines = []
        markdown_lines.append("# AutoTab Meta-Learner Explainability Report\n")
        markdown_lines.append("## Algorithm-Specific Explanations\n")
        
        for algo, model_dict in recommender.models.items():
            logger.info("Computing SHAP for %s", algo)
            
            pipeline = model_dict.get("f1_mean") if isinstance(model_dict, dict) else model_dict
            if pipeline is None:
                continue
                
            imputer = pipeline.named_steps['imputer']
            rf_model = pipeline.named_steps['rf']
            
            X_imputed = imputer.transform(X)
            explainer = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(X_imputed)
            
            # Beeswarm plot
            plt.figure()
            shap.summary_plot(shap_values, X_imputed, feature_names=feature_cols, show=False)
            algo_plot_path = os.path.join(self.output_dir, f'shap_summary_{algo}.png')
            plt.savefig(algo_plot_path, bbox_inches='tight')
            plt.close()
            
            markdown_lines.append(f"### {algo}\n")
            markdown_lines.append(f"![SHAP summary for {algo}](shap_summary_{algo}.png)\n")
            
            # Accumulate global
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            global_importances += mean_abs_shap
            
        # Global importances
        global_importances /= n_models
        importance_dict = {col: float(imp) for col, imp in zip(feature_cols, global_importances)}
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        logger.info("Generating global importance plot")
        top_n = min(20, len(sorted_features))
        top_cols = [x[0] for x in sorted_features[:top_n]]
        top_imps = [x[1] for x in sorted_features[:top_n]]
        
        plt.figure(figsize=(10, 6))
        plt.barh(top_cols[::-1], top_imps[::-1])
        plt.xlabel("Mean Absolute SHAP Value (Global Average)")
        plt.title(f"Top {top_n} Meta-Features Global Importance")
        global_plot_path = os.path.join(self.output_dir, 'global_importance.png')
        plt.savefig(global_plot_path, bbox_inches='tight')
        plt.close()
        
        markdown_lines.insert(1, "## Global Feature Importance\n")
        markdown_lines.insert(2, "![Global Feature Importance](global_importance.png)\n")
        
        # Distributions for top 6
        logger.info("Generating feature distributions")
        top_6_cols = [x[0] for x in sorted_features[:6]]
        if top_6_cols:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            for i, col in enumerate(top_6_cols):
                ax = axes[i]
                ax.hist(meta_dataset[col].dropna(), bins=30, alpha=0.7)
                ax.set_title(col)
                ax.set_ylabel("Frequency")
            
            # Hide unused axes
            for j in range(i + 1, 6):
                fig.delaxes(axes[j])
                
            plt.tight_layout()
            dist_plot_path = os.path.join(self.output_dir, 'top_features_distribution.png')
            plt.savefig(dist_plot_path, bbox_inches='tight')
            plt.close()
            
            markdown_lines.append("## Top 6 Meta-Features Distributions\n")
            markdown_lines.append("![Feature Distributions](top_features_distribution.png)\n")
            
        if meta_features is not None:
            markdown_lines.append("\n## New Dataset Analysis\n")
            
            # Predicted performance
            preds = recommender.predict_all_metrics(meta_features)
            markdown_lines.append("### Predicted Performance\n")
            for algo, metrics in preds.items():
                markdown_lines.append(f"- **{algo}**: F1: {metrics.get('f1_mean', 0):.4f}")
            
            # Uncertainty / 95% Confidence Interval
            markdown_lines.append("\n### 95% Confidence Intervals\n")
            try:
                unc = recommender.recommend_with_uncertainty(meta_features)
                for algo, u_info in unc.items():
                    if isinstance(u_info, dict):
                        ci_lower = u_info.get("ci_lower", 0)
                        ci_upper = u_info.get("ci_upper", 0)
                    else:
                        ci_lower = getattr(u_info, "ci_lower", 0)
                        ci_upper = getattr(u_info, "ci_upper", 0)
                    markdown_lines.append(f"- **{algo}**: [{ci_lower:.4f}, {ci_upper:.4f}]")
            except Exception as e:
                markdown_lines.append(f"Could not compute uncertainty: {e}")
            
            # Case reasoning (Top-5 Similar Datasets)
            markdown_lines.append("\n### Top-5 Similar Datasets\n")
            try:
                from autotab.meta_learner.case_reasoning import CaseBasedReasoner
                reasoner = CaseBasedReasoner(meta_dataset, feature_cols)
                similar_cases = reasoner.find_similar(meta_features, k=5)
                for i, case in enumerate(similar_cases):
                    markdown_lines.append(f"{i+1}. **{case.dataset_name}** (Sim: {case.similarity_score:.4f}) - Best: {case.best_algorithm} (F1: {case.best_f1:.4f})")
            except Exception as e:
                markdown_lines.append(f"Could not find similar datasets: {e}")
                
            # Benchmark Comparisons
            markdown_lines.append("\n### Benchmark Comparisons\n")
            markdown_lines.append("Comparing predicted performance against historical benchmark averages:\n")
            try:
                for algo in recommender.algorithms_:
                    col_name = f"score_{algo}"
                    avg_f1 = meta_dataset[col_name].mean() if col_name in meta_dataset.columns else 0
                    pred_f1 = preds.get(algo, {}).get("f1_mean", 0)
                    markdown_lines.append(f"- **{algo}**: Predicted F1 {pred_f1:.4f} vs Historical Avg {avg_f1:.4f}")
            except Exception as e:
                markdown_lines.append(f"Could not compute benchmark comparisons: {e}")

        report_path_md = os.path.join(self.output_dir, 'explainability_report.md')
        md_content = '\n'.join(markdown_lines)
        with open(report_path_md, 'w', encoding='utf-8') as f:
            f.write(md_content)
            
        report_path_html = os.path.join(self.output_dir, 'explainability_report.html')
        try:
            import markdown
            html_content = markdown.markdown(md_content)
        except ImportError:
            html_content = f"<html><body><pre>{md_content}</pre></body></html>"
            
        with open(report_path_html, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        logger.info("Reports generated at %s and %s", report_path_md, report_path_html)
        return report_path_md, report_path_html
