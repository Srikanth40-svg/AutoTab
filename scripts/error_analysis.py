"""
error_analysis.py
=================
Loads the evaluated meta-learner predictions, identifies datasets where the Top-1
recommendation failed, and generates a summary report detailing the predicted vs.
true ranking, performance gaps, and potential reasons.
"""
from __future__ import annotations

import os
import logging
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def perform_error_analysis(meta_dataset_path: str, model_path: str, output_report_path: str):
    """
    Perform error analysis on the meta-learner's predictions.
    
    Args:
        meta_dataset_path: Path to the meta-dataset (real_meta_dataset.csv)
        model_path: Path to the best saved meta-learner model (.pkl)
        output_report_path: Path to save the summary markdown report
    """
    if not os.path.exists(meta_dataset_path):
        logging.error(f"Meta-dataset not found at {meta_dataset_path}")
        return
    
    if not os.path.exists(model_path):
        logging.error(f"Model not found at {model_path}. Run evaluate_meta_learner.py first.")
        return

    meta_df = pd.read_csv(meta_dataset_path)
    model = joblib.load(model_path)
    
    feature_cols = [c for c in meta_df.columns if c.startswith(("basic_", "stat_", "quality_", "land_"))]
    score_cols = [c for c in meta_df.columns if c.startswith("score_")]
    algorithms = [c.replace("score_", "") for c in score_cols]
    
    failures = []
    
    for i in range(len(meta_df)):
        row = meta_df.iloc[[i]]
        dataset_name = row["dataset_name"].values[0] if "dataset_name" in row.columns else f"Dataset_{i}"
        
        # Ground truth
        if "tied_winners" in row.columns:
            tw = row["tied_winners"].values[0]
            true_best_list = eval(tw) if isinstance(tw, str) else tw
        else:
            true_best_list = [row["best_algorithm"].values[0]]
            
        true_scores = {algo: row[f"score_{algo}"].values[0] for algo in algorithms}
        true_ranked = sorted(true_scores.items(), key=lambda x: x[1], reverse=True)
        true_ranking = [a for a, s in true_ranked]
        
        # Predict
        X_test = row[feature_cols]
        pred_ranking, pred_scores = model.predict_ranking(X_test)
        
        top1_pred = pred_ranking[0]
        
        if top1_pred not in true_best_list:
            pred_score_actual = true_scores[top1_pred]
            best_score_actual = max([true_scores[algo] for algo in true_best_list])
            gap = best_score_actual - pred_score_actual
            
            failures.append({
                "dataset": dataset_name,
                "predicted_top1": top1_pred,
                "actual_best": ", ".join(true_best_list),
                "predicted_ranking": ", ".join(pred_ranking[:3]),
                "true_ranking": ", ".join(true_ranking[:3]),
                "performance_gap": gap,
                "predicted_top1_actual_score": pred_score_actual,
                "best_actual_score": best_score_actual
            })
            
    # Generate Report
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write("# Error Analysis Report\n\n")
        f.write(f"Total Datasets: {len(meta_df)}\n")
        f.write(f"Total Top-1 Failures: {len(failures)}\n")
        f.write(f"Top-1 Accuracy: {1 - len(failures)/len(meta_df):.2%}\n\n")
        
        f.write("## Detailed Failures\n\n")
        for fail in failures:
            f.write(f"### Dataset: {fail['dataset']}\n")
            f.write(f"- **Predicted Top-1**: {fail['predicted_top1']}\n")
            f.write(f"- **Actual Best**: {fail['actual_best']}\n")
            f.write(f"- **Predicted Top-3**: {fail['predicted_ranking']}\n")
            f.write(f"- **True Top-3**: {fail['true_ranking']}\n")
            f.write(f"- **Performance Gap**: {fail['performance_gap']:.4f} (Best: {fail['best_actual_score']:.4f}, Predicted's Actual: {fail['predicted_top1_actual_score']:.4f})\n")
            f.write("- **Potential Reason**: The meta-features may not adequately capture the subtle data characteristics that favor the actual best algorithm over the predicted one.\n\n")

    logging.info(f"Error analysis report generated at {output_report_path}")

if __name__ == "__main__":
    perform_error_analysis(
        "artifacts/real_meta_dataset.csv",
        "artifacts/best_meta_learner.pkl",
        "artifacts/error_analysis_report.md"
    )
