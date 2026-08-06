import os
import time
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from autotab.meta_learner.model import AlgorithmRecommender
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def main():
    meta_df_path = "artifacts/real_meta_dataset.csv"
    if not os.path.exists(meta_df_path):
        logging.error(f"Dataset missing: {meta_df_path}")
        return

    meta_df = pd.read_csv(meta_df_path)
    
    # Feature Families
    families = {
        "Basic": [c for c in meta_df.columns if c.startswith("basic_")],
        "Statistical": [c for c in meta_df.columns if c.startswith("stat_")],
        "Quality": [c for c in meta_df.columns if c.startswith("quality_")],
        "Landmarking": [c for c in meta_df.columns if c.startswith("land_")]
    }
    
    all_features = [c for c in meta_df.columns if c.startswith(("basic_", "stat_", "quality_", "land_"))]
    algorithms = [c.replace("score_", "") for c in meta_df.columns if c.startswith("score_")]
    
    results = []
    
    # Strategy 1: Leave-One-Group-Out (LOGO)
    logging.info("Starting LOGO Ablation Strategy...")
    for group_name, group_features in families.items():
        if not group_features:
            continue
        current_features = [f for f in all_features if f not in group_features]
        acc = evaluate_features(meta_df, current_features, algorithms)
        results.append({
            "Strategy": "LOGO (Without Group)",
            "Feature_Family": group_name,
            "Top1_Accuracy": acc
        })
        logging.info(f"LOGO without {group_name}: {acc:.2%}")

    # Strategy 2: Individual-Group
    logging.info("Starting Individual-Group Ablation Strategy...")
    for group_name, group_features in families.items():
        if not group_features:
            continue
        acc = evaluate_features(meta_df, group_features, algorithms)
        results.append({
            "Strategy": "Individual (Only Group)",
            "Feature_Family": group_name,
            "Top1_Accuracy": acc
        })
        logging.info(f"Individual {group_name}: {acc:.2%}")
        
    # Baseline: All features
    baseline_acc = evaluate_features(meta_df, all_features, algorithms)
    results.append({
        "Strategy": "All Features",
        "Feature_Family": "All",
        "Top1_Accuracy": baseline_acc
    })
    logging.info(f"All Features: {baseline_acc:.2%}")

    results_df = pd.DataFrame(results)
    os.makedirs("artifacts", exist_ok=True)
    csv_path = "artifacts/ablation_study_results.csv"
    results_df.to_csv(csv_path, index=False)
    logging.info(f"Saved CSV results to {csv_path}")

    # Plot grouped bar chart
    plot_results(results_df, baseline_acc)

def evaluate_features(meta_df, features, algorithms):
    # Import from scripts.evaluate_meta_learner to do exact evaluation with MultiRegressorMetaLearner
    from scripts.evaluate_meta_learner import MultiRegressorMetaLearner
    
    total = len(meta_df)
    if total < 2:
        return 0.0
        
    top1_hits = 0
    for i in range(total):
        test_row = meta_df.iloc[[i]]
        train_df = meta_df.drop(index=i)
        
        X_train = train_df[features]
        X_test = test_row[features]
        y_train_dict = {algo: train_df[f"score_{algo}"] for algo in algorithms}
        
        if "tied_winners" in test_row.columns:
            tw = test_row["tied_winners"].values[0]
            true_best = eval(tw) if isinstance(tw, str) else tw
        else:
            true_best = [test_row["best_algorithm"].values[0]]
            
        model = MultiRegressorMetaLearner(RandomForestRegressor, n_estimators=50, random_state=42)
        model.fit(X_train, y_train_dict)
        pred_ranking, _ = model.predict_ranking(X_test)
        
        if pred_ranking[0] in true_best:
            top1_hits += 1
            
    return top1_hits / total

def plot_results(results_df, baseline_acc):
    logo_df = results_df[results_df["Strategy"] == "LOGO (Without Group)"]
    indiv_df = results_df[results_df["Strategy"] == "Individual (Only Group)"]
    
    families = logo_df["Feature_Family"].tolist()
    logo_scores = logo_df["Top1_Accuracy"].tolist()
    indiv_scores = indiv_df["Top1_Accuracy"].tolist()
    
    x = np.arange(len(families))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, logo_scores, width, label='LOGO (Without)')
    rects2 = ax.bar(x + width/2, indiv_scores, width, label='Individual (Only)')
    
    ax.axhline(y=baseline_acc, color='r', linestyle='--', label=f'All Features ({baseline_acc:.2%})')
    
    ax.set_ylabel('Top-1 Accuracy')
    ax.set_title('Feature Ablation Study: Impact of Feature Families')
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.legend()
    
    fig.tight_layout()
    plot_path = "artifacts/ablation_study_plot.png"
    plt.savefig(plot_path)
    logging.info(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    main()
