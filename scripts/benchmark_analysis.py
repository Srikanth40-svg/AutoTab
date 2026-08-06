"""
benchmark_analysis.py
=====================
Implements the Friedman Test and Nemenyi Post-hoc Test across the benchmark database.
Generates a Critical Difference (CD) diagram and Pairwise Win-Rate Matrices.
"""
from __future__ import annotations

import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare
from itertools import combinations
import math

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def compute_nemenyi_critical_difference(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    """
    Computes the Nemenyi Critical Difference.
    Approximated q-values for alpha=0.05 for up to 10 models.
    """
    q_values_05 = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164
    }
    q = q_values_05.get(n_models, 3.2) # default to approx if > 10
    cd = q * math.sqrt((n_models * (n_models + 1)) / (6.0 * n_datasets))
    return cd

def plot_critical_difference(avg_ranks: pd.Series, cd: float, output_path: str):
    """
    Plots a Critical Difference (CD) diagram.
    """
    sorted_ranks = avg_ranks.sort_values()
    models = sorted_ranks.index.tolist()
    ranks = sorted_ranks.values
    
    n_models = len(models)
    
    fig, ax = plt.subplots(figsize=(10, 2 + n_models * 0.2))
    
    # Draw horizontal line for ranks
    ax.hlines(0, 1, n_models, color="black", linewidth=2)
    ax.set_xlim(0.5, n_models + 0.5)
    ax.set_ylim(-1, 1)
    
    # Draw ticks
    for i in range(1, n_models + 1):
        ax.vlines(i, -0.1, 0.1, color="black", linewidth=1.5)
        ax.text(i, 0.15, str(i), ha="center", va="bottom")
        
    # Draw model markers and labels
    for i, (model, rank) in enumerate(zip(models, ranks)):
        y_pos = -0.3 - (i % 2) * 0.2
        ax.plot([rank, rank], [0, y_pos], color="red")
        ax.text(rank, y_pos - 0.1, f"{model} ({rank:.2f})", ha="center", va="top", rotation=45)
        
    # Draw CD bar
    ax.plot([1, 1 + cd], [0.8, 0.8], color="blue", linewidth=3)
    ax.text(1 + cd/2, 0.9, f"CD = {cd:.2f}", ha="center", va="bottom", color="blue")
    
    ax.axis("off")
    plt.title("Critical Difference Diagram")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_win_rate_matrix(win_matrix: pd.DataFrame, output_path: str):
    """
    Plots a pairwise win-rate matrix.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(win_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=0, vmax=1)
    plt.title("Pairwise Win-Rate Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def perform_benchmark_analysis(meta_dataset_path: str, output_dir: str):
    if not os.path.exists(meta_dataset_path):
        logging.error(f"Meta-dataset not found at {meta_dataset_path}")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    meta_df = pd.read_csv(meta_dataset_path)
    score_cols = [c for c in meta_df.columns if c.startswith("score_")]
    algorithms = [c.replace("score_", "") for c in score_cols]
    
    n_datasets = len(meta_df)
    n_models = len(algorithms)
    
    # Calculate ranks (1 is best)
    scores_df = meta_df[score_cols].copy()
    scores_df.columns = algorithms
    # Assuming higher score is better
    ranks_df = scores_df.rank(axis=1, method='average', ascending=False)
    
    # 1. Friedman Test
    stat, p_value = friedmanchisquare(*[ranks_df[algo] for algo in algorithms])
    logging.info(f"Friedman Test - Statistic: {stat:.4f}, p-value: {p_value:.4e}")
    
    with open(os.path.join(output_dir, "statistical_test_results.txt"), "w") as f:
        f.write(f"Friedman Test Statistic: {stat:.4f}\n")
        f.write(f"Friedman Test p-value: {p_value:.4e}\n")
        f.write(f"Degrees of freedom: {n_models - 1}\n\n")
        
        if p_value < 0.05:
            f.write("Significant differences found between algorithms (p < 0.05).\n")
            # 2. Nemenyi Post-hoc Test
            cd = compute_nemenyi_critical_difference(n_models, n_datasets)
            f.write(f"Nemenyi Critical Difference (CD) at alpha=0.05: {cd:.4f}\n")
            
            avg_ranks = ranks_df.mean()
            f.write("\nAverage Ranks:\n")
            f.write(avg_ranks.sort_values().to_string())
            f.write("\n")
            
            plot_critical_difference(avg_ranks, cd, os.path.join(output_dir, "cd_diagram.png"))
            logging.info("Generated Critical Difference Diagram.")
        else:
            f.write("No significant differences found between algorithms (p >= 0.05).\n")

    # 3. Pairwise Win-Rate Matrix
    win_matrix = pd.DataFrame(np.zeros((n_models, n_models)), index=algorithms, columns=algorithms)
    
    for i, algo1 in enumerate(algorithms):
        for j, algo2 in enumerate(algorithms):
            if i != j:
                wins = (scores_df[algo1] > scores_df[algo2]).sum()
                ties = (scores_df[algo1] == scores_df[algo2]).sum()
                # Win rate = wins + 0.5 * ties
                win_matrix.loc[algo1, algo2] = (wins + 0.5 * ties) / n_datasets
            else:
                win_matrix.loc[algo1, algo2] = 0.5
                
    plot_win_rate_matrix(win_matrix, os.path.join(output_dir, "win_rate_matrix.png"))
    logging.info("Generated Pairwise Win-Rate Matrix.")

if __name__ == "__main__":
    perform_benchmark_analysis(
        "artifacts/real_meta_dataset.csv",
        "artifacts/benchmark_analysis"
    )
