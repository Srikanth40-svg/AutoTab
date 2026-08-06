"""
demo.py
=======
End-to-end inference demo showcasing all AutoTab capabilities:
- Multi-metric prediction
- Top-K ranking with configurable objectives
- Uncertainty estimation
- Case-based reasoning
- Explainability
"""

import os
import pandas as pd
import numpy as np
from autotab.pipeline.inference import AutoTabService

def main():
    print("=" * 60)
    print("AutoTab Research-Grade Inference Demo")
    print("=" * 60)

    # 1. Create a dummy dataset to run inference on
    print("\n[1/2] Creating a sample tabular dataset (sample_dataset.csv)...")
    np.random.seed(42)
    df = pd.DataFrame({
        "age": np.random.randint(18, 65, size=500),
        "income": np.random.normal(50000, 15000, size=500),
        "category": np.random.choice(["A", "B", "C"], size=500),
        "purchased": np.random.choice([0, 1], size=500)  # Target
    })
    df.to_csv("sample_dataset.csv", index=False)

    # 2. Run Inference Pipeline
    print("\n[2/2] Running Inference Pipeline...")
    try:
        meta_csv = "artifacts/real_meta_dataset.csv"
        service = AutoTabService(
            "artifacts/meta_learner.pkl",
            meta_dataset_path=meta_csv if os.path.exists(meta_csv) else None
        )
        result = service.process(
            csv_path="sample_dataset.csv",
            target_col="purchased",
            dataset_name="Customer Data",
            objective="MAX_F1"
        )

        print("\n" + "=" * 60)
        print("AUTOTAB RECOMMENDATION RESULTS")
        print("=" * 60)
        print(f"Dataset         : {result.dataset_name}")
        print(f"Shape           : {result.n_samples} rows, {result.n_features} features")
        print(f"Objective       : {result.objective_used}")
        print(f"Recommended     : ** {result.best_algorithm} **")
        print(f"Confidence      : {result.confidence:.4f}")

        # Top-K Ranking
        print("\n[Top-3 Algorithm Ranking]")
        for i, (algo, score) in enumerate(result.top_k_ranking):
            print(f"  {i+1}. {algo} (Expected F1: {score:.4f})")

        # Multi-metric predictions for the best algorithm
        if result.best_algorithm in result.predicted_metrics:
            metrics = result.predicted_metrics[result.best_algorithm]
            print(f"\n[Predicted Metrics for {result.best_algorithm}]")
            for metric, value in sorted(metrics.items()):
                print(f"  {metric:>25s}: {value:.4f}")

        # Uncertainty
        if result.uncertainty is not None:
            print("\n[Uncertainty Estimation]")
            unc = result.uncertainty
            print(f"  Prediction     : {unc.prediction:.4f}")
            print(f"  Std Dev        : {unc.std:.4f}")
            print(f"  95% CI         : [{unc.ci_lower:.4f}, {unc.ci_upper:.4f}]")
            print(f"  Confidence     : {unc.confidence:.4f}")

        # Case-Based Reasoning
        if result.similar_cases:
            print("\n[Similar Historical Datasets]")
            for case in result.similar_cases:
                print(f"  {case.dataset_name}: "
                      f"similarity={case.similarity_score:.3f}, "
                      f"best={case.best_algorithm}, "
                      f"f1={case.best_f1:.4f}")

        # Explanation
        print("\n" + "-" * 60)
        print("EXPLANATION:")
        print(result.nlp_explanation)
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERROR] Failed to run inference: {e}")
        import traceback
        traceback.print_exc()
        print("\nDid you run 'python run_real_benchmarks.py' first to train the Meta-Learner?")

if __name__ == "__main__":
    main()
