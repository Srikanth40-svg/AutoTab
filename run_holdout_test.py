"""
run_holdout_test.py
===================
Tests the trained AlgorithmRecommender on 5 unseen OpenML datasets.
It predicts the best algorithm using meta-features, then runs the actual
cross-validation benchmark to find the true best algorithm, and compares them.
"""

import logging
import warnings

from autotab.data.openml_loader import OpenMLLoader
from autotab.meta_features.extractor import build_default_extractor
from autotab.models.wrappers import (
    RandomForestWrapper, XGBoostWrapper, LightGBMWrapper, 
    CatBoostWrapper, LogisticRegressionWrapper, MLPWrapper, ExtraTreesWrapper
)
from autotab.benchmark.evaluator import BenchmarkEvaluator
from autotab.meta_learner.model import AlgorithmRecommender

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

def main():
    print("=" * 60)
    print("AutoTab Holdout Test")
    print("=" * 60)
    
    from scripts.collect_datasets import collect_openml_datasets
    
    # Get 280 datasets total. 
    # run_real_benchmarks.py uses the first 200. We will use the remaining 80 for holdout testing.
    all_dataset_ids = collect_openml_datasets(target_count=280)
    holdout_ids = all_dataset_ids[200:280]
    
    extractor = build_default_extractor()
    evaluator = BenchmarkEvaluator(cv_folds=5)
    recommender = AlgorithmRecommender("artifacts/meta_learner.pkl")
    
    # Ensure recommender is loaded
    try:
        recommender.load()
    except Exception as e:
        print("Meta-Learner model not found. Run 'python run_real_benchmarks.py' first.")
        return

    wrappers = {
        "RandomForest": RandomForestWrapper,
        "ExtraTrees": ExtraTreesWrapper,
        "XGBoost": XGBoostWrapper,
        "LightGBM": LightGBMWrapper,
        "CatBoost": CatBoostWrapper,
        "LogisticRegression": LogisticRegressionWrapper,
        "MLP": MLPWrapper
    }
    
    correct_predictions = 0
    total = len(holdout_ids)
    
    for openml_id in holdout_ids:
        name = f"OpenML_{openml_id}"
        print(f"\n---> Testing on Unseen Dataset: {name}")
        
        try:
            # 1. Load Dataset
            loader = OpenMLLoader(dataset_id=openml_id, name=name)
            dataset = loader.load()
            
            # 2. Extract Meta-Features
            print("     Extracting meta-features...")
            meta_features = extractor.extract(dataset)
            
            # 3. Predict Best Algorithm
            predicted_algo, conf = recommender.recommend(meta_features)
            print(f"     AutoTab Prediction: {predicted_algo} (Confidence: {conf:.2f})")
            
            # 4. Find True Best Algorithm via Cross-Validation
            print("     Running full 5-Fold Cross Validation to find the Truth...")
            result = evaluator.evaluate(dataset, wrappers)
            
            # Get the top 3 actual algorithms for partial credit analysis
            ranked = result.ranked_algorithms()
            true_best = ranked[0][0]
            true_second = ranked[1][0] if len(ranked) > 1 else None
            true_third = ranked[2][0] if len(ranked) > 2 else None
            
            # Get the predicted algorithm's true score
            pred_score = next((score for a, score in ranked if a == predicted_algo), 0.0)
            true_best_score = ranked[0][1]
            diff = true_best_score - pred_score
            
            print(f"     Ground Truth Best : {true_best} (Score: {true_best_score:.4f})")
            print(f"     Predicted {predicted_algo}  : (Score: {pred_score:.4f}) -> Gap: {diff:.4f}")
            
            if predicted_algo == true_best:
                print("     ✅ EXACT MATCH!")
                correct_predictions += 1
            elif predicted_algo in [true_second, true_third]:
                print(f"     ⚠️ CLOSE! {predicted_algo} was in the Top 3.")
            else:
                print(f"     ❌ MISS! {predicted_algo} was ranked poorly.")
                
        except Exception as e:
            print(f"     Failed processing {name}: {e}")
            total -= 1
            
    if total > 0:
        accuracy = (correct_predictions / total) * 100
        print("\n" + "=" * 60)
        print(f"Final Holdout Accuracy: {correct_predictions}/{total} Exact Top-1 Matches ({accuracy:.1f}%)")
        print("Note: Exact Top-1 match is a very strict metric. Look at the 'Gap' to see how much performance was actually lost.")
        print("=" * 60)

if __name__ == "__main__":
    main()
