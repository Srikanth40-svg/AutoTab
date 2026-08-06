"""
run_real_benchmarks.py
======================
Script to benchmark standard ML algorithms against real datasets from OpenML,
build the meta-dataset, and train the true Meta-Learner.

Warning: This may take several hours to run depending on your CPU.
"""

import os
import logging
from pathlib import Path

from autotab.data.openml_loader import OpenMLLoader
from autotab.meta_features.extractor import build_default_extractor
from autotab.models.wrappers import (
    RandomForestWrapper, XGBoostWrapper, LightGBMWrapper, 
    CatBoostWrapper, LogisticRegressionWrapper, MLPWrapper, ExtraTreesWrapper
)
from autotab.benchmark.evaluator import BenchmarkEvaluator
from autotab.benchmark.database import BenchmarkDatabase
from autotab.pipeline.meta_dataset import MetaDatasetGenerator
from autotab.meta_learner.model import AlgorithmRecommender
from joblib import Memory
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

# Set up caching for datasets and meta-features
memory = Memory(location="artifacts/cache", verbose=0)

@memory.cache
def load_dataset_cached(openml_id: int, name: str):
    loader = OpenMLLoader(dataset_id=openml_id, name=name)
    return loader.load()

@memory.cache
def extract_meta_features_cached(extractor, dataset):
    return extractor.extract(dataset)


def main():
    print("=" * 60)
    print("AutoTab Real Benchmark Suite")
    print("=" * 60)
    
    # 1. Setup the Candidate Models
    wrappers = {
        "RandomForest": RandomForestWrapper,
        "ExtraTrees": ExtraTreesWrapper,
        "XGBoost": XGBoostWrapper,
        "LightGBM": LightGBMWrapper,
        "CatBoost": CatBoostWrapper,
        "LogisticRegression": LogisticRegressionWrapper,
        "MLP": MLPWrapper
    }
    
    # 2. Setup Database and Extractors
    db_path = Path("artifacts/benchmark_db")
    db = BenchmarkDatabase(str(db_path))
    evaluator = BenchmarkEvaluator(cv_folds=5)  # 5-fold Cross-Validation
    extractor = build_default_extractor()
    
    # 3. Famous OpenML Classification Datasets (Dynamically collected 150 Datasets)
    from scripts.collect_datasets import collect_openml_datasets
    dataset_ids = collect_openml_datasets(target_count=200)
    
    print(f"\n[Phase 1] Benchmarking {len(dataset_ids)} Real Datasets")
    
    # Progress tracking for checkpointing and resuming seamlessly
    for openml_id in tqdm(dataset_ids, desc="Benchmarking Datasets"):
        name = f"OpenML_{openml_id}"
        if name in db.benchmarks:
            log.info(f"Skipping {name} (Already benchmarked)")
            continue
            
        log.info(f"\n---> Benchmarking {name} (OpenML ID: {openml_id})...")
        try:
            # Load dataset from OpenML
            dataset = load_dataset_cached(openml_id, name)
            
            # Extract Meta-Features
            log.info(f"Extracting meta-features for {name}...")
            meta_features = extract_meta_features_cached(extractor, dataset)
            
            # Run Evaluation across all models
            log.info(f"Running 5-Fold Cross Validation for {len(wrappers)} models on {name}...")
            result = evaluator.evaluate(dataset, wrappers)
            
            # Save to Benchmark Database (Checkpointing)
            db.add_result(name, meta_features, result)
            log.info(f"Successfully benchmarked {name}. Best Algorithm: {result.best_algorithm}")
            
        except Exception as e:
            log.error(f"Failed to benchmark {name}: {e}")
            
    # 4. Generate Meta-Dataset
    print("\n[Phase 2] Generating Meta-Dataset from Benchmarks")
    generator = MetaDatasetGenerator(db)
    meta_df = generator.generate()
    meta_csv_path = "artifacts/real_meta_dataset.csv"
    meta_df.to_csv(meta_csv_path, index=False)
    print(f"Saved real meta-dataset with {len(meta_df)} rows to {meta_csv_path}")
    
    # 5. Train the Meta-Learner
    print("\n[Phase 3] Training AlgorithmRecommender on Real Data")
    # We only want to train on the actual meta-features, not dataset names, confidence, or benchmark metrics
    feature_cols = [c for c in meta_df.columns if c.startswith(("basic_", "stat_", "quality_", "land_"))]
    
    recommender = AlgorithmRecommender(model_path="artifacts/meta_learner.pkl")
    recommender.train(meta_df, feature_cols)
    
    print("\nReal Meta-Learner Multi-Metric Regressor trained successfully!")
    
    # 6. Generate Explainability Report
    print("\n[Phase 4] Generating Explainability Report")
    try:
        from autotab.meta_learner.report_generator import ExplainabilityReportGenerator
        report_gen = ExplainabilityReportGenerator(output_dir="artifacts/reports")
        report_path = report_gen.generate(recommender, meta_df, feature_cols)
        print(f"Explainability report saved to: {report_path}")
    except Exception as e:
        print(f"Report generation failed (non-critical): {e}")
    
    print("\nYou can now run:")
    print("  python scripts/evaluate_meta_learner.py   (LOOCV evaluation)")
    print("  python demo.py                            (inference demo)")
    print("  mlflow ui                                 (experiment dashboard)")

if __name__ == "__main__":
    main()
