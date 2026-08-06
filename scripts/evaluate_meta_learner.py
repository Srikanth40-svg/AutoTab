"""
evaluate_meta_learner.py
========================
Performs rigorous Leave-One-Dataset-Out (LODO) cross-validation on the meta-dataset
to compare multiple meta-learner architectures AND baseline recommenders.
Logs experiments to MLflow.

Evaluation metrics: Top-1, Top-2, Top-3 Accuracy, NDCG@3, NDCG@5, MRR
"""

import os
import time
import logging
import math
import pandas as pd
import numpy as np
import mlflow
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr, kendalltau
import joblib
from typing import Dict, Any, List, Optional, Tuple

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")


# ============================================================
# Ranking Metrics (Improvement 8)
# ============================================================

def compute_ndcg(true_best_list: List[str], pred_ranking: List[str], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain at k.

    true_best_list: list of acceptable ground-truth best algorithms (handles ties)
    pred_ranking: predicted ranking of algorithms
    """
    dcg = 0.0
    for i, algo in enumerate(pred_ranking[:k]):
        relevance = 1.0 if algo in true_best_list else 0.0
        dcg += relevance / math.log2(i + 2)  # i+2 because log2(1)=0

    # Ideal DCG: all relevant items ranked first
    n_relevant = min(len(true_best_list), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(true_best_list: List[str], pred_ranking: List[str]) -> float:
    """Compute Mean Reciprocal Rank.

    Returns 1/rank of the first correct prediction, or 0 if none found.
    """
    for i, algo in enumerate(pred_ranking):
        if algo in true_best_list:
            return 1.0 / (i + 1)
    return 0.0


# ============================================================
# Multi-Regressor Meta-Learner Wrapper
# ============================================================

class MultiRegressorMetaLearner:
    """Wrapper to train N regressors (one per algorithm) given a base estimator."""
    def __init__(self, base_estimator_class, **kwargs):
        self.base_estimator_class = base_estimator_class
        self.kwargs = kwargs
        self.models = {}
        self.algorithms = []

    def fit(self, X: pd.DataFrame, y_dict: Dict[str, pd.Series]):
        self.algorithms = list(y_dict.keys())
        self.models = {}
        for algo in self.algorithms:
            y = y_dict[algo].fillna(0.0)

            if self.base_estimator_class == MLPRegressor:
                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("scaler", StandardScaler()),
                    ("mlp", MLPRegressor(**self.kwargs))
                ])
            else:
                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("estimator", self.base_estimator_class(**self.kwargs))
                ])

            model.fit(X.values, y.values)
            self.models[algo] = model

    def predict_ranking(self, X_row: pd.DataFrame) -> Tuple[List[str], Dict[str, float]]:
        predicted_scores = {}
        for algo, model in self.models.items():
            predicted_scores[algo] = float(model.predict(X_row.values)[0])
        ranked = sorted(predicted_scores.items(), key=lambda x: x[1], reverse=True)
        return [a for a, s in ranked], predicted_scores


# ============================================================
# Baseline Recommender Wrappers (Improvement 7)
# ============================================================

class BaselineEvaluator:
    """Evaluates baseline recommenders against the meta-dataset."""

    @staticmethod
    def evaluate_baselines(meta_df: pd.DataFrame, feature_cols: List[str],
                           score_cols: List[str], algorithms: List[str]):
        """Run LOOCV for all baseline recommenders."""
        try:
            from autotab.meta_learner.baselines import (
                AlwaysRandomForest, AlwaysXGBoost, MajorityWinner, RuleBasedRecommender
            )
        except ImportError:
            logging.warning("Baseline recommenders not available. Skipping.")
            return

        total = len(meta_df)

        baselines = {
            "AlwaysRandomForest": AlwaysRandomForest(),
            "AlwaysXGBoost": AlwaysXGBoost(),
            "RuleBased": RuleBasedRecommender(),
        }

        for baseline_name, baseline in baselines.items():
            with mlflow.start_run(run_name=f"Baseline_{baseline_name}"):
                top1_hits = 0
                mrr_sum = 0.0

                for i in range(total):
                    test_row = meta_df.iloc[[i]]

                    if "tied_winners" in test_row.columns:
                        tw = test_row["tied_winners"].values[0]
                        true_best_list = eval(tw) if isinstance(tw, str) else tw
                    else:
                        true_best_list = [test_row["best_algorithm"].values[0]]

                    # Build meta-feature dict from the row
                    mf = {col: float(test_row[col].values[0]) for col in feature_cols}
                    predicted_algo, _ = baseline.recommend(mf)

                    if predicted_algo in true_best_list:
                        top1_hits += 1

                    # MRR: baseline only gives 1 prediction so rank is 1 if correct, else 0
                    mrr_sum += 1.0 if predicted_algo in true_best_list else 0.0

                top1_acc = top1_hits / total
                mrr = mrr_sum / total

                logging.info(f"[Baseline {baseline_name}] Top-1: {top1_acc:.2%}, MRR: {mrr:.4f}")

                mlflow.log_param("meta_learner", f"Baseline_{baseline_name}")
                mlflow.log_metric("top1_accuracy", top1_acc)
                mlflow.log_metric("mrr", mrr)

        # MajorityWinner requires per-fold training
        with mlflow.start_run(run_name="Baseline_MajorityWinner"):
            top1_hits = 0
            for i in range(total):
                test_row = meta_df.iloc[[i]]
                train_df = meta_df.drop(index=i)

                if "tied_winners" in test_row.columns:
                    tw = test_row["tied_winners"].values[0]
                    true_best_list = eval(tw) if isinstance(tw, str) else tw
                else:
                    true_best_list = [test_row["best_algorithm"].values[0]]

                majority = MajorityWinner(train_df["best_algorithm"].tolist())
                mf = {col: float(test_row[col].values[0]) for col in feature_cols}
                predicted_algo, _ = majority.recommend(mf)

                if predicted_algo in true_best_list:
                    top1_hits += 1

            top1_acc = top1_hits / total
            logging.info(f"[Baseline MajorityWinner] Top-1: {top1_acc:.2%}")
            mlflow.log_param("meta_learner", "Baseline_MajorityWinner")
            mlflow.log_metric("top1_accuracy", top1_acc)


# ============================================================
# Main Evaluation
# ============================================================

def evaluate_meta_learners():
    meta_df_path = "artifacts/real_meta_dataset.csv"
    if not os.path.exists(meta_df_path):
        logging.error(f"Meta-dataset not found at {meta_df_path}. Run benchmark script first.")
        return

    meta_df = pd.read_csv(meta_df_path)

    # Identify feature and score columns
    feature_cols = [c for c in meta_df.columns if c.startswith(("basic_", "stat_", "quality_", "land_"))]
    score_cols = [c for c in meta_df.columns if c.startswith("score_")]
    algorithms = [c.replace("score_", "") for c in score_cols]

    if len(meta_df) < 5:
        logging.error("Not enough datasets for LOOCV. Need at least 5.")
        return

    candidate_learners = {
        "RandomForest": (RandomForestRegressor, {"n_estimators": 100, "random_state": 42}),
        "ExtraTrees": (ExtraTreesRegressor, {"n_estimators": 100, "random_state": 42}),
        "XGBoost": (XGBRegressor, {"n_estimators": 100, "random_state": 42, "verbosity": 0}),
        "LightGBM": (LGBMRegressor, {"n_estimators": 100, "random_state": 42, "verbose": -1}),
        "MLP": (MLPRegressor, {"hidden_layer_sizes": (64, 32), "max_iter": 500, "random_state": 42}),
        "HistGradientBoosting": (HistGradientBoostingRegressor, {"random_state": 42})
    }
    
    if CatBoostRegressor is not None:
        candidate_learners["CatBoost"] = (CatBoostRegressor, {"iterations": 100, "random_seed": 42, "verbose": 0})

    mlflow.set_experiment("AutoTab_MetaLearner_Evaluation")
    
    best_top1 = -1.0
    best_model_name = ""
    best_model = None

    for learner_name, (estimator_cls, kwargs) in candidate_learners.items():
        with mlflow.start_run(run_name=f"LOOCV_{learner_name}"):
            logging.info(f"Evaluating Meta-Learner: {learner_name}")

            top1_hits = 0
            top2_hits = 0
            top3_hits = 0
            ndcg3_sum = 0.0
            ndcg5_sum = 0.0
            mrr_sum = 0.0
            spearman_sum = 0.0
            kendall_sum = 0.0
            mae_sum = 0.0
            rmse_sum = 0.0
            total = len(meta_df)

            t0 = time.perf_counter()

            for i in range(total):
                # Leave One Out Split
                test_row = meta_df.iloc[[i]]
                train_df = meta_df.drop(index=i)

                X_train = train_df[feature_cols]
                X_test = test_row[feature_cols]

                y_train_dict = {algo: train_df[f"score_{algo}"] for algo in algorithms}

                # Ground truth
                if "tied_winners" in test_row.columns:
                    tw = test_row["tied_winners"].values[0]
                    true_best_list = eval(tw) if isinstance(tw, str) else tw
                else:
                    true_best_list = [test_row["best_algorithm"].values[0]]

                # Train Model
                meta_model = MultiRegressorMetaLearner(estimator_cls, **kwargs)
                meta_model.fit(X_train, y_train_dict)

                # Predict
                pred_ranking, pred_scores = meta_model.predict_ranking(X_test)

                # Top-K accuracy
                if pred_ranking[0] in true_best_list:
                    top1_hits += 1
                if any(p in true_best_list for p in pred_ranking[:2]):
                    top2_hits += 1
                if any(p in true_best_list for p in pred_ranking[:3]):
                    top3_hits += 1

                # Ranking metrics
                ndcg3_sum += compute_ndcg(true_best_list, pred_ranking, 3)
                ndcg5_sum += compute_ndcg(true_best_list, pred_ranking, 5)
                mrr_sum += compute_mrr(true_best_list, pred_ranking)
                
                # Correlation and Error metrics
                true_scores = [test_row[f"score_{a}"].values[0] for a in algorithms]
                predicted_scores_list = [pred_scores[a] for a in algorithms]
                
                # Filter out NaNs for correlation and error metrics
                valid_pairs = [(t, p) for t, p in zip(true_scores, predicted_scores_list) if not np.isnan(t)]
                if valid_pairs:
                    t_valid, p_valid = zip(*valid_pairs)
                    sp_corr, _ = spearmanr(t_valid, p_valid)
                    kd_corr, _ = kendalltau(t_valid, p_valid)
                    spearman_sum += sp_corr if not np.isnan(sp_corr) else 0.0
                    kendall_sum += kd_corr if not np.isnan(kd_corr) else 0.0
                    
                    mae_sum += mean_absolute_error(t_valid, p_valid)
                    rmse_sum += np.sqrt(mean_squared_error(t_valid, p_valid))

            t1 = time.perf_counter()
            train_eval_time = t1 - t0

            top1_acc = top1_hits / total
            top2_acc = top2_hits / total
            top3_acc = top3_hits / total
            ndcg3 = ndcg3_sum / total
            ndcg5 = ndcg5_sum / total
            mrr = mrr_sum / total
            avg_spearman = spearman_sum / total
            avg_kendall = kendall_sum / total
            avg_mae = mae_sum / total
            avg_rmse = rmse_sum / total

            logging.info(
                f"[{learner_name}] Top-1: {top1_acc:.2%}, Top-2: {top2_acc:.2%}, "
                f"Top-3: {top3_acc:.2%}, NDCG@3: {ndcg3:.4f}, NDCG@5: {ndcg5:.4f}, "
                f"MRR: {mrr:.4f}, Spearman: {avg_spearman:.4f}, Kendall: {avg_kendall:.4f}, "
                f"MAE: {avg_mae:.4f}, RMSE: {avg_rmse:.4f}"
            )

            mlflow.log_params(kwargs)
            mlflow.log_param("meta_learner", learner_name)
            mlflow.log_metric("top1_accuracy", top1_acc)
            mlflow.log_metric("top2_accuracy", top2_acc)
            mlflow.log_metric("top3_accuracy", top3_acc)
            mlflow.log_metric("ndcg_at_3", ndcg3)
            mlflow.log_metric("ndcg_at_5", ndcg5)
            mlflow.log_metric("mrr", mrr)
            mlflow.log_metric("spearman_corr", avg_spearman)
            mlflow.log_metric("kendall_tau", avg_kendall)
            mlflow.log_metric("mae", avg_mae)
            mlflow.log_metric("rmse", avg_rmse)
            mlflow.log_metric("loocv_time_seconds", train_eval_time)
            
            if top1_acc > best_top1:
                best_top1 = top1_acc
                best_model_name = learner_name
                best_model = meta_model

    if best_model is not None:
        os.makedirs("artifacts", exist_ok=True)
        model_path = os.path.join("artifacts", "best_meta_learner.pkl")
        joblib.dump(best_model, model_path)
        logging.info(f"Saved best meta-learner ({best_model_name}) to {model_path} with Top-1: {best_top1:.2%}")

    # Evaluate baselines
    logging.info("Evaluating Baseline Recommenders...")
    BaselineEvaluator.evaluate_baselines(meta_df, feature_cols, score_cols, algorithms)


if __name__ == "__main__":
    evaluate_meta_learners()
