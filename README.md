# AutoTab — Meta-Learning for Automatic Model Recommendation on Tabular Datasets

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **AutoTab is NOT an AutoML tool.**  
> It learns *which* algorithm is best for a dataset — not *how* to tune it.

---

## What is AutoTab?

AutoTab uses **meta-learning** to recommend the most suitable ML algorithm for any tabular dataset. Given a new dataset, it:

1. **Analyses** the dataset and extracts meaningful *meta-features* (statistical, information-theoretic, and landmarking features).
2. **Predicts** the most suitable algorithm from a set of 8 candidates using a trained meta-learner.
3. **Explains** why that algorithm was selected, using SHAP values on the meta-learner itself.
4. **Optionally trains** the recommended model on the full dataset.

---

## Candidate Algorithms

| Algorithm           | Library      | Strengths                          |
|---------------------|--------------|------------------------------------|
| XGBoost             | xgboost      | Robust, fast gradient boosting     |
| CatBoost            | catboost     | Native categorical support         |
| LightGBM            | lightgbm     | Speed on large datasets            |
| Random Forest       | sklearn      | Stable, interpretable ensembles    |
| Extra Trees         | sklearn      | Randomised, low-variance ensembles |
| Logistic Regression | sklearn      | Fast linear baseline               |
| MLP                 | sklearn      | Neural network                     |
| TabPFN              | tabpfn       | Transformer prior-fitted network   |

---

## Project Structure

```
autotab/
├── config/                    # All YAML configuration (no hardcoding in code)
│   ├── datasets.yaml          # Dataset registry (OpenML / UCI IDs)
│   ├── algorithms.yaml        # Candidate algorithm definitions
│   └── meta_learner.yaml      # Meta-learner and paths config
│
├── autotab/                   # Main Python package
│   ├── constants.py           # Project-wide constants
│   ├── data/                  # Dataset loading & preprocessing
│   │   ├── base.py            # Abstract DatasetLoader + DatasetInfo
│   │   ├── openml_loader.py   # OpenML-specific loader
│   │   └── registry.py       # Maps config entries → loader instances
│   │
│   ├── meta_features/         # Meta-feature extraction
│   │   ├── base.py            # Abstract MetaFeatureExtractor
│   │   ├── statistical.py     # Statistical meta-features
│   │   ├── information.py     # Information-theoretic meta-features
│   │   ├── landmarking.py     # Landmarking meta-features (fast proxies)
│   │   └── extractor.py       # CompositeExtractor (orchestrator)
│   │
│   ├── benchmark/             # Ground-truth collection
│   │   ├── base.py            # Abstract AlgorithmRunner
│   │   ├── runners.py         # Concrete runners for each candidate
│   │   ├── evaluator.py       # Cross-validation evaluator
│   │   └── result.py          # BenchmarkResult dataclass
│   │
│   ├── meta_learner/          # Meta-learning model
│   │   ├── base.py            # Abstract MetaLearner
│   │   ├── rf_meta_learner.py # RandomForest-based implementation
│   │   └── explainer.py       # SHAP-based recommendation explainer
│   │
│   ├── pipeline/              # End-to-end orchestration
│   │   ├── training_pipeline.py   # Offline: build meta-dataset + train
│   │   └── inference_pipeline.py  # Online: extract → predict → explain
│   │
│   └── utils/                 # Shared utilities
│       ├── config.py          # YAML loader → typed dataclasses
│       ├── logging_setup.py   # Centralised Rich logging
│       └── io.py              # joblib / CSV / JSON helpers
│
├── scripts/                   # CLI entry-points
│   ├── build_meta_dataset.py  # Step 1: run benchmark, collect meta-features
│   ├── train_meta_learner.py  # Step 2: train meta-learner on meta-dataset
│   └── recommend.py           # Step 3: recommend algorithm for a CSV file
│
├── tests/                     # Unit + integration tests
│   ├── test_meta_features.py
│   ├── test_benchmark.py
│   └── test_meta_learner.py
│
├── artifacts/                 # Runtime outputs (git-ignored)
│   ├── meta_dataset.csv       # Built by Step 1
│   ├── meta_learner.joblib    # Built by Step 2
│   ├── benchmark_cache/       # Per-dataset CV score cache
│   └── logs/                  # Run logs
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── requirements.txt
├── pyproject.toml
└── README.md                  ← you are here
```

---

## Quickstart

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Build the meta-dataset (runs benchmarks on 30 OpenML datasets)

```bash
python scripts/build_meta_dataset.py
```

### 3. Train the meta-learner

```bash
python scripts/train_meta_learner.py
```

### 4. Get a recommendation for your CSV

```bash
python scripts/recommend.py --csv path/to/your/dataset.csv --target target_column
```

---

## Architecture

### Data Flow

```
[OpenML / UCI]
      │
      ▼
[DatasetLoader]  ──────────────────────────────────┐
      │                                             │
      ▼                                             ▼
[MetaFeatureExtractor]                   [BenchmarkEvaluator]
  statistical features                   5-fold CV per algorithm
  information-theoretic features                   │
  landmarking features                             ▼
      │                                    [BenchmarkResult]
      └───────────────────┬────────────────────────┘
                          ▼
                  [Meta-Dataset Row]
              (features + best_algorithm)

              [Meta-Dataset] (N × F+1)
                          │
                          ▼
                [MetaLearner.fit()]
                          │
              ── inference time ──
                          │
               [New CSV] → [MetaFeatureExtractor]
                          │
                [MetaLearner.predict()]
                          │
              [Recommendation + SHAP explanation]
```

### Meta-Feature Groups

| Group                  | # Features | Cost   | Examples                                    |
|------------------------|-----------|--------|---------------------------------------------|
| Statistical            | ~25        | Fast   | n_samples, class_imbalance, skewness        |
| Information-Theoretic  | 6          | Medium | class_entropy, mean_MI, normalized_MI       |
| Landmarking            | 8          | Slow   | dt1_acc, nb_acc, 1nn_acc, lda_acc          |

---

## Configuration

Everything is controlled from `config/`. No magic strings in Python code.

| File                        | Controls                                              |
|-----------------------------|-------------------------------------------------------|
| `config/datasets.yaml`      | Which datasets to benchmark (source, id, task)        |
| `config/algorithms.yaml`    | Candidate algorithms and their fixed hyperparameters  |
| `config/meta_learner.yaml`  | Meta-learner type, params, metric, CV folds, paths    |

---

## Design Principles

- **SOLID**: Single responsibility per module, open for extension.
- **No hardcoding**: All tunables live in `config/` YAML files.
- **Pathlib everywhere**: No `os.path`, always `pathlib.Path`.
- **Dataclasses**: Structured data uses `@dataclass` with type hints.
- **Logging**: Every module uses `logging`, never `print`.
- **Error isolation**: One failing algorithm/extractor never crashes the pipeline.
- **Caching**: Benchmark results cached to avoid redundant CV runs.

---

## Environment Variables

| Variable              | Default | Description                  |
|-----------------------|---------|------------------------------|
| `AUTOTAB_LOG_LEVEL`   | `INFO`  | Logging verbosity             |

---

## License

MIT
