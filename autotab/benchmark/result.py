"""
autotab.benchmark.result
=========================
``BenchmarkResult`` — the output contract of the benchmark module.

This dataclass contains multi-metric tracking for benchmarked algorithms.

Attributes
----------
dataset_name:
    Human-readable dataset identifier (matches ``DatasetInfo.name``).
primary_metric:
    The main metric used to rank algorithms (e.g. "f1_macro").
metrics:
    ``{algorithm_name: ModelBenchmarkMetrics}`` for all evaluated algos.
errors:
    ``{algorithm_name: error_message}`` for any algorithms that failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelBenchmarkMetrics:
    """Detailed performance metrics for a single algorithm on a dataset."""
    accuracy_mean: float
    accuracy_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    f1_mean: float
    f1_std: float
    roc_auc_mean: float
    roc_auc_std: float
    
    train_time_sec: float
    inference_time_sec: float
    memory_usage_mb: float

    # Generic accessor for the primary sorting metric (e.g. 'f1_mean')
    def get_score(self, metric_name: str) -> float:
        return getattr(self, metric_name, 0.0)


@dataclass(frozen=True)
class BenchmarkResult:
    """Per-dataset cross-validated performance metrics for candidate algorithms."""

    dataset_name: str
    primary_metric: str
    metrics: Dict[str, ModelBenchmarkMetrics]
    errors: Dict[str, str] = field(default_factory=dict)
    
    # Backward compatibility with Phase 1 scores dictionary
    @property
    def scores(self) -> Dict[str, float]:
        """Returns {algorithm: primary_metric_mean}."""
        return {
            algo: m.get_score(self.primary_metric)
            for algo, m in self.metrics.items()
        }

    @property
    def best_algorithm(self) -> Optional[str]:
        """Algorithm with the highest primary metric score."""
        if not self.metrics:
            return None
        return max(self.metrics.keys(), key=lambda k: self.metrics[k].get_score(self.primary_metric))

    @property
    def best_score(self) -> Optional[float]:
        """Best primary metric score achieved."""
        if not self.metrics:
            return None
        best_algo = self.best_algorithm
        return self.metrics[best_algo].get_score(self.primary_metric) if best_algo else None

    def ranked_algorithms(self) -> list[tuple[str, float]]:
        """Return ``(algorithm, score)`` pairs sorted best-first."""
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)

    def __str__(self) -> str:  # pragma: no cover
        ranked = ", ".join(f"{n}={s:.4f}" for n, s in self.ranked_algorithms())
        return (
            f"BenchmarkResult({self.dataset_name!r}, "
            f"best={self.best_algorithm!r}@{self.best_score:.4f}, "
            f"metric={self.primary_metric!r})"
        )
