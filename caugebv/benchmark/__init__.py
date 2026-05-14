"""
Benchmark module for CauGEBV.

Provides cross-validation splitters and benchmark runner.
"""

from .splitters import (
    Split,
    make_random_kfold_splits,
    make_group_holdout_splits,
    make_leave_one_family_out_splits,
    make_population_holdout_splits,
    make_batch_holdout_splits,
    make_pond_holdout_splits,
)
from .runner import (
    BenchmarkConfig,
    BenchmarkResult,
    discover_simulated_replicates,
    load_replicate_dataset,
    run_benchmark,
    run_benchmark_from_config,
)

__all__ = [
    "Split",
    "make_random_kfold_splits",
    "make_group_holdout_splits",
    "make_leave_one_family_out_splits",
    "make_population_holdout_splits",
    "make_batch_holdout_splits",
    "make_pond_holdout_splits",
    "BenchmarkConfig",
    "BenchmarkResult",
    "discover_simulated_replicates",
    "load_replicate_dataset",
    "run_benchmark",
    "run_benchmark_from_config",
]
