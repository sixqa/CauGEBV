"""
Low-density SNP panel module for CauGEBV.
"""

from .select_panel import (
    PanelSelectionConfig,
    SNPPanel,
    select_snp_panel,
    recommend_panel_size,
)
from .evaluate_panel import (
    PanelBenchmarkConfig,
    PanelBenchmarkResult,
    evaluate_panel_on_replicate,
    run_panel_benchmark,
    run_panel_benchmark_from_config,
)

__all__ = [
    "PanelSelectionConfig",
    "SNPPanel",
    "select_snp_panel",
    "recommend_panel_size",
    "PanelBenchmarkConfig",
    "PanelBenchmarkResult",
    "evaluate_panel_on_replicate",
    "run_panel_benchmark",
    "run_panel_benchmark_from_config",
]
