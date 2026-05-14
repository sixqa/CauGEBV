"""
Report generation module for CauGEBV.
"""

from .summarizer import (
    ReportInput,
    ReportSummary,
    load_model_results,
    load_benchmark_results,
    load_panel_results,
    summarize_candidate_ranking,
    summarize_benchmark_by_model,
    summarize_panel_results,
    collect_report_summary,
)

# Plots require matplotlib — imported lazily to avoid hard dependency
def __getattr__(name):
    if name in ("plot_model_comparison", "plot_panel_accuracy_curve",
                 "plot_candidate_ranking", "plot_runtime_comparison"):
        from . import plots as _plots
        return getattr(_plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from .markdown_report import (
    MarkdownReportConfig,
    generate_markdown_report,
    generate_collaborator_notes,
)

__all__ = [
    "ReportInput",
    "ReportSummary",
    "load_model_results",
    "load_benchmark_results",
    "load_panel_results",
    "summarize_candidate_ranking",
    "summarize_benchmark_by_model",
    "summarize_panel_results",
    "collect_report_summary",
    "plot_model_comparison",
    "plot_panel_accuracy_curve",
    "plot_candidate_ranking",
    "plot_runtime_comparison",
    "MarkdownReportConfig",
    "generate_markdown_report",
    "generate_collaborator_notes",
]
