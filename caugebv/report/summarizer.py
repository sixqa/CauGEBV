"""
Report summarizer for CauGEBV.

Aggregates model results, benchmark results, and panel evaluation
results into standardized summary tables for reporting.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import pandas as pd


@dataclass
class ReportInput:
    """Input sources for report generation."""

    model_result_dir: Path | None = None
    benchmark_dir: Path | None = None
    panel_dir: Path | None = None
    output_dir: Path = Path("results/reports")
    trait_name: str = "body_weight"
    project_name: str = "CauGEBV"


@dataclass
class ReportSummary:
    """Aggregated report data."""

    model_summary: pd.DataFrame | None = None
    benchmark_summary: pd.DataFrame | None = None
    summary_by_model: pd.DataFrame | None = None
    panel_summary: pd.DataFrame | None = None
    recommended_panels: pd.DataFrame | None = None
    candidate_ranking: pd.DataFrame | None = None
    failed_model_log: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)


def load_model_results(model_result_dir: str | Path) -> pd.DataFrame | None:
    """Load predictions.csv from a model result directory."""
    path = Path(model_result_dir) / "predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_benchmark_results(benchmark_dir: str | Path) -> dict[str, pd.DataFrame | None]:
    """Load all CSVs from a benchmark output directory."""
    bdir = Path(benchmark_dir)
    result = {}
    for fname in [
        "benchmark_summary.csv", "summary_by_model.csv",
        "summary_by_scenario.csv", "summary_by_split.csv",
        "failed_model_log.csv",
    ]:
        fpath = bdir / fname
        result[fname.replace(".csv", "")] = pd.read_csv(fpath) if fpath.exists() else None
    return result


def load_panel_results(panel_dir: str | Path) -> dict[str, pd.DataFrame | None]:
    """Load panel summary and recommended panels from a panel directory."""
    pdir = Path(panel_dir)
    result = {}
    for fname in ["panel_summary.csv", "recommended_panels.csv"]:
        fpath = pdir / fname
        result[fname.replace(".csv", "")] = pd.read_csv(fpath) if fpath.exists() else None
    return result


def summarize_candidate_ranking(
    predictions: pd.DataFrame,
    top_n: int = 20,
    score_col: str = "prediction",
) -> pd.DataFrame:
    """Extract top-N candidates sorted by score descending."""
    if score_col not in predictions.columns:
        # Fall back to common column names
        for alt in ["CauGEBV", "GEBV", "EBV", "trait_value"]:
            if alt in predictions.columns:
                score_col = alt
                break
    df = predictions.sort_values(score_col, ascending=False).head(top_n).copy()
    cols = [c for c in ["sample_id", "rank", "prediction", "CauGEBV", "background_GEBV", "causal_marker_score"] if c in df.columns]
    df["rank"] = range(1, len(df) + 1)
    return df[cols].reset_index(drop=True)


def summarize_benchmark_by_model(benchmark_summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate benchmark results by model and eval_type."""
    if len(benchmark_summary) == 0:
        return pd.DataFrame()
    metric_cols = ["Pearson_r", "Spearman_r", "MSE", "runtime_seconds"]
    avail = [c for c in metric_cols if c in benchmark_summary.columns]
    group_cols = [c for c in ["model_name", "eval_type", "truth_col"] if c in benchmark_summary.columns]
    if not group_cols:
        return pd.DataFrame()
    return benchmark_summary.groupby(group_cols).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in avail},
        **{f"std_{c}": (c, "std") for c in avail if c != "MSE"},
    ).reset_index()


def summarize_panel_results(panel_summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate panel results by method, size, and model."""
    if len(panel_summary) == 0 or panel_summary["status"].eq("OK").sum() == 0:
        return pd.DataFrame()
    ok = panel_summary[panel_summary["status"] == "OK"]
    metric_cols = ["Pearson_r", "Spearman_r", "MSE", "runtime_seconds"]
    avail = [c for c in metric_cols if c in ok.columns]
    group_cols = [c for c in ["panel_method", "panel_size", "prediction_model"] if c in ok.columns]
    if not group_cols:
        return pd.DataFrame()
    return ok.groupby(group_cols).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in avail},
    ).reset_index()


def collect_report_summary(inputs: ReportInput) -> ReportSummary:
    """Collect and aggregate all available report data.

    Args:
        inputs: ReportInput with paths to model, benchmark, and panel directories.

    Returns:
        ReportSummary with aggregated DataFrames and warning list.
    """
    summary = ReportSummary()
    warnings: list[str] = []

    # Model results
    if inputs.model_result_dir and Path(inputs.model_result_dir).exists():
        preds = load_model_results(inputs.model_result_dir)
        if preds is not None and len(preds) > 0:
            summary.model_summary = preds
            score_col = "CauGEBV" if "CauGEBV" in preds.columns else "prediction"
            summary.candidate_ranking = summarize_candidate_ranking(preds, score_col=score_col)
        else:
            warnings.append(f"No predictions.csv in {inputs.model_result_dir}")
    else:
        warnings.append(f"Model result dir not found: {inputs.model_result_dir}")

    # Benchmark results
    if inputs.benchmark_dir and Path(inputs.benchmark_dir).exists():
        bench = load_benchmark_results(inputs.benchmark_dir)
        if bench.get("benchmark_summary") is not None:
            summary.benchmark_summary = bench["benchmark_summary"]
        if bench.get("summary_by_model") is not None:
            summary.summary_by_model = bench["summary_by_model"]
        if bench.get("failed_model_log") is not None:
            summary.failed_model_log = bench["failed_model_log"]
        if summary.benchmark_summary is None:
            warnings.append(f"No benchmark_summary.csv in {inputs.benchmark_dir}")
    else:
        warnings.append(f"Benchmark dir not found: {inputs.benchmark_dir}")

    # Panel results
    if inputs.panel_dir and Path(inputs.panel_dir).exists():
        panel = load_panel_results(inputs.panel_dir)
        if panel.get("panel_summary") is not None:
            summary.panel_summary = panel["panel_summary"]
        if panel.get("recommended_panels") is not None:
            summary.recommended_panels = panel["recommended_panels"]
        if summary.panel_summary is None:
            warnings.append(f"No panel_summary.csv in {inputs.panel_dir}")
    else:
        warnings.append(f"Panel dir not found: {inputs.panel_dir}")

    summary.warnings = warnings
    return summary
