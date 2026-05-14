"""
Report figure generation for CauGEBV.

Uses matplotlib to generate model comparison, panel accuracy,
candidate ranking, and runtime comparison figures.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt


def _setup_figure():
    """Create a new figure with default sizing."""
    fig, ax = plt.subplots(figsize=(8, 5))
    return fig, ax


def _save_figure(fig, output_path: str | Path) -> Path:
    """Save figure to disk and close."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(
    summary_by_model: pd.DataFrame,
    output_path: str | Path,
    metric: str = "mean_Pearson_r",
) -> Path:
    """Bar chart comparing models on a metric.

    Args:
        summary_by_model: DataFrame with model_name and metric column.
        output_path: Output file path (.pdf recommended).
        metric: Column name for comparison metric.

    Returns:
        Path to saved figure.
    """
    if len(summary_by_model) == 0 or metric not in summary_by_model.columns:
        raise ValueError(f"Metric '{metric}' not found in summary_by_model")

    fig, ax = _setup_figure()
    df = summary_by_model.sort_values(metric)

    models = df["model_name"].tolist()
    values = df[metric].tolist()

    ax.barh(range(len(models)), values)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_xlabel(metric.replace("mean_", "").replace("_", " "))
    ax.set_title("Model Comparison")
    ax.axvline(x=0, color="black", linewidth=0.5)

    return _save_figure(fig, output_path)


def plot_panel_accuracy_curve(
    panel_summary: pd.DataFrame,
    output_path: str | Path,
    metric: str = "Pearson_r",
) -> Path:
    """Line chart of panel accuracy vs panel size, grouped by method.

    Args:
        panel_summary: Panel benchmark DataFrame.
        output_path: Output file path.
        metric: Accuracy metric column.

    Returns:
        Path to saved figure.
    """
    ok = panel_summary[panel_summary["status"] == "OK"] if "status" in panel_summary.columns else panel_summary
    if len(ok) == 0:
        raise ValueError("No successful panel results to plot")

    fig, ax = _setup_figure()
    for method in ok["panel_method"].unique():
        mdata = ok[ok["panel_method"] == method].sort_values("panel_size")
        agg = mdata.groupby("panel_size")[metric].mean()
        ax.plot(agg.index, agg.values, marker="o", label=method)

    ax.set_xlabel("Panel Size")
    ax.set_ylabel(metric)
    ax.set_title("Panel Accuracy vs Size")
    ax.legend()

    return _save_figure(fig, output_path)


def plot_candidate_ranking(
    candidate_ranking: pd.DataFrame,
    output_path: str | Path,
    score_col: str = "prediction",
    top_n: int = 20,
) -> Path:
    """Horizontal bar chart of top candidates' scores.

    Args:
        candidate_ranking: DataFrame with sample_id and score column.
        output_path: Output file path.
        score_col: Column for score values.
        top_n: Number of candidates to display.

    Returns:
        Path to saved figure.
    """
    df = candidate_ranking.head(top_n)
    if score_col not in df.columns:
        for alt in ["CauGEBV", "GEBV", "prediction"]:
            if alt in df.columns:
                score_col = alt
                break

    fig, ax = _setup_figure()
    samples = df["sample_id"].tolist()[::-1]
    scores = df[score_col].tolist()[::-1]

    ax.barh(range(len(samples)), scores)
    ax.set_yticks(range(len(samples)))
    ax.set_yticklabels(samples, fontsize=8)
    ax.set_xlabel(score_col)
    ax.set_title(f"Top {min(top_n, len(df))} Candidates")

    return _save_figure(fig, output_path)


def plot_runtime_comparison(
    summary_by_model: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Bar chart comparing model runtimes.

    Args:
        summary_by_model: DataFrame with model_name and runtime columns.
        output_path: Output file path.

    Returns:
        Path to saved figure.
    """
    rt_col = "mean_runtime_seconds"
    if rt_col not in summary_by_model.columns:
        for alt in ["runtime_seconds", "mean_runtime_seconds"]:
            if alt in summary_by_model.columns:
                rt_col = alt
                break

    if rt_col not in summary_by_model.columns:
        raise ValueError("No runtime column found in summary_by_model")

    fig, ax = _setup_figure()
    df = summary_by_model.sort_values(rt_col)

    models = df["model_name"].tolist()
    times = df[rt_col].tolist()

    ax.barh(range(len(models)), times)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_xlabel("Runtime (seconds)")
    ax.set_title("Model Runtime Comparison")

    return _save_figure(fig, output_path)
