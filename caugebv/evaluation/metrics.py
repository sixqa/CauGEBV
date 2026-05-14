"""
Evaluation metrics for breeding value prediction in CauGEBV.

Provides Pearson/Spearman correlation, MSE, top-k overlap,
bias slope, and a unified evaluate_predictions function.
"""

import numpy as np
import pandas as pd
from scipy import stats


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation coefficient."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 3:
        return np.nan
    r, _ = stats.pearsonr(y_true[mask], y_pred[mask])
    return float(r)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation coefficient."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 3:
        return np.nan
    rho, _ = stats.spearmanr(y_true[mask], y_pred[mask])
    return float(rho)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean((y_true[mask] - y_pred[mask]) ** 2))


def bias_slope(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Bias slope: regression of y_true ~ y_pred. Ideal = 1.0."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 3:
        return np.nan
    slope, _, _, _, _ = stats.linregress(y_pred[mask], y_true[mask])
    return float(slope)


def top_k_overlap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int | float,
) -> float:
    """Overlap between top-k individuals.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        k: Integer (count) or float (proportion).

    Returns:
        Overlap proportion (0-1).
    """
    n = len(y_true)
    n_top = int(n * k) if isinstance(k, float) else int(k)
    n_top = max(1, min(n_top, n))

    true_top = set(np.argsort(y_true)[::-1][:n_top])
    pred_top = set(np.argsort(y_pred)[::-1][:n_top])

    return len(true_top & pred_top) / n_top


def evaluate_predictions(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    truth_col: str,
    pred_col: str = "prediction",
    sample_col: str = "sample_id",
) -> dict[str, float]:
    """Compute all evaluation metrics for aligned predictions.

    Args:
        truth: DataFrame with true values.
        predictions: DataFrame with predicted values.
        truth_col: Column name for true values.
        pred_col: Column name for predicted values.
        sample_col: Column name for sample IDs.

    Returns:
        Dictionary of metric values.
    """
    # Align by sample_id
    merged = truth[[sample_col, truth_col]].merge(
        predictions[[sample_col, pred_col]], on=sample_col, how="inner"
    )
    y_true = merged[truth_col].values.astype(float)
    y_pred = merged[pred_col].values.astype(float)
    n = (~np.isnan(y_true) & ~np.isnan(y_pred)).sum()

    return {
        "n_samples": int(n),
        "Pearson_r": pearson_corr(y_true, y_pred),
        "Spearman_r": spearman_corr(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "bias_slope": bias_slope(y_true, y_pred),
        "top_5_percent_overlap": top_k_overlap(y_true, y_pred, 0.05),
        "top_10_percent_overlap": top_k_overlap(y_true, y_pred, 0.10),
    }


# Aliases for backward compatibility
pearson_correlation = pearson_corr
spearman_correlation = spearman_corr
mean_squared_error = mse
