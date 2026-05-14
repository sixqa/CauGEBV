"""
Causal-assisted SNP weight builder for CauGEBV.

Converts DML SNP effect estimates into SNP weights for downstream
weighted GRM and causal marker score calculation.

IMPORTANT: Weights from this module represent DML-prioritized /
causal-assisted SNP importance, NOT confirmed causal effects.
"""

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd


@dataclass
class CausalWeightConfig:
    """Configuration for causal-assisted weight building."""

    weight_method: str = "abs_beta_stability"
    min_weight: float = 1e-6
    normalize: bool = True
    top_k: int | None = None
    pvalue_threshold: float | None = None


@dataclass
class CausalWeightResult:
    """Container for causal-assisted SNP weights."""

    weights: pd.DataFrame
    config: CausalWeightConfig
    info: dict[str, Any] = field(default_factory=dict)


def build_causal_weights(
    dml_effects: pd.DataFrame,
    config: CausalWeightConfig | None = None,
) -> CausalWeightResult:
    """Build causal-assisted SNP weights from DML effects.

    Weight methods:
      - abs_beta: weight = |beta_dml|
      - neg_log_p: weight = -log10(pvalue_dml)
      - abs_beta_stability: weight = |beta_dml| * stability_score
      - hybrid: weight = |beta_dml| * stability_score * -log10(pvalue_dml)

    Args:
        dml_effects: DataFrame from DML SNP estimation.
        config: CausalWeightConfig.

    Returns:
        CausalWeightResult with weight DataFrame.
    """
    if config is None:
        config = CausalWeightConfig()

    df = dml_effects.copy()

    # Fill NaN with safe defaults
    beta = df["beta_dml"].fillna(0.0).values
    pval = df["pvalue_dml"].fillna(1.0).values
    stability = df["stability_score"].fillna(0.0).values

    # Protect p-value of zero
    pval = np.clip(pval, 1e-300, 1.0)
    neg_log_p = -np.log10(pval)

    # Compute raw weights by method
    if config.weight_method == "abs_beta":
        raw = np.abs(beta)
    elif config.weight_method == "neg_log_p":
        raw = neg_log_p
    elif config.weight_method == "abs_beta_stability":
        raw = np.abs(beta) * stability
    elif config.weight_method == "hybrid":
        raw = np.abs(beta) * stability * neg_log_p
    else:
        raise ValueError(f"Unknown weight_method: {config.weight_method}")

    raw = np.clip(raw, 0.0, None)

    # Apply p-value threshold
    if config.pvalue_threshold is not None:
        raw[pval > config.pvalue_threshold] = config.min_weight

    # Apply top-k
    if config.top_k is not None and config.top_k < len(raw):
        threshold = np.sort(raw)[-config.top_k]
        raw[raw < threshold] = config.min_weight

    # Ensure non-negative minimum
    raw = np.maximum(raw, config.min_weight)

    # Normalize
    if config.normalize and np.sum(raw) > 0:
        normalized = raw / np.mean(raw)
    else:
        normalized = raw.copy()

    # Build output
    result_cols = ["snp_id", "chr", "pos", "ref", "alt"]
    available_cols = [c for c in result_cols if c in df.columns]
    weights_df = df[available_cols].copy()
    weights_df["beta_dml"] = beta
    weights_df["pvalue_dml"] = pval
    weights_df["stability_score"] = stability
    weights_df["causal_weight"] = normalized

    return CausalWeightResult(
        weights=weights_df,
        config=config,
        info={
            "weight_method": config.weight_method,
            "normalized": config.normalize,
            "top_k": config.top_k,
            "pvalue_threshold": config.pvalue_threshold,
            "n_snps": len(weights_df),
            "n_nonzero": int(np.sum(normalized > config.min_weight)),
            "min_weight": float(np.min(normalized)),
            "max_weight": float(np.max(normalized)),
            "mean_weight": float(np.mean(normalized)),
        },
    )
