"""
SNP panel selector for CauGEBV.

Selects subsets of SNPs (panels) for low-density genotyping using
different prioritization methods.
"""

from dataclasses import dataclass, field
from typing import Any
import warnings
import numpy as np
import pandas as pd


@dataclass
class PanelSelectionConfig:
    """Configuration for panel selection."""

    method: str = "random"
    panel_size: int = 1000
    random_seed: int = 20260511
    score_col: str | None = None
    top_k: int | None = None
    min_maf: float | None = None
    max_missing_rate: float | None = None
    backbone_fraction: float = 0.5


@dataclass
class SNPPanel:
    """Container for a selected SNP panel."""

    method: str
    panel_size: int
    snps: pd.DataFrame
    config: PanelSelectionConfig
    metadata: dict[str, Any] = field(default_factory=dict)


def select_snp_panel(
    snp_metadata: pd.DataFrame,
    config: PanelSelectionConfig,
    *,
    gwas_results: pd.DataFrame | None = None,
    dml_effects: pd.DataFrame | None = None,
    causal_weights: pd.DataFrame | None = None,
) -> SNPPanel:
    """Select a SNP panel using the specified method.

    Args:
        snp_metadata: SNP metadata DataFrame (must have snp_id column).
        config: PanelSelectionConfig with method and parameters.
        gwas_results: GWAS results DataFrame (for gwas_top).
        dml_effects: DML effect estimates (for dml_top).
        causal_weights: Causal weight DataFrame (for causal_weight_top).

    Returns:
        SNPPanel with selected SNPs DataFrame.
    """
    method = config.method
    panel_size = min(config.panel_size, len(snp_metadata))

    if panel_size < config.panel_size:
        warnings.warn(
            f"panel_size ({config.panel_size}) > available SNPs ({len(snp_metadata)}). "
            f"Using all {panel_size} SNPs."
        )

    if method == "random":
        selected, scores, sources = _random_select(snp_metadata, panel_size, config.random_seed)
    elif method == "gwas_top":
        if gwas_results is None:
            raise ValueError("gwas_results required for gwas_top method")
        selected, scores, sources = _gwas_top_select(snp_metadata, gwas_results, panel_size)
    elif method == "dml_top":
        if dml_effects is None:
            raise ValueError("dml_effects required for dml_top method")
        selected, scores, sources = _dml_top_select(snp_metadata, dml_effects, panel_size)
    elif method == "causal_weight_top":
        if causal_weights is None:
            raise ValueError("causal_weights required for causal_weight_top method")
        selected, scores, sources = _causal_weight_top_select(snp_metadata, causal_weights, panel_size)
    elif method == "hybrid":
        selected, scores, sources = _hybrid_select(
            snp_metadata, panel_size, config,
            dml_effects=dml_effects, causal_weights=causal_weights,
        )
    else:
        raise ValueError(f"Unknown panel method: {method}")

    # Build output
    snp_ids_in_meta = set(snp_metadata["snp_id"])
    result_df = snp_metadata[snp_metadata["snp_id"].isin(set(selected))].copy()
    result_df["panel_method"] = method
    result_df["panel_size"] = len(selected)
    result_df["selection_score"] = [scores.get(s, np.nan) for s in result_df["snp_id"]]
    result_df["selection_rank"] = range(1, len(result_df) + 1)
    result_df["panel_source"] = [sources.get(s, "") for s in result_df["snp_id"]]

    actual_size = len(result_df)
    if actual_size < panel_size:
        warnings.warn(f"Selected {actual_size} SNPs (target: {panel_size})")

    return SNPPanel(
        method=method,
        panel_size=actual_size,
        snps=result_df,
        config=config,
        metadata={
            "target_panel_size": config.panel_size,
            "actual_panel_size": actual_size,
            "n_available_snps": len(snp_metadata),
        },
    )


def _random_select(
    snp_metadata: pd.DataFrame, panel_size: int, random_seed: int,
) -> tuple[list[str], dict[str, float], dict[str, str]]:
    rng = np.random.default_rng(random_seed)
    snp_ids = snp_metadata["snp_id"].tolist()
    selected = rng.choice(snp_ids, size=panel_size, replace=False).tolist()
    scores = {s: float(i) for i, s in enumerate(reversed(selected))}
    sources = {s: "random" for s in selected}
    return selected, scores, sources


def _gwas_top_select(
    snp_metadata: pd.DataFrame, gwas_results: pd.DataFrame, panel_size: int,
) -> tuple[list[str], dict[str, float], dict[str, str]]:
    merged = snp_metadata[["snp_id"]].merge(gwas_results, on="snp_id", how="inner")
    if "pvalue" in merged.columns:
        merged = merged.sort_values("pvalue")
    elif "beta" in merged.columns:
        merged["abs_beta"] = merged["beta"].abs()
        merged = merged.sort_values("abs_beta", ascending=False)
    else:
        raise ValueError("gwas_results must have pvalue or beta column")
    selected = merged.head(panel_size)["snp_id"].tolist()
    scores = {}
    for i, row in merged.head(panel_size).iterrows():
        score = -np.log10(max(row.get("pvalue", 0.5), 1e-300))
        scores[row["snp_id"]] = float(score)
    sources = {s: "gwas_top" for s in selected}
    return selected, scores, sources


def _dml_top_select(
    snp_metadata: pd.DataFrame, dml_effects: pd.DataFrame, panel_size: int,
) -> tuple[list[str], dict[str, float], dict[str, str]]:
    merged = snp_metadata[["snp_id"]].merge(dml_effects, on="snp_id", how="inner")
    if "stability_score" in merged.columns and "beta_dml" in merged.columns:
        merged["score"] = merged["beta_dml"].abs() * merged["stability_score"].fillna(0)
    elif "beta_dml" in merged.columns:
        merged["score"] = merged["beta_dml"].abs()
    else:
        raise ValueError("dml_effects must have beta_dml column")
    merged = merged.sort_values("score", ascending=False)
    selected = merged.head(panel_size)["snp_id"].tolist()
    scores = {row["snp_id"]: float(row["score"]) for _, row in merged.head(panel_size).iterrows()}
    sources = {s: "dml_top" for s in selected}
    return selected, scores, sources


def _causal_weight_top_select(
    snp_metadata: pd.DataFrame, causal_weights: pd.DataFrame, panel_size: int,
) -> tuple[list[str], dict[str, float], dict[str, str]]:
    merged = snp_metadata[["snp_id"]].merge(causal_weights, on="snp_id", how="inner")
    if "causal_weight" not in merged.columns:
        raise ValueError("causal_weights must have causal_weight column")
    merged = merged.sort_values("causal_weight", ascending=False)
    selected = merged.head(panel_size)["snp_id"].tolist()
    scores = {row["snp_id"]: float(row["causal_weight"]) for _, row in merged.head(panel_size).iterrows()}
    sources = {s: "causal_weight_top" for s in selected}
    return selected, scores, sources


def _hybrid_select(
    snp_metadata: pd.DataFrame, panel_size: int, config: PanelSelectionConfig,
    dml_effects=None, causal_weights=None,
) -> tuple[list[str], dict[str, float], dict[str, str]]:
    n_backbone = int(panel_size * config.backbone_fraction)
    n_prioritized = panel_size - n_backbone

    backbone, b_scores, b_sources = _random_select(snp_metadata, n_backbone, config.random_seed)

    # Prioritized part from dml_top or causal_weight_top
    remaining_mask = ~snp_metadata["snp_id"].isin(backbone)
    remaining_meta = snp_metadata[remaining_mask]

    if causal_weights is not None:
        cw_filtered = causal_weights[causal_weights["snp_id"].isin(remaining_meta["snp_id"])]
        prioritized, p_scores, p_sources = _causal_weight_top_select(
            remaining_meta, cw_filtered, n_prioritized,
        )
    elif dml_effects is not None:
        dml_filtered = dml_effects[dml_effects["snp_id"].isin(remaining_meta["snp_id"])]
        prioritized, p_scores, p_sources = _dml_top_select(
            remaining_meta, dml_filtered, n_prioritized,
        )
    else:
        prioritized, p_scores, p_sources = _random_select(
            remaining_meta, n_prioritized, config.random_seed + 1,
        )

    selected = backbone + prioritized
    scores = {**b_scores, **p_scores}
    p_sources = {k: f"hybrid_{v}" for k, v in p_sources.items()}
    b_sources = {k: f"hybrid_{v}" for k, v in b_sources.items()}
    sources = {**b_sources, **p_sources}

    # Fill to panel_size if needed
    if len(selected) < panel_size:
        needed = panel_size - len(selected)
        used = set(selected)
        fill_meta = snp_metadata[~snp_metadata["snp_id"].isin(used)]
        filler, f_scores, f_sources = _random_select(fill_meta, needed, config.random_seed + 2)
        selected += filler
        scores.update(f_scores)
        for s in filler:
            sources[s] = "hybrid_filler"

    return selected[:panel_size], scores, sources


def recommend_panel_size(
    panel_summary: pd.DataFrame,
    full_model_accuracy: float | None = None,
    target_relative_accuracy: float = 0.95,
) -> pd.DataFrame:
    """Recommend optimal panel size based on accuracy vs cost trade-off.

    Strategy: smallest panel_size reaching >= target_relative_accuracy.

    Args:
        panel_summary: DataFrame from panel benchmark with Pearson_r and panel_size columns.
        full_model_accuracy: Accuracy of full-SNP model (for relative accuracy).
        target_relative_accuracy: Target relative accuracy threshold.

    Returns:
        DataFrame with one row per panel_method + prediction_model combination.
    """
    if len(panel_summary) == 0:
        return pd.DataFrame()

    df = panel_summary.copy()

    # Calculate relative accuracy if full model accuracy available
    if full_model_accuracy is not None and full_model_accuracy > 0:
        df["relative_accuracy"] = df["Pearson_r"] / full_model_accuracy
    elif "relative_accuracy" not in df.columns:
        # Use ratio to max accuracy per method as proxy
        df["relative_accuracy"] = df.groupby("prediction_model")["Pearson_r"].transform(
            lambda x: x / x.max()
        )

    recommendations = []
    for (method, model), group in df.groupby(["panel_method", "prediction_model"]):
        # Sort by panel_size ascending
        group = group.sort_values("panel_size")

        # Find smallest panel meeting target
        meets_target = group[group["relative_accuracy"] >= target_relative_accuracy]
        if len(meets_target) > 0:
            best = meets_target.iloc[0]
            reason = f"Smallest panel achieving >= {target_relative_accuracy:.0%} relative accuracy"
        else:
            # Pick best accuracy with smallest panel as compromise
            best = group.loc[group["Pearson_r"].idxmax()]
            reason = f"Best accuracy panel (no panel meets {target_relative_accuracy:.0%} threshold)"

        recommendations.append({
            "panel_method": method,
            "prediction_model": model,
            "trait_name": best.get("trait_name", ""),
            "recommended_panel_size": int(best["panel_size"]),
            "actual_panel_size": int(best.get("actual_panel_size", best["panel_size"])),
            "mean_accuracy": float(best["Pearson_r"]),
            "relative_accuracy": float(best["relative_accuracy"]),
            "selection_reason": reason,
        })

    return pd.DataFrame(recommendations)
