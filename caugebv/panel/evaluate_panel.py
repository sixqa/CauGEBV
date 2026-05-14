"""
Panel benchmark module for CauGEBV.

Evaluates prediction accuracy of low-density SNP panels
across different selection methods and panel sizes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import time
import yaml
import numpy as np
import pandas as pd

from ..io.vcf_reader import GenotypeData, read_vcf
from ..qc.genotype_qc import GenotypeQCConfig, run_genotype_qc
from ..qc.phenotype_qc import PhenotypeQCConfig, run_phenotype_qc
from ..qc.covariate_qc import CovariateQCConfig, run_covariate_qc
from ..qc.alignment import align_genotype_phenotype_covariates
from ..evaluation.metrics import evaluate_predictions
from ..benchmark.runner import discover_simulated_replicates, load_replicate_dataset
from ..causal.gwas_scan import run_single_snp_gwas
from ..causal.dml_snp import DMLSNPConfig, run_dml_snp_effects
from ..causal.causal_weight import CausalWeightConfig, build_causal_weights
from .select_panel import PanelSelectionConfig, select_snp_panel, recommend_panel_size


@dataclass
class PanelBenchmarkConfig:
    """Configuration for panel benchmark."""

    dataset_dir: str = "data/simulated/v0_small"
    output_dir: str = "results/panel/v0_small"
    trait_name: str = "body_weight"
    panel_methods: list[str] = field(default_factory=lambda: ["random", "gwas_top", "dml_top", "hybrid"])
    panel_sizes: list[int] = field(default_factory=lambda: [50, 100, 300, 500])
    prediction_models: list[str] = field(default_factory=lambda: ["ridge", "fast-gblup"])
    random_seed: int = 20260511
    max_replicates_per_scenario: int | None = 1
    target_relative_accuracy: float = 0.95
    genotype_qc: dict = field(default_factory=lambda: {
        "max_snp_missing": 0.2, "max_sample_missing": 0.2,
        "min_maf": 0.01, "imputation_method": "mean",
    })
    dml: dict = field(default_factory=lambda: {"max_snps": 200, "n_splits": 3})
    causal_weight: dict = field(default_factory=lambda: {"weight_method": "abs_beta_stability", "normalize": True})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PanelBenchmarkConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


@dataclass
class PanelBenchmarkResult:
    """Container for panel benchmark results."""

    panel_summary: pd.DataFrame
    panel_summary_by_method: pd.DataFrame
    panel_summary_by_size: pd.DataFrame
    recommended_panels: pd.DataFrame
    output_dir: Path


def evaluate_panel_on_replicate(
    replicate_dir: str | Path,
    panel_method: str,
    panel_size: int,
    prediction_model: str,
    trait_name: str,
    output_dir: str | Path,
    random_seed: int = 20260511,
    gdata_in: GenotypeData | None = None,
    pheno_in: pd.DataFrame | None = None,
    covar_in: pd.DataFrame | None = None,
    tbv_in: pd.DataFrame | None = None,
    gwas_in: pd.DataFrame | None = None,
    dml_in: pd.DataFrame | None = None,
    cw_in: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate a single panel on a single replicate.

    Returns a flat dict of results.
    """
    rep_dir = Path(replicate_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use pre-loaded data if provided, else load
    if gdata_in is not None:
        gdata, pheno, covariates, tbv = gdata_in, pheno_in, covar_in, tbv_in
    else:
        gdata, pheno, covariates, tbv = load_replicate_dataset(rep_dir, trait_name)

    # Get GWAS/DML/causal weights if needed
    gwas = gwas_in
    dml_effects = dml_in
    causal_weights = cw_in

    if panel_method in ("gwas_top",) and gwas is None:
        gwas = run_single_snp_gwas(gdata, pheno, trait_name)
    if panel_method in ("dml_top",) and dml_effects is None:
        dml_cfg = DMLSNPConfig(trait_name=trait_name, n_splits=3, max_snps=200, random_seed=random_seed)
        dml_result = run_dml_snp_effects(gdata, pheno, covariates, dml_cfg)
        dml_effects = dml_result.effects
    if panel_method in ("causal_weight_top", "hybrid") and causal_weights is None:
        if dml_effects is None:
            dml_cfg = DMLSNPConfig(trait_name=trait_name, n_splits=3, max_snps=200, random_seed=random_seed)
            dml_result = run_dml_snp_effects(gdata, pheno, covariates, dml_cfg)
            dml_effects = dml_result.effects
        w_cfg = CausalWeightConfig(weight_method="abs_beta_stability")
        cw_result = build_causal_weights(dml_effects, w_cfg)
        causal_weights = cw_result.weights

    # Select panel
    try:
        panel_cfg = PanelSelectionConfig(method=panel_method, panel_size=panel_size, random_seed=random_seed)
        panel = select_snp_panel(
            gdata.snp_metadata, panel_cfg,
            gwas_results=gwas, dml_effects=dml_effects, causal_weights=causal_weights,
        )
        actual_size = len(panel.snps)

        # Subset genotype to panel SNPs
        panel_snp_ids = set(panel.snps["snp_id"].tolist())
        panel_indices = [i for i, s in enumerate(gdata.snps) if s in panel_snp_ids]
        if len(panel_indices) == 0:
            raise ValueError("No panel SNPs found in genotype data")

        panel_gdata = GenotypeData(
            samples=list(gdata.samples),
            snps=[gdata.snps[i] for i in panel_indices],
            dosage=gdata.dosage[:, panel_indices],
            snp_metadata=gdata.snp_metadata.iloc[panel_indices].reset_index(drop=True),
            sample_metadata=gdata.sample_metadata.copy(),
            source_vcf=gdata.source_vcf,
        )

        # Fit model
        t0 = time.time()
        if prediction_model == "ridge":
            from ..models.ridge_gebv import RidgeGEBVModel
            model = RidgeGEBVModel(trait_name=trait_name, use_cv=True)
            model.fit(panel_gdata, pheno)
            preds = model.predict(panel_gdata)
        elif prediction_model == "fast-gblup":
            from ..models.fast_gblup import FastGBLUPModel
            model = FastGBLUPModel(trait_name=trait_name, h2=0.4)
            model.fit(panel_gdata, pheno)
            preds = model.predict(panel_gdata)
        elif prediction_model == "gwas-assisted-gblup":
            from ..models.gwas_assisted_gblup import GWASAssistedGBLUPModel
            model = GWASAssistedGBLUPModel(trait_name=trait_name, h2=0.4)
            model.fit(panel_gdata, pheno)
            preds = model.predict(panel_gdata)
        elif prediction_model == "caugebv":
            from ..models.caugebv_model import CauGEBVModel
            model = CauGEBVModel(trait_name=trait_name, h2=0.4)
            model.fit(panel_gdata, pheno, covariates)
            preds = model.predict(panel_gdata)
        else:
            raise ValueError(f"Unknown prediction model: {prediction_model}")

        runtime = time.time() - t0

        # Evaluate against TBV
        metrics = evaluate_predictions(tbv, preds, truth_col="TBV")

        # Save panel SNPs
        panel.snps.to_csv(output_dir / f"{panel_method}_{actual_size}_snps.csv", index=False)

        # Save predictions
        preds.to_csv(output_dir / f"{panel_method}_{actual_size}_predictions.csv", index=False)

        return {
            "panel_method": panel_method,
            "panel_size": panel_size,
            "actual_panel_size": actual_size,
            "prediction_model": prediction_model,
            "trait_name": trait_name,
            "n_samples": len(panel_gdata.samples),
            "n_snps_total": len(gdata.snps),
            "n_snps_panel": actual_size,
            **metrics,
            "relative_accuracy": np.nan,
            "runtime_seconds": round(runtime, 4),
            "status": "OK",
            "message": "",
        }

    except Exception as e:
        return {
            "panel_method": panel_method,
            "panel_size": panel_size,
            "actual_panel_size": 0,
            "prediction_model": prediction_model,
            "trait_name": trait_name,
            "n_samples": 0,
            "n_snps_total": 0,
            "n_snps_panel": 0,
            "Pearson_r": np.nan, "Spearman_r": np.nan, "MSE": np.nan,
            "bias_slope": np.nan,
            "top_5_percent_overlap": np.nan, "top_10_percent_overlap": np.nan,
            "relative_accuracy": np.nan, "runtime_seconds": 0.0,
            "status": "FAILED",
            "message": str(e)[:200],
        }


def run_panel_benchmark(config: PanelBenchmarkConfig) -> PanelBenchmarkResult:
    """Run full panel benchmark across all scenarios, methods, sizes, and models."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = output_dir / "panels"
    panels_dir.mkdir(exist_ok=True)

    all_reps = discover_simulated_replicates(config.dataset_dir)
    if config.max_replicates_per_scenario:
        all_reps = all_reps.groupby("scenario_id").head(config.max_replicates_per_scenario)

    summary_rows = []

    for _, rep_info in all_reps.iterrows():
        scenario_id = rep_info["scenario_id"]
        replicate_id = rep_info["replicate_id"]
        rep_path = Path(rep_info["replicate_path"])

        # Load and cache data once per replicate
        try:
            gdata, pheno, covariates, tbv = load_replicate_dataset(rep_path, config.trait_name)

            # Pre-compute GWAS/DML/causal weights once
            gwas = run_single_snp_gwas(gdata, pheno, config.trait_name)

            dml_cfg = DMLSNPConfig(
                trait_name=config.trait_name,
                n_splits=config.dml.get("n_splits", 3),
                max_snps=config.dml.get("max_snps", 200),
                random_seed=config.random_seed,
            )
            dml_result = run_dml_snp_effects(gdata, pheno, covariates, dml_cfg)
            dml_effects = dml_result.effects

            w_cfg = CausalWeightConfig(
                weight_method=config.causal_weight.get("weight_method", "abs_beta_stability"),
                normalize=config.causal_weight.get("normalize", True),
            )
            cw_result = build_causal_weights(dml_effects, w_cfg)
            causal_weights = cw_result.weights

        except Exception as e:
            for meth in config.panel_methods:
                for sz in config.panel_sizes:
                    for pm in config.prediction_models:
                        summary_rows.append({
                            "scenario_id": scenario_id, "replicate_id": replicate_id,
                            "panel_method": meth, "panel_size": sz,
                            "actual_panel_size": 0, "prediction_model": pm,
                            "trait_name": config.trait_name,
                            "n_samples": 0, "n_snps_total": 0, "n_snps_panel": 0,
                            "Pearson_r": np.nan, "Spearman_r": np.nan, "MSE": np.nan,
                            "bias_slope": np.nan,
                            "top_5_percent_overlap": np.nan, "top_10_percent_overlap": np.nan,
                            "relative_accuracy": np.nan, "runtime_seconds": 0.0,
                            "status": "FAILED", "message": f"Data loading failed: {str(e)[:150]}",
                        })
            continue

        # Evaluate all panel method × size × model combinations
        for panel_method in config.panel_methods:
            for panel_size in config.panel_sizes:
                for pred_model in config.prediction_models:
                    rep_out = panels_dir / f"{scenario_id}_{replicate_id}"
                    row = evaluate_panel_on_replicate(
                        rep_path, panel_method, panel_size, pred_model,
                        config.trait_name, rep_out, config.random_seed,
                        gdata_in=gdata, pheno_in=pheno, covar_in=covariates, tbv_in=tbv,
                        gwas_in=gwas, dml_in=dml_effects, cw_in=causal_weights,
                    )
                    row["scenario_id"] = scenario_id
                    row["replicate_id"] = replicate_id
                    summary_rows.append(row)

    # Build results
    panel_summary = pd.DataFrame(summary_rows)

    # Calculate relative accuracy
    if len(panel_summary) > 0 and panel_summary["Pearson_r"].notna().any():
        max_acc = panel_summary.groupby(["scenario_id", "replicate_id", "prediction_model"])["Pearson_r"].transform("max")
        panel_summary["relative_accuracy"] = panel_summary["Pearson_r"] / max_acc.replace(0, np.nan)

    by_method = _agg_by(panel_summary, ["panel_method", "prediction_model", "panel_size"])
    by_size = _agg_by(panel_summary, ["panel_size", "prediction_model"])

    recommended = recommend_panel_size(
        panel_summary,
        target_relative_accuracy=config.target_relative_accuracy,
    )

    # Save outputs
    panel_summary.to_csv(output_dir / "panel_summary.csv", index=False)
    by_method.to_csv(output_dir / "panel_summary_by_method.csv", index=False)
    by_size.to_csv(output_dir / "panel_summary_by_size.csv", index=False)
    recommended.to_csv(output_dir / "recommended_panels.csv", index=False)

    manifest = {
        "dataset_dir": config.dataset_dir,
        "n_panel_methods": len(config.panel_methods),
        "n_panel_sizes": len(config.panel_sizes),
        "n_prediction_models": len(config.prediction_models),
        "n_rows": len(panel_summary),
        "n_failed": int((panel_summary["status"] == "FAILED").sum()) if len(panel_summary) > 0 else 0,
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    return PanelBenchmarkResult(
        panel_summary=panel_summary,
        panel_summary_by_method=by_method,
        panel_summary_by_size=by_size,
        recommended_panels=recommended,
        output_dir=output_dir,
    )


def _agg_by(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if len(df) == 0:
        return pd.DataFrame()
    ok = df[df["status"] == "OK"]
    if len(ok) == 0:
        return pd.DataFrame()
    metric_cols = ["Pearson_r", "Spearman_r", "MSE", "runtime_seconds"]
    available = [c for c in metric_cols if c in ok.columns]
    agg = ok.groupby(group_cols).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in available},
    ).reset_index()
    return agg


def run_panel_benchmark_from_config(
    config_path: str | Path,
    output_dir: str | Path | None = None,
) -> PanelBenchmarkResult:
    config = PanelBenchmarkConfig.from_yaml(config_path)
    if output_dir:
        config.output_dir = str(output_dir)
    return run_panel_benchmark(config)
