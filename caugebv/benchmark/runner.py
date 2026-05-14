"""
Benchmark runner for CauGEBV model comparison.

Orchestrates cross-validation benchmarking across multiple models,
split types, and simulated replicates.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import time
import yaml
import numpy as np
import pandas as pd

from ..io.vcf_reader import read_vcf
from ..qc.genotype_qc import GenotypeQCConfig, run_genotype_qc
from ..qc.phenotype_qc import PhenotypeQCConfig, run_phenotype_qc
from ..qc.covariate_qc import CovariateQCConfig, run_covariate_qc
from ..qc.alignment import align_genotype_phenotype_covariates
from ..evaluation.metrics import evaluate_predictions
from .splitters import (
    Split,
    make_random_kfold_splits,
    make_leave_one_family_out_splits,
    make_population_holdout_splits,
    make_batch_holdout_splits,
    make_pond_holdout_splits,
)


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run."""

    dataset_dir: str = "data/simulated/v0_small"
    output_dir: str = "results/benchmark/v0_small_m1"
    trait_name: str = "body_weight"
    models: list[str] = field(default_factory=lambda: ["phenotype", "ridge", "fast-gblup"])
    split_types: list[str] = field(default_factory=lambda: [
        "in_sample", "random_kfold", "family_holdout",
        "population_holdout", "batch_holdout", "pond_holdout",
    ])
    n_splits: int = 3
    random_seed: int = 20260511
    max_replicates_per_scenario: int | None = 1
    run_in_sample_eval: bool = True
    run_holdout_eval: bool = True
    genotype_qc: dict = field(default_factory=lambda: {
        "max_snp_missing": 0.2, "max_sample_missing": 0.2,
        "min_maf": 0.01, "imputation_method": "mean",
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""

    summary: pd.DataFrame
    summary_by_model: pd.DataFrame
    summary_by_scenario: pd.DataFrame
    summary_by_split: pd.DataFrame
    failed_models: pd.DataFrame
    output_dir: Path


# ---- Discovery and Loading ----


def discover_simulated_replicates(
    dataset_dir: str | Path,
) -> pd.DataFrame:
    """Discover all simulated replicates in a dataset directory.

    Returns DataFrame with scenario_id, replicate_id, replicate_path columns.
    """
    dataset_dir = Path(dataset_dir)
    records = []
    for scenario_dir in sorted(dataset_dir.iterdir()):
        if not scenario_dir.is_dir():
            continue
        for rep_dir in sorted(scenario_dir.iterdir()):
            if not rep_dir.is_dir():
                continue
            manifest_path = rep_dir / "manifest.json"
            if manifest_path.exists():
                with open(manifest_path) as f:
                    manifest = json.load(f)
                records.append({
                    "scenario_id": manifest.get("scenario_id", scenario_dir.name),
                    "replicate_id": manifest.get("replicate_id", rep_dir.name),
                    "replicate_path": str(rep_dir),
                    "n_samples": manifest.get("n_samples"),
                    "n_snps": manifest.get("n_snps"),
                    "n_qtn": manifest.get("n_qtn"),
                    "heritability": manifest.get("heritability"),
                })
    return pd.DataFrame(records)


def load_replicate_dataset(
    replicate_dir: str | Path,
    trait_name: str,
):
    """Load and QC a simulated replicate dataset.

    Returns aligned GenotypeData, phenotype, covariates, TBV dataframe.
    """
    rep_dir = Path(replicate_dir)
    vcf_path = rep_dir / "genotype.vcf"
    pheno_path = rep_dir / "phenotype.csv"
    covar_path = rep_dir / "covariates.csv"
    tbv_path = rep_dir / "true_breeding_value.csv"

    # Read and QC genotype
    gdata = read_vcf(vcf_path)
    geno_result = run_genotype_qc(gdata, GenotypeQCConfig(imputation_method="mean"))

    # Read phenotype
    pheno_df = pd.read_csv(pheno_path)
    pheno_result = run_phenotype_qc(pheno_df, PhenotypeQCConfig())

    # Read covariates
    covar_df = pd.read_csv(covar_path)
    covar_result = run_covariate_qc(covar_df, CovariateQCConfig())

    # Read TBV
    tbv_df = pd.read_csv(tbv_path) if tbv_path.exists() else pheno_df[["sample_id", "trait_value"]].copy()

    # Align
    aligned = align_genotype_phenotype_covariates(
        genotype_data=geno_result.genotype_data,
        phenotype=pheno_result.phenotype,
        covariates=covar_result.covariates,
        trait_name=trait_name,
    )

    return aligned.genotype_data, aligned.phenotype, aligned.covariates, tbv_df


# ---- Model Factory ----


def _create_model(model_name: str, trait_name: str):
    """Create a model instance by name."""
    if model_name == "phenotype":
        from ..models.phenotype_baseline import PhenotypeRankingBaseline
        return PhenotypeRankingBaseline(trait_name=trait_name)
    elif model_name == "covariate-adjusted":
        from ..models.covariate_adjusted import CovariateAdjustedBaseline
        return CovariateAdjustedBaseline(trait_name=trait_name)
    elif model_name == "ridge":
        from ..models.ridge_gebv import RidgeGEBVModel
        return RidgeGEBVModel(trait_name=trait_name, use_cv=True)
    elif model_name == "fast-gblup":
        from ..models.fast_gblup import FastGBLUPModel
        return FastGBLUPModel(trait_name=trait_name, h2=0.4)
    elif model_name == "weighted-gblup":
        from ..models.weighted_gblup import WeightedGBLUPModel
        return WeightedGBLUPModel(trait_name=trait_name, h2=0.4)
    elif model_name == "gwas-assisted-gblup":
        from ..models.gwas_assisted_gblup import GWASAssistedGBLUPModel
        return GWASAssistedGBLUPModel(trait_name=trait_name, h2=0.4)
    elif model_name == "caugebv":
        from ..models.caugebv_model import CauGEBVModel
        from ..causal.dml_snp import DMLSNPConfig
        from ..causal.causal_weight import CausalWeightConfig
        return CauGEBVModel(
            trait_name=trait_name, h2=0.4,
            dml_config=DMLSNPConfig(trait_name=trait_name, n_splits=3, max_snps=200, random_seed=20260511),
            weight_config=CausalWeightConfig(weight_method="abs_beta_stability"),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ---- Main Benchmark ----


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    """Run full benchmark across all scenarios, replicates, models, and splits.

    Args:
        config: BenchmarkConfig object.

    Returns:
        BenchmarkResult with summary tables and failed model log.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover replicates
    all_reps = discover_simulated_replicates(config.dataset_dir)
    if config.max_replicates_per_scenario:
        all_reps = all_reps.groupby("scenario_id").head(config.max_replicates_per_scenario)

    if len(all_reps) == 0:
        raise ValueError(f"No replicates found in {config.dataset_dir}")

    summary_rows = []
    failed_rows = []
    rng = np.random.default_rng(config.random_seed)

    for _, rep_info in all_reps.iterrows():
        scenario_id = rep_info["scenario_id"]
        replicate_id = rep_info["replicate_id"]
        rep_path = Path(rep_info["replicate_path"])

        # Load and QC data
        gdata, pheno, covariates, tbv = load_replicate_dataset(rep_path, config.trait_name)

        for model_name in config.models:
            # ---- In-Sample Evaluation ----
            if config.run_in_sample_eval:
                _eval_in_sample(
                    config, model_name, scenario_id, replicate_id,
                    gdata, pheno, covariates, tbv, summary_rows, failed_rows,
                )

            # ---- Holdout Evaluation ----
            if config.run_holdout_eval:
                _eval_holdout(
                    config, model_name, scenario_id, replicate_id,
                    gdata, pheno, covariates, tbv, rng, summary_rows, failed_rows,
                )

    # Build result DataFrames
    summary = pd.DataFrame(summary_rows)
    failed = pd.DataFrame(failed_rows)

    # Ensure failed has headers even if empty
    if len(failed) == 0:
        failed = pd.DataFrame(columns=[
            "scenario_id", "replicate_id", "model_name", "split_type",
            "fold_id", "error_type", "message",
        ])

    # Build summary tables
    by_model = _build_summary_by_model(summary)
    by_scenario = _build_summary_by_scenario(summary)
    by_split = _build_summary_by_split(summary)

    # Save outputs
    summary.to_csv(output_dir / "benchmark_summary.csv", index=False)
    by_model.to_csv(output_dir / "summary_by_model.csv", index=False)
    by_scenario.to_csv(output_dir / "summary_by_scenario.csv", index=False)
    by_split.to_csv(output_dir / "summary_by_split.csv", index=False)
    failed.to_csv(output_dir / "failed_model_log.csv", index=False)

    # Save config snapshot
    with open(output_dir / "benchmark_config.yaml", "w") as f:
        yaml.dump({k: str(v) if isinstance(v, Path) else v for k, v in config.__dict__.items()}, f)

    # Save manifest
    manifest = {
        "dataset_dir": str(config.dataset_dir),
        "n_scenarios": len(all_reps["scenario_id"].unique()),
        "n_replicates": len(all_reps),
        "n_models": len(config.models),
        "n_split_types": len(config.split_types),
        "n_rows": len(summary),
        "n_failed": len(failed),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    return BenchmarkResult(
        summary=summary,
        summary_by_model=by_model,
        summary_by_scenario=by_scenario,
        summary_by_split=by_split,
        failed_models=failed,
        output_dir=output_dir,
    )


def _eval_in_sample(
    config, model_name, scenario_id, replicate_id,
    gdata, pheno, covariates, tbv, summary_rows, failed_rows,
):
    """Evaluate model on full training set (in-sample)."""
    try:
        t0 = time.time()
        model = _create_model(model_name, config.trait_name)

        if model_name in ("phenotype",):
            model.fit(pheno)
            preds = model.predict(pheno)
        elif model_name == "covariate-adjusted":
            model.fit(pheno, covariates)
            preds = model.predict(pheno, covariates)
        elif model_name == "caugebv":
            model.fit(gdata, pheno, covariates)
            preds = model.predict(gdata)
        else:
            model.fit(gdata, pheno)
            preds = model.predict(gdata)

        runtime = time.time() - t0

        # Evaluate against TBV
        metrics_tbv = evaluate_predictions(tbv, preds, truth_col="TBV")
        summary_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": "in_sample",
            "fold_id": "in_sample", "eval_type": "in_sample",
            "truth_col": "TBV", **metrics_tbv,
            "runtime_seconds": round(runtime, 4), "memory_mb": np.nan,
            "status": "OK", "message": "",
        })

        # Evaluate against trait_value
        metrics_pheno = evaluate_predictions(pheno, preds, truth_col="trait_value")
        summary_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": "in_sample",
            "fold_id": "in_sample", "eval_type": "in_sample",
            "truth_col": "trait_value", **metrics_pheno,
            "runtime_seconds": round(runtime, 4), "memory_mb": np.nan,
            "status": "OK", "message": "",
        })

    except Exception as e:
        failed_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": "in_sample",
            "fold_id": "in_sample", "error_type": type(e).__name__,
            "message": str(e)[:200],
        })


def _eval_holdout(
    config, model_name, scenario_id, replicate_id,
    gdata, pheno, covariates, tbv, rng, summary_rows, failed_rows,
):
    """Evaluate model using holdout splits."""
    # Generate splits
    all_splits: list[Split] = []
    sample_meta = covariates  # covariates has all the group columns

    for st in config.split_types:
        if st == "in_sample":
            continue
        try:
            if st == "random_kfold":
                seed = config.random_seed + hash(scenario_id + replicate_id) % 10000
                all_splits.extend(
                    make_random_kfold_splits(list(gdata.samples), config.n_splits, seed)
                )
            elif st == "leave_one_family_out":
                all_splits.extend(
                    make_leave_one_family_out_splits(sample_meta)
                )
            elif st == "family_holdout":
                all_splits.extend(
                    make_leave_one_family_out_splits(sample_meta)
                )
            elif st == "population_holdout":
                all_splits.extend(
                    make_population_holdout_splits(sample_meta)
                )
            elif st == "batch_holdout":
                all_splits.extend(
                    make_batch_holdout_splits(sample_meta)
                )
            elif st == "pond_holdout":
                all_splits.extend(
                    make_pond_holdout_splits(sample_meta)
                )
        except Exception as e:
            failed_rows.append({
                "scenario_id": scenario_id, "replicate_id": replicate_id,
                "model_name": model_name, "split_type": st,
                "fold_id": "N/A", "error_type": type(e).__name__,
                "message": str(e)[:200],
            })

    for split in all_splits:
        try:
            _run_holdout_fold(
                config, model_name, scenario_id, replicate_id,
                gdata, pheno, covariates, tbv, split, summary_rows, failed_rows,
            )
        except Exception as e:
            failed_rows.append({
                "scenario_id": scenario_id, "replicate_id": replicate_id,
                "model_name": model_name, "split_type": split.split_type,
                "fold_id": split.fold_id, "error_type": type(e).__name__,
                "message": str(e)[:200],
            })


def _run_holdout_fold(
    config, model_name, scenario_id, replicate_id,
    gdata, pheno, covariates, tbv, split, summary_rows, failed_rows,
):
    """Run a single holdout fold evaluation."""
    train_samples = split.train_samples
    test_samples = split.test_samples

    # Subset genotype data
    from ..io.vcf_reader import GenotypeData
    train_idx = [gdata.samples.index(s) for s in train_samples if s in gdata.samples]
    test_idx = [gdata.samples.index(s) for s in test_samples if s in gdata.samples]

    if len(train_idx) < 5 or len(test_idx) < 1:
        return  # Too few samples

    train_gdata = GenotypeData(
        samples=[gdata.samples[i] for i in train_idx],
        snps=list(gdata.snps),
        dosage=gdata.dosage[train_idx],
        snp_metadata=gdata.snp_metadata.copy(),
        sample_metadata=gdata.sample_metadata.iloc[train_idx].reset_index(drop=True),
        source_vcf=gdata.source_vcf,
    )
    test_gdata = GenotypeData(
        samples=[gdata.samples[i] for i in test_idx],
        snps=list(gdata.snps),
        dosage=gdata.dosage[test_idx],
        snp_metadata=gdata.snp_metadata.copy(),
        sample_metadata=gdata.sample_metadata.iloc[test_idx].reset_index(drop=True),
        source_vcf=gdata.source_vcf,
    )

    train_pheno = pheno[pheno["sample_id"].isin(train_samples)]
    test_pheno = pheno[pheno["sample_id"].isin(test_samples)]
    train_cov = covariates[covariates["sample_id"].isin(train_samples)]
    test_cov = covariates[covariates["sample_id"].isin(test_samples)]
    test_tbv = tbv[tbv["sample_id"].isin(test_samples)]

    t0 = time.time()

    # Check holdout support
    if model_name in ("fast-gblup", "weighted-gblup", "gwas-assisted-gblup", "caugebv"):
        failed_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": split.split_type,
            "fold_id": split.fold_id, "error_type": "NotSupportedError",
            "message": f"{model_name} does not support holdout prediction in this version",
        })
        return

    model = _create_model(model_name, config.trait_name)

    if model_name == "phenotype":
        model.fit(train_pheno)
        preds = model.predict(test_pheno)
    elif model_name == "covariate-adjusted":
        model.fit(train_pheno, train_cov)
        preds = model.predict(test_pheno, test_cov)
    elif model_name == "ridge":
        model.fit(train_gdata, train_pheno)
        preds = model.predict(test_gdata)
    else:
        return

    runtime = time.time() - t0

    # Evaluate against TBV
    if len(test_tbv) > 0:
        metrics = evaluate_predictions(test_tbv, preds, truth_col="TBV")
        summary_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": split.split_type,
            "fold_id": split.fold_id, "eval_type": "holdout",
            "truth_col": "TBV", **metrics,
            "runtime_seconds": round(runtime, 4), "memory_mb": np.nan,
            "status": "OK", "message": "",
        })

    # Evaluate against trait_value
    if len(test_pheno) > 0:
        metrics_p = evaluate_predictions(test_pheno, preds, truth_col="trait_value")
        summary_rows.append({
            "scenario_id": scenario_id, "replicate_id": replicate_id,
            "model_name": model_name, "split_type": split.split_type,
            "fold_id": split.fold_id, "eval_type": "holdout",
            "truth_col": "trait_value", **metrics_p,
            "runtime_seconds": round(runtime, 4), "memory_mb": np.nan,
            "status": "OK", "message": "",
        })


def _build_summary_by_model(summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results by model."""
    if len(summary) == 0:
        return pd.DataFrame()
    metric_cols = ["Pearson_r", "Spearman_r", "MSE", "runtime_seconds"]
    available = [c for c in metric_cols if c in summary.columns]
    grouped = summary.groupby(["model_name", "eval_type", "truth_col"]).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in available},
        **{f"std_{c}": (c, "std") for c in available if c != "MSE"},
    ).reset_index()
    return grouped


def _build_summary_by_scenario(summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results by scenario and model."""
    if len(summary) == 0:
        return pd.DataFrame()
    metric_cols = ["Pearson_r", "Spearman_r", "MSE"]
    available = [c for c in metric_cols if c in summary.columns]
    grouped = summary.groupby(["scenario_id", "model_name", "eval_type"]).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in available},
    ).reset_index()
    return grouped


def _build_summary_by_split(summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results by split type and model."""
    if len(summary) == 0:
        return pd.DataFrame()
    metric_cols = ["Pearson_r", "Spearman_r", "MSE"]
    available = [c for c in metric_cols if c in summary.columns]
    grouped = summary.groupby(["split_type", "model_name"]).agg(
        n_runs=("Pearson_r", "count"),
        **{f"mean_{c}": (c, "mean") for c in available},
    ).reset_index()
    return grouped


def run_benchmark_from_config(
    config_path: str | Path,
    output_dir: str | Path | None = None,
) -> BenchmarkResult:
    """Run benchmark from a YAML config file.

    Args:
        config_path: Path to benchmark YAML config.
        output_dir: Optional output directory override.

    Returns:
        BenchmarkResult.
    """
    config = BenchmarkConfig.from_yaml(config_path)
    if output_dir:
        config.output_dir = str(output_dir)
    return run_benchmark(config)
