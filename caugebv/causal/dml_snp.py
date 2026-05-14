"""
DML SNP effect estimator for CauGEBV.

Uses Double Machine Learning with cross-fitting to estimate
confounder-adjusted SNP effects. Produces DML-prioritized SNP
effect sizes, standard errors, p-values, and stability scores.
"""

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from scipy import stats as scipy_stats

from ..io.vcf_reader import GenotypeData


@dataclass
class DMLSNPConfig:
    """Configuration for DML SNP effect estimation."""

    trait_name: str = "body_weight"
    confounder_columns: list[str] | None = None
    categorical_columns: list[str] | None = None
    numeric_columns: list[str] | None = None
    n_splits: int = 3
    max_snps: int | None = None
    min_maf: float = 0.0
    random_seed: int = 20260511
    outcome_model: str = "ridge"
    treatment_model: str = "ridge"
    n_jobs: int = 1

    def __post_init__(self):
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2")


@dataclass
class DMLSNPResult:
    """Container for DML SNP effect estimates."""

    effects: pd.DataFrame
    config: DMLSNPConfig
    model_info: dict[str, Any] = field(default_factory=dict)


def run_dml_snp_effects(
    genotype_data: GenotypeData,
    phenotype: pd.DataFrame,
    covariates: pd.DataFrame,
    config: DMLSNPConfig | None = None,
) -> DMLSNPResult:
    """Run DML SNP effect estimation across all (or max_snps) SNPs.

    For each SNP j:
      T = dosage[: , j]
      Y = trait_value
      W = confounder matrix

    Cross-fitting: for each fold k:
      Y_resid = Y_test - E[Y|W]_train(W_test)
      T_resid = T_test - E[T|W]_train(W_test)
      theta_k = mean(Y_resid * T_resid) / var(T_resid)

    Final: beta_dml = mean(theta_k), se_dml = std(theta_k)/sqrt(K)

    Also computes naive beta (simple OLS of Y ~ T) for comparison.
    """
    if config is None:
        config = DMLSNPConfig()

    # Lazy imports to avoid circular dependency
    from ..models.utils import (
        align_phenotype_to_samples,
        check_no_nan_dosage,
        filter_trait_dataframe,
    )

    check_no_nan_dosage(genotype_data.dosage, context="DML SNP")

    # Align phenotype
    pheno = filter_trait_dataframe(phenotype, config.trait_name)
    y = align_phenotype_to_samples(pheno, genotype_data.samples)

    # Build confounder matrix
    W, conf_cols_used = _build_confounder_matrix(
        genotype_data, covariates, config,
    )

    # Filter to complete cases
    valid_mask = ~np.isnan(y)
    if np.isnan(W).any(axis=1).any():
        valid_mask = valid_mask & ~np.isnan(W).any(axis=1)

    y_valid = y[valid_mask]
    W_valid = W[valid_mask]
    dosage_valid = genotype_data.dosage[valid_mask]
    snp_ids = list(genotype_data.snps)

    n_snps = len(snp_ids)
    if config.max_snps is not None:
        n_snps = min(n_snps, config.max_snps)

    results = []
    n_samples = len(y_valid)

    # Set up KFold for cross-fitting
    kf = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)

    # Pre-fit confounder models? No — fit per fold for both outcome and treatment.
    # But we can fit a single OLS for naive beta:
    naive_results = _compute_naive_betas(dosage_valid, y_valid, snp_ids[:n_snps], config.min_maf)

    for i in range(n_snps):
        T = dosage_valid[:, i]
        snp_id = snp_ids[i]

        # Skip monomorphic
        maf_val = np.clip(np.mean(T) / 2.0, 0.0, 0.5)
        maf_val = min(maf_val, 1.0 - maf_val)
        if maf_val < config.min_maf or np.std(T) < 1e-15:
            results.append({
                "snp_id": snp_id, "chr": "", "pos": 0, "ref": "", "alt": "",
                "maf": maf_val,
                "beta_dml": 0.0, "se_dml": np.nan, "pvalue_dml": 1.0,
                "beta_naive": 0.0, "pvalue_naive": 1.0,
                "n_samples": n_samples, "n_non_missing": n_samples,
                "stability_score": 0.0,
            })
            continue

        # Cross-fitting
        theta_folds = []
        for train_idx, test_idx in kf.split(T):
            T_train, T_test = T[train_idx], T[test_idx]
            Y_train, Y_test = y_valid[train_idx], y_valid[test_idx]
            W_train, W_test = W_valid[train_idx], W_valid[test_idx]

            # Fit outcome model: Y ~ W
            model_y = RidgeCV(alphas=[0.1, 1.0, 10.0])
            model_y.fit(W_train, Y_train)
            Y_resid = Y_test - model_y.predict(W_test)

            # Fit treatment model: T ~ W
            model_t = RidgeCV(alphas=[0.1, 1.0, 10.0])
            model_t.fit(W_train, T_train)
            T_resid = T_test - model_t.predict(W_test)

            if np.var(T_resid) > 1e-15:
                theta = np.mean(Y_resid * T_resid) / np.var(T_resid)
                theta_folds.append(theta)

        if len(theta_folds) < 2:
            beta_dml = np.nan
            se_dml = np.nan
            pvalue_dml = np.nan
            stability = 0.0
        else:
            beta_dml = float(np.mean(theta_folds))
            se_dml = float(np.std(theta_folds, ddof=1) / np.sqrt(len(theta_folds)))
            if se_dml > 1e-15:
                pvalue_dml = float(2 * scipy_stats.t.sf(abs(beta_dml / se_dml), df=len(theta_folds) - 1))
            else:
                pvalue_dml = 0.0
            denom = float(np.abs(beta_dml) + 1e-10)
            stability = float(1.0 / (1.0 + np.std(theta_folds) / denom))

        # Get naive counterpart
        naive_row = naive_results.get(snp_id, {"beta": np.nan, "pvalue": np.nan})

        results.append({
            "snp_id": snp_id,
            "chr": genotype_data.snp_metadata.iloc[i]["chr"] if i < len(genotype_data.snp_metadata) else "",
            "pos": int(genotype_data.snp_metadata.iloc[i]["pos"]) if i < len(genotype_data.snp_metadata) else 0,
            "ref": str(genotype_data.snp_metadata.iloc[i]["ref"]) if i < len(genotype_data.snp_metadata) else "",
            "alt": str(genotype_data.snp_metadata.iloc[i]["alt"]) if i < len(genotype_data.snp_metadata) else "",
            "maf": maf_val,
            "beta_dml": beta_dml,
            "se_dml": se_dml,
            "pvalue_dml": pvalue_dml,
            "beta_naive": naive_row["beta"],
            "pvalue_naive": naive_row["pvalue"],
            "n_samples": n_samples,
            "n_non_missing": n_samples,
            "stability_score": stability,
        })

    effects = pd.DataFrame(results)
    return DMLSNPResult(
        effects=effects,
        config=config,
        model_info={
            "n_snps_analyzed": n_snps,
            "n_confounder_columns": len(conf_cols_used),
            "confounder_columns": conf_cols_used,
            "cross_fitting_folds": config.n_splits,
        },
    )


def _build_confounder_matrix(
    genotype_data, covariates, config,
) -> tuple[np.ndarray, list[str]]:
    """Build confounder matrix W from covariates."""
    if config.confounder_columns is None:
        cols = [c for c in covariates.columns if c != "sample_id"]
    else:
        cols = [c for c in config.confounder_columns if c in covariates.columns]

    # Determine categorical vs numeric
    specified_cats = config.categorical_columns or []
    specified_nums = config.numeric_columns or []

    if specified_cats or specified_nums:
        cats = [c for c in cols if c in specified_cats]
        nums = [c for c in cols if c in specified_nums]
    else:
        # Auto-detect: try numeric conversion
        cats = []
        nums = []
        for c in cols:
            if c not in covariates.columns:
                continue
            try:
                pd.to_numeric(covariates[c], errors='raise')
                nums.append(c)
            except (ValueError, TypeError):
                cats.append(c)

    transformers = []
    if nums:
        transformers.append(("num", StandardScaler(), nums))
    if cats:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))

    if not transformers:
        # No confounders — use intercept
        W = np.ones((len(genotype_data.samples), 1))
        return W, ["intercept"]

    # Align covariates to genotype sample order
    sample_order = genotype_data.samples
    cov_aligned = covariates.set_index("sample_id").reindex(sample_order)
    ct = ColumnTransformer(transformers, remainder="drop")
    W = ct.fit_transform(cov_aligned)
    return W, cols


def _compute_naive_betas(
    dosage: np.ndarray, y: np.ndarray, snp_ids: list[str], min_maf: float,
) -> dict[str, dict]:
    """Compute naive OLS beta for each SNP (no confounder adjustment)."""
    results = {}
    for i, snp_id in enumerate(snp_ids):
        T = dosage[:, i]
        if np.std(T) < 1e-15:
            results[snp_id] = {"beta": 0.0, "pvalue": 1.0}
            continue
        slope, intercept, r_val, p_val, std_err = scipy_stats.linregress(T, y)
        results[snp_id] = {"beta": float(slope), "pvalue": float(p_val)}
    return results
