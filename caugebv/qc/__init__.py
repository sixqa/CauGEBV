"""
Quality Control module for CauGEBV.

Provides QC functions for genotypes, phenotypes, and covariates.
"""

from .genotype_qc import (
    GenotypeQC,
    GenotypeQCConfig,
    GenotypeQCResult,
    filter_snps_by_missing_rate,
    filter_samples_by_missing_rate,
    filter_snps_by_maf,
    impute_dosage,
    run_genotype_qc,
    calculate_snp_missing_rate,
    calculate_sample_missing_rate,
    calculate_maf,
)
from .phenotype_qc import (
    PhenotypeQC,
    PhenotypeQCConfig,
    PhenotypeQCResult,
    read_phenotype,
    validate_phenotype_schema,
    run_phenotype_qc,
)
from .covariate_qc import (
    CovariateQC,
    CovariateQCConfig,
    CovariateQCResult,
    read_covariates,
    validate_covariate_schema,
    run_covariate_qc,
)
from .alignment import (
    AlignedDataset,
    align_genotype_phenotype_covariates,
    align_qc_results,
)

__all__ = [
    # Genotype QC
    "GenotypeQC",
    "GenotypeQCConfig",
    "GenotypeQCResult",
    "filter_snps_by_missing_rate",
    "filter_samples_by_missing_rate",
    "filter_snps_by_maf",
    "impute_dosage",
    "run_genotype_qc",
    "calculate_snp_missing_rate",
    "calculate_sample_missing_rate",
    "calculate_maf",
    # Phenotype QC
    "PhenotypeQC",
    "PhenotypeQCConfig",
    "PhenotypeQCResult",
    "read_phenotype",
    "validate_phenotype_schema",
    "run_phenotype_qc",
    # Covariate QC
    "CovariateQC",
    "CovariateQCConfig",
    "CovariateQCResult",
    "read_covariates",
    "validate_covariate_schema",
    "run_covariate_qc",
    # Alignment
    "AlignedDataset",
    "align_genotype_phenotype_covariates",
    "align_qc_results",
]
