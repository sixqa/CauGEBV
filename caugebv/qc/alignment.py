"""
Sample alignment module for CauGEBV.

Aligns genotype, phenotype, and covariate data by sample_id.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
import warnings
import numpy as np
import pandas as pd

from ..io.vcf_reader import GenotypeData
from .genotype_qc import GenotypeQCResult
from .phenotype_qc import PhenotypeQCResult
from .covariate_qc import CovariateQCResult


@dataclass
class AlignedDataset:
    """Aligned dataset containing genotype, phenotype, and covariates."""
    genotype_data: GenotypeData
    phenotype: pd.DataFrame
    covariates: pd.DataFrame
    sample_ids: list[str]
    alignment_report: dict[str, Any]


def align_genotype_phenotype_covariates(
    genotype_data: GenotypeData,
    phenotype: pd.DataFrame,
    covariates: Optional[pd.DataFrame] = None,
    *,
    sample_col: str = "sample_id",
    trait_name: Optional[str] = None,
) -> AlignedDataset:
    """
    Align genotype, phenotype, and covariates by sample_id.
    
    Args:
        genotype_data: GenotypeData object
        phenotype: Phenotype DataFrame
        covariates: Covariates DataFrame (optional)
        sample_col: Name of sample ID column
        trait_name: If specified, filter phenotype to this trait only
        
    Returns:
        AlignedDataset with aligned data
        
    Raises:
        ValueError: If no common samples found
    """
    # Get sample sets
    genotype_samples = set(genotype_data.samples)
    phenotype_samples = set(phenotype[sample_col].unique())
    
    if covariates is not None:
        covariate_samples = set(covariates[sample_col].unique())
    else:
        covariate_samples = set()
    
    # Find common samples
    if covariates is not None:
        common_samples = genotype_samples & phenotype_samples & covariate_samples
    else:
        common_samples = genotype_samples & phenotype_samples
    
    # Find samples unique to each dataset
    genotype_only = genotype_samples - phenotype_samples - covariate_samples
    phenotype_only = phenotype_samples - genotype_samples - covariate_samples
    covariate_only = covariate_samples - genotype_samples - phenotype_samples
    
    # Create alignment report
    alignment_report = {
        "input": {
            "n_genotype_samples": len(genotype_samples),
            "n_phenotype_samples": len(phenotype_samples),
            "n_covariate_samples": len(covariate_samples) if covariates is not None else 0,
        },
        "output": {
            "n_common_samples": len(common_samples),
            "genotype_only_samples": sorted(list(genotype_only)),
            "phenotype_only_samples": sorted(list(phenotype_only)),
            "covariate_only_samples": sorted(list(covariate_only)) if covariates is not None else [],
        },
        "sample_counts": {
            "genotype_only": len(genotype_only),
            "phenotype_only": len(phenotype_only),
            "covariate_only": len(covariate_only) if covariates is not None else 0,
        }
    }
    
    # Check for common samples
    if len(common_samples) == 0:
        raise ValueError(
            f"No common samples found between datasets. "
            f"Genotype samples: {len(genotype_samples)}, "
            f"Phenotype samples: {len(phenotype_samples)}, "
            f"Covariate samples: {len(covariate_samples) if covariates is not None else 0}"
        )
    
    # Sort common samples to maintain consistent order
    common_sample_list = sorted(list(common_samples))
    
    # Filter genotype data
    genotype_sample_indices = [genotype_data.samples.index(s) for s in common_sample_list]
    aligned_genotype = GenotypeData(
        samples=common_sample_list,
        snps=genotype_data.snps.copy(),
        dosage=genotype_data.dosage[genotype_sample_indices, :],
        snp_metadata=genotype_data.snp_metadata.copy(),
        sample_metadata=genotype_data.sample_metadata.iloc[genotype_sample_indices].reset_index(drop=True),
        source_vcf=genotype_data.source_vcf,
    )
    
    # Filter phenotype
    aligned_phenotype = phenotype[phenotype[sample_col].isin(common_sample_list)].copy()
    
    # If trait_name specified, filter to that trait
    if trait_name is not None:
        aligned_phenotype = aligned_phenotype[aligned_phenotype['trait_name'] == trait_name].copy()
    
    # Sort by sample_id to match genotype order
    aligned_phenotype = aligned_phenotype.set_index(sample_col).reindex(common_sample_list).reset_index()
    
    # Filter and align covariates
    if covariates is not None:
        aligned_covariates = covariates[covariates[sample_col].isin(common_sample_list)].copy()
        aligned_covariates = aligned_covariates.set_index(sample_col).reindex(common_sample_list).reset_index()
    else:
        aligned_covariates = pd.DataFrame({sample_col: common_sample_list})
    
    return AlignedDataset(
        genotype_data=aligned_genotype,
        phenotype=aligned_phenotype,
        covariates=aligned_covariates,
        sample_ids=common_sample_list,
        alignment_report=alignment_report,
    )


def align_qc_results(
    genotype_qc_result: GenotypeQCResult,
    phenotype_qc_result: PhenotypeQCResult,
    covariate_qc_result: Optional[CovariateQCResult] = None,
    *,
    sample_col: str = "sample_id",
    trait_name: Optional[str] = None,
) -> AlignedDataset:
    """
    Align QC results from genotype, phenotype, and covariate QC.
    
    Args:
        genotype_qc_result: Result from run_genotype_qc
        phenotype_qc_result: Result from run_phenotype_qc
        covariate_qc_result: Result from run_covariate_qc (optional)
        sample_col: Name of sample ID column
        trait_name: If specified, filter phenotype to this trait only
        
    Returns:
        AlignedDataset with aligned data
    """
    covariates = covariate_qc_result.covariates if covariate_qc_result is not None else None
    
    return align_genotype_phenotype_covariates(
        genotype_data=genotype_qc_result.genotype_data,
        phenotype=phenotype_qc_result.phenotype,
        covariates=covariates,
        sample_col=sample_col,
        trait_name=trait_name,
    )
