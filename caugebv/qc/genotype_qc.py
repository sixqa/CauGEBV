"""
Genotype Quality Control module for CauGEBV.

Provides QC functions for genotype data including:
- SNP missing rate filtering
- Sample missing rate filtering
- Minor allele frequency (MAF) filtering
- Genotype dosage imputation
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Tuple
import warnings
import numpy as np
import pandas as pd
from scipy import stats

from ..io.vcf_reader import GenotypeData


@dataclass
class GenotypeQCConfig:
    """Configuration for genotype QC."""
    max_snp_missing: float = 0.2
    max_sample_missing: float = 0.2
    min_maf: float = 0.01
    imputation_method: Literal["mean", "mode", "none"] = "mean"
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0 <= self.max_snp_missing <= 1:
            raise ValueError(f"max_snp_missing must be in [0, 1], got {self.max_snp_missing}")
        if not 0 <= self.max_sample_missing <= 1:
            raise ValueError(f"max_sample_missing must be in [0, 1], got {self.max_sample_missing}")
        if not 0 <= self.min_maf <= 0.5:
            raise ValueError(f"min_maf must be in [0, 0.5], got {self.min_maf}")


@dataclass
class GenotypeQCResult:
    """Result of genotype QC."""
    genotype_data: GenotypeData
    snp_qc_summary: pd.DataFrame
    sample_qc_summary: pd.DataFrame
    qc_report: dict[str, Any]


def calculate_snp_missing_rate(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate missing rate for each SNP (column-wise).
    
    Args:
        dosage: Genotype dosage array (samples x snps)
        
    Returns:
        Array of missing rates per SNP
    """
    n_samples = dosage.shape[0]
    if n_samples == 0:
        return np.array([])
    return np.isnan(dosage).sum(axis=0) / n_samples


def calculate_sample_missing_rate(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate missing rate for each sample (row-wise).
    
    Args:
        dosage: Genotype dosage array (samples x snps)
        
    Returns:
        Array of missing rates per sample
    """
    n_snps = dosage.shape[1]
    if n_snps == 0:
        return np.array([])
    return np.isnan(dosage).sum(axis=1) / n_snps


def calculate_maf(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate minor allele frequency for each SNP.
    
    Args:
        dosage: Genotype dosage array (samples x snps)
        
    Returns:
        Array of MAF values per SNP
    """
    n_snps = dosage.shape[1]
    maf = np.zeros(n_snps)
    
    for i in range(n_snps):
        snp_dosage = dosage[:, i]
        valid = snp_dosage[~np.isnan(snp_dosage)]
        
        if len(valid) == 0:
            maf[i] = 0.0
        else:
            # Calculate allele frequency
            mean_dosage = np.mean(valid)
            p = mean_dosage / 2  # Alternative allele frequency
            # MAF is the minor allele frequency
            maf[i] = min(p, 1 - p)
    
    return maf


def filter_snps_by_missing_rate(
    data: GenotypeData,
    max_missing: float,
) -> GenotypeData:
    """
    Filter SNPs by missing rate.
    
    Args:
        data: GenotypeData object
        max_missing: Maximum allowed missing rate per SNP
        
    Returns:
        Filtered GenotypeData object
    """
    missing_rates = calculate_snp_missing_rate(data.dosage)
    mask = missing_rates <= max_missing
    
    filtered_snps = [s for s, m in zip(data.snps, mask) if m]
    filtered_dosage = data.dosage[:, mask]
    filtered_snp_metadata = data.snp_metadata[mask].reset_index(drop=True)
    
    return GenotypeData(
        samples=data.samples.copy(),
        snps=filtered_snps,
        dosage=filtered_dosage,
        snp_metadata=filtered_snp_metadata,
        sample_metadata=data.sample_metadata.copy(),
        source_vcf=data.source_vcf,
    )


def filter_samples_by_missing_rate(
    data: GenotypeData,
    max_missing: float,
) -> GenotypeData:
    """
    Filter samples by missing rate.
    
    Args:
        data: GenotypeData object
        max_missing: Maximum allowed missing rate per sample
        
    Returns:
        Filtered GenotypeData object
    """
    missing_rates = calculate_sample_missing_rate(data.dosage)
    mask = missing_rates <= max_missing
    
    filtered_samples = [s for s, m in zip(data.samples, mask) if m]
    filtered_dosage = data.dosage[mask, :]
    filtered_sample_metadata = data.sample_metadata[mask].reset_index(drop=True)
    
    return GenotypeData(
        samples=filtered_samples,
        snps=data.snps.copy(),
        dosage=filtered_dosage,
        snp_metadata=data.snp_metadata.copy(),
        sample_metadata=filtered_sample_metadata,
        source_vcf=data.source_vcf,
    )


def filter_snps_by_maf(
    data: GenotypeData,
    min_maf: float,
) -> GenotypeData:
    """
    Filter SNPs by minor allele frequency.
    
    Args:
        data: GenotypeData object
        min_maf: Minimum minor allele frequency
        
    Returns:
        Filtered GenotypeData object
    """
    maf = calculate_maf(data.dosage)
    mask = maf >= min_maf
    
    filtered_snps = [s for s, m in zip(data.snps, mask) if m]
    filtered_dosage = data.dosage[:, mask]
    filtered_snp_metadata = data.snp_metadata[mask].reset_index(drop=True)
    
    return GenotypeData(
        samples=data.samples.copy(),
        snps=filtered_snps,
        dosage=filtered_dosage,
        snp_metadata=filtered_snp_metadata,
        sample_metadata=data.sample_metadata.copy(),
        source_vcf=data.source_vcf,
    )


def impute_dosage(
    data: GenotypeData,
    method: Literal["mean", "mode", "none"] = "mean",
) -> GenotypeData:
    """
    Impute missing genotype dosages.
    
    Args:
        data: GenotypeData object
        method: Imputation method ("mean", "mode", or "none")
        
    Returns:
        GenotypeData with imputed dosages
    """
    if method == "none":
        return data
    
    dosage = data.dosage.copy()
    n_snps = dosage.shape[1]
    
    for i in range(n_snps):
        snp_dosage = dosage[:, i]
        missing_mask = np.isnan(snp_dosage)
        
        if not missing_mask.any():
            continue
        
        valid = snp_dosage[~missing_mask]
        
        if len(valid) == 0:
            # All missing, impute with 0
            snp_dosage[missing_mask] = 0.0
        elif method == "mean":
            snp_dosage[missing_mask] = np.mean(valid)
        elif method == "mode":
            # For discrete dosages (0, 1, 2), find most common
            mode_result = stats.mode(valid, keepdims=True)
            mode_value = mode_result.mode[0]
            snp_dosage[missing_mask] = mode_value
    
    # Update metadata
    snp_metadata = data.snp_metadata.copy()
    snp_metadata['missing_rate'] = calculate_snp_missing_rate(dosage)
    
    sample_metadata = data.sample_metadata.copy()
    sample_metadata['missing_rate'] = calculate_sample_missing_rate(dosage)
    
    return GenotypeData(
        samples=data.samples.copy(),
        snps=data.snps.copy(),
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf=data.source_vcf,
    )


def run_genotype_qc(
    data: GenotypeData,
    config: Optional[GenotypeQCConfig] = None,
) -> GenotypeQCResult:
    """
    Run complete genotype QC pipeline.
    
    Args:
        data: GenotypeData object
        config: QC configuration (uses defaults if None)
        
    Returns:
        GenotypeQCResult with filtered data and QC reports
    """
    if config is None:
        config = GenotypeQCConfig()
    
    # Record initial counts
    n_samples_before = len(data.samples)
    n_snps_before = len(data.snps)
    
    qc_report = {
        "input": {
            "n_samples": n_samples_before,
            "n_snps": n_snps_before,
        },
        "filters": [],
    }
    
    current_data = data
    
    # Step 1: Filter SNPs by missing rate
    current_data = filter_snps_by_missing_rate(
        current_data, config.max_snp_missing
    )
    n_snps_after_missing = len(current_data.snps)
    qc_report["filters"].append({
        "step": "snp_missing_rate",
        "threshold": config.max_snp_missing,
        "n_snps_before": n_snps_before,
        "n_snps_after": n_snps_after_missing,
        "n_snps_removed": n_snps_before - n_snps_after_missing,
    })
    
    # Step 2: Filter samples by missing rate
    current_data = filter_samples_by_missing_rate(
        current_data, config.max_sample_missing
    )
    n_samples_after_missing = len(current_data.samples)
    qc_report["filters"].append({
        "step": "sample_missing_rate",
        "threshold": config.max_sample_missing,
        "n_samples_before": n_samples_before,
        "n_samples_after": n_samples_after_missing,
        "n_samples_removed": n_samples_before - n_samples_after_missing,
    })
    
    # Step 3: Filter SNPs by MAF
    n_snps_before_maf = len(current_data.snps)
    current_data = filter_snps_by_maf(current_data, config.min_maf)
    n_snps_after_maf = len(current_data.snps)
    qc_report["filters"].append({
        "step": "maf",
        "threshold": config.min_maf,
        "n_snps_before": n_snps_before_maf,
        "n_snps_after": n_snps_after_maf,
        "n_snps_removed": n_snps_before_maf - n_snps_after_maf,
    })
    
    # Step 4: Impute missing values
    if config.imputation_method != "none":
        current_data = impute_dosage(current_data, config.imputation_method)
        qc_report["imputation"] = {
            "method": config.imputation_method,
            "applied": True,
        }
    else:
        qc_report["imputation"] = {
            "method": "none",
            "applied": False,
        }
    
    # Final counts
    qc_report["output"] = {
        "n_samples": len(current_data.samples),
        "n_snps": len(current_data.snps),
    }
    
    # Generate QC summaries
    snp_qc_summary = current_data.snp_metadata.copy()
    snp_qc_summary['maf'] = calculate_maf(current_data.dosage)
    snp_qc_summary['missing_rate'] = calculate_snp_missing_rate(current_data.dosage)
    
    sample_qc_summary = current_data.sample_metadata.copy()
    sample_qc_summary['missing_rate'] = calculate_sample_missing_rate(current_data.dosage)
    
    return GenotypeQCResult(
        genotype_data=current_data,
        snp_qc_summary=snp_qc_summary,
        sample_qc_summary=sample_qc_summary,
        qc_report=qc_report,
    )


# Legacy class for backward compatibility
class GenotypeQC:
    """
    Quality control for genotype data (legacy interface).
    
    Use run_genotype_qc() function instead for new code.
    """
    
    def __init__(
        self,
        snp_missing_threshold: float = 0.1,
        sample_missing_threshold: float = 0.1,
        min_maf: float = 0.01,
        max_maf: float = 0.5,
    ):
        """Initialize genotype QC parameters."""
        self.snp_missing_threshold = snp_missing_threshold
        self.sample_missing_threshold = sample_missing_threshold
        self.min_maf = min_maf
        self.max_maf = max_maf
    
    def filter_snp_missing_rate(
        self, dosage: np.ndarray, snp_ids: list
    ) -> Tuple[np.ndarray, list]:
        """Filter SNPs by missing rate."""
        missing_rates = calculate_snp_missing_rate(dosage)
        mask = missing_rates <= self.snp_missing_threshold
        return dosage[:, mask], [s for s, m in zip(snp_ids, mask) if m]
    
    def filter_sample_missing_rate(
        self, dosage: np.ndarray, sample_ids: list
    ) -> Tuple[np.ndarray, list]:
        """Filter samples by missing rate."""
        missing_rates = calculate_sample_missing_rate(dosage)
        mask = missing_rates <= self.sample_missing_threshold
        return dosage[mask, :], [s for s, m in zip(sample_ids, mask) if m]
    
    def calculate_maf(self, dosage: np.ndarray) -> np.ndarray:
        """Calculate minor allele frequency."""
        return calculate_maf(dosage)
    
    def impute_missing(self, dosage: np.ndarray, method: str = "mean") -> np.ndarray:
        """Impute missing genotype values."""
        # Create temporary GenotypeData for imputation
        n_samples, n_snps = dosage.shape
        temp_data = GenotypeData(
            samples=[f"S{i}" for i in range(n_samples)],
            snps=[f"SNP{i}" for i in range(n_snps)],
            dosage=dosage,
            snp_metadata=pd.DataFrame({'snp_id': [f"SNP{i}" for i in range(n_snps)]}),
            sample_metadata=pd.DataFrame({'sample_id': [f"S{i}" for i in range(n_samples)]}),
            source_vcf="temp",
        )
        imputed = impute_dosage(temp_data, method)
        return imputed.dosage
