"""
CauGEBV: Causal-assisted Genomic Estimated Breeding Value

A Python package for calculating CauGEBV from SNP VCF genotype data,
phenotype data, covariates, and pedigree information.

This package provides:
- VCF reading and genotype dosage extraction
- Data quality control (QC) for genotypes, phenotypes, and covariates
- Traditional breeding value estimation methods (GBLUP, Ridge, etc.)
- Causal-assisted GEBV calculation with DML-prioritized SNP weights
- Cross-validation and model benchmarking
- Low-density SNP panel evaluation
- Automated report generation

Author: CauGEBV Development Team
Version: 0.0.1
"""

__version__ = "0.0.1"
__author__ = "CauGEBV Development Team"
__all__ = [
    "io",
    "qc",
    "simulation",
    "grm",
    "models",
    "causal",
    "benchmark",
    "panel",
    "evaluation",
    "report",
]

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Default paths
DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
