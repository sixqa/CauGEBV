"""
Causal inference module for CauGEBV.

Provides GWAS scan, DML SNP effect estimation, and causal-assisted weight building.
"""

from .gwas_scan import run_single_snp_gwas
from .dml_snp import DMLSNPConfig, DMLSNPResult, run_dml_snp_effects
from .causal_weight import CausalWeightConfig, CausalWeightResult, build_causal_weights

__all__ = [
    "run_single_snp_gwas",
    "DMLSNPConfig",
    "DMLSNPResult",
    "run_dml_snp_effects",
    "CausalWeightConfig",
    "CausalWeightResult",
    "build_causal_weights",
]
