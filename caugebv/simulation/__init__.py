"""
Data Simulation module for CauGEBV.

Provides tools for generating simulated genotype, phenotype, and covariate data
for testing and demonstration purposes.
"""

from .genotype_simulator import (
    GenotypeSimulationConfig,
    SimulatedGenotype,
    simulate_genotype_dosage,
)
from .phenotype_simulator import (
    PhenotypeSimulationConfig,
    SimulatedPhenotype,
    simulate_qtn_effects,
    calculate_true_breeding_value,
    simulate_phenotype,
)
from .toy_vcf_writer import write_snp_vcf
from .runner import run_simulation_from_config

__all__ = [
    "GenotypeSimulationConfig",
    "SimulatedGenotype",
    "simulate_genotype_dosage",
    "PhenotypeSimulationConfig",
    "SimulatedPhenotype",
    "simulate_qtn_effects",
    "calculate_true_breeding_value",
    "simulate_phenotype",
    "write_snp_vcf",
    "run_simulation_from_config",
]
