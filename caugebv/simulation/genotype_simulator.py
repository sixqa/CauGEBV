"""
Genotype dosage simulator for CauGEBV.

Generates synthetic SNP genotype data under Hardy-Weinberg equilibrium
with configurable MAF distribution, family/population structure,
and missing data.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class GenotypeSimulationConfig:
    """Configuration for genotype dosage simulation."""

    n_samples: int = 100
    n_snps: int = 1000
    n_chromosomes: int = 5
    n_families: int = 10
    n_populations: int = 2
    maf_min: float = 0.05
    maf_max: float = 0.5
    missing_rate: float = 0.01
    random_seed: int = 20260511
    scenario_id: str = "simple_additive"
    replicate_id: str = "rep_001"


@dataclass
class SimulatedGenotype:
    """Container for simulated genotype data."""

    dosage: np.ndarray
    sample_metadata: pd.DataFrame
    snp_metadata: pd.DataFrame
    config: GenotypeSimulationConfig


def simulate_genotype_dosage(
    config: GenotypeSimulationConfig,
) -> SimulatedGenotype:
    """
    Simulate genotype dosage matrix with metadata.

    Generates biallelic SNP genotypes under Hardy-Weinberg equilibrium.
    Each SNP has a random MAF sampled uniformly from [maf_min, maf_max].
    Dosage values are 0, 1, 2 for homozygous reference, heterozygous,
    and homozygous alternate. Missing values are encoded as NaN.

    Args:
        config: GenotypeSimulationConfig with simulation parameters.

    Returns:
        SimulatedGenotype with dosage array and metadata DataFrames.
    """
    rng = np.random.default_rng(config.random_seed)

    # Generate sample IDs
    sample_ids = [f"S{i:04d}" for i in range(1, config.n_samples + 1)]

    # Generate sample metadata with covariate structure
    sample_metadata = _generate_sample_metadata(config, sample_ids, rng)

    # Generate SNP IDs and MAF
    snp_metadata = _generate_snp_metadata(config, rng)

    # Generate dosage matrix under HWE
    dosage = np.full((config.n_samples, config.n_snps), np.nan, dtype=float)
    mafs = snp_metadata["maf"].values

    for i in range(config.n_snps):
        p = 1.0 - mafs[i]  # Reference allele frequency
        q = mafs[i]         # Alternate allele frequency
        freq_aa = p * p
        freq_Aa = 2 * p * q
        freq_AA = q * q
        dosage[:, i] = rng.choice(
            [0.0, 1.0, 2.0],
            size=config.n_samples,
            p=[freq_aa, freq_Aa, freq_AA],
        )

    # Introduce missing values
    if config.missing_rate > 0:
        missing_mask = rng.random(dosage.shape) < config.missing_rate
        dosage[missing_mask] = np.nan

    return SimulatedGenotype(
        dosage=dosage,
        sample_metadata=sample_metadata,
        snp_metadata=snp_metadata,
        config=config,
    )


def _generate_sample_metadata(
    config: GenotypeSimulationConfig,
    sample_ids: list,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate sample metadata with covariate structure."""
    n = config.n_samples

    # Assign families (balanced)
    samples_per_family = n // config.n_families
    remainder = n % config.n_families
    family_ids = []
    for f in range(config.n_families):
        count = samples_per_family + (1 if f < remainder else 0)
        family_ids.extend([f"F{f + 1:03d}"] * count)
    rng.shuffle(family_ids)

    # Assign populations (balanced)
    samples_per_pop = n // config.n_populations
    remainder_pop = n % config.n_populations
    population_ids = []
    for p in range(config.n_populations):
        count = samples_per_pop + (1 if p < remainder_pop else 0)
        population_ids.extend([f"P{p + 1:03d}"] * count)
    rng.shuffle(population_ids)

    # Assign batches (4 samples per batch)
    n_batches = max(1, n // 4)
    samples_per_batch = n // n_batches
    remainder_batch = n % n_batches
    batch_ids = []
    for b in range(n_batches):
        count = samples_per_batch + (1 if b < remainder_batch else 0)
        batch_ids.extend([f"B{b + 1:03d}"] * count)
    rng.shuffle(batch_ids)

    # Assign ponds (8 samples per pond)
    n_ponds = max(1, n // 8)
    samples_per_pond = n // n_ponds
    remainder_pond = n % n_ponds
    pond_ids = []
    for p_idx in range(n_ponds):
        count = samples_per_pond + (1 if p_idx < remainder_pond else 0)
        pond_ids.extend([f"Pond{p_idx + 1:03d}"] * count)
    rng.shuffle(pond_ids)

    # Sex
    sex = rng.choice(["M", "F"], size=n)

    # Age (uniform 1-3)
    age = rng.uniform(1.0, 3.0, size=n)

    # Body size (normal with some dependency on sex)
    body_size = np.where(
        sex == "M",
        rng.normal(10.0, 2.0, size=n),
        rng.normal(9.0, 2.0, size=n),
    )

    return pd.DataFrame({
        "sample_id": sample_ids,
        "family_id": family_ids,
        "population_id": population_ids,
        "batch_id": batch_ids,
        "pond_id": pond_ids,
        "sex": sex,
        "age": np.round(age, 2),
        "body_size": np.round(body_size, 2),
    })


def _generate_snp_metadata(
    config: GenotypeSimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate SNP metadata with chromosome, position, alleles, and MAF."""
    n = config.n_snps
    bases = ["A", "C", "G", "T"]

    # Distribute SNPs across chromosomes
    chroms = []
    positions = []
    snps_per_chrom = n // config.n_chromosomes
    remainder = n % config.n_chromosomes

    for c in range(config.n_chromosomes):
        count = snps_per_chrom + (1 if c < remainder else 0)
        chroms.extend([f"chr{c + 1}"] * count)
        positions.extend(rng.integers(1000, 50000000, size=count).tolist())

    # Generate alleles
    ref_bases = rng.choice(bases, size=n)
    alt_bases = []
    for ref in ref_bases:
        other = [b for b in bases if b != ref]
        alt_bases.append(rng.choice(other))
    alt_bases = np.array(alt_bases)

    # Sample MAFs
    mafs = rng.uniform(config.maf_min, config.maf_max, size=n)

    # Generate SNP IDs
    snp_ids = [
        f"{chroms[i]}_{positions[i]}_{ref_bases[i]}_{alt_bases[i]}"
        for i in range(n)
    ]

    return pd.DataFrame({
        "snp_id": snp_ids,
        "chr": chroms,
        "pos": positions,
        "ref": ref_bases,
        "alt": alt_bases,
        "maf": np.round(mafs, 6),
        "is_qtn": False,
        "true_effect": np.nan,
        "effect_type": "",
        "scenario_id": config.scenario_id,
        "replicate_id": config.replicate_id,
    })
