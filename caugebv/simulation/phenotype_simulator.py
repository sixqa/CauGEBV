"""
Phenotype, QTN, TBV, and covariate simulator for CauGEBV.

Generates synthetic trait data with causal QTN effects, true breeding values,
phenotypes with environmental noise and covariate confounding effects.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import date
import numpy as np
import pandas as pd


@dataclass
class PhenotypeSimulationConfig:
    """Configuration for phenotype and QTN simulation."""

    trait_name: str = "body_weight"
    unit: str = "g"
    n_qtn: int = 20
    heritability: float = 0.4
    effect_distribution: str = "normal"  # normal, exponential, mixed
    environmental_sd: float = 1.0
    family_effect_sd: float = 0.0
    population_effect_sd: float = 0.0
    batch_effect_sd: float = 0.0
    pond_effect_sd: float = 0.0
    gxe_effect: bool = False
    random_seed: int = 20260511
    scenario_id: str = "simple_additive"
    replicate_id: str = "rep_001"


@dataclass
class SimulatedPhenotype:
    """Container for simulated phenotype data."""

    phenotype: pd.DataFrame
    true_breeding_value: pd.DataFrame
    causal_qtn: pd.DataFrame
    snp_metadata: pd.DataFrame
    config: PhenotypeSimulationConfig


def simulate_qtn_effects(
    dosage: np.ndarray,
    snp_metadata: pd.DataFrame,
    config: PhenotypeSimulationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Randomly select QTN SNPs and assign effect sizes.

    Args:
        dosage: Genotype dosage matrix (samples x SNPs).
        snp_metadata: SNP metadata DataFrame.
        config: Phenotype simulation configuration.

    Returns:
        Tuple of (causal_qtn DataFrame, updated snp_metadata DataFrame).
    """
    rng = np.random.default_rng(config.random_seed)
    n_snps = len(snp_metadata)

    if config.n_qtn > n_snps:
        raise ValueError(
            f"n_qtn ({config.n_qtn}) cannot exceed n_snps ({n_snps})"
        )

    # Select QTN indices
    qtn_indices = rng.choice(n_snps, size=config.n_qtn, replace=False)
    qtn_indices.sort()

    # Generate effect sizes based on distribution
    if config.effect_distribution == "normal":
        effects = rng.normal(0, 1.0, size=config.n_qtn)
    elif config.effect_distribution == "exponential":
        effects = rng.exponential(0.5, size=config.n_qtn)
        signs = rng.choice([-1, 1], size=config.n_qtn)
        effects = effects * signs
    elif config.effect_distribution == "mixed":
        # Few large, many small
        n_large = max(1, config.n_qtn // 5)
        large_effects = rng.normal(0, 2.0, size=n_large)
        small_effects = rng.normal(0, 0.3, size=config.n_qtn - n_large)
        effects = np.concatenate([large_effects, small_effects])
        rng.shuffle(effects)
    else:
        raise ValueError(f"Unknown effect distribution: {config.effect_distribution}")

    # Update snp_metadata
    snp_meta = snp_metadata.copy()
    snp_meta["is_qtn"] = False
    snp_meta["true_effect"] = np.nan
    snp_meta["effect_type"] = ""

    is_qtn_mask = snp_meta.index.isin(qtn_indices)
    snp_meta.loc[is_qtn_mask, "is_qtn"] = True
    snp_meta.loc[is_qtn_mask, "true_effect"] = effects
    snp_meta.loc[is_qtn_mask, "effect_type"] = config.effect_distribution

    # Build causal_qtn DataFrame
    qtn_rows = snp_meta.iloc[qtn_indices].copy()
    qtn_rows["scenario_id"] = config.scenario_id
    qtn_rows["replicate_id"] = config.replicate_id

    causal_qtn = qtn_rows[[
        "scenario_id", "replicate_id", "snp_id", "chr", "pos",
        "ref", "alt", "true_effect", "effect_type", "maf",
    ]].reset_index(drop=True)

    return causal_qtn, snp_meta


def calculate_true_breeding_value(
    dosage: np.ndarray,
    causal_qtn: pd.DataFrame,
    snp_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate True Breeding Values (TBV) from QTN effects.

    TBV = sum(dosage_at_qtn * effect) for all causal QTNs.

    Args:
        dosage: Genotype dosage matrix (samples x SNPs).
        causal_qtn: DataFrame of causal QTN records.
        snp_metadata: SNP metadata DataFrame.

    Returns:
        DataFrame with sample_id, TBV, and components.
    """
    n_samples = dosage.shape[0]
    tbv = np.zeros(n_samples)

    qtn_snp_ids = set(causal_qtn["snp_id"].tolist())
    snp_id_to_idx = {sid: i for i, sid in enumerate(snp_metadata["snp_id"])}

    for _, qtn in causal_qtn.iterrows():
        snp_id = qtn["snp_id"]
        if snp_id in snp_id_to_idx:
            idx = snp_id_to_idx[snp_id]
            effect = qtn["true_effect"]
            snp_dosage = dosage[:, idx]
            tbv += np.nan_to_num(snp_dosage, nan=0.0) * effect

    df = pd.DataFrame({
        "sample_id": [f"S{i:04d}" for i in range(1, n_samples + 1)],
        "TBV": tbv,
        "additive_genetic_value": tbv,
        "causal_marker_value": tbv,
        "scenario_id": causal_qtn.iloc[0]["scenario_id"] if len(causal_qtn) > 0 else "",
        "replicate_id": causal_qtn.iloc[0]["replicate_id"] if len(causal_qtn) > 0 else "",
    })

    return df


def simulate_phenotype(
    dosage: np.ndarray,
    sample_metadata: pd.DataFrame,
    snp_metadata: pd.DataFrame,
    config: Optional[PhenotypeSimulationConfig] = None,
) -> SimulatedPhenotype:
    """
    Simulate complete phenotype data: QTN effects, TBV, and phenotype.

    phenotype = TBV + covariate_effects + environmental_noise (+ GxE)

    Args:
        dosage: Genotype dosage matrix (samples x SNPs).
        sample_metadata: Sample metadata DataFrame.
        snp_metadata: SNP metadata DataFrame.
        config: Phenotype simulation configuration.

    Returns:
        SimulatedPhenotype with phenotype, TBV, causal QTN, and updated SNP metadata.
    """
    if config is None:
        config = PhenotypeSimulationConfig()

    rng = np.random.default_rng(config.random_seed)
    n_samples = dosage.shape[0]
    sample_ids = sample_metadata["sample_id"].tolist()

    # Step 1: Simulate QTN effects
    causal_qtn, updated_snp_meta = simulate_qtn_effects(dosage, snp_metadata, config)

    # Step 2: Calculate TBV
    tbv_df = calculate_true_breeding_value(dosage, causal_qtn, updated_snp_meta)
    tbv = tbv_df["TBV"].values

    # Step 3: Generate covariate effects
    # Family effects
    family_effects = np.zeros(n_samples)
    if config.family_effect_sd > 0:
        families = sample_metadata["family_id"].unique()
        family_effect_map = {
            f: rng.normal(0, config.family_effect_sd) for f in families
        }
        family_effects = np.array([
            family_effect_map[sample_metadata.iloc[i]["family_id"]]
            for i in range(n_samples)
        ])

    # Population effects
    population_effects = np.zeros(n_samples)
    if config.population_effect_sd > 0:
        pops = sample_metadata["population_id"].unique()
        pop_effect_map = {
            p: rng.normal(0, config.population_effect_sd) for p in pops
        }
        population_effects = np.array([
            pop_effect_map[sample_metadata.iloc[i]["population_id"]]
            for i in range(n_samples)
        ])

    # Batch effects
    batch_effects = np.zeros(n_samples)
    if config.batch_effect_sd > 0:
        batches = sample_metadata["batch_id"].unique()
        batch_effect_map = {
            b: rng.normal(0, config.batch_effect_sd) for b in batches
        }
        batch_effects = np.array([
            batch_effect_map[sample_metadata.iloc[i]["batch_id"]]
            for i in range(n_samples)
        ])

    # Pond effects
    pond_effects = np.zeros(n_samples)
    if config.pond_effect_sd > 0:
        ponds = sample_metadata["pond_id"].unique()
        pond_effect_map = {
            p: rng.normal(0, config.pond_effect_sd) for p in ponds
        }
        pond_effects = np.array([
            pond_effect_map[sample_metadata.iloc[i]["pond_id"]]
            for i in range(n_samples)
        ])

    # Step 4: Calculate environmental noise based on heritability
    var_genetic = np.var(tbv) if np.var(tbv) > 0 else 1.0
    var_env_target = var_genetic * (1.0 - config.heritability) / config.heritability
    env_sd = np.sqrt(max(var_env_target, 0.0))
    env_noise = rng.normal(0, env_sd, size=n_samples) if env_sd > 0 else np.zeros(n_samples)

    # Apply environmental_sd scaling
    env_noise = env_noise * config.environmental_sd

    # Step 5: Assemble phenotype
    phenotype_values = tbv + family_effects + population_effects + batch_effects + pond_effects + env_noise

    # Step 6: GxE interaction (genotype x environment)
    if config.gxe_effect:
        gxe_interaction = tbv * rng.normal(1.0, 0.3, size=n_samples)
        phenotype_values = tbv + family_effects + population_effects + batch_effects + pond_effects + gxe_interaction + env_noise

    # Build phenotype DataFrame
    phenotype = pd.DataFrame({
        "sample_id": sample_ids,
        "trait_name": config.trait_name,
        "trait_value": np.round(phenotype_values, 6),
        "unit": config.unit,
        "measurement_date": date.today().isoformat(),
        "scenario_id": config.scenario_id,
        "replicate_id": config.replicate_id,
    })

    return SimulatedPhenotype(
        phenotype=phenotype,
        true_breeding_value=tbv_df,
        causal_qtn=causal_qtn,
        snp_metadata=updated_snp_meta,
        config=config,
    )
