"""
Batch simulation runner for CauGEBV.

Reads a simulation YAML config, iterates over scenarios and replicates,
and generates complete simulated datasets.
"""

from pathlib import Path
from typing import Union, Optional
import json
import csv
import yaml
from datetime import datetime

from .genotype_simulator import (
    GenotypeSimulationConfig,
    simulate_genotype_dosage,
)
from .phenotype_simulator import (
    PhenotypeSimulationConfig,
    simulate_phenotype,
)
from .toy_vcf_writer import write_snp_vcf


def run_simulation_from_config(
    config_path: Union[str, Path],
    output_dir: Union[str, Path],
) -> list[Path]:
    """
    Run batch simulation from a YAML configuration file.

    Iterates over all scenarios and replicates, generating complete
    simulated datasets including genotype VCF, phenotype, covariates,
    QTN list, true breeding values, and metadata files.

    Args:
        config_path: Path to simulation YAML config file.
        output_dir: Root output directory for simulated data.

    Returns:
        List of paths to each replicate output directory.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If config format is invalid.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Simulation config not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    defaults = config.get("defaults", {})
    scenarios = config.get("scenarios", {})
    replicates_per = defaults.get("replicates_per_scenario", 2)
    base_seed = defaults.get("random_seed", 20260511)

    replicate_dirs = []
    experiment_entries = []

    for scenario_id, scenario_cfg in scenarios.items():
        # Merge defaults with scenario overrides
        merged = {**defaults, **scenario_cfg}
        merged["scenario_id"] = scenario_id

        for rep_idx in range(1, replicates_per + 1):
            replicate_id = f"rep_{rep_idx:03d}"
            rep_seed = base_seed + (list(scenarios.keys()).index(scenario_id) * 100) + rep_idx

            merged["random_seed"] = rep_seed
            merged["replicate_id"] = replicate_id

            # Create output directory
            rep_dir = output_dir / scenario_id / replicate_id
            rep_dir.mkdir(parents=True, exist_ok=True)

            # Step 1: Simulate genotypes
            geno_config = GenotypeSimulationConfig(
                n_samples=merged.get("n_samples", 80),
                n_snps=merged.get("n_snps", 500),
                n_chromosomes=merged.get("n_chromosomes", 5),
                n_families=merged.get("n_families", 8),
                n_populations=merged.get("n_populations", 2),
                maf_min=merged.get("maf_min", 0.05),
                maf_max=merged.get("maf_max", 0.5),
                missing_rate=merged.get("missing_rate", 0.02),
                random_seed=rep_seed,
                scenario_id=scenario_id,
                replicate_id=replicate_id,
            )

            simulated_geno = simulate_genotype_dosage(geno_config)

            # Step 2: Write VCF
            vcf_path = write_snp_vcf(
                simulated_geno.dosage,
                simulated_geno.sample_metadata,
                simulated_geno.snp_metadata,
                rep_dir / "genotype.vcf",
            )

            # Step 3: Simulate phenotype
            pheno_config = PhenotypeSimulationConfig(
                trait_name=merged.get("trait_name", "body_weight"),
                unit=merged.get("unit", "g"),
                n_qtn=merged.get("n_qtn", 20),
                heritability=merged.get("heritability", 0.4),
                effect_distribution=merged.get("effect_distribution", "normal"),
                environmental_sd=merged.get("environmental_sd", 1.0),
                family_effect_sd=merged.get("family_effect_sd", 0.0),
                population_effect_sd=merged.get("population_effect_sd", 0.0),
                batch_effect_sd=merged.get("batch_effect_sd", 0.0),
                pond_effect_sd=merged.get("pond_effect_sd", 0.0),
                gxe_effect=merged.get("gxe_effect", False),
                random_seed=rep_seed,
                scenario_id=scenario_id,
                replicate_id=replicate_id,
            )

            simulated_pheno = simulate_phenotype(
                simulated_geno.dosage,
                simulated_geno.sample_metadata,
                simulated_geno.snp_metadata,
                pheno_config,
            )

            # Step 4: Write output files
            simulated_pheno.phenotype.to_csv(rep_dir / "phenotype.csv", index=False)
            simulated_pheno.true_breeding_value.to_csv(rep_dir / "true_breeding_value.csv", index=False)
            simulated_pheno.causal_qtn.to_csv(rep_dir / "causal_qtn.csv", index=False)
            simulated_geno.snp_metadata.to_csv(rep_dir / "snp_metadata.csv", index=False)
            simulated_geno.sample_metadata.to_csv(rep_dir / "sample_metadata.csv", index=False)

            # Write covariates (from sample_metadata)
            covar_df = simulated_geno.sample_metadata.copy()
            covar_df.to_csv(rep_dir / "covariates.csv", index=False)

            # Write simulation_config.yaml snapshot
            with open(rep_dir / "simulation_config.yaml", "w") as f:
                yaml.dump(merged, f, default_flow_style=False)

            # Write manifest.json
            manifest = {
                "data_version": "v0",
                "scenario_id": scenario_id,
                "replicate_id": replicate_id,
                "random_seed": rep_seed,
                "n_samples": merged.get("n_samples", 80),
                "n_snps": merged.get("n_snps", 500),
                "n_qtn": merged.get("n_qtn", 20),
                "heritability": merged.get("heritability", 0.4),
                "created_at": datetime.now().isoformat(),
            }
            with open(rep_dir / "manifest.json", "w") as f:
                json.dump(manifest, f, indent=2)

            replicate_dirs.append(rep_dir)

            # Collect experiment registry entry
            experiment_entries.append({
                "experiment_id": f"EXP-{datetime.now().strftime('%Y%m%d')}-{len(replicate_dirs):03d}",
                "scenario_id": scenario_id,
                "replicate_id": replicate_id,
                "random_seed": rep_seed,
                "description": f"S1 simulated data: {scenario_id} {replicate_id}",
                "created_at": datetime.now().isoformat(),
                "status": "COMPLETED",
                "data_path": str(rep_dir.relative_to(output_dir.parent.parent)),
                "notes": merged.get("description", ""),
            })

    # Update EXPERIMENT_REGISTRY.csv
    _update_experiment_registry(output_dir, experiment_entries)

    return replicate_dirs


def _update_experiment_registry(
    output_dir: Path,
    entries: list[dict],
) -> None:
    """Append new entries to EXPERIMENT_REGISTRY.csv in project root."""
    registry_path = output_dir.parent.parent / "EXPERIMENT_REGISTRY.csv"

    fieldnames = [
        "experiment_id", "scenario_id", "replicate_id", "random_seed",
        "description", "created_at", "status", "data_path", "notes",
    ]

    existing = []
    if registry_path.exists():
        with open(registry_path, newline="") as f:
            reader = csv.DictReader(f)
            existing = list(reader)

    # Filter out existing entries for same scenario+replicate
    existing_keys = {(e["scenario_id"], e["replicate_id"]) for e in existing}
    new_entries = [
        e for e in entries
        if (e["scenario_id"], e["replicate_id"]) not in existing_keys
    ]

    all_entries = existing + new_entries

    with open(registry_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_entries)
