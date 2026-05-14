"""
Tests for phenotype simulator module.
"""

import numpy as np
import pandas as pd
import pytest

from caugebv.simulation.phenotype_simulator import (
    PhenotypeSimulationConfig,
    SimulatedPhenotype,
    simulate_qtn_effects,
    calculate_true_breeding_value,
    simulate_phenotype,
)
from caugebv.simulation.genotype_simulator import (
    GenotypeSimulationConfig,
    simulate_genotype_dosage,
)


class TestPhenotypeSimulationConfig:
    """Test PhenotypeSimulationConfig."""

    def test_default_config(self):
        config = PhenotypeSimulationConfig()
        assert config.trait_name == "body_weight"
        assert config.n_qtn == 20
        assert config.heritability == 0.4


class TestSimulateQTNEffects:
    """Test QTN effect simulation."""

    @pytest.fixture
    def base_config(self):
        return GenotypeSimulationConfig(
            n_samples=50, n_snps=200, random_seed=42,
            scenario_id="test", replicate_id="rep_001",
        )

    @pytest.fixture
    def geno_result(self, base_config):
        return simulate_genotype_dosage(base_config)

    def test_qtn_count(self, geno_result):
        config = PhenotypeSimulationConfig(n_qtn=10, random_seed=99)
        causal_qtn, updated_snp = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        assert len(causal_qtn) == 10

    def test_qtn_columns(self, geno_result):
        config = PhenotypeSimulationConfig(n_qtn=5, random_seed=99)
        causal_qtn, _ = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        required = ["snp_id", "chr", "pos", "ref", "alt", "true_effect", "maf"]
        for col in required:
            assert col in causal_qtn.columns

    def test_updated_snp_is_qtn(self, geno_result):
        config = PhenotypeSimulationConfig(n_qtn=5, random_seed=99)
        causal_qtn, updated_snp = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        assert updated_snp["is_qtn"].sum() == 5

    def test_n_qtn_exceeds_n_snps_error(self, geno_result):
        config = PhenotypeSimulationConfig(n_qtn=500, random_seed=99)
        with pytest.raises(ValueError):
            simulate_qtn_effects(geno_result.dosage, geno_result.snp_metadata, config)

    def test_effect_distribution_normal(self, geno_result):
        config = PhenotypeSimulationConfig(
            n_qtn=20, effect_distribution="normal", random_seed=99,
        )
        causal_qtn, _ = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        assert len(causal_qtn) == 20
        assert not causal_qtn["true_effect"].isna().any()

    def test_effect_distribution_exponential(self, geno_result):
        config = PhenotypeSimulationConfig(
            n_qtn=10, effect_distribution="exponential", random_seed=99,
        )
        causal_qtn, _ = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        assert len(causal_qtn) == 10

    def test_effect_distribution_mixed(self, geno_result):
        config = PhenotypeSimulationConfig(
            n_qtn=20, effect_distribution="mixed", random_seed=99,
        )
        causal_qtn, _ = simulate_qtn_effects(
            geno_result.dosage, geno_result.snp_metadata, config,
        )
        assert len(causal_qtn) == 20


class TestCalculateTBV:
    """Test true breeding value calculation."""

    @pytest.fixture
    def setup_data(self):
        config = GenotypeSimulationConfig(
            n_samples=20, n_snps=100, random_seed=42,
        )
        geno = simulate_genotype_dosage(config)
        pheno_config = PhenotypeSimulationConfig(
            n_qtn=10, random_seed=99,
        )
        causal_qtn, updated_snp = simulate_qtn_effects(
            geno.dosage, geno.snp_metadata, pheno_config,
        )
        return geno, causal_qtn, updated_snp, config

    def test_tbv_rows_equal_samples(self, setup_data):
        geno, causal_qtn, updated_snp, _ = setup_data
        tbv = calculate_true_breeding_value(geno.dosage, causal_qtn, updated_snp)
        assert len(tbv) == 20

    def test_tbv_columns(self, setup_data):
        geno, causal_qtn, updated_snp, _ = setup_data
        tbv = calculate_true_breeding_value(geno.dosage, causal_qtn, updated_snp)
        required = ["sample_id", "TBV", "additive_genetic_value", "causal_marker_value"]
        for col in required:
            assert col in tbv.columns

    def test_tbv_has_variance(self, setup_data):
        geno, causal_qtn, updated_snp, _ = setup_data
        tbv = calculate_true_breeding_value(geno.dosage, causal_qtn, updated_snp)
        assert tbv["TBV"].var() > 0


class TestSimulatePhenotype:
    """Test complete phenotype simulation."""

    @pytest.fixture
    def config(self):
        return GenotypeSimulationConfig(
            n_samples=50, n_snps=200, random_seed=42,
            scenario_id="test", replicate_id="rep_001",
        )

    @pytest.fixture
    def geno(self, config):
        return simulate_genotype_dosage(config)

    def test_returns_simulated_phenotype(self, geno):
        result = simulate_phenotype(geno.dosage, geno.sample_metadata, geno.snp_metadata)
        assert isinstance(result, SimulatedPhenotype)

    def test_phenotype_rows(self, geno):
        result = simulate_phenotype(geno.dosage, geno.sample_metadata, geno.snp_metadata)
        assert len(result.phenotype) == 50

    def test_phenotype_columns(self, geno):
        result = simulate_phenotype(geno.dosage, geno.sample_metadata, geno.snp_metadata)
        required = ["sample_id", "trait_name", "trait_value", "unit", "scenario_id", "replicate_id"]
        for col in required:
            assert col in result.phenotype.columns

    def test_tbv_rows(self, geno):
        result = simulate_phenotype(geno.dosage, geno.sample_metadata, geno.snp_metadata)
        assert len(result.true_breeding_value) == 50

    def test_causal_qtn_count(self, geno):
        pheno_config = PhenotypeSimulationConfig(n_qtn=15, random_seed=99)
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert len(result.causal_qtn) == 15

    def test_scenario_replicate_id_in_phenotype(self, geno):
        pheno_config = PhenotypeSimulationConfig(
            scenario_id="test_scenario", replicate_id="rep_005",
        )
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert result.phenotype["scenario_id"].iloc[0] == "test_scenario"
        assert result.phenotype["replicate_id"].iloc[0] == "rep_005"

    def test_family_confounding_adds_variance(self, config):
        geno = simulate_genotype_dosage(config)
        config_no_family = PhenotypeSimulationConfig(
            family_effect_sd=0.0, random_seed=42,
        )
        config_with_family = PhenotypeSimulationConfig(
            family_effect_sd=2.0, random_seed=42,
        )
        result1 = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, config_no_family,
        )
        result2 = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, config_with_family,
        )
        assert result2.phenotype["trait_value"].var() > result1.phenotype["trait_value"].var()

    def test_population_confounding(self, config):
        geno = simulate_genotype_dosage(config)
        pheno_config = PhenotypeSimulationConfig(
            population_effect_sd=2.0, random_seed=42,
        )
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert len(result.phenotype) == 50

    def test_gxe_effect(self, config):
        geno = simulate_genotype_dosage(config)
        pheno_config = PhenotypeSimulationConfig(
            gxe_effect=True, random_seed=42,
        )
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert len(result.phenotype) == 50

    def test_low_heritability(self, config):
        geno = simulate_genotype_dosage(config)
        pheno_config = PhenotypeSimulationConfig(
            heritability=0.1, random_seed=42,
        )
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert len(result.phenotype) == 50

    def test_high_heritability(self, config):
        geno = simulate_genotype_dosage(config)
        pheno_config = PhenotypeSimulationConfig(
            heritability=0.7, random_seed=42,
        )
        result = simulate_phenotype(
            geno.dosage, geno.sample_metadata, geno.snp_metadata, pheno_config,
        )
        assert len(result.phenotype) == 50
