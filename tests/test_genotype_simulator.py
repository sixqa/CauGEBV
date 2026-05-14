"""
Tests for genotype dosage simulator module.
"""

import numpy as np
import pandas as pd
import pytest

from caugebv.simulation.genotype_simulator import (
    GenotypeSimulationConfig,
    SimulatedGenotype,
    simulate_genotype_dosage,
)


class TestGenotypeSimulationConfig:
    """Test GenotypeSimulationConfig dataclass."""

    def test_default_config(self):
        config = GenotypeSimulationConfig()
        assert config.n_samples == 100
        assert config.n_snps == 1000
        assert config.random_seed == 20260511
        assert config.scenario_id == "simple_additive"

    def test_custom_config(self):
        config = GenotypeSimulationConfig(
            n_samples=50, n_snps=200, scenario_id="test",
        )
        assert config.n_samples == 50
        assert config.n_snps == 200


class TestSimulateGenotypeDosage:
    """Test genotype dosage simulation."""

    @pytest.fixture
    def small_config(self):
        return GenotypeSimulationConfig(
            n_samples=20, n_snps=50, n_chromosomes=2,
            n_families=4, n_populations=2,
            maf_min=0.05, maf_max=0.5, missing_rate=0.02,
            random_seed=42,
            scenario_id="test", replicate_id="rep_001",
        )

    @pytest.fixture
    def result(self, small_config):
        return simulate_genotype_dosage(small_config)

    def test_returns_simulated_genotype(self, result):
        assert isinstance(result, SimulatedGenotype)
        assert isinstance(result.dosage, np.ndarray)
        assert isinstance(result.sample_metadata, pd.DataFrame)
        assert isinstance(result.snp_metadata, pd.DataFrame)

    def test_dosage_shape(self, result, small_config):
        expected_shape = (small_config.n_samples, small_config.n_snps)
        assert result.dosage.shape == expected_shape

    def test_dosage_values(self, result):
        # Values should only be 0, 1, 2, or NaN
        valid = result.dosage[~np.isnan(result.dosage)]
        assert np.all((valid >= 0) & (valid <= 2))
        assert np.allclose(valid, valid.astype(int))

    def test_sample_metadata_rows(self, result, small_config):
        assert len(result.sample_metadata) == small_config.n_samples

    def test_snp_metadata_rows(self, result, small_config):
        assert len(result.snp_metadata) == small_config.n_snps

    def test_sample_metadata_columns(self, result):
        required = [
            "sample_id", "family_id", "population_id",
            "batch_id", "pond_id", "sex", "age", "body_size",
        ]
        for col in required:
            assert col in result.sample_metadata.columns

    def test_sample_id_format(self, result):
        assert result.sample_metadata["sample_id"].iloc[0].startswith("S")

    def test_snp_metadata_columns(self, result):
        required = ["snp_id", "chr", "pos", "ref", "alt", "maf"]
        for col in required:
            assert col in result.snp_metadata.columns

    def test_snp_id_format(self, result):
        sid = result.snp_metadata["snp_id"].iloc[0]
        parts = sid.split("_")
        assert len(parts) == 4

    def test_maf_range(self, result, small_config):
        mafs = result.snp_metadata["maf"]
        assert mafs.min() >= small_config.maf_min
        assert mafs.max() <= small_config.maf_max

    def test_family_ids_present(self, result, small_config):
        families = result.sample_metadata["family_id"].unique()
        assert len(families) == small_config.n_families

    def test_population_ids_present(self, result, small_config):
        pops = result.sample_metadata["population_id"].unique()
        assert len(pops) == small_config.n_populations

    def test_random_seed_reproducibility(self, small_config):
        result1 = simulate_genotype_dosage(small_config)
        result2 = simulate_genotype_dosage(small_config)
        assert np.array_equal(result1.dosage, result2.dosage, equal_nan=True)
        assert result1.snp_metadata.equals(result2.snp_metadata)

    def test_different_seeds_different_results(self, small_config):
        config2 = GenotypeSimulationConfig(
            n_samples=small_config.n_samples,
            n_snps=small_config.n_snps,
            random_seed=small_config.random_seed + 1,
            scenario_id=small_config.scenario_id,
            replicate_id="rep_002",
        )
        result1 = simulate_genotype_dosage(small_config)
        result2 = simulate_genotype_dosage(config2)
        assert not np.array_equal(result1.dosage, result2.dosage, equal_nan=True)

    def test_missing_rate(self, result, small_config):
        # Check that missing rate is approximately correct
        total = result.dosage.size
        n_missing = np.isnan(result.dosage).sum()
        actual_rate = n_missing / total
        # Allow some tolerance due to randomness
        assert abs(actual_rate - small_config.missing_rate) < 0.05

    def test_scenario_and_replicate_in_metadata(self, result, small_config):
        assert result.snp_metadata["scenario_id"].iloc[0] == small_config.scenario_id
        assert result.snp_metadata["replicate_id"].iloc[0] == small_config.replicate_id

    def test_dosage_is_float(self, result):
        assert result.dosage.dtype == float
