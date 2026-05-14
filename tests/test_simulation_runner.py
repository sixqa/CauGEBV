"""
Tests for simulation runner module.
"""

import json
import yaml
import pytest

from caugebv.simulation.runner import run_simulation_from_config


class TestRunSimulationFromConfig:
    """Test batch simulation runner."""

    @pytest.fixture
    def mini_config(self, tmp_path):
        """Create a minimal simulation config for testing."""
        config = {
            "defaults": {
                "n_samples": 20,
                "n_snps": 50,
                "n_chromosomes": 2,
                "n_families": 4,
                "n_populations": 2,
                "maf_min": 0.05,
                "maf_max": 0.5,
                "missing_rate": 0.02,
                "trait_name": "body_weight",
                "unit": "g",
                "n_qtn": 10,
                "heritability": 0.4,
                "effect_distribution": "normal",
                "environmental_sd": 1.0,
                "family_effect_sd": 0.0,
                "population_effect_sd": 0.0,
                "batch_effect_sd": 0.0,
                "pond_effect_sd": 0.0,
                "gxe_effect": False,
                "random_seed": 20260511,
                "replicates_per_scenario": 1,
            },
            "scenarios": {
                "test_scenario": {
                    "description": "Test scenario",
                    "n_qtn": 5,
                    "heritability": 0.4,
                    "effect_distribution": "normal",
                },
            },
        }
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        return config_path

    @pytest.fixture
    def output_dir(self, tmp_path):
        return tmp_path / "simulated"

    def test_reads_config(self, mini_config, output_dir):
        dirs = run_simulation_from_config(mini_config, output_dir)
        assert len(dirs) > 0

    def test_generates_replicate(self, mini_config, output_dir):
        dirs = run_simulation_from_config(mini_config, output_dir)
        assert len(dirs) == 1  # 1 scenario x 1 replicate

    def test_replicate_has_all_files(self, mini_config, output_dir):
        dirs = run_simulation_from_config(mini_config, output_dir)
        rep_dir = dirs[0]
        expected_files = [
            "genotype.vcf", "phenotype.csv", "covariates.csv",
            "snp_metadata.csv", "sample_metadata.csv",
            "causal_qtn.csv", "true_breeding_value.csv", "manifest.json",
        ]
        for fname in expected_files:
            assert (rep_dir / fname).exists(), f"Missing: {fname}"

    def test_vcf_exists_and_not_empty(self, mini_config, output_dir):
        dirs = run_simulation_from_config(mini_config, output_dir)
        vcf_path = dirs[0] / "genotype.vcf"
        assert vcf_path.exists()
        assert vcf_path.stat().st_size > 0

    def test_phenotype_csv_readable(self, mini_config, output_dir):
        import pandas as pd
        dirs = run_simulation_from_config(mini_config, output_dir)
        pheno = pd.read_csv(dirs[0] / "phenotype.csv")
        assert len(pheno) == 20
        assert "trait_value" in pheno.columns

    def test_manifest_content(self, mini_config, output_dir):
        dirs = run_simulation_from_config(mini_config, output_dir)
        with open(dirs[0] / "manifest.json") as f:
            manifest = json.load(f)
        assert manifest["scenario_id"] == "test_scenario"
        assert manifest["n_samples"] == 20
        assert manifest["n_snps"] == 50
        assert manifest["n_qtn"] == 5

    def test_causal_qtn_csv(self, mini_config, output_dir):
        import pandas as pd
        dirs = run_simulation_from_config(mini_config, output_dir)
        qtn = pd.read_csv(dirs[0] / "causal_qtn.csv")
        assert len(qtn) == 5

    def test_tbv_csv(self, mini_config, output_dir):
        import pandas as pd
        dirs = run_simulation_from_config(mini_config, output_dir)
        tbv = pd.read_csv(dirs[0] / "true_breeding_value.csv")
        assert len(tbv) == 20

    def test_two_replicates(self, tmp_path):
        """Test with 2 replicates."""
        config = {
            "defaults": {
                "n_samples": 20, "n_snps": 50, "n_chromosomes": 2,
                "n_families": 4, "n_populations": 2,
                "maf_min": 0.05, "maf_max": 0.5, "missing_rate": 0.02,
                "trait_name": "body_weight", "unit": "g",
                "n_qtn": 5, "heritability": 0.4,
                "effect_distribution": "normal",
                "environmental_sd": 1.0,
                "family_effect_sd": 0.0, "population_effect_sd": 0.0,
                "batch_effect_sd": 0.0, "pond_effect_sd": 0.0,
                "gxe_effect": False,
                "random_seed": 20260511,
                "replicates_per_scenario": 2,
            },
            "scenarios": {
                "test_scenario": {
                    "description": "Test",
                    "n_qtn": 5, "heritability": 0.4,
                    "effect_distribution": "normal",
                },
            },
        }
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        dirs = run_simulation_from_config(config_path, tmp_path / "out")
        assert len(dirs) == 2  # 1 scenario x 2 replicates

    def test_config_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            run_simulation_from_config(tmp_path / "nonexistent.yaml", tmp_path / "out")
