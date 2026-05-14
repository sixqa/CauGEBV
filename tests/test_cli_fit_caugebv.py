"""Tests for CLI fit command with CauGEBV model."""

import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app

runner = CliRunner()


@pytest.fixture
def simulated_data_dir(tmp_path):
    """Create minimal simulated data."""
    config = {
        "defaults": {
            "n_samples": 20, "n_snps": 50, "n_chromosomes": 2,
            "n_families": 4, "n_populations": 2,
            "maf_min": 0.05, "maf_max": 0.5, "missing_rate": 0.0,
            "trait_name": "body_weight", "unit": "g",
            "n_qtn": 5, "heritability": 0.4,
            "effect_distribution": "normal", "environmental_sd": 1.0,
            "family_effect_sd": 0.0, "population_effect_sd": 0.0,
            "batch_effect_sd": 0.0, "pond_effect_sd": 0.0,
            "gxe_effect": False, "random_seed": 42,
            "replicates_per_scenario": 1,
        },
        "scenarios": {
            "test": {"description": "Test", "n_qtn": 5, "heritability": 0.4,
                     "effect_distribution": "normal"},
        },
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(app, [
        "simulate", "--config", str(config_path), "--out", str(tmp_path / "sim"),
    ])
    assert result.exit_code == 0
    vcf = list((tmp_path / "sim").glob("**/genotype.vcf"))[0]
    pheno = list((tmp_path / "sim").glob("**/phenotype.csv"))[0]
    covar = list((tmp_path / "sim").glob("**/covariates.csv"))[0]
    return vcf, pheno, covar


class TestCLIFitCauGEBV:
    def test_fit_caugebv(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "caugebv", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"

    def test_outputs_exist(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "caugebv", "--out", str(out_dir),
        ])
        assert (out_dir / "predictions.csv").exists()
        assert (out_dir / "model.joblib").exists()
        assert (out_dir / "dml_effects.csv").exists()
        assert (out_dir / "causal_weights.csv").exists()
        assert (out_dir / "background_gebv.csv").exists()
        assert (out_dir / "manifest.json").exists()
