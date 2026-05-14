"""Tests for CLI fit command."""

import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app

runner = CliRunner()

# Reuse simulation to create test data
FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def simulated_data_dir(tmp_path):
    """Create a minimal simulated dataset."""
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
    vcf_files = list((tmp_path / "sim").glob("**/genotype.vcf"))
    pheno_files = list((tmp_path / "sim").glob("**/phenotype.csv"))
    covar_files = list((tmp_path / "sim").glob("**/covariates.csv"))
    assert vcf_files and pheno_files and covar_files
    return vcf_files[0], pheno_files[0], covar_files[0]


class TestCLIFit:
    def test_fit_phenotype(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "phenotype", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"
        assert (out_dir / "predictions.csv").exists()
        assert (out_dir / "model.joblib").exists()
        assert (out_dir / "manifest.json").exists()

    def test_fit_ridge(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "ridge", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"
        assert (out_dir / "predictions.csv").exists()
        assert (out_dir / "model.joblib").exists()

    def test_fit_fast_gblup(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "fast-gblup", "--h2", "0.4", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"
        assert (out_dir / "predictions.csv").exists()
        assert (out_dir / "model.joblib").exists()

    def test_fit_gwas_assisted_gblup(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "gwas-assisted-gblup", "--h2", "0.4", "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"
        assert (out_dir / "predictions.csv").exists()
        assert (out_dir / "model.joblib").exists()
        assert (out_dir / "gwas_results.csv").exists()
        assert (out_dir / "snp_weights.csv").exists()

    def test_fit_invalid_model(self, simulated_data_dir, tmp_path):
        vcf, pheno, covar = simulated_data_dir
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "nonexistent", "--out", str(out_dir),
        ])
        assert result.exit_code == 1
