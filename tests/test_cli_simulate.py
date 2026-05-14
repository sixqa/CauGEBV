"""
Tests for CLI simulate command.
"""

import yaml
import pytest
from typer.testing import CliRunner

from caugebv.cli import app


runner = CliRunner()


class TestCLISimulate:
    """Test CLI simulate command."""

    @pytest.fixture
    def mini_config_path(self, tmp_path):
        """Create a minimal simulation config."""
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
                "n_qtn": 5,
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
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        return config_path

    def test_simulate_help(self):
        result = runner.invoke(app, ["simulate", "--help"])
        assert result.exit_code == 0
        assert "Generate simulated" in result.output

    def test_simulate_minimal(self, mini_config_path, tmp_path):
        out_dir = tmp_path / "output"
        result = runner.invoke(app, [
            "simulate",
            "--config", str(mini_config_path),
            "--out", str(out_dir),
        ])
        assert result.exit_code == 0
        assert "Simulation complete" in result.output

    def test_simulate_creates_output(self, mini_config_path, tmp_path):
        out_dir = tmp_path / "output"
        result = runner.invoke(app, [
            "simulate",
            "--config", str(mini_config_path),
            "--out", str(out_dir),
        ])
        assert result.exit_code == 0
        assert out_dir.exists()

    def test_simulate_generates_vcf(self, mini_config_path, tmp_path):
        out_dir = tmp_path / "output"
        runner.invoke(app, [
            "simulate",
            "--config", str(mini_config_path),
            "--out", str(out_dir),
        ])
        # Find the VCF
        vcf_files = list(out_dir.glob("**/genotype.vcf"))
        assert len(vcf_files) >= 1

    def test_simulate_config_not_found(self, tmp_path):
        result = runner.invoke(app, [
            "simulate",
            "--config", str(tmp_path / "nonexistent.yaml"),
            "--out", str(tmp_path / "out"),
        ])
        assert result.exit_code == 1
        assert "Error" in result.output

    def test_simulated_vcf_readable_by_qc(self, mini_config_path, tmp_path):
        """Verify that simulated VCF can be QC'd."""
        out_dir = tmp_path / "output"
        runner.invoke(app, [
            "simulate",
            "--config", str(mini_config_path),
            "--out", str(out_dir),
        ])

        # Find the VCF
        vcf_files = list(out_dir.glob("**/genotype.vcf"))
        assert len(vcf_files) > 0

        # Run QC on it
        qc_out = tmp_path / "qc_output"
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(vcf_files[0]),
            "--out", str(qc_out),
        ])
        assert result.exit_code == 0
        assert "QC Complete" in result.output

    def test_simulated_pheno_vcf_qc_integration(self, mini_config_path, tmp_path):
        """Full integration: simulate -> QC with phenotype + covariates."""
        out_dir = tmp_path / "output"
        runner.invoke(app, [
            "simulate",
            "--config", str(mini_config_path),
            "--out", str(out_dir),
        ])

        vcf_files = list(out_dir.glob("**/genotype.vcf"))
        pheno_files = list(out_dir.glob("**/phenotype.csv"))
        covar_files = list(out_dir.glob("**/covariates.csv"))

        assert len(vcf_files) > 0
        assert len(pheno_files) > 0
        assert len(covar_files) > 0

        # Run full QC
        qc_out = tmp_path / "qc_output"
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(vcf_files[0]),
            "--pheno", str(pheno_files[0]),
            "--covar", str(covar_files[0]),
            "--trait", "body_weight",
            "--out", str(qc_out),
        ])
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        assert (qc_out / "alignment_report.json").exists()
        assert (qc_out / "aligned_phenotype.csv").exists()
        assert (qc_out / "aligned_covariates.csv").exists()
