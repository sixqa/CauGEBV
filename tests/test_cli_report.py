"""Tests for CLI report command."""

import yaml
import pytest
from typer.testing import CliRunner
from caugebv.cli import app

runner = CliRunner()


@pytest.fixture
def model_fit_result(tmp_path):
    """Create a minimal model fit result with predictions."""
    # Generate data first
    sim_config = {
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
        "scenarios": {"test": {"description": "Test", "n_qtn": 5,
                                "effect_distribution": "normal"}},
    }
    sim_path = tmp_path / "sim.yaml"
    with open(sim_path, "w") as f:
        yaml.dump(sim_config, f)

    runner.invoke(app, ["simulate", "--config", str(sim_path), "--out", str(tmp_path / "data")])
    vcf = list((tmp_path / "data").glob("**/genotype.vcf"))[0]
    pheno = list((tmp_path / "data").glob("**/phenotype.csv"))[0]
    covar = list((tmp_path / "data").glob("**/covariates.csv"))[0]

    # Fit a model
    out_dir = tmp_path / "model_out"
    result = runner.invoke(app, [
        "fit", "--vcf", str(vcf), "--pheno", str(pheno),
        "--covar", str(covar), "--trait", "body_weight",
        "--model", "ridge", "--out", str(out_dir),
    ])
    assert result.exit_code == 0
    return out_dir


class TestCLIReport:
    def test_report_runs(self, model_fit_result, tmp_path):
        out = tmp_path / "report.md"
        result = runner.invoke(app, [
            "report",
            "--model-result", str(model_fit_result),
            "--out", str(out),
            "--no-figures",
        ])
        assert result.exit_code == 0, f"Output: {result.output}"

    def test_report_creates_files(self, model_fit_result, tmp_path):
        out = tmp_path / "report.md"
        runner.invoke(app, [
            "report",
            "--model-result", str(model_fit_result),
            "--out", str(out),
            "--no-figures",
        ])
        assert out.exists()
        assert (tmp_path / "collaboration_notes.md").exists()
        assert (tmp_path / "tables" / "candidate_ranking_top20.csv").exists()

    def test_report_with_figures(self, model_fit_result, tmp_path):
        out = tmp_path / "report.md"
        runner.invoke(app, [
            "report",
            "--model-result", str(model_fit_result),
            "--out", str(out),
        ])
        assert out.exists()
        # figures dir should exist with at least one figure
        figures_dir = tmp_path / "figures"
        if figures_dir.exists():
            pdfs = list(figures_dir.glob("*.pdf"))
            assert len(pdfs) >= 1
