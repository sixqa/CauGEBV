"""Tests for panel evaluation / benchmark."""

import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app
from caugebv.panel.evaluate_panel import evaluate_panel_on_replicate
from caugebv.panel.select_panel import PanelSelectionConfig, select_snp_panel
from caugebv.benchmark.runner import discover_simulated_replicates, load_replicate_dataset

runner = CliRunner()


@pytest.fixture
def mini_data(tmp_path):
    """Create minimal simulated data."""
    config = {
        "defaults": {
            "n_samples": 20, "n_snps": 100, "n_chromosomes": 2,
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
        "scenarios": {"test": {"description": "Test", "n_qtn": 5, "heritability": 0.4,
                                "effect_distribution": "normal"}},
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(app, [
        "simulate", "--config", str(config_path), "--out", str(tmp_path / "data"),
    ])
    assert result.exit_code == 0
    return tmp_path / "data"


class TestEvaluatePanel:
    def test_evaluate_single_panel(self, mini_data, tmp_path):
        df = discover_simulated_replicates(mini_data)
        rep_path = df["replicate_path"].iloc[0]
        gdata, pheno, covariates, tbv = load_replicate_dataset(rep_path, "body_weight")

        # Select random panel
        cfg = PanelSelectionConfig(method="random", panel_size=30, random_seed=42)
        panel = select_snp_panel(gdata.snp_metadata, cfg)

        assert len(panel.snps) == 30

    def test_evaluate_panel_with_model(self, mini_data, tmp_path):
        df = discover_simulated_replicates(mini_data)
        rep_path = df["replicate_path"].iloc[0]
        out_dir = tmp_path / "panel_out"

        row = evaluate_panel_on_replicate(
            rep_path, "random", 30, "ridge", "body_weight", out_dir,
            random_seed=42,
        )
        assert row["panel_method"] == "random"
        assert row["actual_panel_size"] == 30
        assert row["status"] == "OK"

    def test_panel_summary_generated(self, mini_data, tmp_path):
        from caugebv.panel.evaluate_panel import PanelBenchmarkConfig, run_panel_benchmark

        config = PanelBenchmarkConfig(
            dataset_dir=str(mini_data),
            output_dir=str(tmp_path / "panel_bench"),
            trait_name="body_weight",
            panel_methods=["random"],
            panel_sizes=[30],
            prediction_models=["ridge"],
            max_replicates_per_scenario=1,
        )
        result = run_panel_benchmark(config)
        assert len(result.panel_summary) > 0
        assert (result.output_dir / "panel_summary.csv").exists()
        assert (result.output_dir / "recommended_panels.csv").exists()
