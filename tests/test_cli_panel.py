"""Tests for CLI panel command."""

import json
import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app

runner = CliRunner()


@pytest.fixture
def mini_setup(tmp_path):
    """Create minimal data and panel config."""
    sim_config = {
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
    sim_path = tmp_path / "sim.yaml"
    with open(sim_path, "w") as f:
        yaml.dump(sim_config, f)

    result = runner.invoke(app, [
        "simulate", "--config", str(sim_path), "--out", str(tmp_path / "data"),
    ])
    assert result.exit_code == 0

    panel_config = {
        "dataset_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "panel_out"),
        "trait_name": "body_weight",
        "panel_methods": ["random", "gwas_top"],
        "panel_sizes": [30],
        "prediction_models": ["ridge"],
        "random_seed": 42,
        "max_replicates_per_scenario": 1,
        "dml": {"max_snps": 50, "n_splits": 2},
        "causal_weight": {"weight_method": "abs_beta_stability", "normalize": True},
    }
    panel_path = tmp_path / "panel.yaml"
    with open(panel_path, "w") as f:
        yaml.dump(panel_config, f)
    return panel_path, tmp_path


class TestCLIPanel:
    def test_panel_runs(self, mini_setup):
        panel_path, tmp_path = mini_setup
        out_dir = tmp_path / "out"
        result = runner.invoke(app, [
            "panel", "--config", str(panel_path), "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"

    def test_outputs_exist(self, mini_setup):
        panel_path, tmp_path = mini_setup
        out_dir = tmp_path / "out"
        runner.invoke(app, [
            "panel", "--config", str(panel_path), "--out", str(out_dir),
        ])
        assert (out_dir / "panel_summary.csv").exists()
        assert (out_dir / "recommended_panels.csv").exists()
        assert (out_dir / "panels").exists()
        assert (out_dir / "manifest.json").exists()

    def test_manifest_content(self, mini_setup):
        panel_path, tmp_path = mini_setup
        out_dir = tmp_path / "out"
        runner.invoke(app, [
            "panel", "--config", str(panel_path), "--out", str(out_dir),
        ])
        with open(out_dir / "manifest.json") as f:
            m = json.load(f)
        assert m["n_panel_methods"] == 2
        assert m["n_rows"] > 0
