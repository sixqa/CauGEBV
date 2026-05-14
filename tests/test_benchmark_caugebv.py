"""Tests for benchmark runner with CauGEBV model."""

import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app

runner = CliRunner()


@pytest.fixture
def mini_data_and_config(tmp_path):
    """Create minimal data and CauGEBV benchmark config."""
    # Step 1: Generate data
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
        "scenarios": {
            "test": {"description": "Test", "n_qtn": 5, "heritability": 0.4,
                     "effect_distribution": "normal"},
        },
    }
    sim_path = tmp_path / "sim_config.yaml"
    with open(sim_path, "w") as f:
        yaml.dump(sim_config, f)

    result = runner.invoke(app, [
        "simulate", "--config", str(sim_path), "--out", str(tmp_path / "data"),
    ])
    assert result.exit_code == 0

    # Step 2: Create benchmark config with caugebv
    bench_config = {
        "dataset_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "bench"),
        "trait_name": "body_weight",
        "models": ["phenotype", "ridge", "caugebv"],
        "split_types": ["in_sample"],
        "n_splits": 2,
        "random_seed": 42,
        "max_replicates_per_scenario": 1,
        "run_in_sample_eval": True,
        "run_holdout_eval": False,
        "genotype_qc": {
            "max_snp_missing": 0.2, "max_sample_missing": 0.2,
            "min_maf": 0.01, "imputation_method": "mean",
        },
    }
    bench_path = tmp_path / "bench_config.yaml"
    with open(bench_path, "w") as f:
        yaml.dump(bench_config, f)
    return bench_path, tmp_path


class TestBenchmarkCauGEBV:
    def test_benchmark_runs_with_caugebv(self, mini_data_and_config):
        bench_path, tmp_path = mini_data_and_config
        out_dir = tmp_path / "out_bench"
        result = runner.invoke(app, [
            "benchmark", "--config", str(bench_path), "--out", str(out_dir),
        ])
        assert result.exit_code == 0, f"Output: {result.output}"

    def test_caugebv_in_summary(self, mini_data_and_config):
        bench_path, tmp_path = mini_data_and_config
        out_dir = tmp_path / "out_bench"
        runner.invoke(app, [
            "benchmark", "--config", str(bench_path), "--out", str(out_dir),
        ])
        import pandas as pd
        summary = pd.read_csv(out_dir / "benchmark_summary.csv")
        assert "caugebv" in summary["model_name"].values

    def test_failed_model_log_exists(self, mini_data_and_config):
        bench_path, tmp_path = mini_data_and_config
        out_dir = tmp_path / "out_bench"
        runner.invoke(app, [
            "benchmark", "--config", str(bench_path), "--out", str(out_dir),
        ])
        assert (out_dir / "failed_model_log.csv").exists()
