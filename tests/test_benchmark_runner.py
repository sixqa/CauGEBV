"""Tests for benchmark runner."""

import yaml
import pytest
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app
from caugebv.benchmark.runner import (
    BenchmarkConfig,
    discover_simulated_replicates,
    load_replicate_dataset,
    run_benchmark,
)

runner = CliRunner()


@pytest.fixture
def mini_dataset_dir(tmp_path):
    """Create a minimal simulated dataset for benchmarking."""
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
            "test_scenario": {"description": "Test", "n_qtn": 5, "heritability": 0.4,
                              "effect_distribution": "normal"},
        },
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    result = runner.invoke(app, [
        "simulate", "--config", str(config_path), "--out", str(tmp_path / "data"),
    ])
    assert result.exit_code == 0
    return tmp_path / "data"


class TestDiscovery:
    def test_discover_replicates(self, mini_dataset_dir):
        df = discover_simulated_replicates(mini_dataset_dir)
        assert len(df) == 1
        assert df["scenario_id"].iloc[0] == "test_scenario"


class TestLoadReplicate:
    def test_load_dataset(self, mini_dataset_dir):
        df = discover_simulated_replicates(mini_dataset_dir)
        rep_path = df["replicate_path"].iloc[0]
        gdata, pheno, covariates, tbv = load_replicate_dataset(rep_path, "body_weight")
        assert len(gdata.samples) == 20
        assert len(gdata.snps) == 50
        assert len(pheno) > 0
        assert len(tbv) > 0


class TestRunBenchmark:
    def test_minimal_benchmark(self, mini_dataset_dir, tmp_path):
        config = BenchmarkConfig(
            dataset_dir=str(mini_dataset_dir),
            output_dir=str(tmp_path / "bench"),
            trait_name="body_weight",
            models=["phenotype", "ridge"],
            split_types=["in_sample", "random_kfold"],
            n_splits=2,
            max_replicates_per_scenario=1,
            run_in_sample_eval=True,
            run_holdout_eval=True,
        )
        result = run_benchmark(config)

        assert len(result.summary) > 0
        assert len(result.summary_by_model) > 0
        assert "phenotype" in result.summary["model_name"].values
        assert "ridge" in result.summary["model_name"].values
        assert (result.output_dir / "benchmark_summary.csv").exists()
        assert (result.output_dir / "summary_by_model.csv").exists()

    def test_failed_model_log(self, mini_dataset_dir, tmp_path):
        config = BenchmarkConfig(
            dataset_dir=str(mini_dataset_dir),
            output_dir=str(tmp_path / "bench"),
            trait_name="body_weight",
            models=["fast-gblup"],  # fast-gblup holdout not supported
            split_types=["family_holdout"],
            n_splits=2,
            max_replicates_per_scenario=1,
            run_in_sample_eval=True,
            run_holdout_eval=True,
        )
        result = run_benchmark(config)
        # fast-gblup should produce in-sample results
        assert len(result.summary) > 0
        # fast-gblup holdout should produce failures (split_type logged as "leave_one_family_out")
        f = result.failed_models
        has_holdout_fail = ((f["model_name"] == "fast-gblup") &
                            (f["error_type"] == "NotSupportedError")).any()
        assert has_holdout_fail, f"Expected fast-gblup holdout failure in: {f.to_dict()}"
