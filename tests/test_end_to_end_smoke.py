"""End-to-end smoke tests for key CLI commands."""

import json
from pathlib import Path
from typer.testing import CliRunner
from caugebv.cli import app

PROJECT_ROOT = Path(__file__).parent.parent
runner = CliRunner()

FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"
TOY_VCF = FIXTURES_DIR / "toy_snps.vcf"
TOY_PHENO = FIXTURES_DIR / "toy_phenotype.csv"
TOY_COVAR = FIXTURES_DIR / "toy_covariates.csv"


class TestEndToEndSmoke:
    def test_qc_smoke(self, tmp_path):
        out = tmp_path / "qc_out"
        result = runner.invoke(app, [
            "qc", "--vcf", str(TOY_VCF), "--pheno", str(TOY_PHENO),
            "--covar", str(TOY_COVAR), "--trait", "body_weight", "--out", str(out),
        ])
        assert result.exit_code == 0, f"QC failed: {result.output}"
        assert (out / "manifest.json").exists()
        assert (out / "genotype_qc_summary.json").exists()

    def test_simulate_smoke(self, tmp_path):
        import yaml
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
            "scenarios": {"test": {"description": "Test", "n_qtn": 5,
                                    "effect_distribution": "normal"}},
        }
        config_path = tmp_path / "sim.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        out = tmp_path / "data"
        result = runner.invoke(app, [
            "simulate", "--config", str(config_path), "--out", str(out),
        ])
        assert result.exit_code == 0
        vcfs = list(out.glob("**/genotype.vcf"))
        assert len(vcfs) >= 1

    def test_fit_ridge_smoke(self, tmp_path):
        # Generate data first
        import yaml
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
            "scenarios": {"t": {"description": "T", "n_qtn": 5,
                                 "effect_distribution": "normal"}},
        }
        cpath = tmp_path / "s.yaml"
        with open(cpath, "w") as f:
            yaml.dump(config, f)
        runner.invoke(app, ["simulate", "--config", str(cpath), "--out", str(tmp_path / "d")])
        vcf = list((tmp_path / "d").glob("**/genotype.vcf"))[0]
        pheno = list((tmp_path / "d").glob("**/phenotype.csv"))[0]
        covar = list((tmp_path / "d").glob("**/covariates.csv"))[0]

        out = tmp_path / "fit_out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "ridge", "--out", str(out),
        ])
        assert result.exit_code == 0, f"Fit failed: {result.output}"
        assert (out / "predictions.csv").exists()
        assert (out / "model.joblib").exists()
        assert (out / "manifest.json").exists()

    def test_fit_caugebv_smoke(self, tmp_path):
        import yaml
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
            "scenarios": {"t": {"description": "T", "n_qtn": 5,
                                 "effect_distribution": "normal"}},
        }
        cpath = tmp_path / "sim.yaml"
        with open(cpath, "w") as f:
            yaml.dump(config, f)
        runner.invoke(app, ["simulate", "--config", str(cpath), "--out", str(tmp_path / "d")])
        vcf = list((tmp_path / "d").glob("**/genotype.vcf"))[0]
        pheno = list((tmp_path / "d").glob("**/phenotype.csv"))[0]
        covar = list((tmp_path / "d").glob("**/covariates.csv"))[0]

        out = tmp_path / "caugebv_out"
        result = runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "caugebv", "--out", str(out),
        ])
        assert result.exit_code == 0, f"CauGEBV fit failed: {result.output}"
        assert (out / "predictions.csv").exists()
        assert (out / "dml_effects.csv").exists()
        assert (out / "causal_weights.csv").exists()
        assert (out / "background_gebv.csv").exists()

    def test_benchmark_smoke(self, tmp_path):
        import yaml
        # First generate data
        sim_cfg = {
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
            "scenarios": {"t": {"description": "T", "n_qtn": 5,
                                 "effect_distribution": "normal"}},
        }
        spath = tmp_path / "sim.yaml"
        with open(spath, "w") as f:
            yaml.dump(sim_cfg, f)
        runner.invoke(app, ["simulate", "--config", str(spath), "--out", str(tmp_path / "d")])

        bench_cfg = {
            "dataset_dir": str(tmp_path / "d"),
            "output_dir": str(tmp_path / "bench"),
            "trait_name": "body_weight",
            "models": ["phenotype", "ridge"],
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
        bpath = tmp_path / "bench.yaml"
        with open(bpath, "w") as f:
            yaml.dump(bench_cfg, f)

        out = tmp_path / "bench_out"
        result = runner.invoke(app, [
            "benchmark", "--config", str(bpath), "--out", str(out),
        ])
        assert result.exit_code == 0
        assert (out / "benchmark_summary.csv").exists()
        assert (out / "failed_model_log.csv").exists()

    def test_report_smoke(self, tmp_path):
        import yaml
        sim_cfg = {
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
            "scenarios": {"t": {"description": "T", "n_qtn": 5,
                                 "effect_distribution": "normal"}},
        }
        spath = tmp_path / "sim.yaml"
        with open(spath, "w") as f:
            yaml.dump(sim_cfg, f)
        runner.invoke(app, ["simulate", "--config", str(spath), "--out", str(tmp_path / "d")])
        vcf = list((tmp_path / "d").glob("**/genotype.vcf"))[0]
        pheno = list((tmp_path / "d").glob("**/phenotype.csv"))[0]
        covar = list((tmp_path / "d").glob("**/covariates.csv"))[0]

        # Fit ridge
        fit_out = tmp_path / "fit"
        runner.invoke(app, [
            "fit", "--vcf", str(vcf), "--pheno", str(pheno),
            "--covar", str(covar), "--trait", "body_weight",
            "--model", "ridge", "--out", str(fit_out),
        ])

        # Generate report
        out = tmp_path / "report.md"
        result = runner.invoke(app, [
            "report", "--model-result", str(fit_out),
            "--out", str(out), "--no-figures",
        ])
        assert result.exit_code == 0, f"Report failed: {result.output}"
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "CauGEBV" in content

    def test_panel_smoke(self, tmp_path):
        import yaml
        sim_cfg = {
            "defaults": {
                "n_samples": 20, "n_snps": 80, "n_chromosomes": 2,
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
            "scenarios": {"t": {"description": "T", "n_qtn": 5,
                                 "effect_distribution": "normal"}},
        }
        spath = tmp_path / "sim.yaml"
        with open(spath, "w") as f:
            yaml.dump(sim_cfg, f)
        runner.invoke(app, ["simulate", "--config", str(spath), "--out", str(tmp_path / "d")])

        panel_cfg = {
            "dataset_dir": str(tmp_path / "d"),
            "output_dir": str(tmp_path / "panel_out"),
            "trait_name": "body_weight",
            "panel_methods": ["random", "gwas_top"],
            "panel_sizes": [30],
            "prediction_models": ["ridge"],
            "random_seed": 42,
            "max_replicates_per_scenario": 1,
            "dml": {"max_snps": 30, "n_splits": 2},
            "causal_weight": {"weight_method": "abs_beta_stability", "normalize": True},
        }
        ppath = tmp_path / "panel.yaml"
        with open(ppath, "w") as f:
            yaml.dump(panel_cfg, f)

        out = tmp_path / "panel_out"
        result = runner.invoke(app, [
            "panel", "--config", str(ppath), "--out", str(out),
        ])
        assert result.exit_code == 0
        assert (out / "panel_summary.csv").exists()
        assert (out / "recommended_panels.csv").exists()
