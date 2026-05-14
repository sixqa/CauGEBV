"""
Command-line interface for CauGEBV.

Provides CLI commands for:
- qc: Quality control
- simulate: Generate simulated data
- fit: Fit CauGEBV model
- predict: Predict breeding values
- benchmark: Run model comparisons
- panel: Evaluate SNP panels
- report: Generate reports
"""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .io.vcf_reader import read_vcf, save_genotype_cache
from .qc import (
    GenotypeQCConfig,
    PhenotypeQCConfig,
    CovariateQCConfig,
    run_genotype_qc,
    run_phenotype_qc,
    run_covariate_qc,
    align_genotype_phenotype_covariates,
)

# Create Typer app
app = typer.Typer(
    name="caugebv",
    help="CauGEBV: Causal-assisted Genomic Estimated Breeding Value",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def callback():
    """CauGEBV: Causal-assisted Genomic Estimated Breeding Value calculation."""
    pass


@app.command()
def version():
    """Show version information."""
    console.print(f"CauGEBV version: [bold green]{__version__}[/bold green]")


@app.command()
def qc(
    vcf: Path = typer.Option(..., "--vcf", "-v", help="Path to VCF file"),
    pheno: Optional[Path] = typer.Option(None, "--pheno", "-p", help="Path to phenotype CSV"),
    covar: Optional[Path] = typer.Option(None, "--covar", "-c", help="Path to covariates CSV"),
    trait: Optional[str] = typer.Option(None, "--trait", "-t", help="Trait name to filter"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
    max_snp_missing: float = typer.Option(0.2, "--max-snp-missing", help="Max SNP missing rate"),
    max_sample_missing: float = typer.Option(0.2, "--max-sample-missing", help="Max sample missing rate"),
    min_maf: float = typer.Option(0.01, "--min-maf", help="Minimum MAF"),
    imputation_method: str = typer.Option("mean", "--imputation-method", help="Imputation method (mean/mode/none)"),
):
    """Run quality control on VCF, phenotype, and covariates."""
    console.print("[bold blue]Running quality control...[/bold blue]")
    console.print(f"  VCF: {vcf}")
    if pheno:
        console.print(f"  Phenotype: {pheno}")
    if covar:
        console.print(f"  Covariates: {covar}")
    if trait:
        console.print(f"  Trait: {trait}")
    console.print(f"  Output: {out}")
    
    try:
        import json
        import pandas as pd
        
        # Create output directory
        out.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Read and QC genotype data
        console.print("\n[yellow]Step 1: Reading and QC'ing genotype data...[/yellow]")
        genotype_data = read_vcf(vcf)
        
        genotype_config = GenotypeQCConfig(
            max_snp_missing=max_snp_missing,
            max_sample_missing=max_sample_missing,
            min_maf=min_maf,
            imputation_method=imputation_method,
        )
        genotype_qc_result = run_genotype_qc(genotype_data, genotype_config)
        
        console.print(f"  Samples: {genotype_qc_result.qc_report['input']['n_samples']} -> {genotype_qc_result.qc_report['output']['n_samples']}")
        console.print(f"  SNPs: {genotype_qc_result.qc_report['input']['n_snps']} -> {genotype_qc_result.qc_report['output']['n_snps']}")
        
        # Step 2: Read and QC phenotype data (if provided)
        phenotype_qc_result = None
        if pheno:
            console.print("\n[yellow]Step 2: Reading and QC'ing phenotype data...[/yellow]")
            phenotype_df = pd.read_csv(pheno)
            phenotype_config = PhenotypeQCConfig()
            phenotype_qc_result = run_phenotype_qc(phenotype_df, phenotype_config)
            
            console.print(f"  Records: {phenotype_qc_result.qc_report['input']['n_records']} -> {phenotype_qc_result.qc_report['output']['n_records']}")
            console.print(f"  Traits: {phenotype_qc_result.qc_report['output']['n_traits']}")
        
        # Step 3: Read and QC covariate data (if provided)
        covariate_qc_result = None
        if covar:
            console.print("\n[yellow]Step 3: Reading and QC'ing covariate data...[/yellow]")
            covariates_df = pd.read_csv(covar)
            covariate_config = CovariateQCConfig()
            covariate_qc_result = run_covariate_qc(covariates_df, covariate_config)
            
            console.print(f"  Samples: {covariate_qc_result.qc_report['input']['n_samples']} -> {covariate_qc_result.qc_report['output']['n_samples']}")
        
        # Step 4: Align datasets
        console.print("\n[yellow]Step 4: Aligning datasets...[/yellow]")
        
        if phenotype_qc_result is not None:
            aligned = align_genotype_phenotype_covariates(
                genotype_data=genotype_qc_result.genotype_data,
                phenotype=phenotype_qc_result.phenotype,
                covariates=covariate_qc_result.covariates if covariate_qc_result else None,
                trait_name=trait,
            )
            
            console.print(f"  Common samples: {aligned.alignment_report['output']['n_common_samples']}")
            console.print(f"  Genotype-only: {aligned.alignment_report['sample_counts']['genotype_only']}")
            console.print(f"  Phenotype-only: {aligned.alignment_report['sample_counts']['phenotype_only']}")
            if covariate_qc_result:
                console.print(f"  Covariate-only: {aligned.alignment_report['sample_counts']['covariate_only']}")
            
            # Save aligned data
            aligned.phenotype.to_csv(out / "aligned_phenotype.csv", index=False)
            aligned.covariates.to_csv(out / "aligned_covariates.csv", index=False)
            
            with open(out / "alignment_report.json", "w") as f:
                json.dump(aligned.alignment_report, f, indent=2)
            
            # Update genotype data to aligned version
            final_genotype = aligned.genotype_data
        else:
            final_genotype = genotype_qc_result.genotype_data
        
        # Step 5: Save outputs
        console.print("\n[yellow]Step 5: Saving outputs...[/yellow]")
        
        # Save dosage cache
        cache_dir = out / "dosage_cache"
        cache_dir.mkdir(exist_ok=True)
        save_genotype_cache(final_genotype, cache_dir)
        
        # Save QC summaries
        genotype_qc_result.snp_qc_summary.to_csv(out / "snp_qc_summary.csv", index=False)
        genotype_qc_result.sample_qc_summary.to_csv(out / "sample_qc_summary.csv", index=False)
        
        with open(out / "genotype_qc_summary.json", "w") as f:
            json.dump(genotype_qc_result.qc_report, f, indent=2)
        
        if phenotype_qc_result:
            phenotype_qc_result.phenotype_qc_summary.to_csv(out / "phenotype_qc_summary.csv", index=False)
            phenotype_qc_result.phenotype.to_csv(out / "qc_phenotype.csv", index=False)
        
        if covariate_qc_result:
            covariate_qc_result.covariate_qc_summary.to_csv(out / "covariate_qc_summary.csv", index=False)
            covariate_qc_result.covariates.to_csv(out / "qc_covariates.csv", index=False)
        
        # Save manifest
        manifest = {
            "vcf_file": str(vcf),
            "phenotype_file": str(pheno) if pheno else None,
            "covariates_file": str(covar) if covar else None,
            "trait": trait,
            "n_samples": len(final_genotype.samples),
            "n_snps": len(final_genotype.snps),
            "qc_config": {
                "max_snp_missing": max_snp_missing,
                "max_sample_missing": max_sample_missing,
                "min_maf": min_maf,
                "imputation_method": imputation_method,
            }
        }
        with open(out / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        
        # Print final summary
        console.print("\n[bold green]QC Complete![/bold green]")
        console.print(f"  Final samples: {len(final_genotype.samples)}")
        console.print(f"  Final SNPs: {len(final_genotype.snps)}")
        console.print(f"  Output directory: {out}")
        
    except FileNotFoundError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)
    except ImportError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        console.print("[yellow]Please install VCF backend: pip install cyvcf2 or pip install pysam[/yellow]")
        raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Error during QC: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command()
def simulate(
    config: Path = typer.Option(..., "--config", "-c", help="Simulation config YAML"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
):
    """Generate simulated genotype and phenotype data."""
    console.print("[bold blue]Generating simulated data...[/bold blue]")
    console.print(f"  Config: {config}")
    console.print(f"  Output: {out}")

    try:
        from .simulation.runner import run_simulation_from_config

        if not config.exists():
            console.print(f"[bold red]Error: Config file not found: {config}[/bold red]")
            raise typer.Exit(1)

        replicate_dirs = run_simulation_from_config(config, out)

        console.print(f"\n[bold green]Simulation complete![/bold green]")
        console.print(f"  Replicates generated: {len(replicate_dirs)}")
        console.print(f"  Output directory: {out}")

        # Show summary by scenario
        from collections import Counter
        scenario_counts = Counter()
        for d in replicate_dirs:
            scenario_counts[d.parent.name] += 1

        for scenario, count in sorted(scenario_counts.items()):
            console.print(f"    {scenario}: {count} replicate(s)")

    except FileNotFoundError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Error during simulation: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command()
def fit(
    vcf: Path = typer.Option(..., "--vcf", "-v", help="Path to VCF file"),
    pheno: Path = typer.Option(..., "--pheno", "-p", help="Path to phenotype CSV"),
    covar: Optional[Path] = typer.Option(None, "--covar", "-c", help="Path to covariates CSV"),
    trait: str = typer.Option(..., "--trait", "-t", help="Trait name to analyze"),
    model: str = typer.Option("phenotype", "--model", "-m", help="Model type"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
    h2: float = typer.Option(0.4, "--h2", help="Heritability (for GBLUP models)"),
    alpha: Optional[float] = typer.Option(None, "--alpha", help="Ridge alpha (auto if unset)"),
):
    """Fit a breeding value model (phenotype, ridge, fast-gblup, weighted-gblup, gwas-assisted-gblup, covariate-adjusted)."""
    console.print(f"[bold blue]Fitting {model} model for trait '{trait}'...[/bold blue]")

    import json
    import pandas as pd

    valid_models = [
        "phenotype", "covariate-adjusted", "ridge",
        "fast-gblup", "weighted-gblup", "gwas-assisted-gblup",
        "caugebv",
    ]
    if model not in valid_models:
        console.print(f"[bold red]Unknown model: {model}[/bold red]")
        console.print(f"Valid models: {', '.join(valid_models)}")
        raise typer.Exit(1)

    try:
        import numpy as np

        def _make_json_safe(obj):
            if isinstance(obj, dict):
                return {k: _make_json_safe(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_make_json_safe(v) for v in obj]
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            return obj

        out.mkdir(parents=True, exist_ok=True)

        # Step 1: Read VCF and QC
        console.print("[yellow]Reading VCF and running genotype QC...[/yellow]")
        genotype_data = read_vcf(vcf)
        geno_config = GenotypeQCConfig(imputation_method="mean")
        geno_result = run_genotype_qc(genotype_data, geno_config)
        console.print(f"  Genotype: {len(geno_result.genotype_data.samples)} samples, "
                       f"{len(geno_result.genotype_data.snps)} SNPs")

        # Step 2: Read phenotype
        console.print("[yellow]Reading phenotype data...[/yellow]")
        phenotype_df = pd.read_csv(pheno)
        pheno_result = run_phenotype_qc(phenotype_df, PhenotypeQCConfig())
        console.print(f"  Phenotype: {pheno_result.qc_report['output']['n_records']} records")

        # Step 3: Read covariates (if provided)
        covariates_df = None
        if covar:
            console.print("[yellow]Reading covariates...[/yellow]")
            covariates_df = pd.read_csv(covar)
            covar_result = run_covariate_qc(covariates_df, CovariateQCConfig())
            covariates_df = covar_result.covariates
            console.print(f"  Covariates: {covar_result.qc_report['output']['n_samples']} samples")

        # Step 4: Align
        console.print("[yellow]Aligning datasets...[/yellow]")
        aligned = align_genotype_phenotype_covariates(
            genotype_data=geno_result.genotype_data,
            phenotype=pheno_result.phenotype,
            covariates=covariates_df,
            trait_name=trait,
        )
        console.print(f"  Common samples: {aligned.alignment_report['output']['n_common_samples']}")

        # Step 5: Fit model
        console.print(f"[yellow]Fitting {model} model...[/yellow]")
        from caugebv.models import (
            PhenotypeRankingBaseline,
            CovariateAdjustedBaseline,
            RidgeGEBVModel,
            FastGBLUPModel,
            WeightedGBLUPModel,
            GWASAssistedGBLUPModel,
        )

        if model == "phenotype":
            m = PhenotypeRankingBaseline(trait_name=trait)
            m.fit(aligned.phenotype)
            predictions = m.predict(aligned.phenotype)
            model_result = m.to_model_result(aligned.phenotype)

        elif model == "covariate-adjusted":
            m = CovariateAdjustedBaseline(trait_name=trait)
            m.fit(aligned.phenotype, aligned.covariates)
            predictions = m.predict(aligned.phenotype, aligned.covariates)
            model_result = m.to_model_result(aligned.phenotype, aligned.covariates)

        elif model == "ridge":
            m = RidgeGEBVModel(
                trait_name=trait,
                alpha=alpha,
                use_cv=(alpha is None),
            )
            m.fit(aligned.genotype_data, aligned.phenotype)
            predictions = m.predict(aligned.genotype_data)
            model_result = m.to_model_result(aligned.genotype_data)

            # Save SNP effects
            snp_effects = m.get_snp_effects()
            snp_effects.to_csv(out / "snp_effects.csv", index=False)

        elif model in ("fast-gblup", "weighted-gblup", "gwas-assisted-gblup"):
            if model == "fast-gblup":
                m = FastGBLUPModel(trait_name=trait, h2=h2)
            elif model == "weighted-gblup":
                m = WeightedGBLUPModel(trait_name=trait, h2=h2)
            else:
                m = GWASAssistedGBLUPModel(trait_name=trait, h2=h2)

            m.fit(aligned.genotype_data, aligned.phenotype)
            predictions = m.predict(aligned.genotype_data)
            model_result = m.to_model_result(aligned.genotype_data)

            # Save GWAS results if available
            if model == "gwas-assisted-gblup":
                gwas_df = m.get_gwas_results()
                gwas_df.to_csv(out / "gwas_results.csv", index=False)
                weights_df = m.get_snp_weights()
                weights_df.to_csv(out / "snp_weights.csv", index=False)

        elif model == "caugebv":
            from caugebv.models.caugebv_model import CauGEBVModel
            from caugebv.causal.dml_snp import DMLSNPConfig
            from caugebv.causal.causal_weight import CausalWeightConfig

            dml_cfg = DMLSNPConfig(
                trait_name=trait, n_splits=3,
                max_snps=200, random_seed=20260511,
            )
            w_cfg = CausalWeightConfig(weight_method="abs_beta_stability")

            m = CauGEBVModel(
                trait_name=trait, h2=h2,
                dml_config=dml_cfg, weight_config=w_cfg,
            )
            console.print("[yellow]Fitting CauGEBV: DML SNP effects + weights + background + causal score...[/yellow]")
            m.fit(aligned.genotype_data, aligned.phenotype, aligned.covariates)
            predictions = m.predict(aligned.genotype_data)
            model_result = m.to_model_result()

            # Save additional CauGEBV outputs
            dml_effects = m.get_dml_effects()
            dml_effects.to_csv(out / "dml_effects.csv", index=False)
            causal_weights = m.get_causal_weights()
            causal_weights.to_csv(out / "causal_weights.csv", index=False)
            background_df = m.get_background_gebv()
            background_df.to_csv(out / "background_gebv.csv", index=False)
            console.print(f"  DML SNPs analyzed: {len(dml_effects)}")
            console.print(f"  CauGEBV runtime: {model_result.model_info.get('runtime_seconds', 0):.1f}s")

        # Step 6: Save outputs
        console.print("[yellow]Saving outputs...[/yellow]")
        predictions.to_csv(out / "predictions.csv", index=False)

        from caugebv.models.utils import save_model_joblib
        save_model_joblib(m, out / "model.joblib")

        aligned.genotype_data.snp_metadata.to_csv(out / "filtered_snp_metadata.csv", index=False)
        aligned.genotype_data.sample_metadata.to_csv(out / "filtered_sample_metadata.csv", index=False)

        manifest = {
            "model": model,
            "trait": trait,
            "vcf_file": str(vcf),
            "phenotype_file": str(pheno),
            "covariates_file": str(covar) if covar else None,
            "n_samples": int(len(aligned.sample_ids)),
            "n_snps": int(len(aligned.genotype_data.snps)),
            "model_info": _make_json_safe(model_result.model_info),
        }
        with open(out / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        console.print(f"\n[bold green]Fitting complete![/bold green]")
        console.print(f"  Model: {model}")
        console.print(f"  Predictions saved to: {out / 'predictions.csv'}")
        console.print(f"  Model saved to: {out / 'model.joblib'}")
        console.print(f"  Top 5 samples: {predictions.sort_values('rank').head(5)['sample_id'].tolist()}")

    except Exception as e:
        console.print(f"[bold red]Error during fitting: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command()
def predict(
    model_path: Path = typer.Option(..., "--model", "-m", help="Path to fitted model"),
    vcf: Path = typer.Option(..., "--vcf", "-v", help="Path to VCF file"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
):
    """Predict breeding values for new candidates."""
    console.print("[bold blue]Predicting breeding values...[/bold blue]")
    console.print(f"  Model: {model_path}")
    console.print(f"  VCF: {vcf}")
    console.print(f"  Output: {out}")
    console.print("[yellow]Note: Full implementation pending[/yellow]")


@app.command()
def benchmark(
    config: Path = typer.Option(..., "--config", "-c", help="Benchmark config YAML"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
):
    """Run model benchmark comparison across multiple models and validation schemes."""
    console.print("[bold blue]Running benchmark comparison...[/bold blue]")
    console.print(f"  Config: {config}")
    console.print(f"  Output: {out}")

    try:
        import numpy as np
        from caugebv.benchmark.runner import run_benchmark_from_config

        if not config.exists():
            console.print(f"[bold red]Error: Config file not found: {config}[/bold red]")
            raise typer.Exit(1)

        out.mkdir(parents=True, exist_ok=True)
        result = run_benchmark_from_config(config, out)

        console.print(f"\n[bold green]Benchmark complete![/bold green]")
        console.print(f"  Rows in summary: {len(result.summary)}")
        console.print(f"  Failed models: {len(result.failed_models)}")
        console.print(f"  Output directory: {out}")
        console.print(f"  Files: benchmark_summary.csv, summary_by_model.csv, ")
        console.print(f"         summary_by_scenario.csv, summary_by_split.csv, ")
        console.print(f"         failed_model_log.csv, manifest.json")

        if len(result.summary) > 0:
            console.print(f"\n[yellow]Quick summary by model:[/yellow]")
            for _, row in result.summary_by_model.iterrows():
                console.print(
                    f"  {row['model_name']:20s} ({row['eval_type']:10s}, {row['truth_col']:12s}): "
                    f"mean_Pearson_r={row.get('mean_Pearson_r', np.nan):.4f}, "
                    f"n={int(row['n_runs'])}"
                ) if 'mean_Pearson_r' in row else None

    except Exception as e:
        console.print(f"[bold red]Error during benchmark: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command()
def panel(
    config: Path = typer.Option(..., "--config", "-c", help="Panel config YAML"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory"),
):
    """Evaluate low-density SNP panels."""
    console.print("[bold blue]Evaluating SNP panels...[/bold blue]")
    console.print(f"  Config: {config}")
    console.print(f"  Output: {out}")

    try:
        from caugebv.panel.evaluate_panel import run_panel_benchmark_from_config

        if not config.exists():
            console.print(f"[bold red]Error: Config file not found: {config}[/bold red]")
            raise typer.Exit(1)

        out.mkdir(parents=True, exist_ok=True)
        result = run_panel_benchmark_from_config(config, out)

        console.print(f"\n[bold green]Panel benchmark complete![/bold green]")
        console.print(f"  Rows in summary: {len(result.panel_summary)}")
        console.print(f"  Recommended panels: {len(result.recommended_panels)}")
        console.print(f"  Output directory: {out}")

        if len(result.recommended_panels) > 0:
            console.print(f"\n[yellow]Recommended panels:[/yellow]")
            for _, row in result.recommended_panels.iterrows():
                console.print(
                    f"  {row['panel_method']:20s} + {row['prediction_model']:15s}: "
                    f"size={int(row['recommended_panel_size'])}, "
                    f"accuracy={row['mean_accuracy']:.4f}, "
                    f"relative={row['relative_accuracy']:.3f}"
                )

    except Exception as e:
        console.print(f"[bold red]Error during panel benchmark: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command()
def report(
    model_result: Optional[Path] = typer.Option(None, "--model-result", "-m", help="Path to model result directory"),
    benchmark: Optional[Path] = typer.Option(None, "--benchmark", "-b", help="Path to benchmark output directory"),
    panel: Optional[Path] = typer.Option(None, "--panel", "-p", help="Path to panel output directory"),
    out: Path = typer.Option(..., "--out", "-o", help="Output report path (.md)"),
    language: str = typer.Option("zh", "--language", "-l", help="Report language (zh/en)"),
    top_n: int = typer.Option(20, "--top-n", help="Number of top candidates to show"),
    no_figures: bool = typer.Option(False, "--no-figures", help="Skip figure generation"),
):
    """Generate Markdown report from CauGEBV results."""
    console.print("[bold blue]Generating report...[/bold blue]")
    console.print(f"  Model result: {model_result}")
    console.print(f"  Benchmark: {benchmark}")
    console.print(f"  Panel: {panel}")
    console.print(f"  Output: {out}")

    try:
        from caugebv.report.summarizer import ReportInput, collect_report_summary
        from caugebv.report.plots import (
            plot_model_comparison, plot_panel_accuracy_curve,
            plot_candidate_ranking, plot_runtime_comparison,
        )
        from caugebv.report.markdown_report import (
            MarkdownReportConfig, generate_markdown_report, generate_collaborator_notes,
        )

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tables_dir = out.parent / "tables"
        figures_dir = out.parent / "figures"
        tables_dir.mkdir(exist_ok=True)
        figures_dir.mkdir(exist_ok=True)

        # Collect data
        inputs = ReportInput(
            model_result_dir=model_result,
            benchmark_dir=benchmark,
            panel_dir=panel,
            output_dir=out.parent,
        )
        report_summary = collect_report_summary(inputs)

        if report_summary.warnings:
            console.print("[yellow]Warnings:[/yellow]")
            for w in report_summary.warnings:
                console.print(f"  - {w}")

        # Save summary tables
        if report_summary.candidate_ranking is not None:
            report_summary.candidate_ranking.to_csv(
                tables_dir / "candidate_ranking_top20.csv", index=False,
            )
            console.print(f"  Saved candidate ranking to tables/candidate_ranking_top20.csv")

        if report_summary.benchmark_summary is not None:
            report_summary.benchmark_summary.to_csv(
                tables_dir / "benchmark_model_summary.csv", index=False,
            )

        if report_summary.panel_summary is not None:
            report_summary.panel_summary.to_csv(
                tables_dir / "panel_summary.csv", index=False,
            )

        # Generate figures
        figure_paths = {}
        if not no_figures:
            try:
                if report_summary.summary_by_model is not None and len(report_summary.summary_by_model) > 0:
                    fp = figures_dir / "model_comparison.pdf"
                    plot_model_comparison(report_summary.summary_by_model, fp)
                    figure_paths["model_comparison"] = fp
                    console.print(f"  Figure: {fp.name}")

                if report_summary.candidate_ranking is not None and len(report_summary.candidate_ranking) > 0:
                    fp = figures_dir / "candidate_ranking.pdf"
                    plot_candidate_ranking(report_summary.candidate_ranking, fp)
                    figure_paths["candidate_ranking"] = fp
                    console.print(f"  Figure: {fp.name}")

                if report_summary.panel_summary is not None and len(report_summary.panel_summary) > 0:
                    fp = figures_dir / "panel_accuracy_curve.pdf"
                    plot_panel_accuracy_curve(report_summary.panel_summary, fp)
                    figure_paths["panel_accuracy"] = fp
                    console.print(f"  Figure: {fp.name}")

                if report_summary.summary_by_model is not None and len(report_summary.summary_by_model) > 0:
                    if "mean_runtime_seconds" in report_summary.summary_by_model.columns or \
                       "runtime_seconds" in report_summary.summary_by_model.columns:
                        fp = figures_dir / "runtime_comparison.pdf"
                        plot_runtime_comparison(report_summary.summary_by_model, fp)
                        figure_paths["runtime_comparison"] = fp
                        console.print(f"  Figure: {fp.name}")
            except Exception as e:
                console.print(f"[yellow]Warning: Figure generation failed: {e}[/yellow]")

        # Generate Markdown report
        config = MarkdownReportConfig(
            language=language,
            top_n_candidates=top_n,
            include_benchmark=benchmark is not None,
            include_panel=panel is not None,
            include_figures=not no_figures,
        )
        report_path = generate_markdown_report(report_summary, config, out, figure_paths)
        console.print(f"  Report: {report_path}")

        # Generate collaborator notes
        notes_path = generate_collaborator_notes(
            out.parent / "collaboration_notes.md", language=language,
        )
        console.print(f"  Collaborator notes: {notes_path}")

        console.print(f"\n[bold green]Report generation complete![/bold green]")
        console.print(f"  Report: {out}")
        console.print(f"  Tables: {tables_dir}")
        if not no_figures:
            console.print(f"  Figures: {figures_dir}")
        console.print(f"  Warnings: {len(report_summary.warnings)}")

    except Exception as e:
        console.print(f"[bold red]Error during report generation: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
        raise typer.Exit(1)


# Entry point
def main():
    """CLI entry point."""
    app()


if __name__ == "__main__":
    main()
