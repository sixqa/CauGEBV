"""
Test basic package import functionality.
"""

import sys
from pathlib import Path

# Add parent directory to path for import
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_package_import():
    """Test that the caugebv package can be imported."""
    import caugebv
    assert caugebv is not None
    assert caugebv.__version__ == "0.0.1"


def test_package_version():
    """Test that version is correctly set."""
    import caugebv
    assert isinstance(caugebv.__version__, str)
    assert caugebv.__version__ == "0.0.1"


def test_submodules_import():
    """Test that all submodules can be imported."""
    from caugebv import io, qc, simulation, grm, models, causal, benchmark, panel, evaluation, report
    assert io is not None
    assert qc is not None
    assert simulation is not None
    assert grm is not None
    assert models is not None
    assert causal is not None
    assert benchmark is not None
    assert panel is not None
    assert evaluation is not None
    assert report is not None


def test_vcf_reader_import():
    """Test VCF reader import."""
    from caugebv.io import VCFReader, GenotypeData
    assert VCFReader is not None
    assert GenotypeData is not None


def test_qc_modules_import():
    """Test QC modules import."""
    from caugebv.qc import GenotypeQC, PhenotypeQC, CovariateQC
    assert GenotypeQC is not None
    assert PhenotypeQC is not None
    assert CovariateQC is not None


def test_simulation_modules_import():
    """Test simulation modules import."""
    from caugebv.simulation import (
        GenotypeSimulationConfig,
        SimulatedGenotype,
        simulate_genotype_dosage,
        PhenotypeSimulationConfig,
        SimulatedPhenotype,
        simulate_qtn_effects,
        calculate_true_breeding_value,
        simulate_phenotype,
        write_snp_vcf,
        run_simulation_from_config,
    )
    assert GenotypeSimulationConfig is not None
    assert SimulatedGenotype is not None
    assert simulate_genotype_dosage is not None
    assert SimulatedPhenotype is not None
    assert simulate_phenotype is not None
    assert write_snp_vcf is not None
    assert run_simulation_from_config is not None


def test_models_import():
    """Test model classes import."""
    from caugebv.models import (
        ModelResult,
        PhenotypeRankingBaseline,
        CovariateAdjustedBaseline,
        RidgeGEBVModel,
        FastGBLUPModel,
        WeightedGBLUPModel,
        GWASAssistedGBLUPModel,
        CauGEBVModel,
    )
    assert PhenotypeRankingBaseline is not None
    assert CovariateAdjustedBaseline is not None
    assert RidgeGEBVModel is not None
    assert FastGBLUPModel is not None
    assert WeightedGBLUPModel is not None
    assert GWASAssistedGBLUPModel is not None
    assert CauGEBVModel is not None


def test_causal_modules_import():
    """Test causal inference modules import."""
    from caugebv.causal import run_single_snp_gwas
    assert run_single_snp_gwas is not None


def test_evaluation_metrics_import():
    """Test evaluation metrics import."""
    from caugebv.evaluation import (
        pearson_correlation,
        spearman_correlation,
        mean_squared_error,
        top_k_overlap,
        bias_slope,
    )
    assert pearson_correlation is not None
    assert spearman_correlation is not None
    assert mean_squared_error is not None
    assert top_k_overlap is not None
    assert bias_slope is not None


def test_report_generator_import():
    """Test report generator import."""
    from caugebv.report import (
        ReportInput, ReportSummary, generate_markdown_report,
        generate_collaborator_notes, plot_model_comparison,
    )
    assert ReportInput is not None
    assert ReportSummary is not None
    assert generate_markdown_report is not None
    assert generate_collaborator_notes is not None
