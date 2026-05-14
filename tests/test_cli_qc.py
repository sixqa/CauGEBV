"""
Tests for CLI QC command.
"""

import sys
from pathlib import Path
import json
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typer.testing import CliRunner
from caugebv.cli import app


# Path to test fixtures
FIXTURES_DIR = Path(__file__).parent / "fixtures"
TOY_VCF = FIXTURES_DIR / "toy_snps.vcf"
TOY_PHENOTYPE = FIXTURES_DIR / "toy_phenotype.csv"
TOY_COVARIATES = FIXTURES_DIR / "toy_covariates.csv"

runner = CliRunner()


class TestCLIQC:
    """Test CLI QC command."""
    
    def test_qc_vcf_only(self, tmp_path):
        """Test QC with VCF only."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        
        # Check output files exist
        assert (out_dir / "genotype_qc_summary.json").exists()
        assert (out_dir / "snp_qc_summary.csv").exists()
        assert (out_dir / "sample_qc_summary.csv").exists()
        assert (out_dir / "dosage_cache" / "dosage.npz").exists()
        assert (out_dir / "dosage_cache" / "manifest.json").exists()
        assert (out_dir / "manifest.json").exists()
    
    def test_qc_with_phenotype(self, tmp_path):
        """Test QC with VCF and phenotype."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--pheno", str(TOY_PHENOTYPE),
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        
        # Check additional output files
        assert (out_dir / "phenotype_qc_summary.csv").exists()
        assert (out_dir / "qc_phenotype.csv").exists()
        assert (out_dir / "aligned_phenotype.csv").exists()
        assert (out_dir / "alignment_report.json").exists()
    
    def test_qc_with_covariates(self, tmp_path):
        """Test QC with VCF and covariates."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--covar", str(TOY_COVARIATES),
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        
        # Check additional output files
        assert (out_dir / "covariate_qc_summary.csv").exists()
        assert (out_dir / "qc_covariates.csv").exists()
    
    def test_qc_full(self, tmp_path):
        """Test QC with VCF, phenotype, and covariates."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--pheno", str(TOY_PHENOTYPE),
            "--covar", str(TOY_COVARIATES),
            "--trait", "body_weight",
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        
        # Check all output files exist
        assert (out_dir / "genotype_qc_summary.json").exists()
        assert (out_dir / "snp_qc_summary.csv").exists()
        assert (out_dir / "sample_qc_summary.csv").exists()
        assert (out_dir / "phenotype_qc_summary.csv").exists()
        assert (out_dir / "covariate_qc_summary.csv").exists()
        assert (out_dir / "alignment_report.json").exists()
        assert (out_dir / "aligned_phenotype.csv").exists()
        assert (out_dir / "aligned_covariates.csv").exists()
        assert (out_dir / "dosage_cache" / "dosage.npz").exists()
        assert (out_dir / "dosage_cache" / "manifest.json").exists()
        assert (out_dir / "manifest.json").exists()
    
    def test_qc_with_filters(self, tmp_path):
        """Test QC with filtering parameters."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--out", str(out_dir),
            "--max-snp-missing", "0.1",
            "--max-sample-missing", "0.1",
            "--min-maf", "0.05",
            "--imputation-method", "mean",
        ])
        
        assert result.exit_code == 0
        assert "QC Complete" in result.output
        
        # Check manifest contains filter settings
        with open(out_dir / "manifest.json") as f:
            manifest = json.load(f)
        
        assert manifest["qc_config"]["max_snp_missing"] == 0.1
        assert manifest["qc_config"]["min_maf"] == 0.05
    
    def test_qc_vcf_not_found(self, tmp_path):
        """Test error when VCF file not found."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", "/nonexistent/file.vcf",
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 1
        assert "Error" in result.output
    
    def test_qc_manifest_content(self, tmp_path):
        """Test that manifest.json has correct content."""
        out_dir = tmp_path / "qc_output"
        
        result = runner.invoke(app, [
            "qc",
            "--vcf", str(TOY_VCF),
            "--pheno", str(TOY_PHENOTYPE),
            "--covar", str(TOY_COVARIATES),
            "--trait", "body_weight",
            "--out", str(out_dir),
        ])
        
        assert result.exit_code == 0
        
        # Check manifest content
        with open(out_dir / "manifest.json") as f:
            manifest = json.load(f)
        
        assert "vcf_file" in manifest
        assert "phenotype_file" in manifest
        assert "covariates_file" in manifest
        assert "trait" in manifest
        assert "n_samples" in manifest
        assert "n_snps" in manifest
        assert "qc_config" in manifest
        
        assert manifest["trait"] == "body_weight"
        assert manifest["phenotype_file"] == str(TOY_PHENOTYPE)
        assert manifest["covariates_file"] == str(TOY_COVARIATES)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
