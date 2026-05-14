"""
Tests for covariate QC module.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.qc.covariate_qc import (
    CovariateQCConfig,
    CovariateQCResult,
    read_covariates,
    validate_covariate_schema,
    run_covariate_qc,
)


# Path to test fixtures
FIXTURES_DIR = Path(__file__).parent / "fixtures"
TOY_COVARIATES = FIXTURES_DIR / "toy_covariates.csv"


def create_test_covariates_df() -> pd.DataFrame:
    """Create test covariates DataFrame."""
    return pd.DataFrame({
        'sample_id': ['S1', 'S2', 'S3', 'S4', 'S5'],
        'family_id': ['F1', 'F1', 'F2', 'F2', 'F3'],
        'population_id': ['P1', 'P1', 'P2', 'P2', 'P3'],
        'sex': ['F', 'M', 'F', 'M', 'F'],
        'age': [1, 1, 1, 1, 1],
        'body_size': [5.2, 5.5, 4.9, 5.8, np.nan],  # S5 has missing
    })


class TestReadCovariates:
    """Test covariates file reading."""
    
    def test_toy_covariates_exists(self):
        """Test that toy covariates file exists."""
        assert TOY_COVARIATES.exists(), f"Toy covariates not found: {TOY_COVARIATES}"
    
    def test_read_covariates(self):
        """Test reading covariates CSV."""
        df = read_covariates(TOY_COVARIATES)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert 'sample_id' in df.columns
        assert 'family_id' in df.columns
    
    def test_read_covariates_file_not_found(self):
        """Test error on non-existent file."""
        with pytest.raises(FileNotFoundError):
            read_covariates("/nonexistent/file.csv")


class TestValidateCovariateSchema:
    """Test covariate schema validation."""
    
    def test_valid_schema(self):
        """Test valid schema passes."""
        df = create_test_covariates_df()
        config = CovariateQCConfig()
        # Should not raise
        validate_covariate_schema(df, config)
    
    def test_missing_sample_id(self):
        """Test error on missing sample_id."""
        df = pd.DataFrame({'other_col': ['value']})
        config = CovariateQCConfig()
        with pytest.raises(ValueError):
            validate_covariate_schema(df, config)


class TestRunCovariateQC:
    """Test complete covariate QC pipeline."""
    
    def test_run_covariate_qc(self):
        """Test complete QC pipeline."""
        df = create_test_covariates_df()
        config = CovariateQCConfig()
        
        result = run_covariate_qc(df, config)
        
        # Check result type
        assert isinstance(result, CovariateQCResult)
        assert isinstance(result.covariates, pd.DataFrame)
        assert isinstance(result.covariate_qc_summary, pd.DataFrame)
        assert isinstance(result.qc_report, dict)
    
    def test_duplicates_handled(self):
        """Test duplicate handling."""
        df = pd.DataFrame({
            'sample_id': ['S1', 'S1', 'S2'],
            'family_id': ['F1', 'F1', 'F2'],
        })
        config = CovariateQCConfig(remove_duplicates=True)
        
        result = run_covariate_qc(df, config)
        
        # Should have only one S1
        assert len(result.covariates) == 2
        assert result.covariates['sample_id'].value_counts()['S1'] == 1
    
    def test_categorical_conversion(self):
        """Test categorical column conversion."""
        df = create_test_covariates_df()
        config = CovariateQCConfig(
            categorical_columns=('family_id', 'population_id', 'sex'),
        )
        
        result = run_covariate_qc(df, config)
        
        # Check that categorical columns are strings
        assert pd.api.types.is_string_dtype(result.covariates['family_id'])
        assert pd.api.types.is_string_dtype(result.covariates['population_id'])
        assert pd.api.types.is_string_dtype(result.covariates['sex'])
    
    def test_numeric_conversion(self):
        """Test numeric column conversion."""
        df = create_test_covariates_df()
        config = CovariateQCConfig(
            numeric_columns=('age', 'body_size'),
        )
        
        result = run_covariate_qc(df, config)
        
        # Check that numeric columns are numeric
        assert pd.api.types.is_numeric_dtype(result.covariates['age'])
        assert pd.api.types.is_numeric_dtype(result.covariates['body_size'])
    
    def test_missing_rate_calculation(self):
        """Test missing rate calculation."""
        df = create_test_covariates_df()
        config = CovariateQCConfig()
        
        result = run_covariate_qc(df, config)
        
        # Check that missing rates are calculated
        assert 'missing_rate_calculation' in [p['step'] for p in result.qc_report['processing']]
        
        # Check summary has missing_rate column
        assert 'missing_rate' in result.covariate_qc_summary.columns
    
    def test_qc_report_contents(self):
        """Test that QC report has expected content."""
        df = create_test_covariates_df()
        config = CovariateQCConfig()
        
        result = run_covariate_qc(df, config)
        
        # Check input counts
        assert result.qc_report["input"]["n_samples"] == 5
        assert result.qc_report["input"]["n_columns"] == 6
        
        # Check processing steps
        steps = [p["step"] for p in result.qc_report["processing"]]
        assert "duplicates" in steps
        assert "categorical_conversion" in steps
        assert "numeric_conversion" in steps
        assert "missing_rate_calculation" in steps
        
        # Check output counts
        assert "n_samples" in result.qc_report["output"]
        assert "n_columns" in result.qc_report["output"]


class TestCovariateQCSummary:
    """Test covariate QC summary generation."""
    
    def test_summary_numeric_columns(self):
        """Test summary for numeric columns."""
        df = create_test_covariates_df()
        config = CovariateQCConfig(numeric_columns=('age', 'body_size'))
        
        result = run_covariate_qc(df, config)
        
        # Check numeric column summary
        numeric_summary = result.covariate_qc_summary[result.covariate_qc_summary['type'] == 'numeric']
        assert len(numeric_summary) == 2
        
        # Check expected columns for numeric
        expected_cols = ['column', 'type', 'n_missing', 'missing_rate', 'mean', 'std', 'min', 'max']
        for col in expected_cols:
            assert col in numeric_summary.columns
    
    def test_summary_categorical_columns(self):
        """Test summary for categorical columns."""
        df = create_test_covariates_df()
        config = CovariateQCConfig(categorical_columns=('family_id', 'population_id', 'sex'))
        
        result = run_covariate_qc(df, config)
        
        # Check categorical column summary
        cat_summary = result.covariate_qc_summary[result.covariate_qc_summary['type'] == 'categorical']
        assert len(cat_summary) == 3
        
        # Check expected columns for categorical
        expected_cols = ['column', 'type', 'n_missing', 'missing_rate', 'n_unique', 'most_common']
        for col in expected_cols:
            assert col in cat_summary.columns


class TestCovariateQCConfig:
    """Test CovariateQCConfig validation."""
    
    def test_valid_config(self):
        """Test valid configuration."""
        config = CovariateQCConfig(
            sample_col="sample_id",
            categorical_columns=('sex',),
            numeric_columns=('age',),
        )
        assert config.sample_col == "sample_id"
    
    def test_sample_id_added_to_required(self):
        """Test that sample_id is automatically added to required columns."""
        config = CovariateQCConfig(
            sample_col="sample_id",
            required_columns=(),
        )
        assert "sample_id" in config.required_columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
