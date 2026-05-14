"""
Covariate Quality Control module for CauGEBV.

Provides QC functions for covariate data including:
- Schema validation
- Duplicate handling
- Type conversion
- Missing value statistics
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence
import warnings
import numpy as np
import pandas as pd


@dataclass
class CovariateQCConfig:
    """Configuration for covariate QC."""
    sample_col: str = "sample_id"
    required_columns: tuple[str, ...] = ("sample_id",)
    categorical_columns: tuple[str, ...] = ()
    numeric_columns: tuple[str, ...] = ()
    remove_duplicates: bool = True
    
    def __post_init__(self):
        """Ensure sample_id is in required columns."""
        if self.sample_col not in self.required_columns:
            self.required_columns = (self.sample_col,) + tuple(
                c for c in self.required_columns if c != self.sample_col
            )


@dataclass
class CovariateQCResult:
    """Result of covariate QC."""
    covariates: pd.DataFrame
    covariate_qc_summary: pd.DataFrame
    qc_report: dict[str, Any]


def read_covariates(path: str | Path) -> pd.DataFrame:
    """
    Read covariate data from CSV file.
    
    Args:
        path: Path to covariates CSV file
        
    Returns:
        DataFrame with covariate data
        
    Raises:
        FileNotFoundError: If file not found
        pd.errors.EmptyDataError: If file is empty
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Covariates file not found: {path}")
    
    df = pd.read_csv(path)
    return df


def validate_covariate_schema(
    covariates: pd.DataFrame,
    config: CovariateQCConfig,
) -> None:
    """
    Validate covariate DataFrame schema.
    
    Args:
        covariates: Covariates DataFrame
        config: QC configuration
        
    Raises:
        ValueError: If required columns are missing
    """
    missing_cols = [col for col in config.required_columns if col not in covariates.columns]
    
    if missing_cols:
        raise ValueError(
            f"Covariates DataFrame missing required columns: {missing_cols}. "
            f"Available columns: {list(covariates.columns)}"
        )


def run_covariate_qc(
    covariates: pd.DataFrame,
    config: Optional[CovariateQCConfig] = None,
) -> CovariateQCResult:
    """
    Run complete covariate QC pipeline.
    
    Args:
        covariates: Covariates DataFrame
        config: QC configuration (uses defaults if None)
        
    Returns:
        CovariateQCResult with QC'd data and reports
    """
    if config is None:
        config = CovariateQCConfig()
    
    # Validate schema
    validate_covariate_schema(covariates, config)
    
    # Make a copy to avoid modifying input
    df = covariates.copy()
    
    # Record initial state
    n_samples_before = len(df)
    n_columns = len(df.columns)
    
    qc_report = {
        "input": {
            "n_samples": n_samples_before,
            "n_columns": n_columns,
        },
        "processing": [],
    }
    
    # Step 1: Handle duplicates
    duplicate_mask = df.duplicated(subset=[config.sample_col], keep='first')
    n_duplicates = duplicate_mask.sum()
    
    if config.remove_duplicates and n_duplicates > 0:
        df = df[~duplicate_mask]
    
    qc_report["processing"].append({
        "step": "duplicates",
        "n_duplicates": int(n_duplicates),
        "removed": config.remove_duplicates,
    })
    
    # Step 2: Convert categorical columns
    for col in config.categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    qc_report["processing"].append({
        "step": "categorical_conversion",
        "columns_converted": list(config.categorical_columns),
    })
    
    # Step 3: Convert numeric columns
    numeric_conversion_errors = {}
    for col in config.numeric_columns:
        if col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                n_converted = df[col].isna().sum()
                if n_converted > 0:
                    numeric_conversion_errors[col] = int(n_converted)
            except Exception as e:
                numeric_conversion_errors[col] = str(e)
    
    qc_report["processing"].append({
        "step": "numeric_conversion",
        "columns_converted": list(config.numeric_columns),
        "conversion_errors": numeric_conversion_errors,
    })
    
    # Step 4: Calculate missing rates per column
    missing_rates = {}
    for col in df.columns:
        if col != config.sample_col:
            missing_rates[col] = df[col].isna().mean()
    
    qc_report["processing"].append({
        "step": "missing_rate_calculation",
        "missing_rates": missing_rates,
    })
    
    # Final counts
    qc_report["output"] = {
        "n_samples": len(df),
        "n_columns": len(df.columns),
    }
    
    # Generate QC summary
    summary_data = []
    for col in df.columns:
        if col == config.sample_col:
            continue
        
        col_data = df[col]
        
        if pd.api.types.is_numeric_dtype(col_data):
            summary_data.append({
                'column': col,
                'type': 'numeric',
                'n_missing': int(col_data.isna().sum()),
                'missing_rate': col_data.isna().mean(),
                'mean': float(col_data.mean()) if col_data.notna().any() else np.nan,
                'std': float(col_data.std()) if col_data.notna().any() else np.nan,
                'min': float(col_data.min()) if col_data.notna().any() else np.nan,
                'max': float(col_data.max()) if col_data.notna().any() else np.nan,
            })
        else:
            summary_data.append({
                'column': col,
                'type': 'categorical',
                'n_missing': int(col_data.isna().sum()),
                'missing_rate': col_data.isna().mean(),
                'n_unique': col_data.nunique(),
                'most_common': col_data.mode().iloc[0] if not col_data.mode().empty else None,
            })
    
    covariate_qc_summary = pd.DataFrame(summary_data)
    
    return CovariateQCResult(
        covariates=df,
        covariate_qc_summary=covariate_qc_summary,
        qc_report=qc_report,
    )


# Legacy class for backward compatibility
class CovariateQC:
    """
    Quality control for covariate data (legacy interface).
    
    Use run_covariate_qc() function instead for new code.
    """
    
    def __init__(
        self,
        standardize: bool = True,
        encode_categorical: bool = True,
        max_missing_rate: float = 0.1,
    ):
        """Initialize covariate QC parameters."""
        self.standardize = standardize
        self.encode_categorical = encode_categorical
        self.max_missing_rate = max_missing_rate
    
    def load_covariates(self, path: Path) -> pd.DataFrame:
        """Load covariate data from CSV."""
        return read_covariates(path)
    
    def standardize_numeric(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Standardize numeric covariates."""
        df = df.copy()
        for col in columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
        return df
    
    def encode_categorical_vars(
        self, df: pd.DataFrame, columns: list[str]
    ) -> pd.DataFrame:
        """Encode categorical variables."""
        df = df.copy()
        for col in columns:
            if col in df.columns:
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        return df
