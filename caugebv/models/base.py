"""
Base model result dataclass for CauGEBV.

Provides a unified output format for all breeding value models.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class ModelResult:
    """Unified result container for all breeding value models.

    Attributes:
        model_name: Name of the model (e.g., "phenotype", "ridge", "fast-gblup").
        trait_name: Name of the trait being predicted.
        predictions: DataFrame with sample_id, prediction, EBV/GEBV, rank columns.
        model_info: Dictionary of model metadata (parameters, diagnostics, etc.).
    """

    model_name: str
    trait_name: str
    predictions: pd.DataFrame
    model_info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        required_cols = {"sample_id", "trait_name", "model_name", "prediction", "rank"}
        missing = required_cols - set(self.predictions.columns)
        if missing:
            raise ValueError(f"predictions DataFrame missing columns: {missing}")
