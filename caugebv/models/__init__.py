"""
Statistical models module for CauGEBV.

Provides traditional breeding value estimation methods and the CauGEBV model.
"""

from .base import ModelResult
from .utils import (
    filter_trait_dataframe,
    align_phenotype_to_samples,
    rank_predictions,
    save_model_joblib,
    load_model_joblib,
    check_no_nan_dosage,
    check_snp_order,
)
from .phenotype_baseline import PhenotypeRankingBaseline
from .covariate_adjusted import CovariateAdjustedBaseline
from .ridge_gebv import RidgeGEBVModel
from .fast_gblup import FastGBLUPModel, FastGBLUP
from .weighted_gblup import WeightedGBLUPModel, WeightedGBLUP
from .gwas_assisted_gblup import GWASAssistedGBLUPModel
from .caugebv_model import CauGEBVModel

__all__ = [
    "ModelResult",
    "filter_trait_dataframe",
    "align_phenotype_to_samples",
    "rank_predictions",
    "save_model_joblib",
    "load_model_joblib",
    "check_no_nan_dosage",
    "check_snp_order",
    "PhenotypeRankingBaseline",
    "CovariateAdjustedBaseline",
    "RidgeGEBVModel",
    "FastGBLUPModel",
    "FastGBLUP",
    "WeightedGBLUPModel",
    "WeightedGBLUP",
    "GWASAssistedGBLUPModel",
    "CauGEBVModel",
]
