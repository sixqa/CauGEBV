"""
Weighted GBLUP model for CauGEBV.

Uses a weighted GRM where each SNP contributes proportionally to its importance.
When weights=None, falls back to standard VanRaden GRM (equivalent to FastGBLUP).
"""

from pathlib import Path
from typing import Union
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve

from ..io.vcf_reader import GenotypeData
from ..grm.vanraden import calculate_vanraden_grm, validate_grm, calculate_allele_frequencies
from ..grm.weighted_grm import calculate_weighted_grm
from .base import ModelResult
from .utils import (
    align_phenotype_to_samples,
    check_no_nan_dosage,
    filter_trait_dataframe,
    rank_predictions,
)


class WeightedGBLUPModel:
    """Weighted GBLUP with SNP-specific weights.

    Falls back to standard VanRaden GRM when weights is None.
    """

    def __init__(
        self,
        trait_name: str,
        h2: float = 0.4,
        weights: np.ndarray | None = None,
        center_y: bool = True,
        jitter: float = 1e-6,
    ):
        self.trait_name = trait_name
        self.h2 = h2
        self.weights = weights
        self.center_y = center_y
        self.jitter = jitter
        self._is_fitted = False
        self._sample_ids: list[str] = []
        self._u_hat: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._grm_diag: dict | None = None
        self._allele_freqs: np.ndarray | None = None

    def fit(
        self,
        genotype_data: GenotypeData,
        phenotype: pd.DataFrame,
    ) -> "WeightedGBLUPModel":
        check_no_nan_dosage(genotype_data.dosage, context="WeightedGBLUP.fit")
        pheno = filter_trait_dataframe(phenotype, self.trait_name)
        y = align_phenotype_to_samples(pheno, genotype_data.samples)

        valid_mask = ~np.isnan(y)
        dosage_valid = genotype_data.dosage[valid_mask]
        y_valid = y[valid_mask]
        self._sample_ids = [s for s, v in zip(genotype_data.samples, valid_mask) if v]

        if len(y_valid) < 2:
            raise ValueError("Need at least 2 samples with phenotypes.")

        self._y_mean = float(np.mean(y_valid))
        y_centered = y_valid - self._y_mean if self.center_y else y_valid.copy()

        # Compute allele frequencies
        self._allele_freqs = calculate_allele_frequencies(dosage_valid)

        # Compute GRM (weighted or standard)
        if self.weights is not None:
            if len(self.weights) != dosage_valid.shape[1]:
                raise ValueError(
                    f"weights length ({len(self.weights)}) != n_snps ({dosage_valid.shape[1]})"
                )
            if np.any(self.weights < 0):
                raise ValueError("weights must be non-negative")
            # Normalize weights to sum to n_snps
            w_norm = self.weights * (dosage_valid.shape[1] / np.sum(self.weights))
            grm = calculate_weighted_grm(dosage_valid, w_norm, self._allele_freqs)
        else:
            grm = calculate_vanraden_grm(dosage_valid, self._allele_freqs)

        self._grm_diag = validate_grm(grm)

        h2_clipped = np.clip(self.h2, 0.01, 0.99)
        lam = (1.0 - h2_clipped) / h2_clipped
        n = len(y_valid)

        M = grm + lam * np.eye(n) + self.jitter * np.eye(n)
        alpha = solve(M, y_centered, assume_a="pos")
        self._u_hat = grm @ alpha
        self._is_fitted = True
        return self

    def predict(self, genotype_data: GenotypeData | None = None) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        gebv = self._u_hat.copy()
        if self.center_y:
            gebv = gebv + self._y_mean
        result = pd.DataFrame({
            "sample_id": self._sample_ids,
            "trait_name": self.trait_name,
            "model_name": "weighted_gblup",
            "prediction": gebv,
            "GEBV": gebv,
            "EBV": gebv,
        })
        return rank_predictions(result, "prediction")

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump({
            "trait_name": self.trait_name, "h2": self.h2,
            "weights": self.weights, "center_y": self.center_y,
            "jitter": self.jitter, "sample_ids": self._sample_ids,
            "u_hat": self._u_hat, "y_mean": self._y_mean,
            "grm_diag": self._grm_diag, "allele_freqs": self._allele_freqs,
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "WeightedGBLUPModel":
        data = joblib.load(path)
        model = cls(trait_name=data["trait_name"], h2=data["h2"],
                     weights=data["weights"], center_y=data["center_y"],
                     jitter=data["jitter"])
        model._sample_ids = data["sample_ids"]
        model._u_hat = data["u_hat"]
        model._y_mean = data["y_mean"]
        model._grm_diag = data["grm_diag"]
        model._allele_freqs = data["allele_freqs"]
        model._is_fitted = True
        return model

    def to_model_result(self, genotype_data: GenotypeData | None = None) -> ModelResult:
        has_weights = self.weights is not None
        return ModelResult(
            model_name="weighted_gblup", trait_name=self.trait_name,
            predictions=self.predict(genotype_data),
            model_info={"h2": self.h2, "has_external_weights": has_weights,
                        "n_training_samples": len(self._sample_ids),
                        "grm_diagnostics": self._grm_diag or {}},
        )


# Backward-compatible alias
WeightedGBLUP = WeightedGBLUPModel
