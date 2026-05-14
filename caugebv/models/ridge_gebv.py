"""
Ridge GEBV / rrBLUP approximation model for CauGEBV.

Uses sklearn Ridge regression on SNP dosage to predict breeding values.
"""

from pathlib import Path
from typing import Union
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV

from ..io.vcf_reader import GenotypeData
from .base import ModelResult
from .utils import (
    align_phenotype_to_samples,
    check_no_nan_dosage,
    filter_trait_dataframe,
    rank_predictions,
)


class RidgeGEBVModel:
    """Ridge regression on SNP dosage for GEBV estimation."""

    def __init__(
        self,
        trait_name: str,
        alpha: float | None = None,
        alphas: list[float] | None = None,
        use_cv: bool = True,
        random_seed: int = 20260511,
    ):
        self.trait_name = trait_name
        self.alpha = alpha
        self.alphas = alphas
        self.use_cv = use_cv
        self.random_seed = random_seed
        self._is_fitted = False
        self._model: Ridge | RidgeCV | None = None
        self._snp_ids: list[str] = []
        self._sample_ids: list[str] = []
        self._intercept: float = 0.0
        self._coef: np.ndarray | None = None

    def fit(
        self,
        genotype_data: GenotypeData,
        phenotype: pd.DataFrame,
    ) -> "RidgeGEBVModel":
        """Fit Ridge model on SNP dosage.

        Args:
            genotype_data: GenotypeData with dosage matrix.
            phenotype: Phenotype DataFrame.

        Returns:
            Self for chaining.
        """
        check_no_nan_dosage(genotype_data.dosage, context="RidgeGEBV.fit")

        pheno = filter_trait_dataframe(phenotype, self.trait_name)
        y = align_phenotype_to_samples(pheno, genotype_data.samples)

        # Remove samples with missing phenotype
        valid_mask = ~np.isnan(y)
        X = genotype_data.dosage[valid_mask]
        y = y[valid_mask]

        if len(y) == 0:
            raise ValueError("No valid phenotype values after filtering.")

        self._sample_ids = [s for s, v in zip(genotype_data.samples, valid_mask) if v]
        self._snp_ids = list(genotype_data.snps)

        if self.use_cv:
            alphas = self.alphas if self.alphas else np.logspace(-2, 4, 20)
            model = RidgeCV(alphas=alphas, fit_intercept=True)
        else:
            alpha = self.alpha if self.alpha is not None else 1.0
            model = Ridge(alpha=alpha, fit_intercept=True)
        model.fit(X, y)

        self._model = model
        self._intercept = float(model.intercept_)
        self._coef = model.coef_.copy()
        self._is_fitted = True
        return self

    def predict(self, genotype_data: GenotypeData) -> pd.DataFrame:
        """Predict GEBV from genotype data.

        Args:
            genotype_data: GenotypeData object.

        Returns:
            DataFrame with predictions.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        check_no_nan_dosage(genotype_data.dosage, context="RidgeGEBV.predict")

        if list(genotype_data.snps) != self._snp_ids:
            raise ValueError(
                "SNP order mismatch. Predict requires the same SNP set as training. "
                "Use check_snp_order() to validate."
            )

        gebv = self._model.predict(genotype_data.dosage)

        result = pd.DataFrame({
            "sample_id": genotype_data.samples,
            "trait_name": self.trait_name,
            "model_name": "ridge",
            "prediction": gebv,
            "GEBV": gebv,
            "EBV": gebv,
        })
        result = rank_predictions(result, "prediction")
        return result

    def get_snp_effects(self) -> pd.DataFrame:
        """Get estimated SNP effects.

        Returns:
            DataFrame with snp_id and effect (beta).
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return pd.DataFrame({
            "snp_id": self._snp_ids,
            "effect": self._coef,
        })

    def save(self, path: Union[str, Path]) -> None:
        """Save model using joblib."""
        joblib.dump({
            "trait_name": self.trait_name,
            "alpha": self.alpha,
            "alphas": self.alphas,
            "use_cv": self.use_cv,
            "model": self._model,
            "snp_ids": self._snp_ids,
            "sample_ids": self._sample_ids,
            "intercept": self._intercept,
            "coef": self._coef,
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RidgeGEBVModel":
        """Load saved model."""
        data = joblib.load(path)
        model = cls(
            trait_name=data["trait_name"],
            alpha=data["alpha"],
            alphas=data["alphas"],
            use_cv=data["use_cv"],
        )
        model._model = data["model"]
        model._snp_ids = data["snp_ids"]
        model._sample_ids = data["sample_ids"]
        model._intercept = data["intercept"]
        model._coef = data["coef"]
        model._is_fitted = True
        return model

    def to_model_result(self, genotype_data: GenotypeData) -> ModelResult:
        """Generate unified ModelResult."""
        preds = self.predict(genotype_data)
        return ModelResult(
            model_name="ridge",
            trait_name=self.trait_name,
            predictions=preds,
            model_info={
                "alpha": self._model.alpha_ if hasattr(self._model, "alpha_") else self.alpha,
                "intercept": self._intercept,
                "n_snps": len(self._snp_ids),
                "n_training_samples": len(self._sample_ids),
            },
        )
