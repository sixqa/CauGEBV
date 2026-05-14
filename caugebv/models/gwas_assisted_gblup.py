"""
GWAS-assisted GBLUP model for CauGEBV.

Runs GWAS scan to obtain SNP p-values, converts them to weights,
then fits a weighted GBLUP using those weights.
"""

from pathlib import Path
from typing import Union
import joblib
import numpy as np
import pandas as pd

from ..io.vcf_reader import GenotypeData
from ..causal.gwas_scan import run_single_snp_gwas
from .weighted_gblup import WeightedGBLUPModel
from .base import ModelResult


class GWASAssistedGBLUPModel:
    """GWAS-assisted GBLUP: GWAS p-values -> SNP weights -> weighted GBLUP."""

    def __init__(
        self,
        trait_name: str,
        h2: float = 0.4,
        weight_method: str = "neg_log_p",
        top_k: int | None = None,
        jitter: float = 1e-6,
    ):
        self.trait_name = trait_name
        self.h2 = h2
        self.weight_method = weight_method
        self.top_k = top_k
        self.jitter = jitter
        self._is_fitted = False
        self._gwas_results: pd.DataFrame | None = None
        self._snp_weights: np.ndarray | None = None
        self._gblup: WeightedGBLUPModel | None = None
        self._sample_ids: list[str] = []

    def _build_weights(self, gwas_df: pd.DataFrame) -> np.ndarray:
        """Build SNP weights from GWAS p-values."""
        pvalues = gwas_df["pvalue"].fillna(1.0).values
        pvalues = np.clip(pvalues, 1e-300, 1.0)

        if self.weight_method == "neg_log_p":
            weights = -np.log10(pvalues)
        elif self.weight_method == "abs_beta":
            weights = np.abs(gwas_df["beta"].fillna(0.0).values)
        else:
            raise ValueError(f"Unknown weight_method: {self.weight_method}")

        weights = np.clip(weights, 0.0, None)

        if self.top_k is not None and self.top_k < len(weights):
            # Zero out weights below top-k
            threshold = np.sort(weights)[-self.top_k]
            weights[weights < threshold] = 1e-10

        # Avoid all-zero weights
        if np.sum(weights) < 1e-15:
            weights = np.ones_like(weights)

        return weights

    def fit(
        self,
        genotype_data: GenotypeData,
        phenotype: pd.DataFrame,
    ) -> "GWASAssistedGBLUPModel":
        """Run GWAS and fit weighted GBLUP.

        Args:
            genotype_data: GenotypeData with imputed dosage.
            phenotype: Phenotype DataFrame.

        Returns:
            Self for chaining.
        """
        # Step 1: Run GWAS
        self._gwas_results = run_single_snp_gwas(
            genotype_data, phenotype, self.trait_name,
        )

        # Step 2: Build weights
        self._snp_weights = self._build_weights(self._gwas_results)

        # Step 3: Fit weighted GBLUP
        self._gblup = WeightedGBLUPModel(
            trait_name=self.trait_name,
            h2=self.h2,
            weights=self._snp_weights,
            center_y=True,
            jitter=self.jitter,
        )
        self._gblup.fit(genotype_data, phenotype)
        self._sample_ids = list(self._gblup._sample_ids)
        self._is_fitted = True
        return self

    def predict(self, genotype_data: GenotypeData | None = None) -> pd.DataFrame:
        """Get GEBV predictions."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return self._gblup.predict(genotype_data)

    def get_gwas_results(self) -> pd.DataFrame:
        """Get GWAS summary statistics."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return self._gwas_results.copy()

    def get_snp_weights(self) -> pd.DataFrame:
        """Get SNP weights used for weighted GBLUP."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        df = self._gwas_results[["snp_id", "beta", "pvalue", "maf"]].copy()
        df["weight"] = self._snp_weights
        df["weight_method"] = self.weight_method
        return df

    def save(self, path: Union[str, Path]) -> None:
        """Save model using joblib."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "trait_name": self.trait_name, "h2": self.h2,
            "weight_method": self.weight_method, "top_k": self.top_k,
            "jitter": self.jitter, "gwas_results": self._gwas_results,
            "snp_weights": self._snp_weights, "sample_ids": self._sample_ids,
            "gblup_state": {
                "u_hat": self._gblup._u_hat if self._gblup else None,
                "y_mean": self._gblup._y_mean if self._gblup else 0.0,
                "grm_diag": self._gblup._grm_diag if self._gblup else None,
            },
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GWASAssistedGBLUPModel":
        """Load saved model."""
        data = joblib.load(path)
        model = cls(
            trait_name=data["trait_name"], h2=data["h2"],
            weight_method=data["weight_method"], top_k=data["top_k"],
            jitter=data["jitter"],
        )
        model._gwas_results = data["gwas_results"]
        model._snp_weights = data["snp_weights"]
        model._sample_ids = data["sample_ids"]
        # Reconstruct internal GBLUP with saved state
        model._gblup = WeightedGBLUPModel(
            trait_name=data["trait_name"], h2=data["h2"],
            weights=data["snp_weights"],
        )
        gs = data["gblup_state"]
        model._gblup._u_hat = gs["u_hat"]
        model._gblup._y_mean = gs["y_mean"]
        model._gblup._grm_diag = gs["grm_diag"]
        model._gblup._sample_ids = data["sample_ids"]
        model._gblup._is_fitted = True
        model._is_fitted = True
        return model

    def to_model_result(self, genotype_data: GenotypeData | None = None) -> ModelResult:
        return ModelResult(
            model_name="gwas_assisted_gblup", trait_name=self.trait_name,
            predictions=self.predict(genotype_data),
            model_info={
                "h2": self.h2, "weight_method": self.weight_method,
                "top_k": self.top_k, "n_gwas_snps": len(self._gwas_results) if self._gwas_results is not None else 0,
            },
        )
