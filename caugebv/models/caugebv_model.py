"""
CauGEBV core model for CauGEBV.

Implements: CauGEBV_i = Background_GEBV_i + causal_score_weight * Causal_Marker_Score_i
where Background_GEBV comes from genome-wide SNPs (via FastGBLUP or Ridge)
and Causal Marker Score comes from DML-prioritized SNP effects.

IMPORTANT: Causal in this context means causal-assisted / DML-prioritized /
confounder-adjusted, NOT confirmed causal effects.
"""

from pathlib import Path
from typing import Union
import json
import time
import joblib
import numpy as np
import pandas as pd

from ..io.vcf_reader import GenotypeData
from ..causal.dml_snp import DMLSNPConfig, run_dml_snp_effects
from ..causal.causal_weight import CausalWeightConfig, build_causal_weights
from .base import ModelResult
from .utils import (
    align_phenotype_to_samples,
    check_no_nan_dosage,
    filter_trait_dataframe,
    rank_predictions,
)


def calculate_background_gebv(
    genotype_data: GenotypeData,
    phenotype: pd.DataFrame,
    trait_name: str,
    method: str = "fast-gblup",
    h2: float = 0.4,
) -> pd.DataFrame:
    """Calculate background GEBV using a traditional model.

    Reuses M1 models: fast-gblup (default), ridge, or weighted-gblup.

    Args:
        genotype_data: GenotypeData with imputed dosage.
        phenotype: Phenotype DataFrame.
        trait_name: Trait name.
        method: "fast-gblup", "ridge", or "weighted-gblup".
        h2: Heritability (for GBLUP methods).

    Returns:
        DataFrame with sample_id, background_method, background_GEBV.
    """
    if method == "fast-gblup":
        from .fast_gblup import FastGBLUPModel
        model = FastGBLUPModel(trait_name=trait_name, h2=h2)
    elif method == "ridge":
        from .ridge_gebv import RidgeGEBVModel
        model = RidgeGEBVModel(trait_name=trait_name, use_cv=True)
    elif method == "weighted-gblup":
        from .weighted_gblup import WeightedGBLUPModel
        model = WeightedGBLUPModel(trait_name=trait_name, h2=h2)
    else:
        raise ValueError(f"Unknown background method: {method}")

    model.fit(genotype_data, phenotype)
    preds = model.predict(genotype_data)
    return pd.DataFrame({
        "sample_id": preds["sample_id"].values,
        "trait_name": trait_name,
        "background_method": method,
        "background_GEBV": preds["prediction"].values,
    })


def calculate_causal_marker_score(
    genotype_data: GenotypeData,
    causal_weights: pd.DataFrame,
    effect_col: str = "beta_dml",
    weight_col: str = "causal_weight",
    standardize: bool = True,
) -> pd.DataFrame:
    """Calculate causal marker score from genotype and DML-prioritized weights.

    causal_marker_score_i = sum_j dosage_ij * beta_j * weight_j

    Args:
        genotype_data: GenotypeData with imputed dosage.
        causal_weights: DataFrame with snp_id, beta_dml, causal_weight.
        effect_col: Column for beta values.
        weight_col: Column for causal weights.
        standardize: If True, z-score normalize the resulting scores.

    Returns:
        DataFrame with sample_id, causal_marker_score, n_causal_snps_used.
    """
    check_no_nan_dosage(genotype_data.dosage, context="CausalMarkerScore")

    # Build SNP ID -> index map
    snp_id_to_idx = {sid: i for i, sid in enumerate(genotype_data.snps)}

    # Align weights to genotype SNPs
    weights_aligned = []
    snps_used = 0
    for _, row in causal_weights.iterrows():
        sid = row["snp_id"]
        if sid in snp_id_to_idx:
            idx = snp_id_to_idx[sid]
            beta = row.get(effect_col, 0.0)
            w = row.get(weight_col, 0.0)
            if not np.isnan(beta) and not np.isnan(w):
                weights_aligned.append((idx, float(beta) * float(w)))
                snps_used += 1

    if snps_used == 0:
        raise ValueError("No causal weight SNPs aligned with genotype data.")

    # Compute scores
    scores = np.zeros(len(genotype_data.samples))
    for idx, combined_weight in weights_aligned:
        scores += genotype_data.dosage[:, idx] * combined_weight

    if standardize and np.std(scores) > 1e-15:
        scores = (scores - np.mean(scores)) / np.std(scores)

    return pd.DataFrame({
        "sample_id": genotype_data.samples,
        "causal_marker_score": scores,
        "n_causal_snps_used": snps_used,
    })


class CauGEBVModel:
    """CauGEBV: Causal-assisted Genomic Estimated Breeding Value.

    CauGEBV_i = Background_GEBV_i + causal_score_weight * Causal_Marker_Score_i

    where Background_GEBV uses a traditional GBLUP/ridge model on all SNPs,
    and Causal_Marker_Score is driven by DML-prioritized SNP effects.
    """

    def __init__(
        self,
        trait_name: str,
        h2: float = 0.4,
        background_method: str = "fast-gblup",
        dml_config: DMLSNPConfig | None = None,
        weight_config: CausalWeightConfig | None = None,
        causal_score_weight: float = 1.0,
        standardize_components: bool = True,
        random_seed: int = 20260511,
    ):
        self.trait_name = trait_name
        self.h2 = h2
        self.background_method = background_method
        self.dml_config = dml_config or DMLSNPConfig(trait_name=trait_name, random_seed=random_seed)
        self.weight_config = weight_config or CausalWeightConfig()
        self.causal_score_weight = causal_score_weight
        self.standardize_components = standardize_components
        self.random_seed = random_seed

        self._is_fitted = False
        self._dml_result = None
        self._causal_weights = None
        self._background_df = None
        self._causal_score_df = None
        self._predictions = None
        self._runtime = 0.0

    def fit(
        self,
        genotype_data: GenotypeData,
        phenotype: pd.DataFrame,
        covariates: pd.DataFrame,
    ) -> "CauGEBVModel":
        """Fit the full CauGEBV pipeline.

        Steps:
          1. DML SNP effect estimation
          2. Causal-assisted weight building
          3. Background GEBV calculation
          4. Causal marker score calculation
          5. Final CauGEBV assembly
        """
        t0 = time.time()

        # Step 1: DML SNP effects
        self._dml_result = run_dml_snp_effects(
            genotype_data, phenotype, covariates, self.dml_config,
        )

        # Step 2: Build causal weights
        cw_result = build_causal_weights(
            self._dml_result.effects, self.weight_config,
        )
        self._causal_weights = cw_result.weights

        # Step 3: Background GEBV
        self._background_df = calculate_background_gebv(
            genotype_data, phenotype, self.trait_name,
            method=self.background_method, h2=self.h2,
        )

        # Step 4: Causal marker score
        self._causal_score_df = calculate_causal_marker_score(
            genotype_data, self._causal_weights,
            standardize=self.standardize_components,
        )

        # Step 5: Assemble CauGEBV
        preds = self._background_df.merge(
            self._causal_score_df[["sample_id", "causal_marker_score", "n_causal_snps_used"]],
            on="sample_id",
        )
        preds["CauGEBV"] = (
            preds["background_GEBV"]
            + self.causal_score_weight * preds["causal_marker_score"]
        )
        preds["trait_name"] = self.trait_name
        preds["model_name"] = "caugebv"
        preds["prediction"] = preds["CauGEBV"]
        preds["EBV"] = preds["CauGEBV"]
        preds["GEBV"] = preds["CauGEBV"]
        self._predictions = rank_predictions(preds, "prediction")

        self._runtime = time.time() - t0
        self._is_fitted = True
        return self

    def predict(self, genotype_data: GenotypeData | None = None) -> pd.DataFrame:
        """Return CauGEBV predictions for training samples.

        New sample prediction not yet supported.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        if genotype_data is not None and len(genotype_data.samples) != len(self._predictions):
            raise ValueError("CauGEBV currently supports training-set prediction only.")
        return self._predictions.copy()

    def get_dml_effects(self) -> pd.DataFrame:
        """Get DML-prioritized SNP effect estimates."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return self._dml_result.effects.copy()

    def get_causal_weights(self) -> pd.DataFrame:
        """Get causal-assisted SNP weights."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return self._causal_weights.copy()

    def get_background_gebv(self) -> pd.DataFrame:
        """Get background GEBV component."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        return self._background_df.copy()

    def save(self, path: Union[str, Path]) -> None:
        """Save model using joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "trait_name": self.trait_name,
            "h2": self.h2,
            "background_method": self.background_method,
            "dml_config": self.dml_config,
            "weight_config": self.weight_config,
            "causal_score_weight": self.causal_score_weight,
            "standardize_components": self.standardize_components,
            "random_seed": self.random_seed,
            "dml_effects": self._dml_result.effects if self._dml_result else None,
            "causal_weights": self._causal_weights,
            "background_df": self._background_df,
            "causal_score_df": self._causal_score_df,
            "predictions": self._predictions,
            "runtime": self._runtime,
            "model_info": self._dml_result.model_info if self._dml_result else {},
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CauGEBVModel":
        """Load saved model."""
        data = joblib.load(path)
        model = cls(
            trait_name=data["trait_name"],
            h2=data["h2"],
            background_method=data["background_method"],
            dml_config=data["dml_config"],
            weight_config=data["weight_config"],
            causal_score_weight=data["causal_score_weight"],
            standardize_components=data["standardize_components"],
            random_seed=data["random_seed"],
        )
        model._dml_result = type("DMLSNPResult", (), {
            "effects": data["dml_effects"],
            "config": data["dml_config"],
            "model_info": data.get("model_info", {}),
        })()
        model._causal_weights = data["causal_weights"]
        model._background_df = data["background_df"]
        model._causal_score_df = data["causal_score_df"]
        model._predictions = data["predictions"]
        model._runtime = data["runtime"]
        model._is_fitted = True
        return model

    def to_model_result(self) -> ModelResult:
        """Generate unified ModelResult."""
        return ModelResult(
            model_name="caugebv",
            trait_name=self.trait_name,
            predictions=self.predict(),
            model_info={
                "background_method": self.background_method,
                "weight_method": self.weight_config.weight_method,
                "causal_score_weight": self.causal_score_weight,
                "runtime_seconds": self._runtime,
                "n_dml_snps": len(self._dml_result.effects) if self._dml_result else 0,
                "n_causal_snps": (self._causal_weights["causal_weight"] > self.weight_config.min_weight).sum()
                if self._causal_weights is not None else 0,
            },
        )


# Alias for backward compatibility
CauGEBV = CauGEBVModel
