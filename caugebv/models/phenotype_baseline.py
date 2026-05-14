"""
Phenotype ranking baseline model for CauGEBV.

Uses raw trait_value as the prediction, serving as the simplest
baseline for model comparison.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Union
import joblib
import pandas as pd

from .base import ModelResult
from .utils import filter_trait_dataframe, rank_predictions


class PhenotypeRankingBaseline:
    """Baseline model using raw phenotype ranking.

    Assumes higher trait_value = better individual.
    """

    def __init__(self, trait_name: str):
        self.trait_name = trait_name
        self._is_fitted = False
        self._stored_phenotype: pd.DataFrame | None = None

    def fit(self, phenotype: pd.DataFrame) -> "PhenotypeRankingBaseline":
        """Store phenotype data for the trait.

        Args:
            phenotype: DataFrame with sample_id, trait_name, trait_value columns.

        Returns:
            Self for chaining.
        """
        self._stored_phenotype = filter_trait_dataframe(phenotype, self.trait_name)
        self._is_fitted = True
        return self

    def predict(self, phenotype: pd.DataFrame | None = None) -> pd.DataFrame:
        """Produce rankings from stored phenotype.

        Args:
            phenotype: Optional phenotype DataFrame (uses stored if None).

        Returns:
            DataFrame with sample_id, trait_name, model_name, prediction, EBV, rank.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        df = phenotype if phenotype is not None else self._stored_phenotype
        if df is None:
            raise RuntimeError("No phenotype data to predict from.")

        df = filter_trait_dataframe(df, self.trait_name)
        result = df[["sample_id", "trait_name"]].copy()
        result["model_name"] = "phenotype"
        result["prediction"] = df["trait_value"].values
        result["EBV"] = result["prediction"]
        result["GEBV"] = result["prediction"]
        result = rank_predictions(result, "prediction")
        return result

    def save(self, path: Union[str, Path]) -> None:
        """Save model configuration and data."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "trait_name": self.trait_name,
            "phenotype": self._stored_phenotype,
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PhenotypeRankingBaseline":
        """Load saved model."""
        data = joblib.load(path)
        model = cls(trait_name=data["trait_name"])
        model._stored_phenotype = data["phenotype"]
        model._is_fitted = True
        return model

    def to_model_result(self, phenotype: pd.DataFrame | None = None) -> ModelResult:
        """Generate unified ModelResult from predictions."""
        preds = self.predict(phenotype)
        return ModelResult(
            model_name="phenotype",
            trait_name=self.trait_name,
            predictions=preds,
            model_info={"method": "raw_phenotype_ranking"},
        )
