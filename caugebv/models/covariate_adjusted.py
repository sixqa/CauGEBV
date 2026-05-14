"""
Covariate-adjusted baseline model for CauGEBV.

Fits phenotype ~ covariates via linear regression and uses residuals
as adjusted phenotype for ranking.
"""

from pathlib import Path
from typing import Union
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from .base import ModelResult
from .utils import filter_trait_dataframe, rank_predictions


class CovariateAdjustedBaseline:
    """Baseline model using covariate-adjusted phenotype values.

    Fits: phenotype = covariates * beta + residual.
    Uses residuals as adjusted phenotype for ranking.
    """

    def __init__(
        self,
        trait_name: str,
        covariate_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        numeric_columns: list[str] | None = None,
        use_ridge: bool = False,
        alpha: float = 1.0,
    ):
        self.trait_name = trait_name
        self.covariate_columns = covariate_columns
        self.categorical_columns = categorical_columns or []
        self.numeric_columns = numeric_columns or []
        self.use_ridge = use_ridge
        self.alpha = alpha
        self._is_fitted = False
        self._pipeline: Pipeline | None = None
        self._column_transformer: ColumnTransformer | None = None
        self._adjusted_data: pd.DataFrame | None = None

    def _build_preprocessor(self, covariates: pd.DataFrame) -> ColumnTransformer:
        """Build column transformer for covariates."""
        # Determine columns
        if self.covariate_columns is None:
            self.covariate_columns = [
                c for c in covariates.columns if c != "sample_id"
            ]

        all_cols = self.covariate_columns

        # Separate categorical and numeric if not specified
        if not self.categorical_columns and not self.numeric_columns:
            self.numeric_columns = [
                c for c in all_cols
                if pd.api.types.is_numeric_dtype(covariates[c])
            ]
            self.categorical_columns = [
                c for c in all_cols if c not in self.numeric_columns
            ]

        transformers = []
        if self.numeric_columns:
            numeric_present = [
                c for c in self.numeric_columns if c in covariates.columns
            ]
            if numeric_present:
                transformers.append(
                    ("num", Pipeline([("scale", StandardScaler())]), numeric_present)
                )
        if self.categorical_columns:
            cat_present = [
                c for c in self.categorical_columns if c in covariates.columns
            ]
            if cat_present:
                transformers.append(
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_present)
                )

        return ColumnTransformer(transformers, remainder="drop")

    def fit(
        self,
        phenotype: pd.DataFrame,
        covariates: pd.DataFrame,
    ) -> "CovariateAdjustedBaseline":
        """Fit covariate-adjusted model.

        Args:
            phenotype: Phenotype DataFrame.
            covariates: Covariates DataFrame.

        Returns:
            Self for chaining.
        """
        pheno = filter_trait_dataframe(phenotype, self.trait_name)

        # Merge on sample_id
        merged = pheno[["sample_id", "trait_value"]].merge(
            covariates, on="sample_id", how="inner"
        ).dropna(subset=["trait_value"])

        if len(merged) == 0:
            raise ValueError("No common samples between phenotype and covariates.")

        preprocessor = self._build_preprocessor(covariates)
        self._column_transformer = preprocessor
        X = preprocessor.fit_transform(merged)

        y = merged["trait_value"].values

        if self.use_ridge:
            model = Ridge(alpha=self.alpha)
        else:
            model = LinearRegression()
        model.fit(X, y)

        # Calculate adjusted values: observed - predicted_covariate_effect
        y_pred = model.predict(X)
        adjusted = y - y_pred

        self._pipeline = Pipeline([
            ("preprocessor", self._column_transformer),
            ("regressor", model),
        ])

        self._adjusted_data = pd.DataFrame({
            "sample_id": merged["sample_id"].values,
            "trait_name": self.trait_name,
            "adjusted_value": adjusted,
        })

        self._is_fitted = True
        return self

    def predict(
        self,
        phenotype: pd.DataFrame,
        covariates: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predict adjusted phenotype using fitted model.

        Args:
            phenotype: Phenotype DataFrame.
            covariates: Covariates DataFrame.

        Returns:
            DataFrame with sample_id, trait_name, model_name, prediction, EBV, rank.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")

        pheno = filter_trait_dataframe(phenotype, self.trait_name)
        merged = pheno[["sample_id", "trait_value"]].merge(
            covariates, on="sample_id", how="inner"
        )

        X = self._column_transformer.transform(merged)
        y_pred = self._pipeline["regressor"].predict(X)
        adjusted = merged["trait_value"].values - y_pred

        result = pd.DataFrame({
            "sample_id": merged["sample_id"].values,
            "trait_name": self.trait_name,
            "model_name": "covariate_adjusted",
            "prediction": adjusted,
            "EBV": adjusted,
            "GEBV": adjusted,
        })
        result = rank_predictions(result, "prediction")
        return result

    def save(self, path: Union[str, Path]) -> None:
        """Save model using joblib."""
        joblib.dump({
            "trait_name": self.trait_name,
            "covariate_columns": self.covariate_columns,
            "categorical_columns": self.categorical_columns,
            "numeric_columns": self.numeric_columns,
            "pipeline": self._pipeline,
            "column_transformer": self._column_transformer,
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CovariateAdjustedBaseline":
        """Load saved model."""
        data = joblib.load(path)
        model = cls(
            trait_name=data["trait_name"],
            covariate_columns=data["covariate_columns"],
            categorical_columns=data["categorical_columns"],
            numeric_columns=data["numeric_columns"],
        )
        model._pipeline = data["pipeline"]
        model._column_transformer = data["column_transformer"]
        model._is_fitted = True
        return model

    def to_model_result(
        self,
        phenotype: pd.DataFrame,
        covariates: pd.DataFrame,
    ) -> ModelResult:
        """Generate unified ModelResult from predictions."""
        preds = self.predict(phenotype, covariates)
        return ModelResult(
            model_name="covariate_adjusted",
            trait_name=self.trait_name,
            predictions=preds,
            model_info={
                "method": "covariate_adjusted_lm",
                "n_covariates": len(self.covariate_columns) if self.covariate_columns else 0,
            },
        )
