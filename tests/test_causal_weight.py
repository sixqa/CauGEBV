"""Tests for causal-assisted weight builder."""

import numpy as np
import pandas as pd
import pytest
from caugebv.causal.causal_weight import CausalWeightConfig, build_causal_weights


@pytest.fixture
def dml_effects():
    n = 100
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "snp_id": [f"SNP{i:05d}" for i in range(1, n + 1)],
        "chr": ["chr1"] * n,
        "pos": range(1, n + 1),
        "ref": ["A"] * n,
        "alt": ["G"] * n,
        "beta_dml": rng.normal(0, 0.5, n),
        "pvalue_dml": rng.uniform(0.001, 0.5, n),
        "stability_score": rng.uniform(0, 1, n),
    })


class TestCausalWeight:
    def test_abs_beta(self, dml_effects):
        config = CausalWeightConfig(weight_method="abs_beta")
        result = build_causal_weights(dml_effects, config)
        assert "causal_weight" in result.weights.columns
        assert (result.weights["causal_weight"] >= 0).all()

    def test_neg_log_p(self, dml_effects):
        config = CausalWeightConfig(weight_method="neg_log_p")
        result = build_causal_weights(dml_effects, config)
        assert (result.weights["causal_weight"] >= 0).all()

    def test_abs_beta_stability(self, dml_effects):
        config = CausalWeightConfig(weight_method="abs_beta_stability")
        result = build_causal_weights(dml_effects, config)
        assert (result.weights["causal_weight"] >= 0).all()

    def test_hybrid(self, dml_effects):
        config = CausalWeightConfig(weight_method="hybrid")
        result = build_causal_weights(dml_effects, config)
        assert (result.weights["causal_weight"] >= 0).all()

    def test_normalize(self, dml_effects):
        config = CausalWeightConfig(normalize=True, weight_method="abs_beta")
        result = build_causal_weights(dml_effects, config)
        assert abs(result.weights["causal_weight"].mean() - 1.0) < 1e-10

    def test_top_k(self, dml_effects):
        config = CausalWeightConfig(top_k=10, normalize=False)
        result = build_causal_weights(dml_effects, config)
        n_high = (result.weights["causal_weight"] > config.min_weight).sum()
        assert n_high == 10

    def test_nan_handled(self, dml_effects):
        df = dml_effects.copy()
        df.loc[0, "beta_dml"] = np.nan
        df.loc[1, "pvalue_dml"] = np.nan
        config = CausalWeightConfig()
        result = build_causal_weights(df, config)
        assert not result.weights["causal_weight"].isna().any()

    def test_pvalue_threshold(self, dml_effects):
        config = CausalWeightConfig(pvalue_threshold=0.1, normalize=False)
        result = build_causal_weights(dml_effects, config)
        high_pval = dml_effects["pvalue_dml"] > 0.1
        low_weights = result.weights.loc[high_pval, "causal_weight"]
        assert (low_weights <= config.min_weight * 1.1).all()
