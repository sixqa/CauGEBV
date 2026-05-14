"""Tests for SNP panel selector."""

import numpy as np
import pandas as pd
import pytest
from caugebv.panel.select_panel import (
    PanelSelectionConfig,
    SNPPanel,
    select_snp_panel,
    recommend_panel_size,
)


@pytest.fixture
def snp_meta():
    n = 200
    return pd.DataFrame({
        "snp_id": [f"SNP{i:05d}" for i in range(1, n + 1)],
        "chr": ["chr1"] * n,
        "pos": range(1, n + 1),
        "ref": ["A"] * n,
        "alt": ["G"] * n,
        "maf": np.random.default_rng(1).uniform(0.05, 0.5, n),
    })


@pytest.fixture
def gwas_results(snp_meta):
    rng = np.random.default_rng(42)
    df = snp_meta[["snp_id"]].copy()
    df["beta"] = rng.normal(0, 0.5, len(df))
    df["pvalue"] = rng.uniform(0.001, 0.5, len(df))
    return df


@pytest.fixture
def dml_effects(snp_meta):
    rng = np.random.default_rng(42)
    df = snp_meta[["snp_id"]].copy()
    df["beta_dml"] = rng.normal(0, 0.5, len(df))
    df["pvalue_dml"] = rng.uniform(0.001, 0.5, len(df))
    df["stability_score"] = rng.uniform(0, 1, len(df))
    return df


@pytest.fixture
def causal_weights(snp_meta):
    rng = np.random.default_rng(42)
    df = snp_meta[["snp_id"]].copy()
    df["causal_weight"] = rng.uniform(0, 2, len(df))
    return df


class TestPanelSelector:
    def test_random_reproducible(self, snp_meta):
        cfg = PanelSelectionConfig(method="random", panel_size=50, random_seed=42)
        p1 = select_snp_panel(snp_meta, cfg)
        p2 = select_snp_panel(snp_meta, cfg)
        assert p1.snps["snp_id"].tolist() == p2.snps["snp_id"].tolist()

    def test_random_count(self, snp_meta):
        cfg = PanelSelectionConfig(method="random", panel_size=50)
        p = select_snp_panel(snp_meta, cfg)
        assert len(p.snps) == 50

    def test_gwas_top(self, snp_meta, gwas_results):
        cfg = PanelSelectionConfig(method="gwas_top", panel_size=30)
        p = select_snp_panel(snp_meta, cfg, gwas_results=gwas_results)
        assert len(p.snps) == 30
        assert "selection_score" in p.snps.columns

    def test_dml_top(self, snp_meta, dml_effects):
        cfg = PanelSelectionConfig(method="dml_top", panel_size=30)
        p = select_snp_panel(snp_meta, cfg, dml_effects=dml_effects)
        assert len(p.snps) == 30

    def test_causal_weight_top(self, snp_meta, causal_weights):
        cfg = PanelSelectionConfig(method="causal_weight_top", panel_size=30)
        p = select_snp_panel(snp_meta, cfg, causal_weights=causal_weights)
        assert len(p.snps) == 30

    def test_hybrid(self, snp_meta, dml_effects):
        cfg = PanelSelectionConfig(method="hybrid", panel_size=50, backbone_fraction=0.5)
        p = select_snp_panel(snp_meta, cfg, dml_effects=dml_effects)
        sources = p.snps["panel_source"].unique()
        # hybrid_random = backbone, hybrid_dml_top = prioritized
        assert any("random" in s for s in sources)
        assert len(p.snps) == 50

    def test_too_large_panel_size(self, snp_meta):
        cfg = PanelSelectionConfig(method="random", panel_size=500)
        p = select_snp_panel(snp_meta, cfg)
        assert len(p.snps) == len(snp_meta)  # Should return all

    def test_output_fields(self, snp_meta):
        cfg = PanelSelectionConfig(method="random", panel_size=20)
        p = select_snp_panel(snp_meta, cfg)
        required = ["snp_id", "panel_method", "panel_size", "selection_score", "selection_rank", "panel_source"]
        for col in required:
            assert col in p.snps.columns


class TestRecommendPanelSize:
    def test_recommends(self):
        df = pd.DataFrame({
            "panel_method": ["random"] * 3,
            "prediction_model": ["ridge"] * 3,
            "trait_name": ["w"] * 3,
            "panel_size": [50, 100, 300],
            "actual_panel_size": [50, 100, 300],
            "Pearson_r": [0.4, 0.6, 0.65],
        })
        df["relative_accuracy"] = df["Pearson_r"] / df["Pearson_r"].max()
        rec = recommend_panel_size(df, target_relative_accuracy=0.9)
        assert len(rec) == 1
