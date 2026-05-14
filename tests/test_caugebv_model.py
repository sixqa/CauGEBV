"""Tests for CauGEBV model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.causal.dml_snp import DMLSNPConfig
from caugebv.causal.causal_weight import CausalWeightConfig
from caugebv.models.caugebv_model import (
    CauGEBVModel,
    calculate_background_gebv,
    calculate_causal_marker_score,
)


def make_genotype_data(n_samples=30, n_snps=80, seed=42):
    rng = np.random.default_rng(seed)
    dosage = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps)).astype(float)
    samples = [f"S{i:04d}" for i in range(1, n_samples + 1)]
    snps = [f"SNP{i:05d}" for i in range(1, n_snps + 1)]
    snp_meta = pd.DataFrame({
        "snp_id": snps, "chr": ["1"] * n_snps, "pos": range(1, n_snps + 1),
        "ref": ["A"] * n_snps, "alt": ["G"] * n_snps,
    })
    sample_meta = pd.DataFrame({"sample_id": samples})
    return GenotypeData(
        samples=samples, snps=snps, dosage=dosage,
        snp_metadata=snp_meta, sample_metadata=sample_meta, source_vcf="test",
    )


@pytest.fixture
def gdata():
    return make_genotype_data()


@pytest.fixture
def pheno(gdata):
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "sample_id": gdata.samples,
        "trait_name": ["weight"] * len(gdata.samples),
        "trait_value": rng.normal(10, 2, len(gdata.samples)),
    })


@pytest.fixture
def covariates(gdata):
    return pd.DataFrame({
        "sample_id": gdata.samples,
        "age": np.random.default_rng(7).uniform(1, 3, len(gdata.samples)),
    })


@pytest.fixture
def weights_df(gdata):
    rng = np.random.default_rng(11)
    return pd.DataFrame({
        "snp_id": gdata.snps[:50],
        "beta_dml": rng.normal(0, 0.5, 50),
        "causal_weight": rng.uniform(0.1, 1.0, 50),
    })


class TestBackgroundGEBV:
    def test_calculate_background(self, gdata, pheno):
        bg = calculate_background_gebv(gdata, pheno, "weight", method="ridge")
        assert len(bg) == len(gdata.samples)
        assert "background_GEBV" in bg.columns
        assert "background_method" in bg.columns


class TestCausalMarkerScore:
    def test_calculate_score(self, gdata, weights_df):
        scores = calculate_causal_marker_score(gdata, weights_df)
        assert len(scores) == len(gdata.samples)
        assert "causal_marker_score" in scores.columns
        assert "n_causal_snps_used" in scores.columns

    def test_standardize(self, gdata, weights_df):
        scores = calculate_causal_marker_score(gdata, weights_df, standardize=True)
        assert abs(np.mean(scores["causal_marker_score"])) < 1e-10
        assert abs(np.std(scores["causal_marker_score"]) - 1.0) < 1e-10


class TestCauGEBVModel:
    def test_fit(self, gdata, pheno, covariates):
        dml_cfg = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=20, random_seed=42)
        w_cfg = CausalWeightConfig(weight_method="abs_beta")
        model = CauGEBVModel(
            trait_name="weight", h2=0.4,
            dml_config=dml_cfg, weight_config=w_cfg,
        )
        model.fit(gdata, pheno, covariates)
        assert model._is_fitted

    def test_predict(self, gdata, pheno, covariates):
        dml_cfg = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=20, random_seed=42)
        w_cfg = CausalWeightConfig(weight_method="abs_beta")
        model = CauGEBVModel(
            trait_name="weight", h2=0.4,
            dml_config=dml_cfg, weight_config=w_cfg,
        )
        model.fit(gdata, pheno, covariates)
        preds = model.predict(gdata)
        assert "background_GEBV" in preds.columns
        assert "causal_marker_score" in preds.columns
        assert "CauGEBV" in preds.columns
        assert "prediction" in preds.columns
        assert "rank" in preds.columns

    def test_components_not_empty(self, gdata, pheno, covariates):
        dml_cfg = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=20, random_seed=42)
        w_cfg = CausalWeightConfig()
        model = CauGEBVModel(
            trait_name="weight", dml_config=dml_cfg, weight_config=w_cfg,
        )
        model.fit(gdata, pheno, covariates)
        assert len(model.get_dml_effects()) > 0
        assert len(model.get_causal_weights()) > 0
        assert len(model.get_background_gebv()) > 0

    def test_save_load(self, gdata, pheno, covariates, tmp_path):
        dml_cfg = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=20, random_seed=42)
        w_cfg = CausalWeightConfig()
        model = CauGEBVModel(
            trait_name="weight", dml_config=dml_cfg, weight_config=w_cfg,
        )
        model.fit(gdata, pheno, covariates)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = CauGEBVModel.load(path)
        preds = loaded.predict(gdata)
        assert "CauGEBV" in preds.columns
        assert loaded._is_fitted
