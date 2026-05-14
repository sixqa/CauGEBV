"""Tests for report summarizer."""

import numpy as np
import pandas as pd
import pytest
from caugebv.report.summarizer import (
    ReportInput,
    collect_report_summary,
    summarize_candidate_ranking,
    summarize_benchmark_by_model,
    summarize_panel_results,
)


class TestCandidateRanking:
    def test_ranking(self):
        df = pd.DataFrame({
            "sample_id": [f"S{i}" for i in range(10)],
            "prediction": range(10, 0, -1),
        })
        result = summarize_candidate_ranking(df, top_n=5)
        assert len(result) == 5
        assert "sample_id" in result.columns


class TestSummarizeBenchmark:
    def test_aggregation(self):
        df = pd.DataFrame({
            "model_name": ["ridge", "ridge", "phenotype", "phenotype"],
            "eval_type": ["in_sample"] * 4,
            "truth_col": ["TBV"] * 4,
            "Pearson_r": [0.6, 0.7, 0.5, 0.5],
            "Spearman_r": [0.5, 0.6, 0.4, 0.4],
            "MSE": [2.0, 1.5, 3.0, 3.0],
            "runtime_seconds": [0.1, 0.1, 0.05, 0.05],
        })
        result = summarize_benchmark_by_model(df)
        assert len(result) == 2
        assert "mean_Pearson_r" in result.columns


class TestSummarizePanel:
    def test_aggregation(self):
        df = pd.DataFrame({
            "panel_method": ["random", "random"],
            "panel_size": [50, 50],
            "prediction_model": ["ridge", "ridge"],
            "Pearson_r": [0.5, 0.6],
            "MSE": [2.0, 1.5],
            "status": ["OK", "OK"],
        })
        result = summarize_panel_results(df)
        assert len(result) == 1


class TestCollectReport:
    def test_no_dirs_gives_warnings(self, tmp_path):
        inputs = ReportInput(
            model_result_dir=tmp_path / "nonexistent",
            benchmark_dir=tmp_path / "nonexistent2",
            panel_dir=tmp_path / "nonexistent3",
            output_dir=tmp_path / "reports",
        )
        summary = collect_report_summary(inputs)
        assert len(summary.warnings) >= 3

    def test_loads_model_predictions(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        df = pd.DataFrame({"sample_id": ["S1"], "prediction": [10.0], "rank": [1]})
        df.to_csv(model_dir / "predictions.csv", index=False)

        inputs = ReportInput(model_result_dir=model_dir)
        summary = collect_report_summary(inputs)
        assert summary.model_summary is not None
        assert summary.candidate_ranking is not None
