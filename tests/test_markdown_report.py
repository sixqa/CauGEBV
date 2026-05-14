"""Tests for markdown report generation."""

import pandas as pd
import pytest
from caugebv.report.summarizer import ReportSummary
from caugebv.report.markdown_report import (
    MarkdownReportConfig,
    generate_markdown_report,
    generate_collaborator_notes,
)


@pytest.fixture
def report_summary():
    preds = pd.DataFrame({
        "sample_id": [f"S{i:04d}" for i in range(1, 6)],
        "prediction": [10.0, 9.0, 8.0, 7.0, 6.0],
        "CauGEBV": [10.0, 9.0, 8.0, 7.0, 6.0],
        "background_GEBV": [5.0, 5.0, 5.0, 5.0, 5.0],
        "causal_marker_score": [5.0, 4.0, 3.0, 2.0, 1.0],
        "rank": [1, 2, 3, 4, 5],
    })
    benchmark = pd.DataFrame({
        "model_name": ["phenotype", "ridge", "caugebv"],
        "eval_type": ["in_sample"] * 3,
        "truth_col": ["TBV"] * 3,
        "n_runs": [11, 11, 11],
        "mean_Pearson_r": [0.65, 0.68, 0.70],
        "mean_runtime_seconds": [0.01, 0.1, 1.5],
    })
    panel = pd.DataFrame({
        "panel_method": ["random", "gwas_top"],
        "panel_size": [50, 50],
        "prediction_model": ["ridge", "ridge"],
        "Pearson_r": [0.4, 0.5],
        "status": ["OK", "OK"],
    })
    return ReportSummary(
        model_summary=preds,
        benchmark_summary=benchmark,
        summary_by_model=benchmark,
        panel_summary=panel,
        candidate_ranking=preds,
        warnings=[],
    )


class TestMarkdownReport:
    def test_generate_report(self, report_summary, tmp_path):
        config = MarkdownReportConfig()
        path = generate_markdown_report(report_summary, config, tmp_path / "report.md")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "CauGEBV" in content
        assert "causal-assisted" in content

    def test_report_with_warnings(self, tmp_path):
        rs = ReportSummary(warnings=["Test warning 1", "Test warning 2"])
        config = MarkdownReportConfig()
        path = generate_markdown_report(rs, config, tmp_path / "report.md")
        content = path.read_text(encoding="utf-8")
        assert "Test warning 1" in content

    def test_missing_data_still_generates(self, tmp_path):
        rs = ReportSummary()
        config = MarkdownReportConfig()
        path = generate_markdown_report(rs, config, tmp_path / "report.md")
        assert path.exists()

    def test_collaborator_notes(self, tmp_path):
        path = generate_collaborator_notes(tmp_path / "notes.md", language="zh")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "CauGEBV" in content
        assert "causal-assisted" in content
