"""
Markdown report generator for CauGEBV.

Produces comprehensive analysis reports for collaborators,
including model results, benchmark comparisons, panel evaluations,
candidate rankings, and methodology notes.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from .summarizer import ReportSummary


@dataclass
class MarkdownReportConfig:
    """Configuration for markdown report generation."""

    title: str = "CauGEBV Analysis Report"
    language: str = "zh"
    top_n_candidates: int = 20
    include_benchmark: bool = True
    include_panel: bool = True
    include_figures: bool = True
    include_method_notes: bool = True


def generate_markdown_report(
    report_summary: ReportSummary,
    config: MarkdownReportConfig,
    output_path: str | Path,
    figure_paths: dict[str, Path] | None = None,
) -> Path:
    """Generate a comprehensive Markdown report.

    Args:
        report_summary: Aggregated report data.
        config: Report configuration.
        output_path: Output .md file path.
        figure_paths: Optional dict of figure section names to file paths.

    Returns:
        Path to generated report.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    _h = lambda level, text: lines.extend([f"{'#' * level} {text}", ""])

    # Title
    _h(1, config.title)
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 1. Overview
    _h(2, "1. Project Overview")
    lines.append("CauGEBV (Causal-assisted Genomic Estimated Breeding Value) analysis pipeline.")
    lines.append(f"Report generated on {datetime.now().strftime('%Y-%m-%d')}.")
    lines.append("")

    # 2. Input Data & Scope
    _h(2, "2. Input Data and Analysis Scope")
    if report_summary.model_summary is not None:
        lines.append(f"- Model predictions: {len(report_summary.model_summary)} samples")
    if report_summary.benchmark_summary is not None:
        lines.append(f"- Benchmark results: {len(report_summary.benchmark_summary)} evaluation rows")
    if report_summary.panel_summary is not None:
        lines.append(f"- Panel results: {len(report_summary.panel_summary)} rows")
    if config.include_figures and figure_paths:
        lines.append("- Figures included in this report")
    lines.append("")

    # 3. Candidate Ranking
    _h(2, "3. Top Candidate Individuals")
    if report_summary.candidate_ranking is not None:
        cr = report_summary.candidate_ranking.head(config.top_n_candidates)
        lines.append(f"Top {len(cr)} individuals ranked by prediction score:")
        lines.append("")
        lines.append(_df_to_md_table(cr))
        lines.append("")
        if figure_paths and "candidate_ranking" in figure_paths:
            lines.append(f"![Candidate Ranking]({figure_paths['candidate_ranking'].name})")
            lines.append("")
    else:
        lines.append("_No candidate ranking data available._")
        lines.append("")

    # 4. Model Comparison (Benchmark)
    if config.include_benchmark:
        _h(2, "4. Model Comparison Results")
        if report_summary.summary_by_model is not None and len(report_summary.summary_by_model) > 0:
            lines.append("### 4.1 Summary by Model")
            lines.append("")
            sbm = report_summary.summary_by_model
            show_cols = [c for c in ["model_name", "eval_type", "truth_col", "n_runs",
                                       "mean_Pearson_r", "mean_Spearman_r", "mean_MSE",
                                       "mean_runtime_seconds"] if c in sbm.columns]
            lines.append(_df_to_md_table(sbm[show_cols].head(20)))
            lines.append("")
            if figure_paths and "model_comparison" in figure_paths:
                lines.append(f"![Model Comparison]({figure_paths['model_comparison'].name})")
                lines.append("")
        else:
            lines.append("_No benchmark data available._")
            lines.append("")

    # 5. SNP Panel Evaluation
    if config.include_panel:
        _h(2, "5. Low-Density SNP Panel Evaluation")
        if report_summary.panel_summary is not None and len(report_summary.panel_summary) > 0:
            lines.append("### 5.1 Panel Accuracy Summary")
            lines.append("")
            ps = report_summary.panel_summary
            show_cols = [c for c in ["panel_method", "panel_size", "prediction_model",
                                       "Pearson_r", "Spearman_r", "MSE"] if c in ps.columns]
            lines.append(_df_to_md_table(ps[show_cols].head(20)))
            lines.append("")
            if figure_paths and "panel_accuracy" in figure_paths:
                lines.append(f"![Panel Accuracy]({figure_paths['panel_accuracy'].name})")
                lines.append("")

        if report_summary.recommended_panels is not None and len(report_summary.recommended_panels) > 0:
            lines.append("### 5.2 Recommended Panels")
            lines.append("")
            lines.append(_df_to_md_table(report_summary.recommended_panels))
            lines.append("")
        else:
            lines.append("_No panel evaluation data available._")
            lines.append("")

    # 6. Interpretation
    if config.include_method_notes:
        _h(2, "6. Result Interpretation")
        lines.append("### Key Concepts")
        lines.append("")
        lines.append("- **EBV/GEBV**: Estimated/Genomic estimated breeding value")
        lines.append("- **Background_GEBV**: Genome-wide polygenic contribution from all SNPs")
        lines.append("- **Causal_Marker_Score**: Contribution from DML-prioritized SNP effects")
        lines.append("- **CauGEBV**: Causal-assisted GEBV = Background_GEBV + Causal_Marker_Score")
        lines.append("")
        lines.append("### CauGEBV Calculation")
        lines.append("")
        lines.append("```")
        lines.append("CauGEBV_i = Background_GEBV_i + causal_score_weight * Causal_Marker_Score_i")
        lines.append("```")
        lines.append("")

    # 7. Important Notes
    _h(2, "7. Important Notes")
    lines.append("> **Causal-assisted interpretation:** The term 'causal' in this report refers to ")
    lines.append("> causal-assisted / DML-prioritized / confounder-adjusted SNP effects. ")
    lines.append("> It does NOT claim that identified SNPs are confirmed causal variants. ")
    lines.append("> DML helps reduce confounding bias but cannot prove causality.")
    lines.append("")
    lines.append("- All predictions are within-sample unless otherwise noted")
    lines.append("- Rankings are based on predicted breeding values")
    lines.append("- Higher CauGEBV indicates higher predicted genetic merit")
    lines.append("")

    # 8. Output Files
    _h(2, "8. Output File Inventory")
    lines.append("| File | Description |")
    lines.append("|------|-------------|")
    lines.append(f"| {output_path.name} | This report |")
    if figure_paths:
        for name, fpath in figure_paths.items():
            lines.append(f"| {fpath.name} | {name} figure |")
    lines.append("")

    # Warnings
    if report_summary.warnings:
        _h(2, "Appendix: Warnings")
        for w in report_summary.warnings:
            lines.append(f"- {w}")
        lines.append("")

    # Write
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return output_path


def _df_to_md_table(df: pd.DataFrame) -> str:
    """Convert DataFrame to Markdown table string (fallback if tabulate missing)."""
    df = df.copy()
    for col in df.select_dtypes(include="float").columns:
        df[col] = df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    try:
        return df.to_markdown(index=False)
    except ImportError:
        # Manual Markdown table fallback
        lines = ["| " + " | ".join(df.columns) + " |"]
        lines.append("|" + "|".join("---" for _ in df.columns) + "|")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        return "\n".join(lines)


def generate_collaborator_notes(
    output_path: str | Path,
    language: str = "zh",
) -> Path:
    """Generate collaborator-facing explanation document.

    Args:
        output_path: Output .md file path.
        language: "zh" for Chinese, "en" for English.

    Returns:
        Path to generated file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if language == "zh":
        content = _collaborator_notes_zh()
    else:
        content = _collaborator_notes_en()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return output_path


def _collaborator_notes_zh() -> str:
    return """# CauGEBV 合作者说明

## 1. 如何理解 CauGEBV

CauGEBV (Causal-assisted Genomic Estimated Breeding Value) 是因果辅助基因组估计育种值。
其核心公式为：

    CauGEBV_i = Background_GEBV_i + causal_score_weight * Causal_Marker_Score_i

## 2. 如何理解候选亲本排序

候选个体按 CauGEBV 从高到低排序。CauGEBV 越高，预期遗传价值越高。
建议优先选择排名靠前的个体作为候选亲本。

## 3. 如何理解 Background_GEBV

Background_GEBV 来自全基因组 SNP 的 polygenic 效应，反映了基因组整体对性状的贡献。
使用 GBLUP 或 Ridge regression 估计。

## 4. 如何理解 Causal_Marker_Score

Causal_Marker_Score 来自通过 Double Machine Learning (DML) 进行 confounder adjustment 后
的 DML-prioritized SNP effects。这些 SNP 在考虑了群体结构、家系、批次等混杂因素后
仍然与性状显著相关。

## 5. 如何理解低密度 SNP Panel

低密度 SNP panel 是从全基因组 SNP 中筛选出的一小部分 SNP。使用这些 SNP 进行基因分型
可以显著降低成本。Panel 的选择方法包括随机选择、GWAS-top、DML-top、causal-weight-top
和 hybrid (混合 backbone + prioritized)。

选择 panel 时应权衡：
- Panel 越大，准确性越高，但成本也越高；
- 推荐的 panel size 是在满足 95% 相对准确性的前提下最小的 size。

## 6. 如何准备新数据

1. 基因型数据：标准 SNP VCF v4.2 格式，仅需 biallelic SNP；
2. 表型数据：CSV 格式，包含 sample_id, trait_name, trait_value；
3. 协变量数据：CSV 格式，包含 sample_id, family_id, population_id 等。

运行 QC 流程后即可用于模型训练和预测。

## 7. 如何复现本次结果

本项目所有随机种子均记录在 simulation config、benchmark config 和 manifest.json 中。
使用相同的配置文件和数据可复现结果。

## 8. 结果使用边界

- 本分析基于模拟数据，实际效果需在真实数据上验证；
- CauGEBV 的 causal-assisted 不等于因果验证；
- 候选亲本选择应结合育种目标和遗传多样性考虑。

## 9. Causal-Assisted 的解释限制

**重要：** 本项目中的 causal 仅表示 causal-assisted / DML-prioritized / confounder-adjusted，
不宣称 DML 证明了 SNP 是真实因果位点。DML 通过 confounder adjustment 减少了混杂偏倚，
但不能完全消除所有混杂因素的影响。
"""


def _collaborator_notes_en() -> str:
    return """# CauGEBV Collaborator Notes

## 1. Understanding CauGEBV

CauGEBV = Background_GEBV + Causal_Marker_Score

## 2. Candidate Ranking

Candidates are ranked by CauGEBV descending. Higher values indicate higher predicted genetic merit.

## 3. Background GEBV

Genome-wide polygenic contribution estimated from all SNPs using GBLUP or Ridge regression.

## 4. Causal Marker Score

Contribution from DML-prioritized SNP effects after confounder adjustment.

## 5. Low-Density SNP Panel

Trade-off between panel size (cost) and prediction accuracy. Recommended panel is the smallest size achieving >=95% relative accuracy.

## 6. Data Preparation

- Genotype: standard SNP VCF v4.2
- Phenotype: CSV with sample_id, trait_name, trait_value
- Covariates: CSV with sample_id, family_id, population_id, etc.

## 7. Reproducibility

All random seeds are documented in config files and manifests.

## 8. Limitations

- Results based on simulated data
- Causal-assisted does not confirm causal variants
- Candidate selection should consider breeding goals and genetic diversity
"""
