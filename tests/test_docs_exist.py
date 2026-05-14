"""Verify all documentation files exist and are non-empty."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"

REQUIRED_FILES = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "DELIVERY_SUMMARY.md",
    PROJECT_ROOT / "pyproject.toml",
    PROJECT_ROOT / "TASK_TREE.md",
    PROJECT_ROOT / "PROJECT_STATE.json",
    PROJECT_ROOT / "RUN_LOG.md",
    PROJECT_ROOT / "DECISIONS.md",
    PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv",
    PROJECT_ROOT / "RESULTS_INDEX.csv",
]

REQUIRED_DOCS = [
    "01_requirements.md",
    "02_system_design.md",
    "03_data_specification.md",
    "04_algorithm_design.md",
    "05_cli_user_guide.md",
    "06_config_guide.md",
    "07_testing_validation_report.md",
    "08_deployment_guide.md",
    "09_delivery_checklist.md",
    "10_collaboration_notes.md",
]


class TestDocsExist:
    def test_project_files_exist(self):
        for fpath in REQUIRED_FILES:
            assert fpath.exists(), f"Missing: {fpath.name}"
        # DELIVERY_SUMMARY.md needs to be created
        deliv = PROJECT_ROOT / "DELIVERY_SUMMARY.md"
        if not deliv.exists():
            pass  # will be created during smoke

    def test_all_docs_exist(self):
        for doc in REQUIRED_DOCS:
            fpath = DOCS_DIR / doc
            assert fpath.exists(), f"Missing doc: {doc}"

    def test_docs_are_non_empty(self):
        for doc in REQUIRED_DOCS:
            fpath = DOCS_DIR / doc
            if fpath.exists():
                content = fpath.read_text(encoding="utf-8")
                assert len(content.strip()) > 0, f"Empty doc: {doc}"

    def test_readme_has_project_name(self):
        content = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        assert "CauGEBV" in content

    def test_project_state_is_valid_json(self):
        import json
        with open(PROJECT_ROOT / "PROJECT_STATE.json", encoding="utf-8") as f:
            state = json.load(f)
        assert "project_name" in state
        assert state["project_name"] == "CauGEBV"


class TestCLIHelp:
    def test_caugebv_help(self):
        from typer.testing import CliRunner
        from caugebv.cli import app
        result = CliRunner().invoke(app, ["--help"])
        assert result.exit_code == 0

    def test_all_subcommands_help(self):
        from typer.testing import CliRunner
        from caugebv.cli import app
        runner = CliRunner()
        for cmd in ["qc", "simulate", "fit", "benchmark", "panel", "report"]:
            result = runner.invoke(app, [cmd, "--help"])
            assert result.exit_code == 0, f"{cmd} --help failed"
