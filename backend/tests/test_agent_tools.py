from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from tools.agent_tools import (
    compare_models_tool,
    detect_training_issue_tool,
    generate_report_tool,
    inspect_schema_tool,
    plot_metrics_tool,
    read_csv_tool,
)


def _copy_example_upload() -> str:
    file_id = uuid4().hex
    source = Path("examples/experiment_results.csv")
    target = Path("uploads") / f"{file_id}_experiment_results.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)
    return file_id


def test_agent_tools_cover_core_analysis_flow():
    file_id = _copy_example_upload()

    preview = read_csv_tool(file_id)
    schema = inspect_schema_tool(file_id)
    comparison = compare_models_tool(file_id)
    charts = plot_metrics_tool(file_id)
    issues = detect_training_issue_tool(file_id)
    report = generate_report_tool(file_id)

    assert preview["row_count"] == 9
    assert schema["detected_fields"]["model"] == "model"
    assert comparison["best_model"]["model"] == "roberta-base"
    assert charts["charts"]
    assert all(Path(chart).exists() for chart in charts["charts"])
    assert "summary" in issues
    assert Path(report["report_path"]).exists()
    assert "# ResearchPilot Experiment Report" in Path(
        report["report_path"]
    ).read_text(encoding="utf-8")
