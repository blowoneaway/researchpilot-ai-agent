"""Tool functions exposed to the ResearchPilot LLM agent."""

from pathlib import Path
from typing import Any

import pandas as pd

from tools.chart_generator import generate_charts
from tools.file_reader import read_csv
from tools.report_generator import generate_report
from tools.schema_detector import detect_schema
from tools.stats_analyzer import analyze_experiment


BASE_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BASE_DIR / "uploads"


def get_upload_path(file_id: str) -> Path:
    """Resolve a file_id to the uploaded CSV path."""
    matches = sorted(UPLOAD_DIR.glob(f"{file_id}_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No uploaded CSV found for file_id: {file_id}")
    return matches[0]


def build_file_preview(dataframe: pd.DataFrame, max_rows: int = 5) -> dict:
    """Build a compact preview for upload responses."""
    return {
        "columns": list(dataframe.columns),
        "dtypes": {column: str(dtype) for column, dtype in dataframe.dtypes.items()},
        "row_count": int(len(dataframe)),
        "rows": dataframe.head(max_rows).to_dict(orient="records"),
    }


def read_csv_tool(file_id: str, max_rows: int = 5) -> dict:
    """Read an uploaded CSV and return a compact preview."""
    dataframe = read_csv(get_upload_path(file_id))
    max_rows = max(1, min(int(max_rows), 20))
    return build_file_preview(dataframe, max_rows=max_rows)


def inspect_schema_tool(file_id: str) -> dict:
    """Detect canonical ML experiment fields in an uploaded CSV."""
    dataframe = read_csv(get_upload_path(file_id))
    return detect_schema(dataframe)


def compare_models_tool(file_id: str) -> dict:
    """Compare model metrics and select the best model."""
    dataframe = read_csv(get_upload_path(file_id))
    schema = detect_schema(dataframe)
    analysis = analyze_experiment(dataframe, schema)
    return {
        "schema": schema,
        "best_model": analysis["best_model"],
        "metric_summary": analysis["metric_summary"],
        "row_count": analysis["row_count"],
    }


def plot_metrics_tool(file_id: str) -> dict:
    """Generate metric comparison and training curve charts."""
    dataframe = read_csv(get_upload_path(file_id))
    schema = detect_schema(dataframe)
    charts = generate_charts(dataframe, schema, file_id)
    return {
        "charts": list(charts.values()),
        "chart_map": charts,
    }


def detect_training_issue_tool(file_id: str) -> dict:
    """Detect simple training issues such as overfitting or unstable loss."""
    dataframe = read_csv(get_upload_path(file_id))
    schema = detect_schema(dataframe)
    fields = schema["detected_fields"]

    model_col = fields.get("model")
    epoch_col = fields.get("epoch")
    loss_col = fields.get("loss")
    accuracy_col = fields.get("accuracy")
    f1_col = fields.get("f1")

    if not epoch_col:
        return {
            "issues": [],
            "summary": "No epoch column was detected, so training dynamics cannot be analyzed.",
        }

    checks = dataframe.copy()
    checks[epoch_col] = pd.to_numeric(checks[epoch_col], errors="coerce")
    for column in (loss_col, accuracy_col, f1_col):
        if column:
            checks[column] = pd.to_numeric(checks[column], errors="coerce")
    checks = checks.dropna(subset=[epoch_col])

    issues: list[dict[str, Any]] = []
    groups = checks.groupby(model_col, dropna=False) if model_col else [(None, checks)]

    for model_name, model_data in groups:
        model_data = model_data.sort_values(epoch_col)
        label = str(model_name) if model_col else "all_models"

        if loss_col and model_data[loss_col].notna().sum() >= 3:
            loss_values = model_data[loss_col].dropna()
            loss_diff = loss_values.diff().dropna()
            sign_changes = (loss_diff * loss_diff.shift(1) < 0).sum()
            if sign_changes >= 2:
                issues.append(
                    {
                        "model": label,
                        "type": "loss_oscillation",
                        "detail": "Loss changes direction multiple times across epochs.",
                    }
                )

            if loss_values.iloc[-1] > loss_values.iloc[0]:
                issues.append(
                    {
                        "model": label,
                        "type": "loss_increase",
                        "detail": "Final loss is higher than initial loss.",
                    }
                )

        quality_col = accuracy_col or f1_col
        if loss_col and quality_col and len(model_data.dropna(subset=[loss_col, quality_col])) >= 3:
            clean = model_data.dropna(subset=[loss_col, quality_col])
            if clean[quality_col].iloc[-1] >= clean[quality_col].iloc[0] and clean[loss_col].iloc[-1] > clean[loss_col].min():
                issues.append(
                    {
                        "model": label,
                        "type": "possible_overfitting_or_instability",
                        "detail": (
                            f"{quality_col} improved or stayed stable while final loss "
                            "is above the best observed loss."
                        ),
                    }
                )

    summary = (
        "Potential training issues were detected."
        if issues
        else "No obvious overfitting, loss oscillation, or metric anomaly was detected."
    )
    return {"issues": issues, "summary": summary}


def generate_report_tool(file_id: str) -> dict:
    """Generate a Markdown report for the uploaded experiment CSV."""
    upload_path = get_upload_path(file_id)
    dataframe = read_csv(upload_path)
    schema = detect_schema(dataframe)
    analysis = analyze_experiment(dataframe, schema)
    charts = generate_charts(dataframe, schema, file_id)
    report_path = generate_report(upload_path, schema, analysis, charts)
    return {
        "report_path": report_path,
        "charts": list(charts.values()),
    }


TOOL_FUNCTIONS = {
    "read_csv_tool": read_csv_tool,
    "inspect_schema_tool": inspect_schema_tool,
    "compare_models_tool": compare_models_tool,
    "plot_metrics_tool": plot_metrics_tool,
    "detect_training_issue_tool": detect_training_issue_tool,
    "generate_report_tool": generate_report_tool,
}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_csv_tool",
            "description": "Read the uploaded CSV and return columns, dtypes, row count, and sample rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                    "max_rows": {
                        "type": "integer",
                        "description": "Number of preview rows to return, between 1 and 20.",
                    },
                },
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_schema_tool",
            "description": "Detect model, accuracy, f1, loss, epoch, lr, and batch_size fields.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_models_tool",
            "description": "Compare model metrics and select the best model.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_metrics_tool",
            "description": "Generate model metric comparison and training curve charts.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_training_issue_tool",
            "description": "Detect simple training issues such as loss oscillation, increasing loss, or possible overfitting.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report_tool",
            "description": "Generate a Markdown report for the uploaded experiment CSV and return its path.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
]
