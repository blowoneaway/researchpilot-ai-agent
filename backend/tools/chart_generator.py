"""Generate charts from experiment data."""

import logging
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)

_CHART_DIR = Path(__file__).resolve().parents[1] / "outputs" / "charts"

_METRIC_DIRECTION: dict[str, str] = {
    "accuracy": "max",
    "f1": "max",
    "loss": "min",
}


def generate_charts(
    dataframe: "pd.DataFrame",
    schema: dict,
    run_name: str,
) -> dict[str, str]:
    """Generate all available charts for one analysis run."""
    _CHART_DIR.mkdir(parents=True, exist_ok=True)
    fields = schema["detected_fields"]

    charts: dict[str, str] = {}

    metric_chart = _generate_metric_comparison(dataframe, fields, run_name)
    if metric_chart:
        charts["metric_comparison"] = metric_chart

    training_chart = _generate_training_curve(dataframe, fields, run_name)
    if training_chart:
        charts["training_curve"] = training_chart

    return charts


def _generate_metric_comparison(dataframe, fields, run_name) -> str | None:
    """Bar chart: best observed value per model for each detected metric."""
    model_col = fields.get("model")
    metric_pairs = [
        (canonical, fields.get(canonical))
        for canonical in _METRIC_DIRECTION
        if fields.get(canonical)
    ]
    if not model_col or not metric_pairs:
        return None

    aggregations = {
        col: ("max" if _METRIC_DIRECTION[canonical] == "max" else "min")
        for canonical, col in metric_pairs
    }
    metric_cols = [col for _, col in metric_pairs]

    try:
        chart_data = dataframe[[model_col, *metric_cols]].copy()
        for metric_col in metric_cols:
            chart_data[metric_col] = pd.to_numeric(
                chart_data[metric_col],
                errors="coerce",
            )

        grouped = chart_data.groupby(model_col, dropna=False).agg(aggregations)

        ax = grouped.plot(kind="bar", figsize=(10, 6))
        ax.set_title("Model Metric Comparison")
        ax.set_xlabel("Model")
        ax.set_ylabel("Metric Value")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Metric")
        plt.tight_layout()

        output_path = _CHART_DIR / f"{run_name}_metric_comparison.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return str(output_path)
    except Exception as exc:
        logger.warning("Metric comparison chart skipped: %s", exc)
        plt.close()
        return None


def _generate_training_curve(dataframe, fields, run_name) -> str | None:
    """Line chart: metric values across epochs, one line per model and metric."""
    epoch_col = fields.get("epoch")
    model_col = fields.get("model")
    metric_cols = [
        fields.get(canonical)
        for canonical in _METRIC_DIRECTION
        if fields.get(canonical)
    ]
    if not epoch_col or not metric_cols:
        return None

    try:
        curve_data = dataframe.copy()
        curve_data[epoch_col] = pd.to_numeric(curve_data[epoch_col], errors="coerce")
        for metric_col in metric_cols:
            curve_data[metric_col] = pd.to_numeric(
                curve_data[metric_col],
                errors="coerce",
            )
        curve_data = curve_data.dropna(subset=[epoch_col])

        plt.figure(figsize=(10, 6))

        if model_col:
            for model_name, model_data in curve_data.groupby(model_col, dropna=False):
                model_data = model_data.sort_values(epoch_col)
                for metric_col in metric_cols:
                    plt.plot(
                        model_data[epoch_col],
                        model_data[metric_col],
                        marker="o",
                        label=f"{model_name} - {metric_col}",
                    )
        else:
            sorted_data = curve_data.sort_values(epoch_col)
            for metric_col in metric_cols:
                plt.plot(
                    sorted_data[epoch_col],
                    sorted_data[metric_col],
                    marker="o",
                    label=metric_col,
                )

        plt.title("Training Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.legend()
        plt.tight_layout()

        output_path = _CHART_DIR / f"{run_name}_training_curve.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return str(output_path)
    except Exception as exc:
        logger.warning("Training curve chart skipped: %s", exc)
        plt.close()
        return None
