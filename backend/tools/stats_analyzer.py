"""Analyze experiment results: select the best model and summarize metrics."""

import logging

import pandas as pd


logger = logging.getLogger(__name__)

HIGHER_IS_BETTER = ("accuracy", "f1")
LOWER_IS_BETTER = ("loss",)


def analyze_experiment(dataframe: pd.DataFrame, schema: dict) -> dict:
    """Run the full analysis pipeline on detected experiment data."""
    fields = schema["detected_fields"]

    return {
        "best_model": find_best_model(dataframe, fields),
        "metric_summary": summarize_metrics(dataframe, fields),
        "row_count": int(len(dataframe)),
    }


def find_best_model(dataframe: pd.DataFrame, fields: dict) -> dict:
    """Select the best model by accuracy, then f1, then loss."""
    model_col = fields.get("model")
    if not model_col:
        return {"reason": "No model column detected; cannot select a best model."}

    acc_col = fields.get("accuracy")
    if acc_col and acc_col in dataframe.columns:
        return _best_by(dataframe, model_col, acc_col, "highest")

    f1_col = fields.get("f1")
    if f1_col and f1_col in dataframe.columns:
        return _best_by(dataframe, model_col, f1_col, "highest")

    loss_col = fields.get("loss")
    if loss_col and loss_col in dataframe.columns:
        return _best_by(dataframe, model_col, loss_col, "lowest")

    return {"reason": "No accuracy, f1, or loss column detected."}


def _best_by(
    dataframe: pd.DataFrame,
    model_col: str,
    metric_col: str,
    rule: str,
) -> dict:
    """Pick the best model by one numeric metric."""
    try:
        scoring_data = dataframe[[model_col, metric_col]].copy()
        scoring_data[metric_col] = pd.to_numeric(
            scoring_data[metric_col],
            errors="coerce",
        )
        scoring_data = scoring_data.dropna(subset=[metric_col])

        if scoring_data.empty:
            return {
                "reason": f"Column '{metric_col}' has no numeric values to compare."
            }

        scores = (
            scoring_data.groupby(model_col, dropna=False)[metric_col].max()
            if rule == "highest"
            else scoring_data.groupby(model_col, dropna=False)[metric_col].min()
        )
        best_name = scores.idxmax() if rule == "highest" else scores.idxmin()
        best_value = float(scores.loc[best_name])

        return {
            "model": str(best_name),
            "selection_metric": metric_col,
            "selection_rule": rule,
            "value": round(best_value, 4),
        }
    except Exception as exc:
        logger.warning("Failed to select best model via %s: %s", metric_col, exc)
        return {"reason": f"Could not select best model ({exc})."}


def summarize_metrics(dataframe: pd.DataFrame, fields: dict) -> dict:
    """Compute per-model mean, max, and min for numeric metric columns."""
    model_col = fields.get("model")
    if not model_col:
        return {}

    summary_data = dataframe.copy()
    metric_cols: list[str] = []

    for canonical in (*HIGHER_IS_BETTER, *LOWER_IS_BETTER):
        col = fields.get(canonical)
        if col and col in summary_data.columns:
            summary_data[col] = pd.to_numeric(summary_data[col], errors="coerce")
            if summary_data[col].notna().any():
                metric_cols.append(col)
            else:
                logger.info("Skipping column %r with no numeric metric values.", col)

    if not metric_cols:
        return {}

    try:
        summary_df = summary_data.groupby(model_col, dropna=False)[metric_cols].agg(
            ["mean", "max", "min"]
        )
        summary_df.columns = [
            "_".join(column).strip()
            for column in summary_df.columns.values
        ]
        return summary_df.round(4).to_dict(orient="index")
    except Exception as exc:
        logger.warning("Metric summary failed: %s", exc)
        return {}
