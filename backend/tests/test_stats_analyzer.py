import pandas as pd

from tools.schema_detector import detect_schema
from tools.stats_analyzer import analyze_experiment


def test_best_model_converts_string_accuracy_to_numeric():
    dataframe = pd.DataFrame(
        {
            "model": ["baseline", "candidate"],
            "accuracy": ["0.91", "0.95"],
        }
    )
    schema = detect_schema(dataframe)

    analysis = analyze_experiment(dataframe, schema)

    assert analysis["best_model"]["model"] == "candidate"
    assert analysis["best_model"]["value"] == 0.95
    assert analysis["metric_summary"]["candidate"]["accuracy_max"] == 0.95


def test_best_model_converts_string_loss_to_numeric_for_lowest_rule():
    dataframe = pd.DataFrame(
        {
            "model": ["bad", "good"],
            "loss": ["10", "9"],
        }
    )
    schema = detect_schema(dataframe)

    analysis = analyze_experiment(dataframe, schema)

    assert analysis["best_model"]["model"] == "good"
    assert analysis["best_model"]["selection_rule"] == "lowest"
    assert analysis["best_model"]["value"] == 9.0


def test_best_model_reports_reason_when_metric_has_no_numeric_values():
    dataframe = pd.DataFrame(
        {
            "model": ["a", "b"],
            "accuracy": ["high", "low"],
        }
    )
    schema = detect_schema(dataframe)

    analysis = analyze_experiment(dataframe, schema)

    assert "reason" in analysis["best_model"]
    assert analysis["metric_summary"] == {}
