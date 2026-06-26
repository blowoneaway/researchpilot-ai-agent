import pandas as pd

from tools.schema_detector import detect_schema


def test_detect_schema_uses_stable_alias_priority():
    dataframe = pd.DataFrame(
        {
            "model": ["a"],
            "acc": [0.81],
            "val_accuracy": [0.82],
            "accuracy": [0.83],
        }
    )

    schema = detect_schema(dataframe)

    assert schema["detected_fields"]["accuracy"] == "accuracy"


def test_detect_schema_falls_back_to_alias_when_primary_missing():
    dataframe = pd.DataFrame(
        {
            "model_name": ["a"],
            "val_accuracy": [0.82],
            "learning_rate": [0.0001],
        }
    )

    schema = detect_schema(dataframe)

    assert schema["detected_fields"]["model"] == "model_name"
    assert schema["detected_fields"]["accuracy"] == "val_accuracy"
    assert schema["detected_fields"]["lr"] == "learning_rate"
