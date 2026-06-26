"""Detect ML experiment fields from CSV column names."""


# Alias order is intentional: the first matching alias is selected.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "model": ("model", "model_name", "name", "algorithm", "architecture"),
    "accuracy": ("accuracy", "val_accuracy", "validation_accuracy", "acc"),
    "f1": ("f1", "f1_score", "macro_f1", "weighted_f1"),
    "loss": ("loss", "val_loss", "validation_loss"),
    "epoch": ("epoch", "epochs", "step", "iteration"),
    "lr": ("lr", "learning_rate"),
    "batch_size": ("batch_size", "batch", "bs"),
}


def detect_schema(dataframe: "pd.DataFrame") -> dict:
    """Match DataFrame columns against known ML experiment fields."""
    columns = set(dataframe.columns)
    detected: dict[str, str | None] = {}
    missing: list[str] = []

    for field, aliases in FIELD_ALIASES.items():
        matched = next((column for column in aliases if column in columns), None)
        if matched:
            detected[field] = matched
        else:
            detected[field] = None
            missing.append(field)

    return {
        "detected_fields": detected,
        "missing_fields": missing,
        "columns": list(dataframe.columns),
        "dtypes": {column: str(dtype) for column, dtype in dataframe.dtypes.items()},
    }
