"""Read and normalize CSV experiment data."""

from pathlib import Path

import pandas as pd


def read_csv(file_path: Path) -> pd.DataFrame:
    """Read a CSV file and normalize its column names.

    Args:
        file_path: Path to the CSV file.

    Returns:
        A pandas DataFrame with normalized (lowercase, underscore-separated) column names.

    Raises:
        ValueError: If the file cannot be parsed or contains no rows.
    """
    try:
        dataframe = pd.read_csv(file_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file: {exc}") from exc

    if dataframe.empty:
        raise ValueError("CSV file has no rows.")

    dataframe.columns = [normalize_column_name(col) for col in dataframe.columns]
    return dataframe


def normalize_column_name(column: str) -> str:
    """Normalize a column name: strip whitespace, lowercase, replace spaces and hyphens
    with underscores."""
    return str(column).strip().lower().replace(" ", "_").replace("-", "_")
