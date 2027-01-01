"""Reusable synthetic data builders for tests."""

from pathlib import Path

import numpy as np
import pandas as pd


def regression_frame(rows: int) -> pd.DataFrame:
    """Build fresh synthetic numeric features and a continuous target."""
    return pd.DataFrame(
        {
            "amount": np.arange(rows, dtype=float),
            "cycle": 1.0 + np.arange(rows) % 30,
            "target": np.arange(rows, dtype=float) / 3 + 0.25,
        }
    )


def write_snapshot(
    directory: Path, features: pd.DataFrame, targets: pd.DataFrame
) -> None:
    """Write feature and target frames in the snapshot layout."""
    features.to_parquet(directory / "features.parquet")
    targets.to_parquet(directory / "targets.parquet")
