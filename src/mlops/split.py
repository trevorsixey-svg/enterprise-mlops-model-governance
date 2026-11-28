"""Chronological partitioning for model development."""
import pandas as pd
from src.mlops.data import TARGET, validate_data

def temporal_split(frame: pd.DataFrame):
    data = validate_data(frame)
    train = data[data.snapshot_date <= "2024-12-31"].copy()
    validation = data[(data.snapshot_date > "2024-12-31") & (data.snapshot_date <= "2025-06-30")].copy()
    test = data[data.snapshot_date > "2025-06-30"].copy()
    for name, part in [("train", train), ("validation", validation), ("test", test)]:
        if part.empty or part[TARGET].nunique() != 2:
            raise ValueError(f"{name} partition must be non-empty and contain both classes")
    if train.snapshot_date.max() >= validation.snapshot_date.min() or validation.snapshot_date.max() >= test.snapshot_date.min():
        raise ValueError("temporal partitions overlap")
    return train, validation, test
