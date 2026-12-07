import pandas as pd
import pytest

from src.mlops.data import generate_data
from src.mlops.split import temporal_split


def test_temporal_partitions_are_ordered():
    train, validation, test = temporal_split(generate_data(3000))
    assert train.snapshot_date.max() < validation.snapshot_date.min()
    assert validation.snapshot_date.max() < test.snapshot_date.min()


def test_temporal_split_rejects_empty_validation_partition():
    frame = generate_data(3000)
    frame["snapshot_date"] = pd.Timestamp("2023-06-01")

    with pytest.raises(ValueError, match="validation partition"):
        temporal_split(frame)


def test_temporal_split_rejects_partition_with_one_target_class():
    frame = generate_data(3000)
    frame.loc[frame["snapshot_date"] > "2025-06-30", "churn_90d"] = 0

    with pytest.raises(ValueError, match="test partition"):
        temporal_split(frame)
