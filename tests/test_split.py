from src.mlops.data import generate_data
from src.mlops.split import temporal_split

def test_temporal_partitions_are_ordered():
    train,val,test=temporal_split(generate_data(3000))
    assert train.snapshot_date.max()<val.snapshot_date.min()
    assert val.snapshot_date.max()<test.snapshot_date.min()
