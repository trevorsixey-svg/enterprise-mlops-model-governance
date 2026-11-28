import pytest
from src.mlops.data import generate_data, validate_data

def test_generation_is_reproducible():
    assert generate_data(700, 11).equals(generate_data(700, 11))

def test_generator_returns_unique_ids_and_binary_target():
    df=generate_data(700)
    assert df.customer_id.is_unique
    assert set(df.churn_90d.unique()) <= {0,1}

def test_small_dataset_rejected():
    with pytest.raises(ValueError): generate_data(100)

def test_duplicate_ids_rejected():
    df=generate_data(700); df.loc[1,"customer_id"]=df.loc[0,"customer_id"]
    with pytest.raises(ValueError,match="unique"): validate_data(df)
