import pandas as pd
import pytest
from src.mlops.monitoring import psi

def test_identical_distribution_has_zero_psi():
    x=pd.Series(range(100))
    assert psi(x,x)==pytest.approx(0,abs=1e-10)

def test_shifted_distribution_has_positive_psi():
    assert psi(pd.Series(range(100)),pd.Series(range(100,200)))>0
