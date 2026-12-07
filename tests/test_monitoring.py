import numpy as np
import pandas as pd
import pytest

from src.mlops.monitoring import drift_report, psi


def test_identical_distribution_has_zero_psi():
    values = pd.Series(range(100))
    assert psi(values, values) == pytest.approx(0, abs=1e-10)


def test_shifted_distribution_has_positive_psi():
    assert psi(pd.Series(range(100)), pd.Series(range(100, 200))) > 0


def test_psi_rejects_empty_or_non_numeric_samples():
    with pytest.raises(ValueError, match="numeric observations"):
        psi(pd.Series([np.nan, "bad"]), pd.Series([1, 2]))


def test_psi_returns_zero_for_constant_reference_values():
    assert psi(pd.Series([4] * 20), pd.Series([1, 2, 3])) == 0.0


def test_drift_report_labels_and_sorts_features():
    reference = pd.DataFrame({"stable": range(100), "shifted": range(100)})
    current = pd.DataFrame({"stable": range(100), "shifted": range(1000, 1100)})

    report = drift_report(reference, current, ["stable", "shifted"])

    assert report.iloc[0]["feature"] == "shifted"
    assert report.iloc[0]["screening_band"] == "high"
    assert report.iloc[-1]["screening_band"] == "low"


def test_drift_report_returns_empty_frame_for_no_requested_columns():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    report = drift_report(frame, frame, [])
    assert report.empty
    assert list(report.columns) == []


def test_drift_report_returns_empty_frame_for_no_requested_columns():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    report = drift_report(frame, frame, [])
    assert report.empty
    assert list(report.columns) == []


def test_drift_report_returns_empty_frame_for_no_requested_columns():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    report = drift_report(frame, frame, [])
    assert report.empty
    assert list(report.columns) == []
