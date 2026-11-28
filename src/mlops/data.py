"""Synthetic dataset generation and data-contract validation."""
from __future__ import annotations
import numpy as np
import pandas as pd

NUMERIC = ["tenure_months", "monthly_charges", "support_tickets_90d", "payment_failures_90d", "usage_change_pct"]
CATEGORICAL = ["contract_type", "payment_method", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn_90d"
REQUIRED = ["customer_id", "snapshot_date", *FEATURES, TARGET]

def generate_data(rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, non-personal customer snapshot dataset."""
    if rows < 600:
        raise ValueError("rows must be at least 600 for chronological partitioning")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
    snapshot = pd.to_datetime(rng.choice(dates.to_numpy(), rows))
    tenure = rng.integers(1, 121, rows)
    contract = rng.choice(["monthly", "annual", "two_year"], rows, p=[.55, .30, .15])
    payment = rng.choice(["card", "bank_transfer", "wallet"], rows, p=[.55, .30, .15])
    region = rng.choice(["north", "south", "east", "west"], rows)
    charges = np.clip(rng.normal(75, 22, rows), 15, 220).round(2)
    tickets = rng.poisson(.7, rows).clip(0, 8)
    failures = rng.poisson(.16, rows).clip(0, 4)
    usage = rng.normal(-1.5, 17, rows).clip(-70, 70).round(2)
    logit = (-2.7 + 1.0*(contract == "monthly") - .55*(contract == "two_year")
             + .78*failures + .27*tickets - .018*tenure + .012*(charges-75)
             - .018*usage + .28*(payment == "wallet"))
    probability = 1/(1+np.exp(-logit))
    churn = rng.binomial(1, probability)
    frame = pd.DataFrame({"customer_id": [f"SYN-{i:07d}" for i in range(rows)],
        "snapshot_date": snapshot, "tenure_months": tenure, "monthly_charges": charges,
        "support_tickets_90d": tickets, "payment_failures_90d": failures,
        "usage_change_pct": usage, "contract_type": contract,
        "payment_method": payment, "region": region, TARGET: churn})
    return validate_data(frame)

def validate_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Enforce required columns, valid types, unique IDs and target domain."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    missing = sorted(set(REQUIRED)-set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    data = frame[REQUIRED].copy()
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"], errors="coerce")
    if data["snapshot_date"].isna().any():
        raise ValueError("snapshot_date contains invalid values")
    if data["customer_id"].isna().any() or data["customer_id"].duplicated().any():
        raise ValueError("customer_id must be non-null and unique")
    for col in NUMERIC + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any() or not np.isfinite(data[col]).all():
            raise ValueError(f"{col} contains missing or non-finite values")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("churn_90d must be binary")
    if (data["tenure_months"] < 1).any() or (data["monthly_charges"] <= 0).any():
        raise ValueError("tenure and monthly charges must be positive")
    for col in CATEGORICAL:
        if data[col].isna().any():
            raise ValueError(f"{col} contains missing values")
        data[col] = data[col].astype(str)
    data[TARGET] = data[TARGET].astype(int)
    return data.sort_values("snapshot_date").reset_index(drop=True)
