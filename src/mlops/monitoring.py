"""Feature drift screening using Population Stability Index."""
from __future__ import annotations
import numpy as np
import pandas as pd

def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("reference and current samples must contain numeric observations")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins+1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a, _ = np.histogram(ref, bins=edges)
    b, _ = np.histogram(cur, bins=edges)
    pa = (a+.5)/(a.sum()+.5*len(a))
    pb = (b+.5)/(b.sum()+.5*len(b))
    return float(np.sum((pb-pa)*np.log(pb/pa)))

def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows=[]
    for col in columns:
        value=psi(reference[col], current[col])
        rows.append({"feature":col,"psi":value,"screening_band":"low" if value < .1 else "moderate" if value < .25 else "high"})
    report = pd.DataFrame(rows, columns=["feature", "psi", "screening_band"])
    return report.sort_values("psi", ascending=False).reset_index(drop=True)
