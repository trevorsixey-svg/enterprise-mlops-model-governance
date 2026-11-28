"""Explicit validation gates and auditable model-promotion decisions."""
from __future__ import annotations
import json
from pathlib import Path

def evaluate_candidate(metrics: dict, policy_path: str | Path = "configs/model_policy.json") -> dict:
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    checks = {
        "roc_auc": metrics.get("roc_auc", 0) >= policy["minimum_validation_roc_auc"],
        "pr_auc": metrics.get("pr_auc", 0) >= policy["minimum_validation_pr_auc"],
        "brier_score": metrics.get("brier_score", 1) <= policy["maximum_validation_brier_score"],
    }
    approved = all(checks.values()) if policy.get("promotion_requires_all_gates", True) else any(checks.values())
    return {"policy_version": policy["policy_version"], "checks": checks,
            "approved": bool(approved), "decision": "APPROVED" if approved else "REJECTED",
            "metrics": metrics, "reason": "All configured validation gates passed." if approved else "One or more validation gates failed."}
