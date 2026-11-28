from src.mlops.governance import evaluate_candidate

def test_candidate_passes_all_configured_gates():
    result=evaluate_candidate({"roc_auc":.8,"pr_auc":.35,"brier_score":.12})
    assert result["approved"] is True

def test_candidate_fails_when_one_gate_fails():
    result=evaluate_candidate({"roc_auc":.8,"pr_auc":.05,"brier_score":.12})
    assert result["approved"] is False
    assert result["checks"]["pr_auc"] is False
