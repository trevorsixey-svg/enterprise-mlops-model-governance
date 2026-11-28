# Operations runbook

1. Validate the data contract before training.
2. Run `python -m mlops.train --rows 12000 --seed 42`.
3. Review validation metrics and the governance decision JSON.
4. Inspect the MLflow run when tracking is enabled.
5. Start the API with `uvicorn mlops.api:app --port 8000`.
6. Check `/health` and `/ready`; readiness requires a local model artefact.
7. Monitor feature PSI against an appropriate reference window.
8. Investigate drift before retraining; do not auto-promote based solely on PSI.
9. Preserve run metadata, policy version and model artefact for traceability.

For a real system, add authentication, TLS, secrets management, immutable audit logs, access controls, monitoring alerts, backup/restore and change approval.
