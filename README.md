# Enterprise MLOps & Model Governance Platform


> **Access note:** Anonymous requests currently redirect to Streamlit Community Cloud sign-in. To make this application publicly viewable, change its Sharing setting to **This app is public and searchable** in Streamlit Community Cloud.

A reproducible, end-to-end MLOps reference implementation for training, validating, registering, serving and monitoring machine-learning models. The project demonstrates lifecycle engineering with a synthetic customer-retention classification use case.

> **Demo data only.** This repository generates synthetic records. Metrics are illustrative, not evidence of real-world performance. Do not use the demo model for consequential decisions.

## Streamlit app URL (sign-in currently required)

**MLOps Governance Console URL (sign-in currently required):** https://enterprise-mlops-model-governance-h7qdjdxnneqz6jkhvtbfsd.streamlit.app

The hosted dashboard uses local joblib model artefacts and does not initialise an implicit MLflow run. Configure `MLFLOW_TRACKING_URI` only when connecting to a separately managed MLflow tracking server.

## Engineering capabilities

- Deterministic synthetic data generation and schema checks.
- Reproducible scikit-learn training pipeline with preprocessing encapsulated inside the estimator.
- MLflow experiment tracking and model artefact logging.
- Chronological train/validation/test split to reduce temporal leakage.
- Validation-gated model promotion with explicit acceptance criteria.
- MLflow model logging and conditional registration when MLflow is installed; local artefact and governance-decision fallback otherwise.
- FastAPI prediction endpoint with input validation and health/readiness routes.
- Feature-distribution drift screening using Population Stability Index (PSI).
- Model performance and operational monitoring report.
- Interactive offline prediction monitoring with threshold-based alert, precision, recall, specificity and confusion-matrix diagnostics.
- Configurable synthetic feature-drift stress testing across selected numeric fields.
- Streamlit operations dashboard.
- Docker Compose reference stack for the app, API, MLflow and PostgreSQL.
- Unit tests, linting and GitHub Actions CI.

## Architecture

```text
Synthetic data generator
        |
        v
Data contract + validation
        |
        v
Chronological split (train / validation / test)
        |
        v
Training pipeline -----> MLflow experiment tracking
        |                         |
        v                         v
Validation gates ------> Model candidate artefact
        |                         |
        +------ approved --------+
                    |
                    v
             FastAPI inference
                    |
          +---------+---------+
          |                   |
          v                   v
   Prediction logs       Monitoring job
                              |
                    Drift / quality report
                              |
                              v
                    Streamlit operations UI
```

## Quick start

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/trevorsixey-svg/enterprise-mlops-model-governance.git
cd enterprise-mlops-model-governance
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install and run the reproducible pipeline:

```bash
python -m pip install -r requirements-dev.txt
python -m mlops.train --rows 12000 --seed 42
python -m pytest -q
ruff check .
```

Launch the API and dashboard in separate terminals:

```bash
uvicorn mlops.api:app --host 127.0.0.1 --port 8000
streamlit run dashboard.py
```

API documentation is available at `http://127.0.0.1:8000/docs`.

## MLflow tracking

For local experiment tracking:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

In another terminal:

```bash
# Windows PowerShell
$env:MLFLOW_TRACKING_URI=\"http://127.0.0.1:5000\"
# macOS / Linux
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m mlops.train --rows 12000 --seed 42
```

Without `MLFLOW_TRACKING_URI`, training uses local joblib artefacts under `artifacts/` and deliberately skips MLflow model serialisation. This is the mode used by the public Streamlit dashboard. When a remote tracking URI is configured, metrics and model artefacts are logged to that server using cloudpickle serialisation; registration occurs only when validation gates pass.

## Validation and promotion policy

A candidate is promoted only when it meets the configurable validation gates in `configs/model_policy.json`. The default gates require a minimum ROC-AUC and PR-AUC and cap the Brier score. These are demonstration policy values, not universal standards. A model failing a gate remains a candidate and is not marked approved. Final test data are not used for model selection or threshold tuning.

## Docker reference deployment

```bash
docker compose up --build
```

The compose file starts PostgreSQL, MLflow, the inference API and Streamlit. It is a local reference environment, not a hardened production deployment. Configure secrets, TLS, authentication, network policies, backups and persistent storage before any real deployment.

## Repository map

- `src/mlops/` — data contracts, data generation, training, validation, registry, monitoring.
- `mlops/` — command-line entry points and FastAPI service.
- `dashboard.py` — Streamlit operations dashboard.
- `tests/` — unit tests for core contracts, gates and drift metrics.
- `configs/` — versioned model acceptance policy.
- `docs/` — architecture, methodology, model card, operations and security.
- `.github/workflows/` — automated test and lint checks.

## Research question

How can reproducible training, validation gates, model versioning and continuous monitoring improve the traceability and operational reliability of machine-learning systems under changing data distributions?

## Limitations

The data are synthetic; the pipeline is a teaching and portfolio reference. PSI is a screening indicator, not proof of model degradation. The default API has no authentication and should only be exposed locally or behind suitable security controls. When MLflow is available, the model is logged to the tracking server and registered only if the configured validation gates pass. Local mode stores a versioned model artefact and a governance decision record without a central registry. Registration is not the same as production deployment approval.

## License

MIT. See [LICENSE](LICENSE).
