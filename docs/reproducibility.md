# Reproducibility record

The default run uses 12,000 synthetic rows and random seed 42. Data generation, chronological partitioning, preprocessing and model fitting are deterministic for a fixed dependency environment and seed. Exact metric values can vary slightly across library versions and numerical backends.

The local validation run for this package produced 8,075 training rows, 1,976 validation rows and 1,949 test rows. Validation ROC-AUC was approximately 0.763, validation PR-AUC approximately 0.226 and validation Brier score approximately 0.196. The configured example gates passed. These are synthetic demonstration outputs, not a benchmark or real-world claim.

The core test suite contains 10 tests and passed in the preparation environment. Python compilation passed. Ruff could not be executed in the preparation environment because package installation was blocked by unavailable network access; the GitHub Actions workflow installs Ruff and will provide the authoritative lint result after publication.
