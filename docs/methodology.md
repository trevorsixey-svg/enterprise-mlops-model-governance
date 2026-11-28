# Methodology

## Research question
How do reproducible training, explicit validation gates, versioned artefacts and drift screening contribute to the traceability and operational reliability of a machine-learning lifecycle?

## Dataset
A deterministic synthetic subscription-customer snapshot dataset is generated with a fixed random seed. The target is churn within a subsequent illustrative horizon. No personal or proprietary data are used.

## Modelling
A logistic-regression baseline is embedded in a scikit-learn Pipeline. Numeric imputation and scaling, and categorical imputation and one-hot encoding, are fitted only on training data.

## Validation
Chronological train, validation and test partitions are used. ROC-AUC, average precision and Brier score are reported. A policy file specifies validation acceptance thresholds. The final test set is held out from promotion decisions.

## Monitoring
PSI compares reference and current numeric feature distributions. It is a screening statistic; a drift alert requires investigation and does not by itself imply performance degradation.

## Limitations
Synthetic relationships are simplified. This project demonstrates lifecycle mechanisms, not a production-ready risk model.
