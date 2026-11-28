# Architecture

See the architecture diagram in the README. Core layers are data contract, temporal partitioning, model training, experiment tracking, validation governance, artefact storage, inference API and monitoring. The local mode is self-contained; MLflow registry operations require a configured tracking server with model-registry support.
