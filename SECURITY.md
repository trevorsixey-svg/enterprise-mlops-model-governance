# Security Policy

## Scope

This repository is a portfolio reference implementation for model training, governance and monitoring. The API is unauthenticated by default and is intended for local demonstration. See [docs/security.md](docs/security.md) before running or exposing any service.

Do not commit credentials, API keys, access tokens, private model artifacts, personal data, confidential datasets or employer-owned information. Use synthetic or appropriately licensed public data only.

Do not expose the API, dashboard, tracking server or container ports to untrusted networks without a separate security review, authentication, TLS, rate limiting, network controls and managed secrets.

## Reporting a vulnerability

Do not publish exploit details, secrets or sensitive data in a public issue. If GitHub private vulnerability reporting is available in this repository, use the Security tab. Otherwise, contact the maintainer privately through the GitHub profile and include the affected component, impact and safe reproduction steps.

## Supported versions

Security fixes are applied to the latest code on the default branch. This portfolio project is not a supported production MLOps service.
