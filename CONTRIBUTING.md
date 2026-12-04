# Contributing

Thank you for helping improve the MLOps reference implementation.

## Before opening a change

1. Open an issue describing the defect, governance concern or proposed improvement.
2. Create a focused branch and keep changes scoped.
3. Add or update tests for changed behaviour.
4. Update the model card, operations documentation or security guidance when assumptions or deployment behaviour change.

## Local validation

From the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
ruff check .
```

## Data and security requirements

- Use synthetic or appropriately licensed public data.
- Never commit credentials, private model files, personal data or confidential records.
- Do not weaken validation, governance gates or monitoring checks without documenting the reason and adding tests.
- Do not expose the unauthenticated demo API publicly as a production service.
- Keep generated artifacts reproducible and avoid committing large or sensitive outputs.

Pull requests should explain the change, tests run, assumptions and known limitations.
