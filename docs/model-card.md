# Model card

**Model:** Logistic Regression retention-risk demonstration.

**Intended use:** Demonstrate model lifecycle engineering, validation gates and inference API design on synthetic data.

**Out-of-scope:** Real customer targeting, eligibility, pricing, denial or any consequential decision.

**Data:** Deterministically generated synthetic customer snapshots.

**Inputs:** Tenure, charges, support contacts, payment failures, usage change, contract, payment method and synthetic region.

**Output:** A probability-like score from a fitted classifier. It is not a causal explanation or certainty.

**Limitations:** No real-world validation, fairness certification, security review, drift-performance study or intervention evaluation has been completed.
