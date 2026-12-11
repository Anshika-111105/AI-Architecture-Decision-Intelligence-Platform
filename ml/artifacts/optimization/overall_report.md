# ADIP Phase 9 — Multi-Target Hyperparameter Optimization Summary (`p9opt_54a5ba25`)

- **Strategy:** `optuna`
- **Evaluation Scenario:** `simulation_only` | **Split Scenario:** `unseen_architectures`
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Claim Scope:** `simulation_domain_only` | **Real-World Validation Possible:** `False`
- **Pipeline Status:** `COMPLETED`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Per-Target Independent Results (No Cross-Target Error Aggregation)

| Target | Unit | Baseline RMSE | Optimized RMSE | RMSE Impr % | Baseline MAE | Optimized MAE | MAE Impr % | Optimized R² | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `latency` | `ms` | 150.4029 | 59.7292 | 60.29% | 58.1631 | 35.4592 | 39.03% | 0.9701 | `REJECTED` |
| `throughput` | `requests/sec (RPS)` | 142.2270 | 118.5334 | 16.66% | 114.0367 | 92.3004 | 19.06% | 0.9924 | `CONDITIONALLY_ACCEPTED` |
| `cost` | `USD/month` | 282.8815 | 275.3304 | 2.67% | 216.7125 | 206.7551 | 4.59% | 0.9494 | `CONDITIONALLY_ACCEPTED` |
| `cpu` | `percentage [0, 100]` | 14.7120 | 10.5514 | 28.28% | 9.4820 | 6.6784 | 29.57% | 0.8811 | `CONDITIONALLY_ACCEPTED` |
| `memory` | `percentage [0, 100]` | 13.2287 | 12.1316 | 8.29% | 7.7350 | 7.1920 | 7.02% | 0.8285 | `CONDITIONALLY_ACCEPTED` |
| `scalability` | `effective_RPS_per_replica` | 76.8364 | 70.2641 | 8.55% | 54.9618 | 55.3733 | -0.75% | 0.5112 | `CONDITIONALLY_ACCEPTED` |
| `reliability` | `success_percentage [0, 100]` | 2.5223 | 2.5168 | 0.22% | 1.1883 | 1.2018 | -1.14% | 0.9240 | `REJECTED` |

## Summary Counts

- **Accepted:** `[]`
- **Conditionally Accepted:** `['throughput', 'cost', 'cpu', 'memory', 'scalability']`
- **Rejected:** `['latency', 'reliability']`
- **Insufficient Data:** `[]`
- **Failed:** `[]`

## Limitations

- Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.
- Phase 9 models are NOT automatically promoted to production; review acceptance status and provenance disclosures before deployment.
