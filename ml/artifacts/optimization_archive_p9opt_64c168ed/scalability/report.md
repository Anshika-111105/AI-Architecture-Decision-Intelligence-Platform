# Phase 9 Optimization Report — Target: `scalability`

- **Experiment ID:** `exp_scalability_optuna_8ace1aff`
- **Target:** `scalability` (`scalability_score`, Unit: `effective_RPS_per_replica`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `c992eced3ebf13fd...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` | **Candidate Model:** `xgboost_optuna_exp_scalability_optuna_8ace1aff`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=7, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.024119777050706576, "max_depth": 3, "n_estimators": 180, "subsample": 0.7540533728088604, "colsample_bytree": 0.6427133821956725, "min_child_weight": 6, "gamma": 0.06877704223043679, "reg_alpha": 1.8744302901656154, "reg_lambda": 0.3292759134423616}`
- **CV Scores:** `{"best_cv_score": -120.589581, "cv_mae": 82.5079, "cv_rmse": 120.5896, "cv_r2": 0.3572}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `effective_RPS_per_replica` | **Primary Metric:** `rmse`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (effective_RPS_per_replica) | 54.9618 | 55.3733 | -0.7487% |
| RMSE (effective_RPS_per_replica) | 76.8364 | 70.2641 | 8.5536% |
| R² | 0.4154 | 0.5112 | abs=0.0958, rel=23.0621% |
| WAPE % | 34.2431 | 34.4994 | -0.7485% |
| SMAPE % | 38.5321 | 39.8978 | -3.5443% |
| MAPE % | 39.8869 | 50.1391 | -25.7032 |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `11.4286%`
- **CV vs Test R² Gap:** `-0.154`
- **Val vs Test RMSE Drift:** `-33.7033%`
- **Search Time:** `33.8049s` | **Optimized Train Time:** `1.2543s`
- **Inference Latency:** baseline=0.347753 ms/sample vs optimized=0.509423 ms/sample
- **Artifact Size:** baseline=360082 B vs optimized=219878 B

## Acceptance Decision & Reasons

- Optimized candidate 'xgboost_optuna' improved 'rmse' on validation (11.43%) and test (8.55%) without guardrail or overfitting violations.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
