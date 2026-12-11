# Phase 9 Optimization Report — Target: `latency`

- **Experiment ID:** `exp_latency_optuna_1c5dbd8e`
- **Target:** `latency` (`p99`, Unit: `ms`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `c992eced3ebf13fd...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` | **Candidate Model:** `xgboost_optuna_exp_latency_optuna_1c5dbd8e`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=10, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.05424719713867437, "max_depth": 3, "n_estimators": 120, "subsample": 0.7685638000136967, "colsample_bytree": 0.6978845381892815, "min_child_weight": 7, "gamma": 0.6749781878950922, "reg_alpha": 0.005713568942866194, "reg_lambda": 4.786255040174882}`
- **CV Scores:** `{"best_cv_score": -191.100511, "cv_mae": 97.777, "cv_rmse": 191.1005, "cv_r2": 0.6669}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `ms` | **Primary Metric:** `rmse`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (ms) | 58.1631 | 35.4592 | 39.0349% |
| RMSE (ms) | 150.4029 | 59.7292 | 60.2872% |
| R² | 0.8105 | 0.9701 | abs=0.1596, rel=19.6915% |
| WAPE % | 30.9088 | 18.8436 | 39.0348% |
| SMAPE % | 23.2462 | 32.8355 | -41.251% |
| MAPE % | 28.5126 | 40.8159 | -43.1504 |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `18.5765%`
- **CV vs Test R² Gap:** `-0.3032`
- **Val vs Test RMSE Drift:** `-24.9942%`
- **Search Time:** `60.3169s` | **Optimized Train Time:** `0.7177s`
- **Inference Latency:** baseline=0.393945 ms/sample vs optimized=0.330965 ms/sample
- **Artifact Size:** baseline=253526 B vs optimized=135889 B

## Acceptance Decision & Reasons

- Optimized candidate 'xgboost_optuna' improved 'rmse' on validation (18.58%) and test (60.29%) without guardrail or overfitting violations.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
