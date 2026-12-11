# Phase 9 Optimization Report — Target: `cost`

- **Experiment ID:** `exp_cost_optuna_ed3d9f32`
- **Target:** `cost` (`monthly_cost`, Unit: `USD/month`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `c992eced3ebf13fd...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `CONDITIONALLY_ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` | **Candidate Model:** `xgboost_optuna_exp_cost_optuna_ed3d9f32`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=7, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.11959744346084802, "max_depth": 2, "n_estimators": 200, "subsample": 0.9581106602001055, "colsample_bytree": 0.8030847776695691, "min_child_weight": 1, "gamma": 0.09170225492671691, "reg_alpha": 0.0018644183618444642, "reg_lambda": 0.692933063494212}`
- **CV Scores:** `{"best_cv_score": -413.358763, "cv_mae": 413.3588, "cv_rmse": 620.9561, "cv_r2": 0.7797}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `USD/month` | **Primary Metric:** `mae`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (USD/month) | 216.7125 | 205.5541 | 5.1489% |
| RMSE (USD/month) | 282.8815 | 273.8742 | 3.1841% |
| R² | 0.9466 | 0.95 | abs=0.0034, rel=0.3592% |
| WAPE % | 14.6871 | 13.9309 | 5.1487% |
| SMAPE % | 20.5149 | 16.0983 | 21.5287% |
| MAPE % | 21.4823 | 16.4545 | 23.4044 |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `24.4761%`
- **CV vs Test R² Gap:** `-0.1703`
- **Val vs Test RMSE Drift:** `83.3264%`
- **Search Time:** `44.123s` | **Optimized Train Time:** `1.2166s`
- **Inference Latency:** baseline=0.316403 ms/sample vs optimized=0.329118 ms/sample
- **Artifact Size:** baseline=312754 B vs optimized=196991 B

## Acceptance Decision & Reasons

- Val-to-Test RMSE drift (83.33%) exceeds 30.0%.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
