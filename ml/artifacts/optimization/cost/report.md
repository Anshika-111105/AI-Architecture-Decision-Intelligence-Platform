# Phase 9 Optimization Report — Target: `cost`

- **Experiment ID:** `exp_cost_optuna_f40ea762`
- **Target:** `cost` (`monthly_cost`, Unit: `USD/month`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `CONDITIONALLY_ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` (`mode=default`) | **Candidate Model:** `xgboost_optuna_exp_cost_optuna_f40ea762`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=7, pruned=5, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.11959744346084802, "max_depth": 2, "n_estimators": 225, "subsample": 0.9581106602001055, "colsample_bytree": 0.8030847776695691, "min_child_weight": 1, "gamma": 0.09170225492671691, "reg_alpha": 0.0018644183618444642, "reg_lambda": 0.692933063494212}`
- **CV Scores:** `{"best_cv_score": -413.427472, "cv_mae": 413.4275, "cv_rmse": 621.1336, "cv_r2": 0.7795}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `USD/month` | **Primary Metric:** `mae`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (USD/month) | 216.7125 | 206.7551 | 4.5948% |
| RMSE (USD/month) | 282.8815 | 275.3304 | 2.6694% |
| R² | 0.9466 | 0.9494 | abs=0.0028, rel=0.2958% |
| WAPE % | 14.6871 | 14.0123 | 4.5945% |
| SMAPE % | 20.5149 | 16.1765 | 21.1476% |
| MAPE % | 21.4823 | 16.5493 | 22.9631% |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `24.5633%`
- **CV vs Test R² Gap:** `-0.1699`
- **Val vs Test Primary Drift (`mae`):** signed=`59.1341%`, symmetric=`59.1341%`, degradation=`59.1341%`, favorable_improvement=`0.0%`, warning=`True`
- **Legacy Val vs Test RMSE Drift:** `84.7271%`
- **Search Time:** `34.6841s` | **Optimized Train Time:** `1.1684s`
- **Inference Latency:** baseline=0.566198 ms/sample vs optimized=0.415168 ms/sample
- **Artifact Size:** baseline=312754 B vs optimized=219146 B

## Acceptance Decision & Reasons

- Symmetric CV-to-Test R² gap |-0.1699| (Test higher than CV (partition shift)) exceeds 0.12.
- Val-to-Test 'mae' degradation (59.13% symmetric) exceeds 30.0% limit.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
