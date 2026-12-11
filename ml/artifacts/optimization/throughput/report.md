# Phase 9 Optimization Report — Target: `throughput`

- **Experiment ID:** `exp_throughput_optuna_abc41487`
- **Target:** `throughput` (`throughput`, Unit: `requests/sec (RPS)`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `CONDITIONALLY_ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` (`mode=default`) | **Candidate Model:** `xgboost_optuna_exp_throughput_optuna_abc41487`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=5, pruned=7, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.05634486964376269, "max_depth": 4, "n_estimators": 180, "subsample": 0.7418481581956126, "colsample_bytree": 0.7876433945605654, "min_child_weight": 3, "gamma": 0.45606998421703593, "reg_alpha": 0.23826780381970353, "reg_lambda": 0.21839352923182975}`
- **CV Scores:** `{"best_cv_score": -329.129694, "cv_mae": 239.8075, "cv_rmse": 329.1297, "cv_r2": 0.9226}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `requests/sec (RPS)` | **Primary Metric:** `rmse`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (requests/sec (RPS)) | 114.0367 | 92.3004 | 19.0608% |
| RMSE (requests/sec (RPS)) | 142.2270 | 118.5334 | 16.659% |
| R² | 0.989 | 0.9924 | abs=0.0034, rel=0.3438% |
| WAPE % | 6.7477 | 5.4615 | 19.0613% |
| SMAPE % | 13.0626 | 9.9602 | 23.7502% |
| MAPE % | 14.1409 | 10.7676 | 23.8549% |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `7.571%`
- **CV vs Test R² Gap:** `-0.0698`
- **Val vs Test Primary Drift (`rmse`):** signed=`-67.7184%`, symmetric=`67.7184%`, degradation=`0.0%`, favorable_improvement=`67.7184%`, warning=`True`
- **Legacy Val vs Test RMSE Drift:** `-50.5893%`
- **Search Time:** `33.7921s` | **Optimized Train Time:** `1.3339s`
- **Inference Latency:** baseline=0.440317 ms/sample vs optimized=0.425382 ms/sample
- **Artifact Size:** baseline=317854 B vs optimized=285988 B

## Acceptance Decision & Reasons

- Favorable Val-to-Test 'rmse' variance (67.72% symmetric lower error on test than validation) exceeds 35.0% stability limit.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
