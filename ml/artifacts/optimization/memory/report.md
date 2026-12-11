# Phase 9 Optimization Report — Target: `memory`

- **Experiment ID:** `exp_memory_optuna_582af62f`
- **Target:** `memory` (`memory`, Unit: `percentage [0, 100]`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `CONDITIONALLY_ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` (`mode=default`) | **Candidate Model:** `xgboost_optuna_exp_memory_optuna_582af62f`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=10, pruned=2, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.10924752296717063, "max_depth": 3, "n_estimators": 220, "subsample": 0.9497327922401265, "colsample_bytree": 0.7637017332034828, "min_child_weight": 2, "gamma": 0.14672360788274705, "reg_alpha": 0.002034955951308028, "reg_lambda": 0.7790143126276238}`
- **CV Scores:** `{"best_cv_score": -9.418159, "cv_mae": 9.4182, "cv_rmse": 13.3896, "cv_r2": 0.8052}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `percentage [0, 100]` | **Primary Metric:** `mae`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (percentage [0, 100]) | 7.7350 | 7.1920 | 7.02% |
| RMSE (percentage [0, 100]) | 13.2287 | 12.1316 | 8.2933% |
| R² | 0.7961 | 0.8285 | abs=0.0324, rel=4.0698% |
| WAPE % | 13.0079 | 12.0948 | 7.0196% |
| SMAPE % | 13.301 | 13.5502 | -1.8735% |
| MAPE % | 11.5509 | 11.9882 | -3.7859% |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `11.6021%`
- **CV vs Test R² Gap:** `-0.0233`
- **Val vs Test Primary Drift (`mae`):** signed=`-30.5193%`, symmetric=`30.5193%`, degradation=`0.0%`, favorable_improvement=`30.5193%`, warning=`False`
- **Legacy Val vs Test RMSE Drift:** `-18.8728%`
- **Search Time:** `34.8766s` | **Optimized Train Time:** `0.7612s`
- **Inference Latency:** baseline=0.165677 ms/sample vs optimized=0.156408 ms/sample
- **Artifact Size:** baseline=370620 B vs optimized=266671 B

## Acceptance Decision & Reasons

- Secondary error trade-off detected (within hard limit, requires review): smape=-1.87%.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
