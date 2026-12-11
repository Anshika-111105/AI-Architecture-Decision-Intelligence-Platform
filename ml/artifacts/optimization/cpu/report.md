# Phase 9 Optimization Report — Target: `cpu`

- **Experiment ID:** `exp_cpu_optuna_9fb8aafa`
- **Target:** `cpu` (`cpu`, Unit: `percentage [0, 100]`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `CONDITIONALLY_ACCEPTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` (`mode=default`) | **Candidate Model:** `xgboost_optuna_exp_cpu_optuna_9fb8aafa`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=10, pruned=2, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.04151954128236935, "max_depth": 3, "n_estimators": 180, "subsample": 0.8320457481218804, "colsample_bytree": 0.7366114704534336, "min_child_weight": 3, "gamma": 0.027510816892174716, "reg_alpha": 0.8147311571220186, "reg_lambda": 0.27520696850790527}`
- **CV Scores:** `{"best_cv_score": -9.850474, "cv_mae": 9.8505, "cv_rmse": 15.4754, "cv_r2": 0.7423}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `percentage [0, 100]` | **Primary Metric:** `mae`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (percentage [0, 100]) | 9.4820 | 6.6784 | 29.5676% |
| RMSE (percentage [0, 100]) | 14.7120 | 10.5514 | 28.2803% |
| R² | 0.7689 | 0.8811 | abs=0.1122, rel=14.5923% |
| WAPE % | 15.1637 | 10.6801 | 29.568% |
| SMAPE % | 17.3821 | 11.7829 | 32.2124% |
| MAPE % | 16.3693 | 11.4105 | 30.2933% |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `29.6504%`
- **CV vs Test R² Gap:** `-0.1388`
- **Val vs Test Primary Drift (`mae`):** signed=`-36.692%`, symmetric=`36.692%`, degradation=`0.0%`, favorable_improvement=`36.692%`, warning=`True`
- **Legacy Val vs Test RMSE Drift:** `-26.9769%`
- **Search Time:** `35.2871s` | **Optimized Train Time:** `0.9903s`
- **Inference Latency:** baseline=0.510998 ms/sample vs optimized=0.346508 ms/sample
- **Artifact Size:** baseline=306496 B vs optimized=219939 B

## Acceptance Decision & Reasons

- Favorable Val-to-Test 'mae' variance (36.69% symmetric lower error on test than validation) exceeds 35.0% stability limit.

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
