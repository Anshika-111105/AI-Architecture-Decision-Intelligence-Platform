# Phase 9 Optimization Report — Target: `reliability`

- **Experiment ID:** `exp_reliability_optuna_a994c27a`
- **Target:** `reliability` (`reliability_score`, Unit: `success_percentage [0, 100]`)
- **Dataset Version:** `v1.0_clean` | **Fingerprint:** `d0f69a141e6bf9f3...`
- **Split Scenario:** `unseen_architectures` | **Evaluation Scenario:** `simulation_only`
- **Optimization Strategy:** `optuna` | **Run Status:** `COMPLETED`
- **Acceptance Status:** `REJECTED` | **Promoted to Production:** `False`
- **Baseline Model:** `xgboost_baseline` (`mode=default`) | **Candidate Model:** `xgboost_optuna_exp_reliability_optuna_a994c27a`
- **Seed:** `42` | **Search Space Version:** `1.0.0`

## Source Provenance & Disclosures

- **Domain Claim Scope:** `simulation_domain_only`
- **Real-World Validation Possible:** `False`
- **Train Sources:** `{'simulation': 240}` | **Val:** `{'simulation': 60}` | **Test:** `{'simulation': 60}`

> **Disclosure:** Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation.

## Hyperparameter Search & Budget

- **Budget:** `{'max_trials': 12, 'max_grid_candidates': 36, 'n_iter': 12, 'timeout_sec': 120.0, 'n_jobs': 1, 'cv_folds': 3, 'early_stopping_rounds': None, 'enable_pruning': True, 'random_seed': 42}`
- **Trials:** attempted=12, successful=9, pruned=3, failed=0
- **Best Hyperparameters:** `{"learning_rate": 0.060713587921488975, "max_depth": 4, "n_estimators": 120, "subsample": 0.7402786585866814, "colsample_bytree": 0.800761727617805, "min_child_weight": 1, "gamma": 0.5367336003493047, "reg_alpha": 0.30858562963170316, "reg_lambda": 0.23869057843750635}`
- **CV Scores:** `{"best_cv_score": -2.388261, "cv_mae": 2.3883, "cv_rmse": 3.7535, "cv_r2": 0.7458}`

## Baseline vs. Optimized Comparison (Untouched Test Set)

- **Unit:** `success_percentage [0, 100]` | **Primary Metric:** `mae`

| Metric | Baseline | Optimized | Change / Improvement |
| :--- | :---: | :---: | :---: |
| MAE (success_percentage [0, 100]) | 1.1883 | 1.2018 | -1.1361% |
| RMSE (success_percentage [0, 100]) | 2.5223 | 2.5168 | 0.2181% |
| R² | 0.9236 | 0.924 | abs=0.0004, rel=0.0433% |
| WAPE % | 1.2559 | 1.2702 | -1.1386% |
| SMAPE % | 1.3711 | 1.3952 | -1.7577% |
| MAPE % | 1.4144 | 1.4376 | -1.6403% |

## Validation, Overfitting & Compute Diagnostics

- **Validation Primary Improvement:** `14.9548%`
- **CV vs Test R² Gap:** `-0.1782`
- **Val vs Test Primary Drift (`mae`):** signed=`-18.0263%`, symmetric=`18.0263%`, degradation=`0.0%`, favorable_improvement=`18.0263%`, warning=`False`
- **Legacy Val vs Test RMSE Drift:** `9.5261%`
- **Search Time:** `40.6193s` | **Optimized Train Time:** `1.1433s`
- **Inference Latency:** baseline=0.60266 ms/sample vs optimized=0.61511 ms/sample
- **Artifact Size:** baseline=328256 B vs optimized=160685 B

## Acceptance Decision & Reasons

- Primary test metric 'mae' did not improve over baseline (improvement=-1.1361%).

## Reproducibility & Limitations

- Seed=42 propagated to splitter, optimizer sampler, and XGBRegressor.
- Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.
