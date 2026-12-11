import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ml.src.features.feature_registry import CATEGORICAL_FEATURES
from ml.src.models.optimization import (
    GridSearchXGBoostOptimizer,
    NumericHyperparamSpec,
    OptunaXGBoostOptimizer,
    OptimizationRunStatus,
    OptimizationStrategy,
    RandomSearchXGBoostOptimizer,
    SearchBudgetConfig,
    TargetSearchSpace,
    build_default_search_spaces,
    build_grid_search_param_grid,
    validate_xgboost_params,
)
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario


def make_opt_dataset(n_archs: int = 12, reps_per_arch: int = 4, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    idx = 0
    for a in range(n_archs):
        arch_id = f"arch_{a:03d}"
        pattern = CATEGORICAL_FEATURES["architecture_pattern"][a % len(CATEGORICAL_FEATURES["architecture_pattern"])]
        db = CATEGORICAL_FEATURES["database"][a % len(CATEGORICAL_FEATURES["database"])]
        cache = "redis" if a % 2 == 0 else "none"
        service_count = 1 if pattern == "monolith" else (2 + (a % 4))
        replica_count = service_count * (1 + (a % 3))
        cpu_limit = float(replica_count * 2.0)
        memory_limit = float(replica_count * 4.0)

        for r in range(reps_per_arch):
            wl_g = r // 2
            rps = float(120.0 + a * 45.0 + wl_g * 30.0)
            concurrency = float(rps * 0.4)
            rw = 0.8 if wl_g % 2 == 0 else 0.65
            p99 = 12.0 + 0.09 * rps + (15.0 if cache == "none" else 0.0) + rng.normal(0, 1.0)
            throughput = max(10.0, rps * 0.95 + rng.normal(0, 1.5))
            monthly_cost = 35.0 + cpu_limit * 20.0 + memory_limit * 5.0 + (75.0 if cache == "redis" else 0.0)
            cpu = float(np.clip(10.0 + (rps / max(cpu_limit * 30.0, 1.0)) * 50.0, 1.0, 99.0))
            memory = float(np.clip(20.0 + (concurrency / max(memory_limit * 10.0, 1.0)) * 40.0, 5.0, 95.0))
            error_rate = float(np.clip(0.001 + (0.015 if cpu > 65 else 0.0), 0.0, 1.0))

            rows.append(
                {
                    "architecture_id": arch_id,
                    "architecture_config_hash": f"cfg_{a:03d}",
                    "workload_id": f"wl_{a:03d}_{wl_g}",
                    "simulation_run_id": f"run_{a:03d}_{wl_g}",
                    "replication_index": r,
                    "random_seed": 42 + wl_g,
                    "timestamp": (base_ts + timedelta(hours=idx)).isoformat(),
                    "data_origin": "simulated",
                    "is_simulated": True,
                    "is_synthetic": False,
                    "architecture_pattern": pattern,
                    "architecture_style": "hexagonal",
                    "database": db,
                    "cache": cache,
                    "messaging": "none",
                    "api_style": "rest",
                    "deployment": "kubernetes",
                    "cloud": "aws",
                    "workload_type": "oltp",
                    "traffic_pattern": "steady",
                    "service_count": service_count,
                    "replica_count": replica_count,
                    "cpu_limit": cpu_limit,
                    "memory_limit": memory_limit,
                    "node_count": service_count + 2,
                    "edge_count": service_count + 3,
                    "rps": rps,
                    "concurrency": concurrency,
                    "read_write_ratio": rw,
                    "data_size": 40.0 + a * 5.0,
                    "request_size": 2.0,
                    "graph_depth": 3,
                    "average_degree": 1.5,
                    "max_fan_in": 2,
                    "max_fan_out": 2,
                    "critical_path_length": 4.5,
                    "architecture_complexity_score": 5.0 + service_count * 0.5,
                    "rps_per_service": rps / service_count,
                    "concurrency_per_replica": concurrency / replica_count,
                    "data_per_request_ratio": (40.0 * 1024.0) / rps,
                    "cache_capacity_coverage": 0.0 if cache == "none" else 1.0,
                    "p99": round(max(1.0, p99), 3),
                    "throughput": round(throughput, 2),
                    "monthly_cost": round(monthly_cost, 2),
                    "cpu": round(cpu, 2),
                    "memory": round(memory, 2),
                    "error_rate": error_rate,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_search_space_validation_and_invalid_hyperparameters():
    spaces = build_default_search_spaces()
    assert set(spaces.keys()) == {"latency", "throughput", "cost", "cpu", "memory", "scalability", "reliability"}

    # Missing mandatory param rejected
    with pytest.raises(ValueError, match="mandatory"):
        TargetSearchSpace(
            target_name="latency",
            parameters={
                "learning_rate": NumericHyperparamSpec(name="learning_rate", param_type="float", low=0.01, high=0.2),
            },
        )

    # Invalid bounds / log scale <= 0 rejected
    with pytest.raises(ValueError, match="low"):
        NumericHyperparamSpec(name="learning_rate", param_type="float", low=0.2, high=0.1)
    with pytest.raises(ValueError, match="Log-scale"):
        NumericHyperparamSpec(name="learning_rate", param_type="float", low=0.0, high=0.2, log=True)

    # Concrete invalid XGBoost hyperparams rejected
    with pytest.raises(ValueError, match="learning_rate"):
        validate_xgboost_params({"learning_rate": 0.0})
    with pytest.raises(ValueError, match="max_depth"):
        validate_xgboost_params({"max_depth": 3.5})
    with pytest.raises(ValueError, match="subsample"):
        validate_xgboost_params({"subsample": 1.5})
    with pytest.raises(ValueError, match="Unsupported"):
        validate_xgboost_params({"unknown_xgb_param": 1})

    # Grid budget cap respected
    grid = build_grid_search_param_grid(spaces["latency"], max_candidates=16)
    total = 1
    for vals in grid.values():
        total *= len(vals)
    assert total <= 16


def test_optuna_grid_and_random_search_execute_with_grouped_cv():
    df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42)
    splitter = LeakageSafeSplitter(random_seed=42)
    train_df, _, _, rep = splitter.split(df, scenario=SplitScenario.UNSEEN_ARCHITECTURES)
    assert rep.leakage_status == "PASSED"

    cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
        train_df, scenario=SplitScenario.UNSEEN_ARCHITECTURES, n_splits=3
    )
    feature_cols = ["architecture_pattern", "database", "cache", "service_count", "replica_count", "cpu_limit", "rps"]
    X_train = train_df[feature_cols].copy()
    y_train = train_df["p99"].to_numpy(dtype=float)
    space = build_default_search_spaces()["latency"]
    budget = SearchBudgetConfig(max_trials=4, max_grid_candidates=8, n_iter=4, timeout_sec=30.0, cv_folds=3, random_seed=42)

    # 1. Optuna TPE
    res_opt = OptunaXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=space,
        budget=budget,
        primary_metric="rmse",
    )
    assert res_opt.strategy == OptimizationStrategy.OPTUNA
    assert res_opt.status in (OptimizationRunStatus.COMPLETED, OptimizationRunStatus.PARTIALLY_COMPLETED)
    assert res_opt.successful_trials >= 1
    assert res_opt.best_params is not None

    # 2. GridSearchCV
    res_gs = GridSearchXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=space,
        budget=budget,
        primary_metric="rmse",
        custom_param_grid={"n_estimators": [30, 50], "max_depth": [3, 4], "learning_rate": [0.08]},
    )
    assert res_gs.strategy == OptimizationStrategy.GRID_SEARCH
    assert res_gs.status == OptimizationRunStatus.COMPLETED
    assert res_gs.total_trials_attempted == 4
    assert res_gs.successful_trials == 4

    # 3. RandomizedSearchCV
    res_rs = RandomSearchXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=space,
        budget=budget,
        primary_metric="rmse",
    )
    assert res_rs.strategy == OptimizationStrategy.RANDOM_SEARCH
    assert res_rs.status == OptimizationRunStatus.COMPLETED
    assert res_rs.total_trials_attempted == 4
    assert res_rs.best_params is not None


def test_optuna_handles_failed_trials_and_cancellation():
    df = make_opt_dataset(n_archs=9, reps_per_arch=3, seed=7)
    splitter = LeakageSafeSplitter(random_seed=7)
    train_df, _, _, _ = splitter.split(df, scenario=SplitScenario.UNSEEN_ARCHITECTURES)
    cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(train_df, SplitScenario.UNSEEN_ARCHITECTURES, n_splits=3)

    feature_cols = ["architecture_pattern", "database", "cache", "service_count", "rps"]
    X_train = train_df[feature_cols].copy()
    y_train = train_df["p99"].to_numpy(dtype=float)

    # Pre-cancelled event -> must report CANCELLED, not COMPLETED
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = OptunaXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=build_default_search_spaces()["latency"],
        budget=SearchBudgetConfig(max_trials=3, timeout_sec=10.0, cv_folds=3, random_seed=7),
        cancel_event=cancel_ev,
    )
    assert res_cancel.status == OptimizationRunStatus.CANCELLED

    # Simulate an unrecoverable CV splitter failure -> FAILED status (not silently COMPLETED)
    class BrokenCV:
        def split(self, *args, **kwargs):
            raise RuntimeError("Simulated fold failure")

    res_fail = OptunaXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=BrokenCV(),
        cv_groups=cv_groups,
        cv_strategy_desc="BrokenCV",
        search_space=build_default_search_spaces()["latency"],
        budget=SearchBudgetConfig(max_trials=2, timeout_sec=10.0, cv_folds=3, random_seed=7),
    )
    assert res_fail.status == OptimizationRunStatus.FAILED
    assert res_fail.failed_trials == 2
    assert res_fail.successful_trials == 0
