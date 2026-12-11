from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field

from ml.src.models.optimization.schemas import (
    OptimizationAcceptanceRule,
    OptimizationStrategy,
    SearchBudgetConfig,
)
from ml.src.models.target_evaluator import build_default_target_rules

FEATURE_SCHEMA_VERSION = "1.0.0"

DEFAULT_PRIMARY_METRIC_BY_TARGET: Dict[str, str] = {
    "latency": "rmse",
    "throughput": "rmse",
    "cost": "mae",
    "cpu": "mae",
    "memory": "mae",
    "scalability": "rmse",
    "reliability": "mae",
}


def build_default_acceptance_rules() -> Dict[str, OptimizationAcceptanceRule]:
    """
    Target-specific Phase 9 acceptance and overfitting guardrails anchored directly
    to Phase 8 `build_default_target_rules()` so strict and conditional R² floors stay consistent.
    """
    p8_rules = build_default_target_rules()
    drift_limits = {
        "latency": 40.0,
        "throughput": 35.0,
        "cost": 30.0,
        "cpu": 35.0,
        "memory": 40.0,
        "scalability": 45.0,
        "reliability": 35.0,
    }
    gap_limits = {
        "latency": 0.18,
        "throughput": 0.15,
        "cost": 0.12,
        "cpu": 0.15,
        "memory": 0.18,
        "scalability": 0.22,
        "reliability": 0.15,
    }
    secondary_limits = {
        "latency": 5.0,
        "throughput": 5.0,
        "cost": 5.0,
        "cpu": 5.0,
        "memory": 5.0,
        "scalability": 5.0,
        "reliability": 5.0,
    }
    rules: Dict[str, OptimizationAcceptanceRule] = {}
    for tgt_name, primary_metric in DEFAULT_PRIMARY_METRIC_BY_TARGET.items():
        p8 = p8_rules[tgt_name]
        rules[tgt_name] = OptimizationAcceptanceRule(
            target_name=tgt_name,
            primary_metric=primary_metric,
            min_primary_improvement_pct=0.5,
            max_secondary_degradation_pct=secondary_limits[tgt_name],
            max_cv_test_r2_gap=gap_limits[tgt_name],
            max_val_test_drift_pct=drift_limits[tgt_name],
            max_val_test_rmse_drift_pct=drift_limits[tgt_name],
            val_r2_min_floor=0.0,
            r2_min_floor=p8.r2_conditional_min,
            r2_min_strict=p8.r2_min,
        )
    return rules


class OptimizationConfig(BaseModel):
    """Top-level configurable Phase 9 optimization settings."""
    strategy: OptimizationStrategy = OptimizationStrategy.OPTUNA
    budget: SearchBudgetConfig = Field(default_factory=SearchBudgetConfig)
    dataset_version: str = "v1.0_clean"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    artifact_root: str = "ml/artifacts/optimization"
    enable_mlflow: bool = False
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_name: str = "ADIP_Phase9_Hyperparameter_Optimization"
    primary_metrics: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_PRIMARY_METRIC_BY_TARGET))
    acceptance_rules: Dict[str, OptimizationAcceptanceRule] = Field(default_factory=build_default_acceptance_rules)

    @classmethod
    def from_yaml(cls, yaml_path: str = "ml/configs/training.yaml") -> "OptimizationConfig":
        """Loads configurable defaults from training.yaml while preserving safe budget bounds."""
        p = Path(yaml_path)
        if not p.exists():
            return cls()
        raw: Dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        hs = raw.get("hyperparameter_search", {})
        cv = raw.get("cross_validation", {})
        mlf = raw.get("mlflow", {})
        dv = raw.get("dataset_versioning", {})

        budget = SearchBudgetConfig(
            max_trials=min(int(hs.get("optuna_trials", 20)), 50),
            timeout_sec=float(hs.get("optuna_timeout_sec", 120.0)),
            cv_folds=max(2, min(int(cv.get("n_splits", 3)), 5)),
            random_seed=int(cv.get("random_state", 42)),
        )
        return cls(
            budget=budget,
            dataset_version=str(dv.get("active_version", "v1.0_clean")),
            mlflow_tracking_uri=str(mlf.get("tracking_uri", "mlruns")),
            mlflow_experiment_name=str(mlf.get("experiment_name", "ADIP_Phase9_Hyperparameter_Optimization")),
        )
