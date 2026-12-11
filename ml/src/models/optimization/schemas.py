from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary
from ml.src.models.splitting import SplitScenario, SplitValidationReport
from ml.src.models.target_evaluator import ResidualSummary, TargetRegressionMetrics


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OptimizationStrategy(str, Enum):
    """Supported Phase 9 hyperparameter search algorithms."""
    OPTUNA = "optuna"
    GRID_SEARCH = "grid_search"
    RANDOM_SEARCH = "random_search"


class OptimizationRunStatus(str, Enum):
    """Execution lifecycle status of an optimization search."""
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class OptimizationAcceptanceStatus(str, Enum):
    """Independent per-target Phase 9 optimization acceptance decision."""
    ACCEPTED = "ACCEPTED"
    CONDITIONALLY_ACCEPTED = "CONDITIONALLY_ACCEPTED"
    REJECTED = "REJECTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class NumericHyperparamSpec(BaseModel):
    """Bounds and sampling specification for a single XGBoost hyperparameter."""
    name: str
    param_type: str = Field(description="'int' or 'float'")
    low: float
    high: float
    step: Optional[float] = None
    log: bool = False
    grid_values: List[float] = Field(default_factory=list)
    description: str = ""

    @model_validator(mode="after")
    def validate_spec(self) -> "NumericHyperparamSpec":
        if self.param_type not in ("int", "float"):
            raise ValueError(f"Unsupported param_type='{self.param_type}' for '{self.name}'.")
        if self.low >= self.high:
            raise ValueError(f"Invalid range for '{self.name}': low ({self.low}) must be < high ({self.high}).")
        if self.log and self.low <= 0.0:
            raise ValueError(f"Log-scale parameter '{self.name}' requires low > 0; got {self.low}.")
        if self.step is not None and self.step <= 0.0:
            raise ValueError(f"Step for '{self.name}' must be > 0; got {self.step}.")
        for gv in self.grid_values:
            if gv < self.low or gv > self.high:
                raise ValueError(
                    f"Grid value {gv} for '{self.name}' lies outside [{self.low}, {self.high}]."
                )
        return self


class TargetSearchSpace(BaseModel):
    """Target-specific XGBoost hyperparameter search space definition."""
    target_name: str
    search_space_version: str = "1.0.0"
    parameters: Dict[str, NumericHyperparamSpec]

    @model_validator(mode="after")
    def validate_mandatory_params(self) -> "TargetSearchSpace":
        mandatory = (
            "learning_rate",
            "max_depth",
            "n_estimators",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
        )
        missing = [p for p in mandatory if p not in self.parameters]
        if missing:
            raise ValueError(f"Search space for '{self.target_name}' missing mandatory parameters: {missing}.")
        return self


class SearchBudgetConfig(BaseModel):
    """Resource and execution limits for hyperparameter optimization."""
    max_trials: int = Field(default=15, ge=1, le=500)
    max_grid_candidates: int = Field(default=36, ge=1, le=1000)
    n_iter: int = Field(default=12, ge=1, le=500)
    timeout_sec: float = Field(default=120.0, gt=0.0, le=7200.0)
    n_jobs: int = Field(default=1, ge=-1, le=64)
    cv_folds: int = Field(default=3, ge=2, le=10)
    early_stopping_rounds: Optional[int] = Field(default=None, ge=1, le=200)
    enable_pruning: bool = True
    random_seed: int = Field(default=42, ge=0)


class TrialRecord(BaseModel):
    """Single hyperparameter candidate / Optuna trial execution trace."""
    trial_number: int
    params: Dict[str, Any]
    status: str  # "COMPLETE" | "PRUNED" | "FAIL"
    primary_cv_score: Optional[float] = None
    cv_mae: Optional[float] = None
    cv_rmse: Optional[float] = None
    cv_r2: Optional[float] = None
    duration_sec: float = 0.0
    error_message: Optional[str] = None


class OptimizerSearchResult(BaseModel):
    """Uniform output returned by Optuna, GridSearchCV, and RandomizedSearchCV optimizers."""
    strategy: OptimizationStrategy
    target_name: str
    status: OptimizationRunStatus
    scoring_metric: str
    cv_strategy: str
    best_params: Optional[Dict[str, Any]] = None
    best_cv_score: Optional[float] = None
    best_cv_mae: Optional[float] = None
    best_cv_rmse: Optional[float] = None
    best_cv_r2: Optional[float] = None
    total_trials_attempted: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    pruned_trials: int = 0
    search_duration_sec: float = 0.0
    trials: List[TrialRecord] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None


class DistributionShiftSummary(BaseModel):
    """Diagnostics quantifying validation-to-test distribution and residual differences."""
    unit: str
    val_n_samples: int
    test_n_samples: int
    val_unique_groups: int = 0
    test_unique_groups: int = 0
    val_target_mean: float
    test_target_mean: float
    val_target_std: float
    test_target_std: float
    val_target_min: float
    test_target_min: float
    val_target_max: float
    test_target_max: float
    val_target_p50: float
    test_target_p50: float
    val_target_p95: float
    test_target_p95: float
    val_mean_residual: Optional[float] = None
    test_mean_residual: Optional[float] = None
    val_underprediction_pct: Optional[float] = None
    test_underprediction_pct: Optional[float] = None
    target_mean_shift_pct: Optional[float] = None
    shift_detected: bool = False
    notes: List[str] = Field(default_factory=list)


class TargetComparisonReport(BaseModel):
    """Baseline vs. Optimized comparison for a single target in its native unit."""
    target_name: str
    target_col: str
    unit: str
    primary_metric: str
    baseline_model_name: str
    optimized_model_name: str
    baseline_val_metrics: TargetRegressionMetrics
    optimized_val_metrics: TargetRegressionMetrics
    baseline_test_metrics: TargetRegressionMetrics
    optimized_test_metrics: TargetRegressionMetrics
    baseline_test_residuals: ResidualSummary
    optimized_test_residuals: ResidualSummary
    optimized_source_test_metrics: Dict[str, TargetRegressionMetrics] = Field(default_factory=dict)
    baseline_source_test_metrics: Dict[str, TargetRegressionMetrics] = Field(default_factory=dict)
    # Improvements (positive % means error decreased for MAE/RMSE/WAPE/SMAPE/MAPE)
    val_primary_improvement_pct: Optional[float] = None
    mae_improvement_pct: Optional[float] = None
    rmse_improvement_pct: Optional[float] = None
    wape_improvement_pct: Optional[float] = None
    smape_improvement_pct: Optional[float] = None
    mape_improvement_pct: Optional[float] = None
    # R2 changes reported separately (never error-reduction formula!)
    r2_absolute_change: Optional[float] = None
    r2_relative_change_pct: Optional[float] = None
    # Overfitting & stability diagnostics
    cv_r2: Optional[float] = None
    cv_rmse: Optional[float] = None
    cv_vs_test_r2_gap: Optional[float] = None
    # Legacy signed RMSE drift retained for compatibility
    val_vs_test_rmse_drift_pct: Optional[float] = None
    # Corrected target-primary & symmetric drift + directional decomposition (F-03)
    val_vs_test_primary_drift_pct: Optional[float] = None
    val_vs_test_symmetric_drift_pct: Optional[float] = None
    test_error_degradation_pct: Optional[float] = None
    test_error_improvement_pct: Optional[float] = None
    validation_test_variance_warning: bool = False
    distribution_shift: Optional[DistributionShiftSummary] = None
    # Resource & latency telemetry
    search_time_sec: float = 0.0
    baseline_training_time_sec: float = 0.0
    optimized_training_time_sec: float = 0.0
    baseline_inference_ms_per_sample: float = 0.0
    optimized_inference_ms_per_sample: float = 0.0
    baseline_model_size_bytes: int = 0
    optimized_model_size_bytes: int = 0
    acceptance_status: OptimizationAcceptanceStatus
    acceptance_reasons: List[str] = Field(default_factory=list)


class OptimizationAcceptanceRule(BaseModel):
    """Configurable per-target optimization acceptance & guardrail policy aligned with Phase 8."""
    target_name: str
    primary_metric: str = "rmse"  # "rmse" or "mae"
    min_primary_improvement_pct: float = 0.5
    max_secondary_degradation_pct: float = 5.0
    max_cv_test_r2_gap: float = 0.15
    max_val_test_drift_pct: float = 35.0
    max_val_test_rmse_drift_pct: float = 35.0
    max_inference_ms_per_sample: float = 50.0
    max_model_size_mb: float = 100.0
    require_val_improvement: bool = True
    require_test_improvement: bool = True
    val_r2_min_floor: float = 0.0
    r2_min_floor: float = 0.45
    r2_min_strict: Optional[float] = None


class ExperimentRecord(BaseModel):
    """Auditable Phase 9 optimization experiment & reproducibility record."""
    experiment_id: str
    target_name: str
    baseline_model_id: str
    baseline_mode: str = "default"
    baseline_lineage: Dict[str, Any] = Field(default_factory=dict)
    candidate_model_id: str
    optimization_strategy: OptimizationStrategy
    run_status: OptimizationRunStatus
    started_at: str
    completed_at: str
    dataset_version: str
    dataset_fingerprint: str
    feature_schema_version: str
    split_scenario: SplitScenario
    evaluation_scenario: EvaluationScenario
    random_seed: int
    source_provenance: ProvenanceSummary
    dependency_versions: Dict[str, str] = Field(default_factory=dict)
    search_space_version: str
    search_space: Dict[str, Any]
    budget: SearchBudgetConfig
    best_params: Optional[Dict[str, Any]] = None
    effective_n_estimators: Optional[int] = None
    total_trials_attempted: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    pruned_trials: int = 0
    trials: List[TrialRecord] = Field(default_factory=list)
    cv_scores: Dict[str, Optional[float]] = Field(default_factory=dict)
    val_scores: Dict[str, Any] = Field(default_factory=dict)
    test_scores: Dict[str, Any] = Field(default_factory=dict)
    baseline_scores: Dict[str, Any] = Field(default_factory=dict)
    comparison: Optional[TargetComparisonReport] = None
    acceptance_status: OptimizationAcceptanceStatus
    acceptance_reasons: List[str] = Field(default_factory=list)
    artifact_paths: Dict[str, str] = Field(default_factory=dict)
    promoted_to_production: bool = False
    reproducibility_notes: List[str] = Field(default_factory=list)


class Phase9OptimizationSummary(BaseModel):
    """Overall Phase 9 multi-target optimization summary (no cross-target raw error aggregation)."""
    summary_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    optimization_strategy: OptimizationStrategy
    evaluation_scenario: EvaluationScenario
    split_scenario: SplitScenario
    dataset_version: str
    dataset_fingerprint: str
    provenance_summary: ProvenanceSummary
    split_validation: Optional[SplitValidationReport] = None
    target_experiments: Dict[str, ExperimentRecord] = Field(default_factory=dict)
    accepted_targets: List[str] = Field(default_factory=list)
    conditionally_accepted_targets: List[str] = Field(default_factory=list)
    rejected_targets: List[str] = Field(default_factory=list)
    insufficient_data_targets: List[str] = Field(default_factory=list)
    failed_targets: List[str] = Field(default_factory=list)
    pipeline_status: str
    limitations: List[str] = Field(default_factory=list)
