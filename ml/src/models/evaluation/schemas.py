from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary
from ml.src.models.splitting import SplitScenario, SplitValidationReport
from ml.src.models.target_evaluator import ResidualSummary, TargetRegressionMetrics


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Phase10AcceptanceStatus(str, Enum):
    """Formal Phase 10 target-specific acceptance classification."""
    ACCEPTED = "ACCEPTED"
    CONDITIONALLY_ACCEPTED = "CONDITIONALLY_ACCEPTED"
    REJECTED = "REJECTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PENDING_TEAM_APPROVAL = "PENDING_TEAM_APPROVAL"


class PairedComparisonClassification(str, Enum):
    """Outcome category for paired fold-level model comparisons."""
    CLEAR_IMPROVEMENT = "CLEAR_IMPROVEMENT"
    SMALL_WITHIN_VARIATION = "SMALL_WITHIN_VARIATION"
    NO_MEANINGFUL_DIFFERENCE = "NO_MEANINGFUL_DIFFERENCE"
    PERFORMANCE_DEGRADATION = "PERFORMANCE_DEGRADATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class SelectionOutcomeStatus(str, Enum):
    """Final per-target model selection decision."""
    SELECTED = "SELECTED"
    CONDITIONALLY_SELECTED = "CONDITIONALLY_SELECTED"
    NO_ACCEPTABLE_MODEL = "NO_ACCEPTABLE_MODEL"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class TestSetIntegrityStatus(str, Enum):
    """Scientific integrity audit state of the held-out test partition."""
    FRESH_UNTOUCHED_SINGLE_USE = "FRESH_UNTOUCHED_SINGLE_USE"
    COMPROMISED_REPEATED_EXAMINATION = "COMPROMISED_REPEATED_EXAMINATION"
    NOT_EVALUATED = "NOT_EVALUATED"


class FoldMetricRecord(BaseModel):
    """Single CV fold execution record for one candidate model on one target."""
    fold_id: int
    model_name: str
    status: str = "COMPLETE"  # "COMPLETE" | "FAILED"
    train_samples: int
    val_samples: int
    train_groups: int = 0
    val_groups: int = 0
    mae: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    wape_pct: Optional[float] = None
    smape_pct: Optional[float] = None
    mape_pct: Optional[float] = None
    mape_defined: bool = False
    fit_time_sec: float = 0.0
    predict_time_ms_per_sample: float = 0.0
    error_message: Optional[str] = None


class AggregateMetricStats(BaseModel):
    """Summary statistics across identical CV folds."""
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None


class CandidateCVSummary(BaseModel):
    """Complete identical-fold cross-validation profile for one candidate model."""
    target_name: str
    target_col: str
    unit: str
    model_name: str
    cv_strategy: str
    n_folds_requested: int
    n_folds_completed: int
    n_folds_failed: int
    incomplete_cv: bool = False
    fold_records: List[FoldMetricRecord] = Field(default_factory=list)
    mae_stats: AggregateMetricStats = Field(default_factory=AggregateMetricStats)
    rmse_stats: AggregateMetricStats = Field(default_factory=AggregateMetricStats)
    r2_stats: AggregateMetricStats = Field(default_factory=AggregateMetricStats)
    mape_stats: AggregateMetricStats = Field(default_factory=AggregateMetricStats)
    mean_fit_time_sec: float = 0.0
    mean_predict_ms_per_sample: float = 0.0
    oof_residual_summary: Optional[ResidualSummary] = None
    oof_overall_metrics: Optional[TargetRegressionMetrics] = None
    source_oof_metrics: Dict[str, TargetRegressionMetrics] = Field(default_factory=dict)
    weak_segment_flags: List[str] = Field(default_factory=list)
    segment_metrics: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class PairedFoldComparison(BaseModel):
    """Paired fold-level comparison between a candidate model and a reference model."""
    target_name: str
    metric_name: str
    unit: str
    candidate_model: str
    reference_model: str
    n_paired_folds: int
    per_fold_differences: List[float] = Field(default_factory=list)  # positive => candidate improves error
    mean_difference: Optional[float] = None
    std_difference: Optional[float] = None
    wins: int = 0
    losses: int = 0
    ties: int = 0
    p_value_exploratory: Optional[float] = None
    statistical_caveat: str
    classification: PairedComparisonClassification
    summary: str


class TargetComparisonMatrix(BaseModel):
    """Target-scoped comparison of all candidates evaluated on identical CV folds."""
    target_name: str
    target_col: str
    unit: str
    primary_metric: str
    cv_strategy: str
    n_folds: int
    comparison_incomplete: bool = False
    incomplete_reasons: List[str] = Field(default_factory=list)
    candidates: Dict[str, CandidateCVSummary] = Field(default_factory=dict)
    missing_candidates: List[str] = Field(default_factory=list)
    paired_comparisons: List[PairedFoldComparison] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class Phase9OptimizationReviewItem(BaseModel):
    """Structured review of Phase 9 hyperparameter tuning for a single target."""
    target_name: str
    experiment_found: bool = False
    experiment_id: Optional[str] = None
    baseline_model: Optional[str] = None
    optimized_model: Optional[str] = None
    optimizer_used: Optional[str] = None
    best_params: Optional[Dict[str, Any]] = None
    total_trials: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    pruned_trials: int = 0
    experiment_duration_sec: Optional[float] = None
    search_space_version: Optional[str] = None
    cv_r2: Optional[float] = None
    cv_rmse: Optional[float] = None
    val_r2: Optional[float] = None
    test_r2: Optional[float] = None
    rmse_improvement_pct: Optional[float] = None
    mae_improvement_pct: Optional[float] = None
    mape_improvement_pct: Optional[float] = None
    phase9_acceptance_status: Optional[str] = None
    did_optimization_improve: Optional[bool] = None
    improved_across_cv_folds: Optional[bool] = None
    practically_meaningful_gain: Optional[bool] = None
    metric_tradeoff_detected: bool = False
    instability_detected: bool = False
    gain_worth_complexity: Optional[bool] = None
    actually_better_than_baseline: Optional[bool] = None
    review_findings: List[str] = Field(default_factory=list)


class Phase10TargetAcceptanceRule(BaseModel):
    """Frozen pre-test target-specific Phase 10 acceptance policy."""
    policy_version: str = "1.0.0"
    target_name: str
    target_col: str
    unit: str
    primary_metric: str = "rmse"
    min_r2_cv: float = 0.70
    min_r2_conditional: float = 0.35
    min_val_r2_floor: float = 0.0
    max_mae_practical: Optional[float] = None
    max_rmse_practical: Optional[float] = None
    max_wape_pct: Optional[float] = None
    max_cv_r2_std: float = 0.15
    max_cv_val_r2_gap: float = 0.20
    max_secondary_degradation_pct: float = 5.0
    max_inference_ms_per_sample: Optional[float] = None
    require_real_data_for_full_approval: bool = True
    practical_thresholds_team_approved: bool = False
    threshold_provenance: Dict[str, str] = Field(default_factory=dict)


class CandidateAcceptanceAssessment(BaseModel):
    """Per-candidate outcome against frozen Phase 10 acceptance criteria."""
    target_name: str
    model_name: str
    status: Phase10AcceptanceStatus
    passed_mandatory_gates: bool = False
    r2_cv_mean: Optional[float] = None
    r2_cv_std: Optional[float] = None
    val_r2: Optional[float] = None
    primary_cv_mean: Optional[float] = None
    mean_predict_ms_per_sample: float = 0.0
    weak_segment_warnings: List[str] = Field(default_factory=list)
    failed_criteria: List[str] = Field(default_factory=list)
    conditional_or_pending_reasons: List[str] = Field(default_factory=list)


class TargetSelectionDecision(BaseModel):
    """Final Phase 10 model selection record for one prediction target."""
    target_name: str
    target_col: str
    unit: str
    selection_status: SelectionOutcomeStatus
    selected_model: Optional[str] = None
    next_best_model: Optional[str] = None
    acceptance_status: Phase10AcceptanceStatus
    primary_metric: str
    primary_cv_mean: Optional[float] = None
    primary_cv_std: Optional[float] = None
    secondary_metrics_summary: Dict[str, Any] = Field(default_factory=dict)
    stability_findings: List[str] = Field(default_factory=list)
    inference_ms_per_sample: Optional[float] = None
    fit_time_sec: Optional[float] = None
    simplicity_rank: Optional[int] = None
    explainability_compatibility: Dict[str, Any] = Field(default_factory=dict)
    comparison_with_next_best: Optional[str] = None
    selection_justification: str
    known_limitations: List[str] = Field(default_factory=list)
    final_test_status: str = "NOT_EVALUATED"  # "EVALUATED_SINGLE_USE" | "REFERENCE_ONLY_COMPROMISED" | "NOT_EVALUATED"
    final_test_metrics: Optional[TargetRegressionMetrics] = None
    final_test_residuals: Optional[ResidualSummary] = None
    final_source_test_metrics: Dict[str, TargetRegressionMetrics] = Field(default_factory=dict)


class TestSetIntegrityAudit(BaseModel):
    """Audit verifying whether the test partition has remained unexamined prior to Phase 10 selection."""
    status: TestSetIntegrityStatus
    dataset_fingerprint: str
    prior_phase8_or_9_references_found: int = 0
    prior_referencing_experiments: List[str] = Field(default_factory=list)
    can_carve_independent_holdout: bool = False
    independent_final_test_status: str
    findings: List[str] = Field(default_factory=list)


class ReproducibilityRecord(BaseModel):
    """Complete lineage record guaranteeing deterministic Phase 10 evaluation replay."""
    evaluation_run_id: str
    executed_at: str = Field(default_factory=utc_now_iso)
    dataset_version: str
    dataset_fingerprint: str
    feature_schema_version: str
    encoder_version: str
    model_candidate_versions: Dict[str, str] = Field(default_factory=dict)
    model_artifact_identities: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    random_seed: int
    split_scenario: SplitScenario
    evaluation_scenario: EvaluationScenario
    cv_config: Dict[str, Any] = Field(default_factory=dict)
    fold_identifiers: List[int] = Field(default_factory=list)
    grouping_config: Dict[str, Any] = Field(default_factory=dict)
    acceptance_policy_version: str = "1.0.0"
    selection_policy_version: str = "1.0.0"
    software_versions: Dict[str, str] = Field(default_factory=dict)
    mlflow_status: Dict[str, Any] = Field(default_factory=dict)
    source_provenance: ProvenanceSummary
    reproducibility_notes: List[str] = Field(default_factory=list)


class Phase10EvaluationReport(BaseModel):
    """End-to-end Phase 10 Model Evaluation, Selection, Acceptance & Reproducibility bundle."""
    report_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    evaluation_scenario: EvaluationScenario
    split_scenario: SplitScenario
    test_integrity_audit: TestSetIntegrityAudit
    provenance_summary: ProvenanceSummary
    split_validation: Optional[SplitValidationReport] = None
    anshika_dependency_status: Dict[str, Any] = Field(default_factory=dict)
    comparison_matrices: Dict[str, TargetComparisonMatrix] = Field(default_factory=dict)
    optimization_reviews: Dict[str, Phase9OptimizationReviewItem] = Field(default_factory=dict)
    acceptance_rules: Dict[str, Phase10TargetAcceptanceRule] = Field(default_factory=dict)
    candidate_assessments: Dict[str, Dict[str, CandidateAcceptanceAssessment]] = Field(default_factory=dict)
    selection_decisions: Dict[str, TargetSelectionDecision] = Field(default_factory=dict)
    reproducibility: Optional[ReproducibilityRecord] = None
    pipeline_status: str = "COMPLETED"
    limitations: List[str] = Field(default_factory=list)
