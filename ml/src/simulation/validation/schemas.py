from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    """Returns an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# 1. Simulation Assumptions Register Schemas
# =============================================================================


class AssumptionSourceType(str, Enum):
    """Classification of where a simulation parameter value originates."""
    MEASURED = "measured"
    BENCHMARK_DERIVED = "benchmark_derived"
    CONFIGURED = "configured"
    ASSUMED = "assumed"


class EvidenceStatus(str, Enum):
    """Confidence and supporting evidence level for a modeling assumption."""
    EXPERIMENTALLY_VALIDATED = "experimentally_validated"
    BENCHMARK_BACKED = "benchmark_backed"
    LITERATURE_INFORMED = "literature_informed"
    HEURISTIC = "heuristic"
    UNVERIFIED = "unverified"


class ValidationStatus(str, Enum):
    """Current validation state of an assumption."""
    VALIDATED = "validated"
    PARTIALLY_VALIDATED = "partially_validated"
    UNVALIDATED = "unvalidated"
    NEEDS_CALIBRATION = "needs_calibration"
    DEPRECATED = "deprecated"


class SimulationAssumption(BaseModel):
    """Structured record documenting a single Phase 7 simulation assumption."""
    assumption_id: str = Field(min_length=1, description="Unique identifier for the assumption")
    component_name: str = Field(min_length=1, description="Modeled component or subsystem (e.g. 'database', 'cache', 'arrival_process')")
    parameter_name: str = Field(min_length=1, description="Parameter or modeling rule name")
    description: str = Field(min_length=5, description="Clear description of what the parameter/rule governs")
    assumed_value_or_distribution: str = Field(min_length=1, description="Configured value, formula, or probability distribution")
    unit: str = Field(min_length=1, description="Physical or dimensionless unit (e.g. 'ms', 'ratio [0,1]', 'requests/sec')")
    source_of_assumption: str = Field(min_length=1, description="Specific code file, benchmark, or engineering source")
    source_type: AssumptionSourceType
    confidence_or_evidence_status: EvidenceStatus
    limitations: str = Field(min_length=1, description="Known approximations, omissions, or validity boundaries")
    validation_status: ValidationStatus
    numeric_value: Optional[float] = Field(default=None, description="Optional scalar value for range validation")
    min_valid_value: Optional[float] = Field(default=None, description="Inclusive lower physical bound")
    max_valid_value: Optional[float] = Field(default=None, description="Inclusive upper physical bound")
    supporting_evidence_refs: List[str] = Field(default_factory=list, description="Links or IDs of benchmark/experiment evidence")
    engine_version: str = Field(default="1.0.0")
    last_reviewed_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def validate_bounds_and_evidence_integrity(self) -> "SimulationAssumption":
        if (
            self.min_valid_value is not None
            and self.max_valid_value is not None
            and self.min_valid_value > self.max_valid_value
        ):
            raise ValueError(
                f"Invalid valid range for {self.assumption_id}: "
                f"min_valid_value ({self.min_valid_value}) > max_valid_value ({self.max_valid_value})."
            )

        if self.numeric_value is not None:
            if self.min_valid_value is not None and self.numeric_value < self.min_valid_value:
                raise ValueError(
                    f"Assumption {self.assumption_id} numeric_value ({self.numeric_value}) "
                    f"is below min_valid_value ({self.min_valid_value})."
                )
            if self.max_valid_value is not None and self.numeric_value > self.max_valid_value:
                raise ValueError(
                    f"Assumption {self.assumption_id} numeric_value ({self.numeric_value}) "
                    f"exceeds max_valid_value ({self.max_valid_value})."
                )

        # Prevent ungrounded claims of experimental validation
        if (
            self.confidence_or_evidence_status == EvidenceStatus.EXPERIMENTALLY_VALIDATED
            or self.validation_status == ValidationStatus.VALIDATED
        ):
            if self.source_type == AssumptionSourceType.ASSUMED:
                raise ValueError(
                    f"Assumption {self.assumption_id} has source_type='assumed' and cannot be marked experimentally validated."
                )
            if not self.supporting_evidence_refs:
                raise ValueError(
                    f"Assumption {self.assumption_id} cannot be marked validated without supporting_evidence_refs."
                )

        return self


class AssumptionsRegister(BaseModel):
    """Complete exportable Phase 7 simulation assumptions register."""
    register_version: str = "1.0.0"
    engine_version: str = "1.0.0"
    generated_at: str = Field(default_factory=utc_now_iso)
    assumptions: List[SimulationAssumption] = Field(default_factory=list)
    counts_by_source_type: Dict[str, int] = Field(default_factory=dict)
    counts_by_validation_status: Dict[str, int] = Field(default_factory=dict)
    engine_limitations: List[str] = Field(default_factory=list)


# =============================================================================
# 2. Reproducibility Schemas
# =============================================================================


class SeedStrategy(str, Enum):
    """Deterministic seed derivation strategies across replications."""
    SEQUENTIAL_OFFSET = "sequential_offset"
    SEED_SEQUENCE = "seed_sequence"


class ReproducibilityMetadata(BaseModel):
    """Complete lineage record needed to reproduce a simulation run."""
    run_id: str
    architecture_id: str
    architecture_config: Dict[str, Any]
    workload_config: Dict[str, Any]
    simulation_config: Dict[str, Any]
    duration_sec: float = Field(gt=0.0)
    replications: int = Field(ge=1)
    base_seed: int = Field(ge=0)
    replication_seeds: List[int] = Field(default_factory=list)
    seed_strategy: SeedStrategy = SeedStrategy.SEQUENTIAL_OFFSET
    engine_version: str = "1.0.0"
    config_version: str = "1.0.0"
    config_hash: str
    execution_timestamp: str = Field(default_factory=utc_now_iso)
    dependency_versions: Dict[str, str] = Field(default_factory=dict)
    data_origin: str = "simulated"
    is_simulated: bool = True


class ReproducibilityComparisonReport(BaseModel):
    """Verification result comparing two simulation runs for determinism or seed sensitivity."""
    passed: bool
    run_id_a: str
    run_id_b: str
    seed_a: int
    seed_b: int
    same_seed: bool
    same_config_hash: bool
    tolerance: float
    metric_differences: Dict[str, float] = Field(default_factory=dict)
    max_abs_diff: float = 0.0
    replication_diffs: List[Dict[str, float]] = Field(default_factory=list)
    bottleneck_match: bool = True
    notes: List[str] = Field(default_factory=list)


# =============================================================================
# 3. Sensitivity Analysis Schemas
# =============================================================================


class SensitivityParameterSpec(BaseModel):
    """Specification of a single input parameter tested in sensitivity analysis."""
    parameter_name: str
    display_name: str
    scope: str = Field(description="One of 'requirement', 'config', 'component'")
    target_component: Optional[str] = Field(default=None, description="Component ID or type when scope == 'component'")
    unit: str
    baseline_value: float
    values: List[float] = Field(min_length=1)


class MetricSensitivityPoint(BaseModel):
    """Measured output delta and normalized sensitivity coefficient at one parameter value."""
    parameter_value: float
    replication_count: int
    baseline_metric_mean: float
    changed_metric_mean: float
    changed_metric_std: float
    changed_ci_lower: float
    changed_ci_upper: float
    absolute_change: float
    percentage_change: Optional[float] = None
    percentage_change_defined: bool = True
    sensitivity_coefficient: Optional[float] = None
    sensitivity_coefficient_defined: bool = True
    undefined_reason: Optional[str] = None


class ParameterSensitivityResult(BaseModel):
    """Sensitivity profile for a single input parameter across output metrics."""
    parameter_name: str
    display_name: str
    scope: str
    target_component: Optional[str] = None
    unit: str
    baseline_value: float
    tested_values: List[float]
    replications: int
    seed_strategy: str
    metric_results: Dict[str, List[MetricSensitivityPoint]] = Field(default_factory=dict)
    max_abs_sensitivity_by_metric: Dict[str, Optional[float]] = Field(default_factory=dict)
    max_abs_pct_change_by_metric: Dict[str, Optional[float]] = Field(default_factory=dict)
    interpretation: str
    limitations: List[str] = Field(default_factory=list)


class ParameterInfluenceRank(BaseModel):
    """Ranked influence summary for a parameter on a primary metric."""
    parameter_name: str
    target_metric: str
    max_abs_percentage_change: Optional[float] = None
    max_abs_sensitivity_coefficient: Optional[float] = None


class SensitivityAnalysisReport(BaseModel):
    """Complete OAT parameter sensitivity report (JSON + Markdown exportable)."""
    report_id: str
    report_type: str = "simulation_sensitivity_analysis"
    is_validation_report: bool = True
    data_origin: str = "simulated"
    architecture_id: str
    engine_version: str = "1.0.0"
    generated_at: str = Field(default_factory=utc_now_iso)
    method: str = "one_at_a_time"
    replications: int
    seed_strategy: str
    base_seed: int
    baseline_config: Dict[str, Any]
    baseline_metrics: Dict[str, float]
    baseline_uncertainty: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    parameters_analyzed: List[str]
    results: List[ParameterSensitivityResult] = Field(default_factory=list)
    parameter_ranking: Dict[str, List[ParameterInfluenceRank]] = Field(default_factory=dict)
    calibration_recommendations: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


# =============================================================================
# 4. Simulation-to-Real Deviation Schemas
# =============================================================================


class ComparisonValidityStatus(str, Enum):
    """Overall validity classification for simulation vs. real experiment comparison."""
    VALID = "valid"
    PARTIALLY_VALID = "partially_valid"
    INVALID = "invalid"


class MetricToleranceRule(BaseModel):
    """Configurable acceptance tolerance for a single metric."""
    metric_name: str
    absolute_tolerance: Optional[float] = Field(default=None, ge=0.0)
    relative_tolerance_pct: Optional[float] = Field(default=None, ge=0.0)
    rationale: str = Field(default="Configurable domain tolerance; not a universal physical constant.")


class DeviationToleranceConfig(BaseModel):
    """Configurable deviation tolerances and condition-matching thresholds."""
    config_version: str = "1.0.0"
    numeric_match_rel_tol_pct: float = Field(default=10.0, ge=0.0, le=100.0)
    duration_match_rel_tol_pct: float = Field(default=25.0, ge=0.0, le=500.0)
    zero_denominator_epsilon: float = Field(default=1e-9, gt=0.0)
    methodology_notes: str = (
        "Tolerances are configurable per workload domain and architecture tier. "
        "Relative tolerances are avoided when real reference values are zero or near zero."
    )
    metric_tolerances: Dict[str, MetricToleranceRule] = Field(default_factory=dict)


class ConditionMatchResult(BaseModel):
    """Verification result for one architecture/workload matching condition."""
    field_name: str
    sim_value: Optional[Any] = None
    real_value: Optional[Any] = None
    matched: bool
    required: bool = True
    status: str = Field(description="'matched', 'mismatched', 'missing_in_sim', 'missing_in_real', or 'missing_in_both'")
    relative_diff_pct: Optional[float] = None
    detail: str = ""


class MetricComparisonItem(BaseModel):
    """Deviation metrics for a single comparable KPI."""
    metric_name: str
    unit_sim: Optional[str] = None
    unit_real: Optional[str] = None
    unit_compatible: bool = True
    simulated_value: float
    real_value: float
    sim_std: Optional[float] = None
    sim_ci_lower: Optional[float] = None
    sim_ci_upper: Optional[float] = None
    real_std: Optional[float] = None
    absolute_error: float
    relative_error: Optional[float] = None
    percentage_error: Optional[float] = None
    relative_error_defined: bool = True
    undefined_reason: Optional[str] = None
    within_tolerance: Optional[bool] = None
    tolerance_rule: Optional[str] = None


class DeviationComparisonReport(BaseModel):
    """Complete simulation-to-real deviation evaluation report."""
    report_id: str
    report_type: str = "simulation_to_real_deviation"
    is_validation_report: bool = True
    simulation_run_id: str
    experiment_id: str
    architecture_id: str
    workload_id: Optional[str] = None
    sim_data_origin: str = "simulated"
    real_data_origin: str
    comparison_validity: ComparisonValidityStatus
    validity_reasons: List[str] = Field(default_factory=list)
    condition_checks: List[ConditionMatchResult] = Field(default_factory=list)
    missing_matching_fields: List[str] = Field(default_factory=list)
    mismatched_conditions: List[str] = Field(default_factory=list)
    metrics_compared: List[MetricComparisonItem] = Field(default_factory=list)
    skipped_metrics: Dict[str, str] = Field(default_factory=dict)
    aggregate_mae: Optional[float] = None
    aggregate_mean_percentage_error: Optional[float] = None
    metrics_within_tolerance: int = 0
    total_comparable_metrics: int = 0
    tolerance_config: DeviationToleranceConfig
    calibration_guidance: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now_iso)


# =============================================================================
# 5. Phase 4-Compliant Simulation Data Quality Report Schema
# =============================================================================


class SimulationQualityReport(BaseModel):
    """Structured result of Phase 4 data quality and leakage checks on simulation/experiment data."""
    report_id: str
    report_type: str = "simulation_data_quality"
    is_validation_report: bool = True
    passed: bool
    record_count: int
    data_origin_valid: bool
    storage_path_valid: bool
    finite_metrics_valid: bool
    percentile_ordering_valid: bool
    rate_bounds_valid: bool
    positivity_valid: bool
    metadata_complete: bool
    leakage_group_safe: bool
    violations_by_rule: Dict[str, int] = Field(default_factory=dict)
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utc_now_iso)
