from __future__ import annotations

import math
from typing import List, Optional, Tuple

from ml.src.models.optimization.schemas import (
    OptimizationAcceptanceRule,
    OptimizationAcceptanceStatus,
    OptimizationRunStatus,
    OptimizerSearchResult,
    TargetComparisonReport,
)


def _is_finite_number(val: Optional[float]) -> bool:
    return val is not None and math.isfinite(float(val))


def evaluate_optimization_acceptance(
    comparison: TargetComparisonReport,
    search_result: OptimizerSearchResult,
    rule: OptimizationAcceptanceRule,
) -> Tuple[OptimizationAcceptanceStatus, List[str]]:
    """
    Evaluates target-specific Phase 9 optimization acceptance using:
      - Validation & Test R² floors (strict Phase 8 R² alignment + non-finite guards)
      - Validation & Test primary metric improvements
      - Secondary guardrail degradation checks across MAE/RMSE/WAPE/SMAPE/MAPE
      - Symmetric CV-vs-Test R² gap & symmetric primary-metric Val-vs-Test drift checks
      - Inference latency & artifact size constraints
      - Search lifecycle completeness
    Never promotes automatically to production.
    """
    reasons: List[str] = []

    if search_result.status in (OptimizationRunStatus.FAILED, OptimizationRunStatus.CANCELLED):
        reasons.append(f"Optimization search ended with status '{search_result.status.value}'.")
        return OptimizationAcceptanceStatus.REJECTED, reasons

    if search_result.status == OptimizationRunStatus.INSUFFICIENT_DATA:
        reasons.append("Insufficient data for target optimization.")
        return OptimizationAcceptanceStatus.INSUFFICIENT_DATA, reasons

    opt_val_r2 = comparison.optimized_val_metrics.r2
    opt_test_r2 = comparison.optimized_test_metrics.r2

    if not _is_finite_number(opt_val_r2):
        reasons.append("Validation generalization failure: optimized validation R² is missing or non-finite.")
        return OptimizationAcceptanceStatus.REJECTED, reasons

    if not _is_finite_number(opt_test_r2):
        reasons.append("Test generalization failure: optimized test R² is missing or non-finite.")
        return OptimizationAcceptanceStatus.REJECTED, reasons

    primary_test_imp = (
        comparison.mae_improvement_pct
        if rule.primary_metric == "mae"
        else comparison.rmse_improvement_pct
    )
    secondary_name = "rmse" if rule.primary_metric == "mae" else "mae"
    secondary_test_imp = (
        comparison.rmse_improvement_pct
        if rule.primary_metric == "mae"
        else comparison.mae_improvement_pct
    )

    # Hard rejection gates
    hard_rejects: List[str] = []

    if opt_val_r2 < rule.val_r2_min_floor:
        hard_rejects.append(
            f"Validation generalization failure: optimized val R²={opt_val_r2:.4f} below validation floor {rule.val_r2_min_floor}."
        )

    if opt_test_r2 < rule.r2_min_floor:
        hard_rejects.append(
            f"Test generalization failure: optimized test R²={opt_test_r2:.4f} below conditional floor {rule.r2_min_floor}."
        )

    if rule.require_test_improvement and (not _is_finite_number(primary_test_imp) or primary_test_imp < 0.0):
        hard_rejects.append(
            f"Primary test metric '{rule.primary_metric}' did not improve over baseline "
            f"(improvement={primary_test_imp}%)."
        )

    if rule.require_val_improvement and (
        not _is_finite_number(comparison.val_primary_improvement_pct) or comparison.val_primary_improvement_pct < 0.0
    ):
        hard_rejects.append(
            f"Primary validation metric '{rule.primary_metric}' degraded vs baseline "
            f"(val_improvement={comparison.val_primary_improvement_pct}%)."
        )

    # Secondary error guardrails: prevent single-metric trade-off regressions
    secondary_checks: List[Tuple[str, Optional[float]]] = [
        (secondary_name, secondary_test_imp),
        ("wape", comparison.wape_improvement_pct),
        ("smape", comparison.smape_improvement_pct),
    ]
    regressed_secondaries: List[str] = []
    for m_name, m_imp in secondary_checks:
        if _is_finite_number(m_imp) and m_imp < 0.0:
            regressed_secondaries.append(f"{m_name}={m_imp:+.2f}%")
            if m_imp < -rule.max_secondary_degradation_pct:
                hard_rejects.append(
                    f"Secondary guardrail '{m_name}' degraded by {abs(m_imp):.2f}% "
                    f"(max allowed {rule.max_secondary_degradation_pct}%)."
                )

    if hard_rejects:
        return OptimizationAcceptanceStatus.REJECTED, hard_rejects

    # Conditional warnings (generalization below strict Phase 8 floor, multi-metric trade-off, marginal gain, or drift)
    conditional_flags: List[str] = []

    if rule.r2_min_strict is not None and opt_test_r2 < rule.r2_min_strict:
        conditional_flags.append(
            f"Optimized test R²={opt_test_r2:.4f} meets conditional floor ({rule.r2_min_floor}) "
            f"but is below strict Phase 8 threshold ({rule.r2_min_strict})."
        )

    if regressed_secondaries:
        conditional_flags.append(
            "Secondary error trade-off detected (within hard limit, requires review): "
            + ", ".join(regressed_secondaries)
            + "."
        )

    if _is_finite_number(comparison.mape_improvement_pct) and comparison.mape_improvement_pct < -rule.max_secondary_degradation_pct:
        conditional_flags.append(
            f"Defined MAPE regressed by {abs(comparison.mape_improvement_pct):.2f}% "
            f"(exceeds {rule.max_secondary_degradation_pct:.1f}% secondary tolerance)."
        )

    if primary_test_imp is not None and primary_test_imp < rule.min_primary_improvement_pct:
        conditional_flags.append(
            f"Marginal primary metric improvement ({primary_test_imp:.2f}% < min {rule.min_primary_improvement_pct:.2f}%)."
        )

    if search_result.status == OptimizationRunStatus.PARTIALLY_COMPLETED:
        conditional_flags.append(
            f"Search was only partially completed ({search_result.successful_trials}/{search_result.total_trials_attempted} trials succeeded)."
        )

    if _is_finite_number(comparison.cv_vs_test_r2_gap) and abs(comparison.cv_vs_test_r2_gap) > rule.max_cv_test_r2_gap:
        direction = "CV higher than Test" if comparison.cv_vs_test_r2_gap > 0 else "Test higher than CV (partition shift)"
        conditional_flags.append(
            f"Symmetric CV-to-Test R² gap |{comparison.cv_vs_test_r2_gap:.4f}| ({direction}) exceeds {rule.max_cv_test_r2_gap}."
        )

    drift_limit = rule.max_val_test_drift_pct
    if _is_finite_number(comparison.val_vs_test_symmetric_drift_pct):
        if comparison.val_vs_test_symmetric_drift_pct > drift_limit:
            if comparison.test_error_degradation_pct and comparison.test_error_degradation_pct > 0.0:
                conditional_flags.append(
                    f"Val-to-Test '{rule.primary_metric}' degradation ({comparison.test_error_degradation_pct:.2f}% symmetric) "
                    f"exceeds {drift_limit:.1f}% limit."
                )
            elif comparison.test_error_improvement_pct and comparison.test_error_improvement_pct > 0.0:
                conditional_flags.append(
                    f"Favorable Val-to-Test '{rule.primary_metric}' variance ({comparison.test_error_improvement_pct:.2f}% "
                    f"symmetric lower error on test than validation) exceeds {drift_limit:.1f}% stability limit."
                )
    elif _is_finite_number(comparison.val_vs_test_rmse_drift_pct) and abs(comparison.val_vs_test_rmse_drift_pct) > drift_limit:
        conditional_flags.append(
            f"Val-to-Test RMSE drift ({comparison.val_vs_test_rmse_drift_pct:.2f}%) exceeds {drift_limit:.1f}%."
        )

    if comparison.optimized_inference_ms_per_sample > rule.max_inference_ms_per_sample:
        conditional_flags.append(
            f"Inference latency ({comparison.optimized_inference_ms_per_sample:.3f} ms/sample) exceeds {rule.max_inference_ms_per_sample} ms."
        )

    opt_mb = comparison.optimized_model_size_bytes / (1024.0 * 1024.0)
    if opt_mb > rule.max_model_size_mb:
        conditional_flags.append(
            f"Serialized model size ({opt_mb:.2f} MB) exceeds {rule.max_model_size_mb:.2f} MB."
        )

    if conditional_flags:
        return OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED, conditional_flags

    reasons.append(
        f"Optimized candidate '{comparison.optimized_model_name}' improved '{rule.primary_metric}' on validation "
        f"({comparison.val_primary_improvement_pct:.2f}%) and test ({primary_test_imp:.2f}%) "
        f"and met both validation (R²={opt_val_r2:.4f} >= {rule.val_r2_min_floor}) and test "
        f"(R²={opt_test_r2:.4f} >= {rule.r2_min_strict if rule.r2_min_strict is not None else rule.r2_min_floor}) generalization floors."
    )
    return OptimizationAcceptanceStatus.ACCEPTED, reasons
