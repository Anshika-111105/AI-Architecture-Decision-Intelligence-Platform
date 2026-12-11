from __future__ import annotations

import math
from typing import Dict, List, Optional

from ml.src.models.evaluation.schemas import (
    CandidateAcceptanceAssessment,
    CandidateCVSummary,
    Phase10AcceptanceStatus,
    Phase10TargetAcceptanceRule,
    Phase9OptimizationReviewItem,
)
from ml.src.models.provenance import ProvenanceSummary


def _finite(val: Optional[float]) -> bool:
    return val is not None and math.isfinite(float(val))


def evaluate_candidate_acceptance(
    candidate: CandidateCVSummary,
    rule: Phase10TargetAcceptanceRule,
    provenance: ProvenanceSummary,
    val_r2: Optional[float] = None,
    p9_review: Optional[Phase9OptimizationReviewItem] = None,
    naive_cv_rmse: Optional[float] = None,
) -> CandidateAcceptanceAssessment:
    """
    Evaluates one candidate model against frozen Phase 10 target-specific criteria BEFORE
    final test inspection. Enforces R², validation R², CV stability, weak-segment,
    practical unit error, real-evidence, and team-approval gates cleanly.
    """
    r2_mean = candidate.r2_stats.mean
    r2_std = candidate.r2_stats.std
    prim_mean = candidate.mae_stats.mean if rule.primary_metric == "mae" else candidate.rmse_stats.mean
    rmse_mean = candidate.rmse_stats.mean
    mae_mean = candidate.mae_stats.mean
    wape_mean = candidate.oof_overall_metrics.wape_pct if candidate.oof_overall_metrics else None

    failed: List[str] = []
    pending_or_cond: List[str] = []

    # 1. Incomplete CV or undefined generalization -> INSUFFICIENT_EVIDENCE
    if candidate.incomplete_cv or candidate.n_folds_completed == 0 or not _finite(r2_mean) or not _finite(prim_mean):
        failed.append(
            f"Incomplete CV ({candidate.n_folds_completed}/{candidate.n_folds_requested} completed folds) or undefined metrics."
        )
        return CandidateAcceptanceAssessment(
            target_name=rule.target_name,
            model_name=candidate.model_name,
            status=Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE,
            passed_mandatory_gates=False,
            r2_cv_mean=r2_mean,
            r2_cv_std=r2_std,
            val_r2=val_r2,
            primary_cv_mean=prim_mean,
            mean_predict_ms_per_sample=candidate.mean_predict_ms_per_sample,
            weak_segment_warnings=list(candidate.weak_segment_flags),
            failed_criteria=failed,
        )

    # 2. Mandatory technical & generalization failure gates -> REJECTED
    if r2_mean < rule.min_r2_conditional:
        failed.append(
            f"CV mean R²={r2_mean:.4f} falls below mandatory conditional floor {rule.min_r2_conditional}."
        )

    if naive_cv_rmse is not None and _finite(rmse_mean) and rmse_mean >= naive_cv_rmse:
        failed.append(
            f"Candidate CV RMSE ({rmse_mean:.4f} {rule.unit}) does not beat naive_mean baseline ({naive_cv_rmse:.4f})."
        )

    effective_val_r2 = val_r2
    if effective_val_r2 is None and candidate.model_name == "xgboost_optimized" and p9_review is not None:
        effective_val_r2 = p9_review.val_r2

    if effective_val_r2 is not None:
        if not _finite(effective_val_r2) or effective_val_r2 < rule.min_val_r2_floor:
            failed.append(
                f"Validation R²={effective_val_r2} violates validation floor {rule.min_val_r2_floor}."
            )

    if (
        candidate.model_name == "xgboost_optimized"
        and p9_review is not None
        and p9_review.experiment_found
        and p9_review.phase9_acceptance_status == "REJECTED"
    ):
        failed.append("Candidate failed mandatory Phase 9 optimization acceptance gates.")

    # Practical team-approved unit thresholds (only enforced strictly when team-approved)
    if rule.practical_thresholds_team_approved:
        if rule.max_mae_practical is not None and _finite(mae_mean) and mae_mean > rule.max_mae_practical:
            failed.append(
                f"CV MAE={mae_mean:.4f} {rule.unit} exceeds team-approved practical limit {rule.max_mae_practical} {rule.unit}."
            )
        if rule.max_rmse_practical is not None and _finite(rmse_mean) and rmse_mean > rule.max_rmse_practical:
            failed.append(
                f"CV RMSE={rmse_mean:.4f} {rule.unit} exceeds team-approved practical limit {rule.max_rmse_practical} {rule.unit}."
            )
        if rule.max_wape_pct is not None and _finite(wape_mean) and wape_mean > rule.max_wape_pct:
            failed.append(
                f"OOF WAPE={wape_mean:.2f}% exceeds practical limit {rule.max_wape_pct}%."
            )

    if failed:
        return CandidateAcceptanceAssessment(
            target_name=rule.target_name,
            model_name=candidate.model_name,
            status=Phase10AcceptanceStatus.REJECTED,
            passed_mandatory_gates=False,
            r2_cv_mean=r2_mean,
            r2_cv_std=r2_std,
            val_r2=effective_val_r2,
            primary_cv_mean=prim_mean,
            mean_predict_ms_per_sample=candidate.mean_predict_ms_per_sample,
            weak_segment_warnings=list(candidate.weak_segment_flags),
            failed_criteria=failed,
        )

    # 3. Missing team sign-off on practical limits -> PENDING_TEAM_APPROVAL
    if not rule.practical_thresholds_team_approved:
        unapproved = [k for k, v in rule.threshold_provenance.items() if v == "pending_team_approval"]
        pending_or_cond.append(
            f"Team approval pending for practical unit / interactive latency thresholds: {unapproved}."
        )
        if r2_mean < rule.min_r2_cv:
            pending_or_cond.append(
                f"CV mean R²={r2_mean:.4f} meets conditional floor ({rule.min_r2_conditional}) "
                f"but is below strict threshold ({rule.min_r2_cv})."
            )
        if candidate.weak_segment_flags:
            pending_or_cond.extend(candidate.weak_segment_flags)
        return CandidateAcceptanceAssessment(
            target_name=rule.target_name,
            model_name=candidate.model_name,
            status=Phase10AcceptanceStatus.PENDING_TEAM_APPROVAL,
            passed_mandatory_gates=True,
            r2_cv_mean=r2_mean,
            r2_cv_std=r2_std,
            val_r2=effective_val_r2,
            primary_cv_mean=prim_mean,
            mean_predict_ms_per_sample=candidate.mean_predict_ms_per_sample,
            weak_segment_warnings=list(candidate.weak_segment_flags),
            conditional_or_pending_reasons=pending_or_cond,
        )

    # 4. Conditional acceptance checks (strict R², fold stability, weak segments, inference latency, real data)
    if r2_mean < rule.min_r2_cv:
        pending_or_cond.append(
            f"CV mean R²={r2_mean:.4f} is below strict R² target ({rule.min_r2_cv})."
        )
    if _finite(r2_std) and r2_std > rule.max_cv_r2_std:
        pending_or_cond.append(
            f"CV R² fold std ({r2_std:.4f}) exceeds stability limit ({rule.max_cv_r2_std})."
        )
    if effective_val_r2 is not None and _finite(r2_mean) and abs(r2_mean - effective_val_r2) > rule.max_cv_val_r2_gap:
        pending_or_cond.append(
            f"CV-to-Validation R² gap |{r2_mean - effective_val_r2:.4f}| exceeds {rule.max_cv_val_r2_gap}."
        )
    if rule.max_inference_ms_per_sample is not None and candidate.mean_predict_ms_per_sample > rule.max_inference_ms_per_sample:
        pending_or_cond.append(
            f"Mean inference time ({candidate.mean_predict_ms_per_sample:.4f} ms/sample) exceeds {rule.max_inference_ms_per_sample} ms."
        )
    if candidate.weak_segment_flags:
        pending_or_cond.extend(candidate.weak_segment_flags)
    if rule.require_real_data_for_full_approval and not provenance.real_world_validation_possible:
        pending_or_cond.append(
            "Controlled experiment (Type B real) measurements unavailable; simulation-domain evidence only."
        )

    if pending_or_cond:
        return CandidateAcceptanceAssessment(
            target_name=rule.target_name,
            model_name=candidate.model_name,
            status=Phase10AcceptanceStatus.CONDITIONALLY_ACCEPTED,
            passed_mandatory_gates=True,
            r2_cv_mean=r2_mean,
            r2_cv_std=r2_std,
            val_r2=effective_val_r2,
            primary_cv_mean=prim_mean,
            mean_predict_ms_per_sample=candidate.mean_predict_ms_per_sample,
            weak_segment_warnings=list(candidate.weak_segment_flags),
            conditional_or_pending_reasons=pending_or_cond,
        )

    return CandidateAcceptanceAssessment(
        target_name=rule.target_name,
        model_name=candidate.model_name,
        status=Phase10AcceptanceStatus.ACCEPTED,
        passed_mandatory_gates=True,
        r2_cv_mean=r2_mean,
        r2_cv_std=r2_std,
        val_r2=effective_val_r2,
        primary_cv_mean=prim_mean,
        mean_predict_ms_per_sample=candidate.mean_predict_ms_per_sample,
        weak_segment_warnings=[],
        conditional_or_pending_reasons=["Passed all strict accuracy, stability, practical unit, and provenance checks."],
    )
