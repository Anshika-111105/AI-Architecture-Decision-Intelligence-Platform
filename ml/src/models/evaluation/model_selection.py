from __future__ import annotations

from typing import Dict, List, Optional

from ml.src.models.evaluation.config import (
    CANDIDATE_COMPLEXITY_RANK,
    CANDIDATE_EXPLAINABILITY_COMPAT,
)
from ml.src.models.evaluation.model_comparison import compute_paired_fold_comparison
from ml.src.models.evaluation.schemas import (
    CandidateAcceptanceAssessment,
    CandidateCVSummary,
    PairedComparisonClassification,
    Phase10AcceptanceStatus,
    Phase10TargetAcceptanceRule,
    SelectionOutcomeStatus,
    TargetComparisonMatrix,
    TargetSelectionDecision,
)


def select_final_model_for_target(
    matrix: TargetComparisonMatrix,
    assessments: Dict[str, CandidateAcceptanceAssessment],
    rule: Phase10TargetAcceptanceRule,
    comparable_std_multiplier: float = 0.5,
) -> TargetSelectionDecision:
    """
    Selects the final candidate model for `rule.target_name` BEFORE final test
    evaluation, jointly weighing:
      1. Mandatory & conditional acceptance status (never selecting REJECTED models)
      2. Primary CV accuracy & fold-to-fold stability
      3. Simplicity / parsimony tie-breaking when candidates lie within CV variation
      4. Inference latency & fit cost
      5. Explainability compatibility (SHAP readiness metadata only; SHAP not yet implemented)
    """
    prim = rule.primary_metric

    eligible: List[CandidateCVSummary] = [
        matrix.candidates[m]
        for m, ass in assessments.items()
        if ass.passed_mandatory_gates and m in matrix.candidates
    ]

    if not eligible:
        statuses = [a.status for a in assessments.values()]
        all_insuff = bool(statuses) and all(s == Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE for s in statuses)
        rej_summary = "; ".join(
            f"{m}: {a.failed_criteria[0] if a.failed_criteria else a.status.value}"
            for m, a in assessments.items()
        )
        return TargetSelectionDecision(
            target_name=rule.target_name,
            target_col=rule.target_col,
            unit=rule.unit,
            selection_status=(
                SelectionOutcomeStatus.INSUFFICIENT_EVIDENCE
                if all_insuff
                else SelectionOutcomeStatus.NO_ACCEPTABLE_MODEL
            ),
            selected_model=None,
            acceptance_status=(
                Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE
                if all_insuff
                else Phase10AcceptanceStatus.REJECTED
            ),
            primary_metric=prim,
            selection_justification=(
                f"No candidate model passed mandatory Phase 10 acceptance criteria for '{rule.target_name}'. "
                f"Details: {rej_summary}"
            ),
            known_limitations=[
                "Target flagged NO_ACCEPTABLE_MODEL; requires additional representative data, feature engineering, or policy review."
            ],
            final_test_status="NOT_EVALUATED",
        )

    def _score_key(c: CandidateCVSummary):
        prim_val = c.mae_stats.mean if prim == "mae" else c.rmse_stats.mean
        rank = CANDIDATE_COMPLEXITY_RANK.get(c.model_name, 99)
        return (
            float(prim_val if prim_val is not None else float("inf")),
            rank,
            c.mean_predict_ms_per_sample,
        )

    ranked = sorted(eligible, key=_score_key)
    top_cand = ranked[0]
    chosen = top_cand

    # Parsimony / simplicity preference: check if any simpler eligible candidate is statistically indistinguishable
    simplicity_note: Optional[str] = None
    top_prim = top_cand.mae_stats.mean if prim == "mae" else top_cand.rmse_stats.mean
    for alt in ranked[1:]:
        alt_rank = CANDIDATE_COMPLEXITY_RANK.get(alt.model_name, 99)
        chosen_rank = CANDIDATE_COMPLEXITY_RANK.get(chosen.model_name, 99)
        if alt_rank >= chosen_rank:
            continue

        paired = compute_paired_fold_comparison(top_cand, alt, metric_name=prim)
        alt_prim = alt.mae_stats.mean if prim == "mae" else alt.rmse_stats.mean
        if top_prim is None or alt_prim is None:
            continue

        gap = abs(float(alt_prim) - float(top_prim))
        rel_gap = (gap / abs(float(top_prim))) if abs(float(top_prim)) > 1e-9 else gap
        std_bound = comparable_std_multiplier * float(paired.std_difference or 0.0)

        within_noise = (
            paired.classification == PairedComparisonClassification.NO_MEANINGFUL_DIFFERENCE
            or (
                paired.classification == PairedComparisonClassification.SMALL_WITHIN_VARIATION
                and (gap <= std_bound or rel_gap <= 0.015)
            )
            or rel_gap <= 0.01
        )
        if within_noise and assessments[alt.model_name].status == assessments[chosen.model_name].status:
            simplicity_note = (
                f"Preferred simpler model '{alt.model_name}' (complexity rank {alt_rank}) over "
                f"'{chosen.model_name}' (rank {chosen_rank}): primary CV {prim} gap is {gap:.4f} {rule.unit} "
                f"({rel_gap * 100:.2f}%), within paired fold variation."
            )
            chosen = alt
            break

    remaining = [c for c in ranked if c.model_name != chosen.model_name]
    next_best = remaining[0] if remaining else None

    comp_next = None
    if next_best is not None:
        paired_nb = compute_paired_fold_comparison(chosen, next_best, metric_name=prim)
        comp_next = f"vs {next_best.model_name}: {paired_nb.summary}"

    chosen_ass = assessments[chosen.model_name]
    if chosen_ass.status == Phase10AcceptanceStatus.ACCEPTED:
        sel_status = SelectionOutcomeStatus.SELECTED
    elif chosen_ass.status == Phase10AcceptanceStatus.CONDITIONALLY_ACCEPTED:
        sel_status = SelectionOutcomeStatus.CONDITIONALLY_SELECTED
    else:
        sel_status = SelectionOutcomeStatus.PENDING_APPROVAL

    stability_findings: List[str] = [
        f"Completed {chosen.n_folds_completed}/{chosen.n_folds_requested} identical grouped/temporal CV folds.",
        f"CV R² mean={chosen.r2_stats.mean} (std={chosen.r2_stats.std}, range=[{chosen.r2_stats.min}, {chosen.r2_stats.max}]).",
    ]
    if chosen.weak_segment_flags:
        stability_findings.extend(chosen.weak_segment_flags)

    limitations: List[str] = list(chosen_ass.conditional_or_pending_reasons)
    if matrix.comparison_incomplete:
        limitations.extend(matrix.incomplete_reasons)
    limitations.append(
        "Explainability note: compatibility recorded (`shap_implemented_in_repo=False`; SHAP module is a later-phase dependency)."
    )

    just_parts = [
        f"Selected '{chosen.model_name}' (lowest/parsimonious {prim}: mean={chosen_ass.primary_cv_mean} {rule.unit}, "
        f"CV R²={chosen.r2_stats.mean} +/- {chosen.r2_stats.std}, predict={chosen.mean_predict_ms_per_sample:.4f} ms/sample)."
    ]
    if simplicity_note:
        just_parts.append(simplicity_note)
    if comp_next:
        just_parts.append(f"Next-best comparison ({comp_next}).")

    secondary_summary = {
        "mae_cv_mean": chosen.mae_stats.mean,
        "mae_cv_std": chosen.mae_stats.std,
        "rmse_cv_mean": chosen.rmse_stats.mean,
        "rmse_cv_std": chosen.rmse_stats.std,
        "r2_cv_mean": chosen.r2_stats.mean,
        "r2_cv_std": chosen.r2_stats.std,
        "mape_cv_mean": chosen.mape_stats.mean,
        "oof_wape_pct": chosen.oof_overall_metrics.wape_pct if chosen.oof_overall_metrics else None,
        "oof_smape_pct": chosen.oof_overall_metrics.smape_pct if chosen.oof_overall_metrics else None,
    }

    return TargetSelectionDecision(
        target_name=rule.target_name,
        target_col=rule.target_col,
        unit=rule.unit,
        selection_status=sel_status,
        selected_model=chosen.model_name,
        next_best_model=next_best.model_name if next_best else None,
        acceptance_status=chosen_ass.status,
        primary_metric=prim,
        primary_cv_mean=chosen_ass.primary_cv_mean,
        primary_cv_std=(chosen.mae_stats.std if prim == "mae" else chosen.rmse_stats.std),
        secondary_metrics_summary=secondary_summary,
        stability_findings=stability_findings,
        inference_ms_per_sample=chosen.mean_predict_ms_per_sample,
        fit_time_sec=chosen.mean_fit_time_sec,
        simplicity_rank=CANDIDATE_COMPLEXITY_RANK.get(chosen.model_name),
        explainability_compatibility=CANDIDATE_EXPLAINABILITY_COMPAT.get(
            chosen.model_name, {"shap_compatible": False, "shap_implemented_in_repo": False}
        ),
        comparison_with_next_best=comp_next,
        selection_justification=" ".join(just_parts),
        known_limitations=limitations,
        final_test_status="NOT_EVALUATED",
    )
