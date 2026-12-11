from ml.src.models.evaluation.acceptance import evaluate_candidate_acceptance
from ml.src.models.evaluation.config import build_default_phase10_acceptance_rules
from ml.src.models.evaluation.schemas import (
    AggregateMetricStats,
    CandidateCVSummary,
    Phase10AcceptanceStatus,
    Phase9OptimizationReviewItem,
)
from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary


def _prov(real_possible: bool = False) -> ProvenanceSummary:
    return ProvenanceSummary(
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        real_world_validation_possible=real_possible,
        domain_claim_scope="real_world_validated" if real_possible else "simulation_domain_only",
    )


def _cand_summary(
    target: str = "latency",
    r2_mean: float = 0.85,
    r2_std: float = 0.03,
    rmse_mean: float = 20.0,
    mae_mean: float = 15.0,
    incomplete: bool = False,
    weak_flags: list[str] | None = None,
) -> CandidateCVSummary:
    return CandidateCVSummary(
        target_name=target,
        target_col="p99",
        unit="ms",
        model_name="gradient_boosting",
        cv_strategy="GroupKFold",
        n_folds_requested=3,
        n_folds_completed=2 if incomplete else 3,
        n_folds_failed=1 if incomplete else 0,
        incomplete_cv=incomplete,
        mae_stats=AggregateMetricStats(mean=mae_mean, std=1.0),
        rmse_stats=AggregateMetricStats(mean=rmse_mean, std=2.0),
        r2_stats=AggregateMetricStats(mean=r2_mean, std=r2_std),
        mean_predict_ms_per_sample=0.05,
        weak_segment_flags=weak_flags or [],
    )


def test_pending_team_approval_and_strict_rejection_and_weak_segments():
    # Default config without team sign-off on practical unit limits -> PENDING_TEAM_APPROVAL
    pending_rules = build_default_phase10_acceptance_rules(practical_thresholds_team_approved=False)
    ass_pend = evaluate_candidate_acceptance(
        _cand_summary(r2_mean=0.88),
        pending_rules["latency"],
        _prov(real_possible=False),
        val_r2=0.82,
    )
    assert ass_pend.status == Phase10AcceptanceStatus.PENDING_TEAM_APPROVAL
    assert ass_pend.passed_mandatory_gates is True

    # Negative validation R² MUST still be REJECTED even when CV R² is strong (F-01 preserved)
    ass_neg_val = evaluate_candidate_acceptance(
        _cand_summary(r2_mean=0.88),
        pending_rules["latency"],
        _prov(real_possible=False),
        val_r2=-0.05,
    )
    assert ass_neg_val.status == Phase10AcceptanceStatus.REJECTED
    assert ass_neg_val.passed_mandatory_gates is False

    # Incomplete CV -> INSUFFICIENT_EVIDENCE
    ass_inc = evaluate_candidate_acceptance(
        _cand_summary(incomplete=True),
        pending_rules["latency"],
        _prov(real_possible=False),
    )
    assert ass_inc.status == Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE

    # Team-approved rules: simulation-only / weak-segment -> CONDITIONALLY_ACCEPTED; practical breach -> REJECTED; real+clean -> ACCEPTED
    approved_rules = build_default_phase10_acceptance_rules(
        practical_thresholds_team_approved=True,
        team_practical_limits={"latency": {"max_mae_practical": 25.0, "max_rmse_practical": 40.0, "max_inference_ms_per_sample": 10.0}},
        require_real_data_for_full_approval=True,
    )
    ass_cond = evaluate_candidate_acceptance(
        _cand_summary(r2_mean=0.88, rmse_mean=20.0, mae_mean=15.0, weak_flags=["Weak segment monolith"]),
        approved_rules["latency"],
        _prov(real_possible=True),
        val_r2=0.85,
    )
    assert ass_cond.status == Phase10AcceptanceStatus.CONDITIONALLY_ACCEPTED
    assert any("Weak segment" in r for r in ass_cond.conditional_or_pending_reasons)

    ass_prac_fail = evaluate_candidate_acceptance(
        _cand_summary(r2_mean=0.88, rmse_mean=65.0, mae_mean=15.0),
        approved_rules["latency"],
        _prov(real_possible=True),
        val_r2=0.85,
    )
    assert ass_prac_fail.status == Phase10AcceptanceStatus.REJECTED

    ass_full = evaluate_candidate_acceptance(
        _cand_summary(r2_mean=0.88, rmse_mean=20.0, mae_mean=15.0),
        approved_rules["latency"],
        _prov(real_possible=True),
        val_r2=0.85,
    )
    assert ass_full.status == Phase10AcceptanceStatus.ACCEPTED

    # Phase 9 rejected xgboost_optimized cannot pass mandatory Phase 10 gate
    xgb_opt_cand = _cand_summary(r2_mean=0.88).model_copy(update={"model_name": "xgboost_optimized"})
    p9_rej = Phase9OptimizationReviewItem(target_name="latency", experiment_found=True, phase9_acceptance_status="REJECTED")
    ass_p9_rej = evaluate_candidate_acceptance(
        xgb_opt_cand, approved_rules["latency"], _prov(real_possible=True), val_r2=0.85, p9_review=p9_rej
    )
    assert ass_p9_rej.status == Phase10AcceptanceStatus.REJECTED
