from ml.src.models.evaluation.config import build_default_phase10_acceptance_rules
from ml.src.models.evaluation.model_comparison import build_target_comparison_matrix
from ml.src.models.evaluation.model_selection import select_final_model_for_target
from ml.src.models.evaluation.schemas import (
    AggregateMetricStats,
    CandidateAcceptanceAssessment,
    CandidateCVSummary,
    FoldMetricRecord,
    Phase10AcceptanceStatus,
    SelectionOutcomeStatus,
)


def _cand_folds(name: str, rmses: list[float], pred_ms: float = 0.05) -> CandidateCVSummary:
    folds = [
        FoldMetricRecord(
            fold_id=i,
            model_name=name,
            status="COMPLETE",
            train_samples=50,
            val_samples=15,
            mae=v * 0.8,
            rmse=v,
            r2=0.88,
            predict_time_ms_per_sample=pred_ms,
        )
        for i, v in enumerate(rmses)
    ]
    mean_r = sum(rmses) / len(rmses)
    return CandidateCVSummary(
        target_name="latency",
        target_col="p99",
        unit="ms",
        model_name=name,
        cv_strategy="GroupKFold",
        n_folds_requested=len(rmses),
        n_folds_completed=len(rmses),
        n_folds_failed=0,
        fold_records=folds,
        mae_stats=AggregateMetricStats(mean=round(mean_r * 0.8, 4), std=0.5),
        rmse_stats=AggregateMetricStats(mean=round(mean_r, 4), std=1.5),
        r2_stats=AggregateMetricStats(mean=0.88, std=0.02),
        mean_predict_ms_per_sample=pred_ms,
    )


def test_simpler_model_preferred_within_variation_and_explainability_metadata():
    rules = build_default_phase10_acceptance_rules(practical_thresholds_team_approved=True, require_real_data_for_full_approval=False)
    rule = rules["latency"]

    # xgboost_optimized barely beats linear_regression (19.90 vs 20.00 = 0.5% diff, well within fold variation)
    c_opt = _cand_folds("xgboost_optimized", [19.9, 19.9, 19.9], pred_ms=0.25)
    c_lr = _cand_folds("linear_regression", [20.0, 20.0, 20.0], pred_ms=0.01)
    matrix = build_target_comparison_matrix(
        target_name="latency",
        target_col="p99",
        unit="ms",
        primary_metric="rmse",
        cv_strategy="GroupKFold",
        n_folds=3,
        candidates={"xgboost_optimized": c_opt, "linear_regression": c_lr},
        missing_candidates=[],
    )
    assessments = {
        "xgboost_optimized": CandidateAcceptanceAssessment(
            target_name="latency", model_name="xgboost_optimized", status=Phase10AcceptanceStatus.ACCEPTED,
            passed_mandatory_gates=True, r2_cv_mean=0.88, primary_cv_mean=19.9, mean_predict_ms_per_sample=0.25,
        ),
        "linear_regression": CandidateAcceptanceAssessment(
            target_name="latency", model_name="linear_regression", status=Phase10AcceptanceStatus.ACCEPTED,
            passed_mandatory_gates=True, r2_cv_mean=0.88, primary_cv_mean=20.0, mean_predict_ms_per_sample=0.01,
        ),
    }

    dec = select_final_model_for_target(matrix, assessments, rule)
    assert dec.selection_status == SelectionOutcomeStatus.SELECTED
    assert dec.selected_model == "linear_regression"
    assert dec.explainability_compatibility["shap_compatible"] is True
    assert dec.explainability_compatibility["shap_implemented_in_repo"] is False
    assert dec.inference_ms_per_sample == 0.01


def test_no_acceptable_model_never_forces_rejected_winner():
    rule = build_default_phase10_acceptance_rules(practical_thresholds_team_approved=True)["latency"]
    c_xgb = _cand_folds("xgboost", [20.0, 22.0, 21.0])
    matrix = build_target_comparison_matrix(
        target_name="latency",
        target_col="p99",
        unit="ms",
        primary_metric="rmse",
        cv_strategy="GroupKFold",
        n_folds=3,
        candidates={"xgboost": c_xgb},
        missing_candidates=[],
    )
    assessments = {
        "xgboost": CandidateAcceptanceAssessment(
            target_name="latency",
            model_name="xgboost",
            status=Phase10AcceptanceStatus.REJECTED,
            passed_mandatory_gates=False,
            failed_criteria=["Validation R²=-0.10 below floor 0.0"],
        )
    }
    dec = select_final_model_for_target(matrix, assessments, rule)
    assert dec.selection_status == SelectionOutcomeStatus.NO_ACCEPTABLE_MODEL
    assert dec.selected_model is None
    assert dec.final_test_status == "NOT_EVALUATED"
