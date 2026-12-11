from ml.src.models.evaluation.model_comparison import (
    build_target_comparison_matrix,
    compute_paired_fold_comparison,
)
from ml.src.models.evaluation.schemas import (
    AggregateMetricStats,
    CandidateCVSummary,
    FoldMetricRecord,
    PairedComparisonClassification,
)


def _cand(name: str, rmses: list[float], fail_fold: int | None = None) -> CandidateCVSummary:
    folds = []
    for i, val in enumerate(rmses):
        if fail_fold is not None and i == fail_fold:
            folds.append(FoldMetricRecord(fold_id=i, model_name=name, status="FAILED", train_samples=40, val_samples=10))
        else:
            folds.append(
                FoldMetricRecord(
                    fold_id=i,
                    model_name=name,
                    status="COMPLETE",
                    train_samples=40,
                    val_samples=10,
                    mae=val * 0.8,
                    rmse=val,
                    r2=0.85,
                )
            )
    complete = [f for f in folds if f.status == "COMPLETE"]
    vals = [f.rmse for f in complete]
    mean_v = sum(vals) / len(vals) if vals else None
    return CandidateCVSummary(
        target_name="latency",
        target_col="p99",
        unit="ms",
        model_name=name,
        cv_strategy="GroupKFold",
        n_folds_requested=len(rmses),
        n_folds_completed=len(complete),
        n_folds_failed=len(folds) - len(complete),
        incomplete_cv=fail_fold is not None,
        fold_records=folds,
        rmse_stats=AggregateMetricStats(mean=mean_v, std=1.0),
        mae_stats=AggregateMetricStats(mean=(mean_v * 0.8 if mean_v else None), std=0.8),
        r2_stats=AggregateMetricStats(mean=0.85, std=0.02),
    )


def test_paired_fold_comparisons_classify_improvement_noise_degradation_and_incomplete():
    ref = _cand("xgboost", [20.0, 22.0, 21.0, 23.0])

    # Clear consistent improvement across all 4 folds
    clear_imp = _cand("xgboost_optimized", [14.0, 15.0, 14.5, 16.0])
    pc_clear = compute_paired_fold_comparison(clear_imp, ref, metric_name="rmse")
    assert pc_clear.classification == PairedComparisonClassification.CLEAR_IMPROVEMENT
    assert pc_clear.wins == 4 and pc_clear.losses == 0
    assert "not independent" in pc_clear.statistical_caveat.lower()

    # Small gain overwhelmed by fold-to-fold swings
    noisy = _cand("gradient_boosting", [16.0, 25.0, 19.0, 24.5])
    pc_noise = compute_paired_fold_comparison(noisy, ref, metric_name="rmse")
    assert pc_noise.classification in (
        PairedComparisonClassification.SMALL_WITHIN_VARIATION,
        PairedComparisonClassification.NO_MEANINGFUL_DIFFERENCE,
    )

    # Consistent performance degradation
    worse = _cand("linear_regression", [30.0, 32.0, 29.0, 35.0])
    pc_bad = compute_paired_fold_comparison(worse, ref, metric_name="rmse")
    assert pc_bad.classification == PairedComparisonClassification.PERFORMANCE_DEGRADATION

    # Incomplete CV flagged INSUFFICIENT_EVIDENCE
    inc = _cand("random_forest", [15.0, 16.0, 15.0, 16.0], fail_fold=1)
    pc_inc = compute_paired_fold_comparison(inc, ref, metric_name="rmse")
    assert pc_inc.classification == PairedComparisonClassification.INSUFFICIENT_EVIDENCE

    matrix = build_target_comparison_matrix(
        target_name="latency",
        target_col="p99",
        unit="ms",
        primary_metric="rmse",
        cv_strategy="GroupKFold",
        n_folds=4,
        candidates={"xgboost": ref, "xgboost_optimized": clear_imp, "random_forest": inc},
        missing_candidates=["catboost_stub"],
    )
    assert matrix.comparison_incomplete is True
    assert len(matrix.incomplete_reasons) == 2
