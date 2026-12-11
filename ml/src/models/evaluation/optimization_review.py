from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from ml.src.models.evaluation.model_comparison import compute_paired_fold_comparison
from ml.src.models.evaluation.schemas import (
    CandidateCVSummary,
    PairedComparisonClassification,
    Phase9OptimizationReviewItem,
)
from ml.src.models.optimization.schemas import (
    OptimizationAcceptanceStatus,
    Phase9OptimizationSummary,
)

logger = logging.getLogger("ADIP_Phase10_OptReview")


def load_phase9_summary_and_experiments(
    artifact_root: str = "ml/artifacts/optimization",
) -> Optional[Phase9OptimizationSummary]:
    """Loads Phase 9 `overall_summary.json` read-only if present and valid."""
    root = Path(artifact_root)
    sum_path = root / "overall_summary.json"
    if not sum_path.exists():
        return None
    try:
        return Phase9OptimizationSummary.model_validate_json(sum_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse Phase 9 summary at %s: %s", sum_path, exc)
        return None


def extract_phase9_best_params_by_target(
    p9_summary: Optional[Phase9OptimizationSummary],
) -> Dict[str, Optional[Dict[str, object]]]:
    """Extracts tuned XGBoost hyperparameters per target from persisted Phase 9 experiments."""
    out: Dict[str, Optional[Dict[str, object]]] = {}
    if p9_summary is None:
        return out
    for tgt, rec in p9_summary.target_experiments.items():
        out[tgt] = dict(rec.best_params) if rec.best_params else None
    return out


def review_phase9_experiments(
    targets: List[str],
    p9_summary: Optional[Phase9OptimizationSummary],
    cv_candidates_by_target: Optional[Dict[str, Dict[str, CandidateCVSummary]]] = None,
) -> Dict[str, Phase9OptimizationReviewItem]:
    """
    Reviews Phase 9 optimization outcomes per target across all 7 required diagnostic
    questions without mutating Phase 9 artifacts or automatically preferring XGBoost.
    """
    reviews: Dict[str, Phase9OptimizationReviewItem] = {}

    for tgt in targets:
        rec = p9_summary.target_experiments.get(tgt) if p9_summary is not None else None
        if rec is None:
            reviews[tgt] = Phase9OptimizationReviewItem(
                target_name=tgt,
                experiment_found=False,
                review_findings=[f"No Phase 9 optimization experiment found for target '{tgt}'."],
            )
            continue

        comp = rec.comparison
        prim = comp.primary_metric if comp else "rmse"
        prim_imp = (
            (comp.mae_improvement_pct if prim == "mae" else comp.rmse_improvement_pct)
            if comp
            else None
        )
        other_imp = (
            (comp.rmse_improvement_pct if prim == "mae" else comp.mae_improvement_pct)
            if comp
            else None
        )

        # Identical-fold paired check between xgboost and xgboost_optimized (when available)
        tgt_cv = (cv_candidates_by_target or {}).get(tgt, {})
        improved_folds: Optional[bool] = None
        fold_finding = ""
        if "xgboost" in tgt_cv and "xgboost_optimized" in tgt_cv:
            paired = compute_paired_fold_comparison(
                tgt_cv["xgboost_optimized"], tgt_cv["xgboost"], metric_name=prim
            )
            improved_folds = paired.classification in (
                PairedComparisonClassification.CLEAR_IMPROVEMENT,
                PairedComparisonClassification.SMALL_WITHIN_VARIATION,
            ) and paired.wins > paired.losses
            fold_finding = f"Identical-fold paired comparison: {paired.classification.value} ({paired.summary})."

        tradeoff = bool(
            comp is not None
            and any(
                v is not None and v < -0.5
                for v in (
                    other_imp,
                    comp.wape_improvement_pct,
                    comp.smape_improvement_pct,
                )
            )
        )
        instability = bool(
            comp is not None
            and (
                comp.validation_test_variance_warning
                or (comp.cv_vs_test_r2_gap is not None and abs(comp.cv_vs_test_r2_gap) > 0.15)
            )
        )

        did_improve = bool(prim_imp is not None and prim_imp > 0.0)
        meaningful = bool(prim_imp is not None and prim_imp >= 2.0)

        # Compare latency & acceptance status to judge whether gain justifies complexity
        worth_complexity = bool(
            did_improve
            and meaningful
            and rec.acceptance_status != OptimizationAcceptanceStatus.REJECTED
            and (improved_folds is None or improved_folds)
        )
        actually_better = bool(
            did_improve
            and not (other_imp is not None and other_imp < -5.0)
            and rec.acceptance_status != OptimizationAcceptanceStatus.REJECTED
            and (improved_folds is None or improved_folds)
        )

        findings: List[str] = []
        if rec.acceptance_status == OptimizationAcceptanceStatus.REJECTED:
            findings.append(
                f"Phase 9 rejected optimized XGBoost for '{tgt}': {'; '.join(rec.acceptance_reasons)}"
            )
        else:
            findings.append(
                f"Phase 9 status '{rec.acceptance_status.value}' with primary ({prim}) improvement={prim_imp}%."
            )
        if fold_finding:
            findings.append(fold_finding)
        if tradeoff:
            findings.append(
                f"Metric trade-off observed (other_primary={other_imp}%, wape={comp.wape_improvement_pct}%, smape={comp.smape_improvement_pct}%)."
            )
        if instability:
            findings.append(
                f"Partition instability / variance noted (val_test_sym_drift={comp.val_vs_test_symmetric_drift_pct}%, cv_test_r2_gap={comp.cv_vs_test_r2_gap})."
            )

        dur = comp.search_time_sec if comp else None
        val_r2 = comp.optimized_val_metrics.r2 if comp else None
        test_r2 = comp.optimized_test_metrics.r2 if comp else None

        reviews[tgt] = Phase9OptimizationReviewItem(
            target_name=tgt,
            experiment_found=True,
            experiment_id=rec.experiment_id,
            baseline_model=rec.baseline_model_id,
            optimized_model=rec.candidate_model_id,
            optimizer_used=rec.optimization_strategy.value,
            best_params=rec.best_params,
            total_trials=rec.total_trials_attempted,
            successful_trials=rec.successful_trials,
            failed_trials=rec.failed_trials,
            pruned_trials=rec.pruned_trials,
            experiment_duration_sec=dur,
            search_space_version=rec.search_space_version,
            cv_r2=rec.cv_scores.get("cv_r2"),
            cv_rmse=rec.cv_scores.get("cv_rmse"),
            val_r2=val_r2,
            test_r2=test_r2,
            rmse_improvement_pct=comp.rmse_improvement_pct if comp else None,
            mae_improvement_pct=comp.mae_improvement_pct if comp else None,
            mape_improvement_pct=comp.mape_improvement_pct if comp else None,
            phase9_acceptance_status=rec.acceptance_status.value,
            did_optimization_improve=did_improve,
            improved_across_cv_folds=improved_folds,
            practically_meaningful_gain=meaningful,
            metric_tradeoff_detected=tradeoff,
            instability_detected=instability,
            gain_worth_complexity=worth_complexity,
            actually_better_than_baseline=actually_better,
            review_findings=findings,
        )

    return reviews
