from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.stats import ttest_rel

from ml.src.models.evaluation.schemas import (
    CandidateCVSummary,
    PairedComparisonClassification,
    PairedFoldComparison,
    TargetComparisonMatrix,
)


def compute_paired_fold_comparison(
    candidate: CandidateCVSummary,
    reference: CandidateCVSummary,
    metric_name: str = "rmse",
) -> PairedFoldComparison:
    """
    Compares `candidate` vs `reference` across identical completed CV folds.
    Positive difference = `reference_error - candidate_error > 0` (candidate improved).
    Explicitly warns about CV fold dependence and insufficient fold count.
    """
    cand_folds = {f.fold_id: f for f in candidate.fold_records if f.status == "COMPLETE"}
    ref_folds = {f.fold_id: f for f in reference.fold_records if f.status == "COMPLETE"}
    shared_ids = sorted(set(cand_folds.keys()) & set(ref_folds.keys()))

    diffs: List[float] = []
    wins = losses = ties = 0
    for fid in shared_ids:
        c_val = getattr(cand_folds[fid], metric_name, None)
        r_val = getattr(ref_folds[fid], metric_name, None)
        if c_val is None or r_val is None:
            continue
        diff = float(r_val) - float(c_val)  # positive means candidate reduced error
        diffs.append(round(diff, 4))
        if abs(diff) <= 1e-9:
            ties += 1
        elif diff > 0:
            wins += 1
        else:
            losses += 1

    caveat = (
        f"Paired CV folds (n={len(diffs)}) share overlapping training observations and are NOT independent; "
        "hypothesis statistics are exploratory only and do not establish real-world superiority."
    )

    if len(diffs) < 2 or candidate.incomplete_cv or reference.incomplete_cv:
        return PairedFoldComparison(
            target_name=candidate.target_name,
            metric_name=metric_name,
            unit=candidate.unit,
            candidate_model=candidate.model_name,
            reference_model=reference.model_name,
            n_paired_folds=len(diffs),
            per_fold_differences=diffs,
            statistical_caveat=caveat,
            classification=PairedComparisonClassification.INSUFFICIENT_EVIDENCE,
            summary=(
                f"Insufficient paired complete folds (n={len(diffs)}, incomplete={candidate.incomplete_cv or reference.incomplete_cv}) "
                f"to compare {candidate.model_name} vs {reference.model_name}."
            ),
        )

    arr = np.asarray(diffs, dtype=np.float64)
    mean_diff = float(np.mean(arr))
    std_diff = float(np.std(arr, ddof=1))

    p_val: Optional[float] = None
    if len(arr) >= 3 and std_diff > 1e-12:
        try:
            _, raw_p = ttest_rel(arr, np.zeros_like(arr))
            if np.isfinite(raw_p):
                p_val = round(float(raw_p), 6)
        except Exception:
            p_val = None

    rel_tol = max(1e-6, 0.005 * abs(float(getattr(reference, f"{metric_name}_stats").mean or 1.0)))
    if mean_diff < -rel_tol and losses >= wins:
        cls = PairedComparisonClassification.PERFORMANCE_DEGRADATION
        desc = (
            f"{candidate.model_name} degraded {metric_name} vs {reference.model_name} by mean "
            f"{mean_diff:+.4f} {candidate.unit} (losses={losses}/{len(diffs)} folds)."
        )
    elif abs(mean_diff) <= rel_tol or (wins == losses):
        cls = PairedComparisonClassification.NO_MEANINGFUL_DIFFERENCE
        desc = (
            f"No meaningful difference between {candidate.model_name} and {reference.model_name} on {metric_name} "
            f"(mean_diff={mean_diff:+.4f}, std={std_diff:.4f}, wins={wins}, losses={losses})."
        )
    elif mean_diff > 0 and (wins == len(diffs) or mean_diff > std_diff):
        cls = PairedComparisonClassification.CLEAR_IMPROVEMENT
        desc = (
            f"{candidate.model_name} showed consistent {metric_name} improvement over {reference.model_name}: "
            f"mean={mean_diff:+.4f} +/- {std_diff:.4f} {candidate.unit} across {wins}/{len(diffs)} folds."
        )
    elif mean_diff > 0:
        cls = PairedComparisonClassification.SMALL_WITHIN_VARIATION
        desc = (
            f"{candidate.model_name} improved average {metric_name} over {reference.model_name} "
            f"({mean_diff:+.4f} {candidate.unit}), but within fold-to-fold std ({std_diff:.4f})."
        )
    else:
        cls = PairedComparisonClassification.PERFORMANCE_DEGRADATION
        desc = (
            f"{candidate.model_name} underperformed {reference.model_name} on {metric_name} "
            f"(mean_diff={mean_diff:+.4f}, std={std_diff:.4f})."
        )

    return PairedFoldComparison(
        target_name=candidate.target_name,
        metric_name=metric_name,
        unit=candidate.unit,
        candidate_model=candidate.model_name,
        reference_model=reference.model_name,
        n_paired_folds=len(diffs),
        per_fold_differences=diffs,
        mean_difference=round(mean_diff, 4),
        std_difference=round(std_diff, 4),
        wins=wins,
        losses=losses,
        ties=ties,
        p_value_exploratory=p_val,
        statistical_caveat=caveat,
        classification=cls,
        summary=desc,
    )


def build_target_comparison_matrix(
    target_name: str,
    target_col: str,
    unit: str,
    primary_metric: str,
    cv_strategy: str,
    n_folds: int,
    candidates: Dict[str, CandidateCVSummary],
    missing_candidates: List[str],
) -> TargetComparisonMatrix:
    """Builds the target-specific comparison table and paired fold comparisons."""
    incomplete_reasons: List[str] = []
    for m_name, c in candidates.items():
        if c.incomplete_cv:
            incomplete_reasons.append(
                f"Candidate '{m_name}' failed {c.n_folds_failed}/{c.n_folds_requested} CV fold(s)."
            )
    if missing_candidates:
        incomplete_reasons.append(f"Unavailable candidate artifact(s): {missing_candidates}.")

    # Build pairwise comparisons against XGBoost baseline (and against linear_regression for complexity check)
    paired: List[PairedFoldComparison] = []
    ref_model = "xgboost" if "xgboost" in candidates else next(iter(candidates.keys()), None)
    if ref_model:
        ref_summary = candidates[ref_model]
        for m_name, cand_summary in candidates.items():
            if m_name == ref_model:
                continue
            paired.append(compute_paired_fold_comparison(cand_summary, ref_summary, metric_name=primary_metric))

    notes: List[str] = []
    if n_folds < 5:
        notes.append(
            f"CV uses k={n_folds} grouped folds; paired p-values have low statistical power and are informational only."
        )
    if len(candidates) > 2:
        notes.append(
            f"Comparing {len(candidates)} candidate models introduces multiple-comparison variance; fold consistency and simplicity tie-breaking are prioritized."
        )

    return TargetComparisonMatrix(
        target_name=target_name,
        target_col=target_col,
        unit=unit,
        primary_metric=primary_metric,
        cv_strategy=cv_strategy,
        n_folds=n_folds,
        comparison_incomplete=bool(incomplete_reasons),
        incomplete_reasons=incomplete_reasons,
        candidates=candidates,
        missing_candidates=missing_candidates,
        paired_comparisons=paired,
        notes=notes,
    )
