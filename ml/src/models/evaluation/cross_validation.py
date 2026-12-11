from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models.evaluation.schemas import (
    AggregateMetricStats,
    CandidateCVSummary,
    FoldMetricRecord,
)
from ml.src.models.optimization._base import build_xgb_pipeline
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario
from ml.src.models.target_evaluator import (
    TargetAcceptanceRule,
    _build_adaptive_preprocessor,
    _filter_valid_target_rows,
    compute_residual_summary,
    compute_safe_target_metrics,
)
from ml.src.models.train import get_model_candidates

logger = logging.getLogger("ADIP_Phase10_CV")


def _compute_agg_stats(values: List[Optional[float]]) -> AggregateMetricStats:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return AggregateMetricStats()
    arr = np.asarray(clean, dtype=np.float64)
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return AggregateMetricStats(
        mean=round(float(np.mean(arr)), 4),
        std=round(std_val, 4),
        min=round(float(np.min(arr)), 4),
        max=round(float(np.max(arr)), 4),
        median=round(float(np.median(arr)), 4),
    )


def analyze_oof_segments(
    dev_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    overall_rmse: float,
    unit: str,
    mape_min_denominator: float,
    fold_train_max_rps: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """
    Interfaces with Anshika's metric/residual evaluators to surface segment-level weak spots
    across architecture_pattern, workload_level, source_classification, and high-load extrapolation.
    """
    segments: Dict[str, Dict[str, Any]] = {}
    weak_flags: List[str] = []

    def _eval_mask(group_name: str, slice_label: str, mask: np.ndarray) -> None:
        if not np.any(mask) or int(np.sum(mask)) < 2:
            return
        m = compute_safe_target_metrics(
            y_true[mask],
            y_pred[mask],
            unit=unit,
            mape_min_denominator=mape_min_denominator,
        )
        segments.setdefault(group_name, {})[slice_label] = m.model_dump()
        if overall_rmse > 1e-9 and m.rmse > overall_rmse * 1.50 and int(np.sum(mask)) >= 3:
            weak_flags.append(
                f"Weak segment {group_name}='{slice_label}': RMSE={m.rmse:.4f} {unit} "
                f"(>1.5x overall OOF RMSE={overall_rmse:.4f}, n={m.n_samples})."
            )

    if "architecture_pattern" in dev_df.columns:
        for pat in sorted(dev_df["architecture_pattern"].dropna().astype(str).unique()):
            _eval_mask("architecture_pattern", pat, (dev_df["architecture_pattern"].astype(str) == pat).to_numpy())

    if "rps" in dev_df.columns and dev_df["rps"].notna().any():
        rps_vals = dev_df["rps"].astype(float).to_numpy()
        _eval_mask("workload_level", "low_under_1k_rps", rps_vals < 1000.0)
        _eval_mask("workload_level", "medium_1k_to_10k_rps", (rps_vals >= 1000.0) & (rps_vals <= 10000.0))
        _eval_mask("workload_level", "high_over_10k_rps", rps_vals > 10000.0)
        if fold_train_max_rps is not None:
            _eval_mask("outside_training_range", "rps_above_train_max", rps_vals > fold_train_max_rps)

    if "source_classification" in dev_df.columns:
        for src in sorted(dev_df["source_classification"].dropna().astype(str).unique()):
            _eval_mask("source_classification", src, (dev_df["source_classification"].astype(str) == src).to_numpy())

    # Worst-case single residual telemetry (absolute units)
    if len(y_true) > 0:
        abs_err = np.abs(y_true - y_pred)
        worst_pos = int(np.argmax(abs_err))
        worst_row_info: Dict[str, Any] = {
            "max_abs_error": round(float(abs_err[worst_pos]), 4),
            "y_true": round(float(y_true[worst_pos]), 4),
            "y_pred": round(float(y_pred[worst_pos]), 4),
            "unit": unit,
        }
        for id_col in ("architecture_id", "architecture_pattern", "rps", "workload_id"):
            if id_col in dev_df.columns:
                val = dev_df.iloc[worst_pos][id_col]
                worst_row_info[id_col] = val if isinstance(val, str) else float(val) if pd.notna(val) else None
        segments["worst_case"] = worst_row_info

    return segments, weak_flags


def _build_candidate_pipeline(
    model_name: str,
    feature_cols: List[str],
    X_sample: pd.DataFrame,
    random_state: int,
    fast_mode: bool,
    optimized_xgb_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Builds a leak-free Pipeline with fresh train-only preprocessing for one candidate."""
    if model_name == "xgboost_optimized":
        if not optimized_xgb_params:
            raise ValueError("Missing Phase 9 best_params for 'xgboost_optimized'.")
        return build_xgb_pipeline(
            feature_cols=feature_cols,
            X_sample=X_sample,
            xgb_params=optimized_xgb_params,
            random_state=random_state,
            n_jobs=1,
        )

    candidates = get_model_candidates(random_state=random_state, fast_mode=fast_mode)
    if model_name not in candidates:
        raise ValueError(f"Unsupported candidate model '{model_name}'.")
    est = candidates[model_name]
    # Enforce single-threaded determinism for RandomForest during identical-fold CV
    if hasattr(est, "n_jobs"):
        est.n_jobs = 1

    return Pipeline(
        steps=[
            ("preprocessor", _build_adaptive_preprocessor(feature_cols, X_sample)),
            ("regressor", est),
        ]
    )


def run_identical_fold_cv(
    dev_df: pd.DataFrame,
    target_rule: TargetAcceptanceRule,
    feature_cols: List[str],
    candidate_names: List[str],
    split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
    cv_folds: int = 3,
    random_state: int = 42,
    fast_mode: bool = False,
    optimized_xgb_params: Optional[Dict[str, Any]] = None,
    anshika_segment_diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, CandidateCVSummary], List[str], str, List[int]]:
    """
    Evaluates every candidate model for `target_rule.target_name` on the EXACT SAME
    grouped/temporal CV fold splits derived strictly from `dev_df` (never test_df).
    Returns: (summaries_by_model, missing_candidates, cv_strategy_desc, fold_ids).
    """
    clean_dev, _ = _filter_valid_target_rows(dev_df, target_rule)
    if len(clean_dev) < max(target_rule.min_train_samples, cv_folds * 2):
        raise ValueError(
            f"Insufficient clean development rows ({len(clean_dev)}) for {cv_folds}-fold CV on '{target_rule.target_name}'."
        )

    cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
        clean_dev, scenario=split_scenario, n_splits=cv_folds
    )
    fold_indices = list(cv_splitter.split(clean_dev[feature_cols], clean_dev[target_rule.target_col], groups=cv_groups))
    fold_ids = list(range(len(fold_indices)))

    grp_col = None
    if cv_groups is not None:
        grp_col = (
            "architecture_config_hash"
            if "architecture_config_hash" in clean_dev.columns
            else ("architecture_id" if "architecture_id" in clean_dev.columns else None)
        )

    X_dev = clean_dev[feature_cols].copy()
    y_dev = clean_dev[target_rule.target_col].to_numpy(dtype=np.float64)

    summaries: Dict[str, CandidateCVSummary] = {}
    missing_candidates: List[str] = []

    for model_name in candidate_names:
        if model_name == "xgboost_optimized" and not optimized_xgb_params:
            missing_candidates.append(model_name)
            continue

        fold_records: List[FoldMetricRecord] = []
        oof_preds = np.full(len(clean_dev), np.nan, dtype=np.float64)
        oof_covered = np.zeros(len(clean_dev), dtype=bool)
        fit_times: List[float] = []
        pred_ms_list: List[float] = []
        train_max_rps: Optional[float] = None

        for fold_id, (tr_idx, va_idx) in enumerate(fold_indices):
            X_tr = X_dev.iloc[tr_idx]
            y_tr = y_dev[tr_idx]
            X_va = X_dev.iloc[va_idx]
            y_va = y_dev[va_idx]

            n_tr_grp = int(len(np.unique(cv_groups[tr_idx]))) if cv_groups is not None else 0
            n_va_grp = int(len(np.unique(cv_groups[va_idx]))) if cv_groups is not None else 0
            if "rps" in X_tr.columns and X_tr["rps"].notna().any():
                fold_max = float(X_tr["rps"].max())
                train_max_rps = fold_max if train_max_rps is None else min(train_max_rps, fold_max)

            try:
                pipe = _build_candidate_pipeline(
                    model_name=model_name,
                    feature_cols=feature_cols,
                    X_sample=X_tr,
                    random_state=random_state,
                    fast_mode=fast_mode,
                    optimized_xgb_params=optimized_xgb_params,
                )
                t0 = time.perf_counter()
                pipe.fit(X_tr, y_tr)
                fit_sec = time.perf_counter() - t0

                t1 = time.perf_counter()
                preds = pipe.predict(X_va)
                pred_ms = ((time.perf_counter() - t1) * 1000.0) / max(len(X_va), 1)

                m = compute_safe_target_metrics(
                    y_va,
                    preds,
                    unit=target_rule.unit,
                    mape_min_denominator=target_rule.mape_min_denominator,
                )
                oof_preds[va_idx] = preds
                oof_covered[va_idx] = True
                fit_times.append(fit_sec)
                pred_ms_list.append(pred_ms)

                fold_records.append(
                    FoldMetricRecord(
                        fold_id=fold_id,
                        model_name=model_name,
                        status="COMPLETE",
                        train_samples=int(len(tr_idx)),
                        val_samples=int(len(va_idx)),
                        train_groups=n_tr_grp,
                        val_groups=n_va_grp,
                        mae=m.mae,
                        rmse=m.rmse,
                        r2=m.r2,
                        wape_pct=m.wape_pct,
                        smape_pct=m.smape_pct,
                        mape_pct=m.mape_pct,
                        mape_defined=m.mape_defined,
                        fit_time_sec=round(fit_sec, 4),
                        predict_time_ms_per_sample=round(pred_ms, 6),
                    )
                )
            except Exception as exc:
                logger.warning("Fold %d failed for %s/%s: %s", fold_id, target_rule.target_name, model_name, exc)
                fold_records.append(
                    FoldMetricRecord(
                        fold_id=fold_id,
                        model_name=model_name,
                        status="FAILED",
                        train_samples=int(len(tr_idx)),
                        val_samples=int(len(va_idx)),
                        train_groups=n_tr_grp,
                        val_groups=n_va_grp,
                        error_message=str(exc),
                    )
                )

        completed = [f for f in fold_records if f.status == "COMPLETE"]
        failed = [f for f in fold_records if f.status == "FAILED"]

        oof_overall = None
        oof_residuals = None
        src_oof: Dict[str, Any] = {}
        seg_metrics: Dict[str, Any] = {}
        weak_flags: List[str] = []

        if np.any(oof_covered):
            cov_df = clean_dev.iloc[oof_covered].reset_index(drop=True)
            cov_y = y_dev[oof_covered]
            cov_p = oof_preds[oof_covered]
            oof_overall = compute_safe_target_metrics(
                cov_y,
                cov_p,
                unit=target_rule.unit,
                mape_min_denominator=target_rule.mape_min_denominator,
            )
            oof_residuals = compute_residual_summary(cov_y, cov_p, unit=target_rule.unit)

            if "source_classification" in cov_df.columns:
                for src_val in sorted(cov_df["source_classification"].dropna().astype(str).unique()):
                    mask = (cov_df["source_classification"].astype(str) == src_val).to_numpy()
                    src_oof[src_val] = compute_safe_target_metrics(
                        cov_y[mask],
                        cov_p[mask],
                        unit=target_rule.unit,
                        mape_min_denominator=target_rule.mape_min_denominator,
                    )

            # Use external Anshika diagnostics if explicitly provided for this target/model,
            # else run our adapter over Anshika's metric/residual evaluators.
            ext = (anshika_segment_diagnostics or {}).get(target_rule.target_name, {}).get(model_name)
            if isinstance(ext, dict) and ext.get("segment_metrics"):
                seg_metrics = ext["segment_metrics"]
                weak_flags = list(ext.get("weak_segment_flags", []))
            else:
                seg_metrics, weak_flags = analyze_oof_segments(
                    dev_df=cov_df,
                    y_true=cov_y,
                    y_pred=cov_p,
                    overall_rmse=oof_overall.rmse,
                    unit=target_rule.unit,
                    mape_min_denominator=target_rule.mape_min_denominator,
                    fold_train_max_rps=train_max_rps,
                )

        summaries[model_name] = CandidateCVSummary(
            target_name=target_rule.target_name,
            target_col=target_rule.target_col,
            unit=target_rule.unit,
            model_name=model_name,
            cv_strategy=cv_desc,
            n_folds_requested=len(fold_indices),
            n_folds_completed=len(completed),
            n_folds_failed=len(failed),
            incomplete_cv=len(failed) > 0,
            fold_records=fold_records,
            mae_stats=_compute_agg_stats([f.mae for f in completed]),
            rmse_stats=_compute_agg_stats([f.rmse for f in completed]),
            r2_stats=_compute_agg_stats([f.r2 for f in completed]),
            mape_stats=_compute_agg_stats([f.mape_pct if f.mape_defined else None for f in completed]),
            mean_fit_time_sec=round(float(np.mean(fit_times)), 4) if fit_times else 0.0,
            mean_predict_ms_per_sample=round(float(np.mean(pred_ms_list)), 6) if pred_ms_list else 0.0,
            oof_residual_summary=oof_residuals,
            oof_overall_metrics=oof_overall,
            source_oof_metrics=src_oof,
            weak_segment_flags=weak_flags,
            segment_metrics=seg_metrics,
        )

    return summaries, missing_candidates, cv_desc, fold_ids


def fit_frozen_candidate(
    model_name: str,
    dev_df: pd.DataFrame,
    target_rule: TargetAcceptanceRule,
    feature_cols: List[str],
    random_state: int = 42,
    fast_mode: bool = False,
    optimized_xgb_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Fits the selected frozen candidate strictly on `dev_df` for single-use final holdout evaluation."""
    clean_dev, _ = _filter_valid_target_rows(dev_df, target_rule)
    X_dev = clean_dev[feature_cols].copy()
    y_dev = clean_dev[target_rule.target_col].to_numpy(dtype=np.float64)
    pipe = _build_candidate_pipeline(
        model_name=model_name,
        feature_cols=feature_cols,
        X_sample=X_dev,
        random_state=random_state,
        fast_mode=fast_mode,
        optimized_xgb_params=optimized_xgb_params,
    )
    pipe.fit(X_dev, y_dev)
    return pipe
