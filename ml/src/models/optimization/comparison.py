from __future__ import annotations

import io
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.src.models.optimization.schemas import (
    DistributionShiftSummary,
    OptimizationAcceptanceRule,
    OptimizationAcceptanceStatus,
    OptimizerSearchResult,
    TargetComparisonReport,
)
from ml.src.models.target_evaluator import (
    TargetAcceptanceRule,
    TargetRegressionMetrics,
    compute_residual_summary,
    compute_safe_target_metrics,
)


def compute_symmetric_drift(
    val_error: Optional[float],
    test_error: Optional[float],
    eps: float = 1e-9,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Computes symmetric percentage validation-to-test drift without denominator bias:
      signed_pct = ((test_error - val_error) / ((|test_error| + |val_error|) / 2)) * 100

    Returns:
      (signed_drift_pct, symmetric_magnitude_pct, test_degradation_pct, test_improvement_pct)

    - Returns all None when inputs are missing, non-finite, or the symmetric denominator <= eps.
    - Positive signed drift -> test_error > val_error (degradation).
    - Negative signed drift -> test_error < val_error (favorable variance).
    """
    if val_error is None or test_error is None:
        return None, None, None, None
    v = float(val_error)
    t = float(test_error)
    if not (np.isfinite(v) and np.isfinite(t)):
        return None, None, None, None
    sym_denom = 0.5 * (abs(v) + abs(t))
    if sym_denom <= eps:
        return None, None, None, None
    signed = ((t - v) / sym_denom) * 100.0
    mag = abs(signed)
    degradation = round(signed, 4) if signed > 0.0 else 0.0
    improvement = round(abs(signed), 4) if signed < 0.0 else 0.0
    return round(signed, 4), round(mag, 4), degradation, improvement


def compute_distribution_shift_summary(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val: np.ndarray,
    y_test: np.ndarray,
    val_pred: np.ndarray,
    test_pred: np.ndarray,
    unit: str,
) -> DistributionShiftSummary:
    """Computes validation vs. test target distributions, group counts, and residual bias."""
    yv = np.asarray(y_val, dtype=np.float64)
    yt = np.asarray(y_test, dtype=np.float64)
    val_res = np.asarray(val_pred, dtype=np.float64) - yv
    test_res = np.asarray(test_pred, dtype=np.float64) - yt

    grp_col = (
        "architecture_config_hash"
        if "architecture_config_hash" in val_df.columns and "architecture_config_hash" in test_df.columns
        else ("architecture_id" if "architecture_id" in val_df.columns and "architecture_id" in test_df.columns else None)
    )
    val_groups = int(val_df[grp_col].nunique()) if grp_col else 0
    test_groups = int(test_df[grp_col].nunique()) if grp_col else 0

    val_mean = float(np.mean(yv)) if len(yv) else 0.0
    test_mean = float(np.mean(yt)) if len(yt) else 0.0
    denom = 0.5 * (abs(val_mean) + abs(test_mean))
    mean_shift_pct = round(((test_mean - val_mean) / denom) * 100.0, 4) if denom > 1e-9 else None

    val_std = float(np.std(yv, ddof=1)) if len(yv) > 1 else 0.0
    test_std = float(np.std(yt, ddof=1)) if len(yt) > 1 else 0.0

    val_mean_res = round(float(np.mean(val_res)), 4) if len(val_res) else None
    test_mean_res = round(float(np.mean(test_res)), 4) if len(test_res) else None
    val_under = round(float(np.mean(val_res < 0.0) * 100.0), 2) if len(val_res) else None
    test_under = round(float(np.mean(test_res < 0.0) * 100.0), 2) if len(test_res) else None

    notes: List[str] = []
    shift_detected = False
    if mean_shift_pct is not None and abs(mean_shift_pct) >= 20.0:
        shift_detected = True
        direction = "higher" if mean_shift_pct > 0 else "lower"
        notes.append(
            f"Test target mean ({test_mean:.4f} {unit}) is {abs(mean_shift_pct):.2f}% {direction} "
            f"(symmetric) than validation mean ({val_mean:.4f} {unit})."
        )
    if val_std > 1e-9 and test_std / val_std >= 1.75:
        shift_detected = True
        notes.append(
            f"Test target spread (std={test_std:.4f} {unit}) is {test_std / val_std:.2f}x validation spread ({val_std:.4f} {unit})."
        )
    elif test_std > 1e-9 and val_std / test_std >= 1.75:
        shift_detected = True
        notes.append(
            f"Validation target spread (std={val_std:.4f} {unit}) is {val_std / test_std:.2f}x test spread ({test_std:.4f} {unit})."
        )
    if test_mean_res is not None and abs(test_mean) > 1e-9 and abs(test_mean_res) / abs(test_mean) >= 0.05:
        bias_dir = "underprediction" if test_mean_res < 0 else "overprediction"
        notes.append(
            f"Systematic test {bias_dir}: mean_residual={test_mean_res:.4f} {unit} "
            f"({test_under:.1f}% of test predictions below target)."
        )

    return DistributionShiftSummary(
        unit=unit,
        val_n_samples=int(len(yv)),
        test_n_samples=int(len(yt)),
        val_unique_groups=val_groups,
        test_unique_groups=test_groups,
        val_target_mean=round(val_mean, 4),
        test_target_mean=round(test_mean, 4),
        val_target_std=round(val_std, 4),
        test_target_std=round(test_std, 4),
        val_target_min=round(float(np.min(yv)), 4) if len(yv) else 0.0,
        test_target_min=round(float(np.min(yt)), 4) if len(yt) else 0.0,
        val_target_max=round(float(np.max(yv)), 4) if len(yv) else 0.0,
        test_target_max=round(float(np.max(yt)), 4) if len(yt) else 0.0,
        val_target_p50=round(float(np.percentile(yv, 50)), 4) if len(yv) else 0.0,
        test_target_p50=round(float(np.percentile(yt, 50)), 4) if len(yt) else 0.0,
        val_target_p95=round(float(np.percentile(yv, 95)), 4) if len(yv) else 0.0,
        test_target_p95=round(float(np.percentile(yt, 95)), 4) if len(yt) else 0.0,
        val_mean_residual=val_mean_res,
        test_mean_residual=test_mean_res,
        val_underprediction_pct=val_under,
        test_underprediction_pct=test_under,
        target_mean_shift_pct=mean_shift_pct,
        shift_detected=shift_detected,
        notes=notes,
    )


def compute_error_improvement_pct(
    baseline_error: Optional[float],
    optimized_error: Optional[float],
    eps: float = 1e-9,
) -> Optional[float]:
    """
    Computes percentage error reduction:
      ((baseline_error - optimized_error) / baseline_error) * 100
    Returns None when either metric is undefined or baseline_error <= eps.
    """
    if baseline_error is None or optimized_error is None:
        return None
    b = float(baseline_error)
    o = float(optimized_error)
    if not (np.isfinite(b) and np.isfinite(o)) or abs(b) <= eps:
        return None
    return round(((b - o) / abs(b)) * 100.0, 4)


def compute_r2_changes(
    baseline_r2: Optional[float],
    optimized_r2: Optional[float],
    eps: float = 1e-9,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Computes (absolute_change, relative_change_pct) for R² without ever applying
    the error-reduction formula.
    """
    if baseline_r2 is None or optimized_r2 is None:
        return None, None
    b = float(baseline_r2)
    o = float(optimized_r2)
    if not (np.isfinite(b) and np.isfinite(o)):
        return None, None
    abs_chg = round(o - b, 4)
    rel_chg = round(((o - b) / abs(b)) * 100.0, 4) if abs(b) > eps else None
    return abs_chg, rel_chg


def measure_inference_ms_per_sample(pipe: Pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
    """Runs prediction on X and returns (predictions, mean_ms_per_sample)."""
    t0 = time.perf_counter()
    preds = pipe.predict(X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_sample = elapsed_ms / max(len(X), 1)
    return preds, round(per_sample, 6)


def measure_pipeline_size_bytes(pipe: Pipeline) -> int:
    """Measures serialized joblib payload size in bytes without touching disk."""
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    return int(buf.tell())


def _compute_source_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit: str,
    mape_min_denominator: float,
) -> Dict[str, TargetRegressionMetrics]:
    if "source_classification" not in df.columns or df.empty:
        return {}
    out: Dict[str, TargetRegressionMetrics] = {}
    for src_val, idx_s in df.groupby("source_classification").groups.items():
        pos = df.index.get_indexer(list(idx_s))
        out[str(src_val)] = compute_safe_target_metrics(
            y_true[pos],
            y_pred[pos],
            unit=unit,
            mape_min_denominator=mape_min_denominator,
        )
    return out


def compare_baseline_and_optimized(
    target_rule: TargetAcceptanceRule,
    opt_rule: OptimizationAcceptanceRule,
    baseline_model_name: str,
    baseline_pipe: Pipeline,
    baseline_train_time_sec: float,
    optimized_model_name: str,
    optimized_pipe: Pipeline,
    optimized_train_time_sec: float,
    search_result: OptimizerSearchResult,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    evaluator_fn=None,
) -> TargetComparisonReport:
    """
    Compares Phase 8 baseline model vs Phase 9 optimized model across validation
    and untouched test partitions using Phase 8 target-specific metrics.
    """
    t_col = target_rule.target_col
    unit = target_rule.unit
    min_den = target_rule.mape_min_denominator

    X_val = val_df[feature_cols]
    y_val = val_df[t_col].to_numpy(dtype=np.float64)
    X_test = test_df[feature_cols]
    y_test = test_df[t_col].to_numpy(dtype=np.float64)

    base_val_pred = baseline_pipe.predict(X_val)
    opt_val_pred = optimized_pipe.predict(X_val)
    base_test_pred, base_inf_ms = measure_inference_ms_per_sample(baseline_pipe, X_test)
    opt_test_pred, opt_inf_ms = measure_inference_ms_per_sample(optimized_pipe, X_test)

    base_val_m = compute_safe_target_metrics(y_val, base_val_pred, unit=unit, mape_min_denominator=min_den)
    opt_val_m = compute_safe_target_metrics(y_val, opt_val_pred, unit=unit, mape_min_denominator=min_den)
    base_test_m = compute_safe_target_metrics(y_test, base_test_pred, unit=unit, mape_min_denominator=min_den)
    opt_test_m = compute_safe_target_metrics(y_test, opt_test_pred, unit=unit, mape_min_denominator=min_den)

    base_res = compute_residual_summary(y_test, base_test_pred, unit=unit)
    opt_res = compute_residual_summary(y_test, opt_test_pred, unit=unit)

    base_src_m = _compute_source_metrics(test_df, y_test, base_test_pred, unit=unit, mape_min_denominator=min_den)
    opt_src_m = _compute_source_metrics(test_df, y_test, opt_test_pred, unit=unit, mape_min_denominator=min_den)

    prim = opt_rule.primary_metric
    val_prim_imp = compute_error_improvement_pct(
        getattr(base_val_m, prim), getattr(opt_val_m, prim)
    )
    mae_imp = compute_error_improvement_pct(base_test_m.mae, opt_test_m.mae)
    rmse_imp = compute_error_improvement_pct(base_test_m.rmse, opt_test_m.rmse)
    wape_imp = compute_error_improvement_pct(base_test_m.wape_pct, opt_test_m.wape_pct)
    smape_imp = compute_error_improvement_pct(base_test_m.smape_pct, opt_test_m.smape_pct)
    mape_imp = (
        compute_error_improvement_pct(base_test_m.mape_pct, opt_test_m.mape_pct)
        if (base_test_m.mape_defined and opt_test_m.mape_defined)
        else None
    )

    r2_abs_chg, r2_rel_chg = compute_r2_changes(base_test_m.r2, opt_test_m.r2)

    cv_r2 = search_result.best_cv_r2
    cv_rmse = search_result.best_cv_rmse
    cv_vs_test_r2_gap = round(float(cv_r2 - opt_test_m.r2), 4) if (cv_r2 is not None and opt_test_m.r2 is not None) else None

    # Legacy signed RMSE drift preserved for compatibility; primary & symmetric drift added (F-03)
    val_vs_test_rmse_drift = (
        round(((opt_test_m.rmse - opt_val_m.rmse) / abs(opt_val_m.rmse)) * 100.0, 4)
        if np.isfinite(opt_val_m.rmse) and np.isfinite(opt_test_m.rmse) and abs(opt_val_m.rmse) > 1e-9
        else None
    )
    prim_val_err = getattr(opt_val_m, prim)
    prim_test_err = getattr(opt_test_m, prim)
    prim_drift_signed, sym_drift_mag, test_deg_pct, test_imp_pct = compute_symmetric_drift(
        prim_val_err, prim_test_err
    )
    drift_limit = getattr(opt_rule, "max_val_test_drift_pct", opt_rule.max_val_test_rmse_drift_pct)
    var_warning = bool(sym_drift_mag is not None and sym_drift_mag > drift_limit)

    dist_shift = compute_distribution_shift_summary(
        val_df=val_df,
        test_df=test_df,
        y_val=y_val,
        y_test=y_test,
        val_pred=opt_val_pred,
        test_pred=opt_test_pred,
        unit=unit,
    )

    base_size = measure_pipeline_size_bytes(baseline_pipe)
    opt_size = measure_pipeline_size_bytes(optimized_pipe)

    preliminary = TargetComparisonReport(
        target_name=target_rule.target_name,
        target_col=t_col,
        unit=unit,
        primary_metric=prim,
        baseline_model_name=baseline_model_name,
        optimized_model_name=optimized_model_name,
        baseline_val_metrics=base_val_m,
        optimized_val_metrics=opt_val_m,
        baseline_test_metrics=base_test_m,
        optimized_test_metrics=opt_test_m,
        baseline_test_residuals=base_res,
        optimized_test_residuals=opt_res,
        baseline_source_test_metrics=base_src_m,
        optimized_source_test_metrics=opt_src_m,
        val_primary_improvement_pct=val_prim_imp,
        mae_improvement_pct=mae_imp,
        rmse_improvement_pct=rmse_imp,
        wape_improvement_pct=wape_imp,
        smape_improvement_pct=smape_imp,
        mape_improvement_pct=mape_imp,
        r2_absolute_change=r2_abs_chg,
        r2_relative_change_pct=r2_rel_chg,
        cv_r2=cv_r2,
        cv_rmse=cv_rmse,
        cv_vs_test_r2_gap=cv_vs_test_r2_gap,
        val_vs_test_rmse_drift_pct=val_vs_test_rmse_drift,
        val_vs_test_primary_drift_pct=prim_drift_signed,
        val_vs_test_symmetric_drift_pct=sym_drift_mag,
        test_error_degradation_pct=test_deg_pct,
        test_error_improvement_pct=test_imp_pct,
        validation_test_variance_warning=var_warning,
        distribution_shift=dist_shift,
        search_time_sec=search_result.search_duration_sec,
        baseline_training_time_sec=round(baseline_train_time_sec, 4),
        optimized_training_time_sec=round(optimized_train_time_sec, 4),
        baseline_inference_ms_per_sample=base_inf_ms,
        optimized_inference_ms_per_sample=opt_inf_ms,
        baseline_model_size_bytes=base_size,
        optimized_model_size_bytes=opt_size,
        acceptance_status=OptimizationAcceptanceStatus.REJECTED,
        acceptance_reasons=[],
    )

    if evaluator_fn is not None:
        status, reasons = evaluator_fn(preliminary, search_result, opt_rule)
        preliminary = preliminary.model_copy(
            update={"acceptance_status": status, "acceptance_reasons": reasons}
        )

    return preliminary
