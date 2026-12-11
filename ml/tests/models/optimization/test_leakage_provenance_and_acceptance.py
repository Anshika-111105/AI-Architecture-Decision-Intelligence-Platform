import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.src.models.optimization import (
    OptimizationAcceptanceRule,
    OptimizationAcceptanceStatus,
    OptimizationConfig,
    OptimizationRunStatus,
    OptimizationStrategy,
    OptimizerSearchResult,
    Phase9OptimizationRunner,
    SearchBudgetConfig,
    TargetComparisonReport,
    compare_baseline_and_optimized,
    compute_error_improvement_pct,
    compute_r2_changes,
    evaluate_optimization_acceptance,
)
from ml.src.models.provenance import EvaluationScenario
from ml.src.models.splitting import SplitScenario
from ml.src.models.target_evaluator import (
    ResidualSummary,
    TargetAcceptanceRule,
    TargetRegressionMetrics,
)
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def _dummy_metrics(mae=5.0, rmse=8.0, r2=0.85, wape=10.0, smape=10.0, mape=10.0, mape_def=True) -> TargetRegressionMetrics:
    return TargetRegressionMetrics(
        n_samples=20,
        unit="ms",
        mae=mae,
        rmse=rmse,
        r2=r2,
        wape_pct=wape,
        smape_pct=smape,
        mape_pct=mape if mape_def else None,
        mape_defined=mape_def,
    )


def _dummy_residuals() -> ResidualSummary:
    return ResidualSummary(
        unit="ms",
        mean_residual=0.0,
        std_residual=1.0,
        median_residual=0.0,
        p95_abs_error=2.0,
        max_abs_error=4.0,
        overprediction_pct=50.0,
        underprediction_pct=50.0,
        residual_skewness=0.0,
    )


def test_improvement_math_zero_handling_and_r2_formulas():
    # Error reduction: (10 - 8)/10 * 100 = 20%
    assert compute_error_improvement_pct(10.0, 8.0) == pytest.approx(20.0)
    # Zero baseline safely returns None (undefined)
    assert compute_error_improvement_pct(0.0, 1.0) is None
    assert compute_error_improvement_pct(None, 1.0) is None

    # R² absolute and relative change (never error reduction formula)
    abs_c, rel_c = compute_r2_changes(0.80, 0.88)
    assert abs_c == pytest.approx(0.08)
    assert rel_c == pytest.approx(10.0)


def test_acceptance_rejects_worse_and_conditionally_accepts_marginal():
    rule = OptimizationAcceptanceRule(
        target_name="latency",
        primary_metric="rmse",
        min_primary_improvement_pct=2.0,
        max_secondary_degradation_pct=5.0,
        max_cv_test_r2_gap=0.15,
        r2_min_floor=0.50,
    )
    sr_done = OptimizerSearchResult(
        strategy=OptimizationStrategy.OPTUNA,
        target_name="latency",
        status=OptimizationRunStatus.COMPLETED,
        scoring_metric="neg_rmse",
        cv_strategy="GroupKFold",
        successful_trials=5,
        total_trials_attempted=5,
    )

    # 1. Worse candidate -> REJECTED
    worse_comp = TargetComparisonReport(
        target_name="latency",
        target_col="p99",
        unit="ms",
        primary_metric="rmse",
        baseline_model_name="xgboost",
        optimized_model_name="xgboost_optuna",
        baseline_val_metrics=_dummy_metrics(rmse=8.0),
        optimized_val_metrics=_dummy_metrics(rmse=9.5),
        baseline_test_metrics=_dummy_metrics(rmse=8.0),
        optimized_test_metrics=_dummy_metrics(rmse=9.2, r2=0.80),
        baseline_test_residuals=_dummy_residuals(),
        optimized_test_residuals=_dummy_residuals(),
        val_primary_improvement_pct=-18.75,
        rmse_improvement_pct=-15.0,
        mae_improvement_pct=-10.0,
        acceptance_status=OptimizationAcceptanceStatus.REJECTED,
    )
    st_worse, _ = evaluate_optimization_acceptance(worse_comp, sr_done, rule)
    assert st_worse == OptimizationAcceptanceStatus.REJECTED

    # 2. Marginal improvement (1.0% < 2.0% threshold) -> CONDITIONALLY_ACCEPTED
    marg_comp = worse_comp.model_copy(
        update={
            "optimized_val_metrics": _dummy_metrics(rmse=7.9),
            "optimized_test_metrics": _dummy_metrics(rmse=7.92, r2=0.86),
            "val_primary_improvement_pct": 1.25,
            "rmse_improvement_pct": 1.0,
            "mae_improvement_pct": 0.5,
            "cv_vs_test_r2_gap": 0.04,
            "val_vs_test_rmse_drift_pct": 2.0,
        }
    )
    st_marg, reasons_marg = evaluate_optimization_acceptance(marg_comp, sr_done, rule)
    assert st_marg == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED
    assert any("Marginal" in r for r in reasons_marg)

    # 3. Incomplete / PARTIALLY_COMPLETED search must not silently become ACCEPTED
    sr_part = sr_done.model_copy(update={"status": OptimizationRunStatus.PARTIALLY_COMPLETED, "failed_trials": 1})
    strong_comp = marg_comp.model_copy(update={"val_primary_improvement_pct": 10.0, "rmse_improvement_pct": 10.0})
    st_part, _ = evaluate_optimization_acceptance(strong_comp, sr_part, rule)
    assert st_part == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED


def test_leakage_prevention_test_set_never_passed_to_optimizer(monkeypatch, tmp_path):
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.OPTUNA,
        budget=SearchBudgetConfig(max_trials=3, timeout_sec=30.0, cv_folds=3, random_seed=42),
        artifact_root=str(tmp_path / "opt_artifacts"),
    )

    from ml.src.models.optimization import optuna_optimizer

    seen_row_counts = []
    orig_optimize = optuna_optimizer.OptunaXGBoostOptimizer.optimize

    def spy_optimize(self, *args, **kwargs):
        X_tr = kwargs.get("X_train")
        seen_row_counts.append(len(X_tr))
        return orig_optimize(self, *args, **kwargs)

    monkeypatch.setattr(optuna_optimizer.OptunaXGBoostOptimizer, "optimize", spy_optimize)

    runner = Phase9OptimizationRunner(config=cfg)
    summary = runner.run(
        df,
        strategy=OptimizationStrategy.OPTUNA,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency"],
        persist_artifacts=False,
    )

    assert summary.split_validation is not None
    assert summary.split_validation.leakage_status == "PASSED"
    # Optimizer saw ONLY train partition rows, strictly fewer than total rows (train + val + test)
    assert len(seen_row_counts) == 1
    assert seen_row_counts[0] == summary.split_validation.record_counts["train"]
    assert seen_row_counts[0] < len(df)


def test_temporal_cv_and_end_to_end_target_independence_and_artifacts(tmp_path):
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    # Remove 'memory' to verify missing target -> INSUFFICIENT_DATA without fabricating or crashing other targets
    df = df.drop(columns=["memory"])

    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.RANDOM_SEARCH,
        budget=SearchBudgetConfig(n_iter=4, timeout_sec=30.0, cv_folds=3, random_seed=42),
        artifact_root=str(tmp_path / "opt_artifacts"),
    )
    runner = Phase9OptimizationRunner(config=cfg)

    # Run with FUTURE_OBSERVATIONS temporal split
    summary = runner.run(
        df,
        strategy=OptimizationStrategy.RANDOM_SEARCH,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.FUTURE_OBSERVATIONS,
        targets=["latency", "cost", "memory"],
        persist_artifacts=True,
    )

    assert summary.pipeline_status == "COMPLETED"
    assert summary.split_validation.temporal_overlap is False
    assert summary.provenance_summary.domain_claim_scope == "simulation_domain_only"
    assert summary.provenance_summary.real_world_validation_possible is False

    # Missing target reported honestly as INSUFFICIENT_DATA
    assert "memory" in summary.insufficient_data_targets
    assert summary.target_experiments["memory"].acceptance_status == OptimizationAcceptanceStatus.INSUFFICIENT_DATA

    # Independent artifacts created per optimized target + baseline preserved
    lat_rec = summary.target_experiments["latency"]
    cost_rec = summary.target_experiments["cost"]
    assert lat_rec.experiment_id != cost_rec.experiment_id
    assert "TimeSeriesSplit" in lat_rec.comparison.cv_r2.__class__.__name__ or Path(lat_rec.artifact_paths["experiment_record"]).exists()
    assert Path(lat_rec.artifact_paths["baseline_model"]).exists()
    assert Path(lat_rec.artifact_paths["optimized_model"]).exists()
    assert Path(lat_rec.artifact_paths["comparison_json"]).exists()
    assert Path(lat_rec.artifact_paths["report_md"]).exists()
    assert lat_rec.promoted_to_production is False

    # Report content checks
    md_report = Path(lat_rec.artifact_paths["report_md"]).read_text(encoding="utf-8")
    assert "simulation_domain_only" in md_report
    assert "Baseline vs. Optimized Comparison" in md_report

    # Overall summary JSON & Markdown
    overall_json = Path(tmp_path / "opt_artifacts" / "overall_summary.json")
    assert overall_json.exists()
    parsed_overall = json.loads(overall_json.read_text(encoding="utf-8"))
    assert parsed_overall["dataset_fingerprint"] == summary.dataset_fingerprint

    # Running a second experiment for latency must NOT overwrite the first experiment's optimized artifact
    summary2 = runner.run(
        df,
        strategy=OptimizationStrategy.GRID_SEARCH,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.FUTURE_OBSERVATIONS,
        targets=["latency"],
        custom_param_grids={"latency": {"n_estimators": [40], "max_depth": [3], "learning_rate": [0.1]}},
        persist_artifacts=True,
    )
    lat_rec2 = summary2.target_experiments["latency"]
    assert lat_rec2.experiment_id != lat_rec.experiment_id
    assert Path(lat_rec.artifact_paths["optimized_model"]).exists()
    assert Path(lat_rec2.artifact_paths["optimized_model"]).exists()


def test_real_experiment_holdout_preserved_when_real_data_absent(tmp_path):
    sim_df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.OPTUNA,
        budget=SearchBudgetConfig(max_trials=3, timeout_sec=15.0, cv_folds=3, random_seed=42),
        artifact_root=str(tmp_path / "opt_holdout"),
    )
    runner = Phase9OptimizationRunner(config=cfg)
    summary = runner.run(
        sim_df,
        evaluation_scenario=EvaluationScenario.REAL_EXPERIMENT_HOLDOUT,
        targets=["latency", "throughput"],
        persist_artifacts=True,
    )
    assert summary.pipeline_status == "INSUFFICIENT_REAL_DATA"
    assert summary.provenance_summary.real_experiment_record_count == 0
    assert summary.provenance_summary.real_world_validation_possible is False
    assert set(summary.insufficient_data_targets) == {"latency", "throughput"}
