import json
import time
from pathlib import Path

import joblib
import numpy as np
import pytest

from ml.src.models.phase8_pipeline import Phase8EvaluationPipeline
from ml.src.models.optimization import (
    ExperimentRecord,
    GridSearchXGBoostOptimizer,
    NumericHyperparamSpec,
    OptimizationAcceptanceRule,
    OptimizationAcceptanceStatus,
    OptimizationArtifactManager,
    OptimizationConfig,
    OptimizationRunStatus,
    OptimizationStrategy,
    OptimizerSearchResult,
    OptunaXGBoostOptimizer,
    Phase9OptimizationRunner,
    RandomSearchXGBoostOptimizer,
    SearchBudgetConfig,
    TargetComparisonReport,
    TargetSearchSpace,
    build_default_acceptance_rules,
    build_default_search_spaces,
    build_random_search_distributions,
    compare_baseline_and_optimized,
    compute_symmetric_drift,
    evaluate_optimization_acceptance,
    validate_custom_param_grid,
    validate_search_space,
    validate_xgboost_params,
)
from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario
from ml.src.models.target_evaluator import (
    ResidualSummary,
    TargetAcceptanceRule,
    TargetRegressionMetrics,
    build_default_target_rules,
)
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def _m(
    mae: float = 5.0,
    rmse: float = 8.0,
    r2: float | None = 0.85,
    wape: float | None = 10.0,
    smape: float | None = 10.0,
    mape: float | None = 10.0,
    mape_def: bool = True,
) -> TargetRegressionMetrics:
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


def _res(unit: str = "ms", mean_res: float = 0.0, under_pct: float = 50.0) -> ResidualSummary:
    return ResidualSummary(
        unit=unit,
        mean_residual=mean_res,
        std_residual=1.0,
        median_residual=mean_res,
        p95_abs_error=2.0,
        max_abs_error=4.0,
        overprediction_pct=100.0 - under_pct,
        underprediction_pct=under_pct,
        residual_skewness=0.0,
    )


def _make_comparison(
    target_name: str = "latency",
    primary_metric: str = "rmse",
    val_r2: float | None = 0.80,
    test_r2: float | None = 0.85,
    val_rmse: float = 8.0,
    test_rmse: float = 8.0,
    val_mae: float = 5.0,
    test_mae: float = 5.0,
    val_prim_imp: float = 10.0,
    rmse_imp: float | None = 10.0,
    mae_imp: float | None = 10.0,
    wape_imp: float | None = 10.0,
    smape_imp: float | None = 10.0,
    mape_imp: float | None = 10.0,
    cv_gap: float | None = 0.02,
    sym_drift: float | None = 0.0,
    test_deg: float | None = 0.0,
    test_imp: float | None = 0.0,
) -> TargetComparisonReport:
    return TargetComparisonReport(
        target_name=target_name,
        target_col="p99",
        unit="ms",
        primary_metric=primary_metric,
        baseline_model_name="xgboost",
        optimized_model_name="xgboost_optuna",
        baseline_val_metrics=_m(mae=6.0, rmse=10.0, r2=0.60),
        optimized_val_metrics=_m(mae=val_mae, rmse=val_rmse, r2=val_r2),
        baseline_test_metrics=_m(mae=6.0, rmse=10.0, r2=0.70),
        optimized_test_metrics=_m(mae=test_mae, rmse=test_rmse, r2=test_r2),
        baseline_test_residuals=_res(),
        optimized_test_residuals=_res(),
        val_primary_improvement_pct=val_prim_imp,
        rmse_improvement_pct=rmse_imp,
        mae_improvement_pct=mae_imp,
        wape_improvement_pct=wape_imp,
        smape_improvement_pct=smape_imp,
        mape_improvement_pct=mape_imp,
        cv_vs_test_r2_gap=cv_gap,
        val_vs_test_rmse_drift_pct=sym_drift,
        val_vs_test_primary_drift_pct=sym_drift,
        val_vs_test_symmetric_drift_pct=abs(sym_drift) if sym_drift is not None else None,
        test_error_degradation_pct=test_deg,
        test_error_improvement_pct=test_imp,
        acceptance_status=OptimizationAcceptanceStatus.REJECTED,
    )


def _sr_done(target_name: str = "latency") -> OptimizerSearchResult:
    return OptimizerSearchResult(
        strategy=OptimizationStrategy.OPTUNA,
        target_name=target_name,
        status=OptimizationRunStatus.COMPLETED,
        scoring_metric="neg_rmse",
        cv_strategy="GroupKFold",
        successful_trials=10,
        total_trials_attempted=10,
    )


class _PicklableConstPipe:
    def __init__(self, c: float):
        self.c = c

    def predict(self, X):
        return np.full(len(X), self.c, dtype=float)


# ---------------------------------------------------------------------------
# PART 1 (F-01): Validation R² floor, symmetric CV gap, NaN/None guards
# ---------------------------------------------------------------------------


def test_f01_validation_r2_floor_and_symmetric_cv_gap_and_nan_guards():
    rule = build_default_acceptance_rules()["latency"]

    # 1. Exact latency audit case: test R²=0.9701, val R²=-0.0499 -> MUST be REJECTED
    latency_case = _make_comparison(
        target_name="latency",
        primary_metric="rmse",
        val_r2=-0.0499,
        test_r2=0.9701,
        val_prim_imp=32.57,
        rmse_imp=60.29,
        mae_imp=39.03,
        cv_gap=-0.3032,
    )
    st, reasons = evaluate_optimization_acceptance(latency_case, _sr_done("latency"), rule)
    assert st == OptimizationAcceptanceStatus.REJECTED
    assert any("validation" in r.lower() and "r²" in r.lower() for r in reasons)

    # 2. Val R² valid (0.78), test R² below floor (0.20 < 0.45) -> REJECTED
    bad_test_r2 = _make_comparison(val_r2=0.78, test_r2=0.20)
    st_t, reasons_t = evaluate_optimization_acceptance(bad_test_r2, _sr_done("latency"), rule)
    assert st_t == OptimizationAcceptanceStatus.REJECTED
    assert any("test generalization failure" in r.lower() for r in reasons_t)

    # 3. Symmetric CV-to-test R² gap: -0.25 and +0.25 both caught identically vs threshold 0.18
    pos_gap = _make_comparison(val_r2=0.80, test_r2=0.82, cv_gap=0.25)
    neg_gap = _make_comparison(val_r2=0.80, test_r2=0.82, cv_gap=-0.25)
    st_p, r_p = evaluate_optimization_acceptance(pos_gap, _sr_done("latency"), rule)
    st_n, r_n = evaluate_optimization_acceptance(neg_gap, _sr_done("latency"), rule)
    assert st_p == st_n == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED
    assert any("symmetric cv-to-test r² gap" in r.lower() for r in r_p)
    assert any("symmetric cv-to-test r² gap" in r.lower() for r in r_n)

    # 4. None or NaN R² values cannot bypass acceptance
    for bad_r2 in (None, float("nan"), float("inf")):
        bad_val = _make_comparison(val_r2=bad_r2, test_r2=0.90)
        st_bv, _ = evaluate_optimization_acceptance(bad_val, _sr_done("latency"), rule)
        assert st_bv == OptimizationAcceptanceStatus.REJECTED

        bad_te = _make_comparison(val_r2=0.80, test_r2=bad_r2)
        st_bt, _ = evaluate_optimization_acceptance(bad_te, _sr_done("latency"), rule)
        assert st_bt == OptimizationAcceptanceStatus.REJECTED


# ---------------------------------------------------------------------------
# PART 2 (F-02): Scalability policy alignment & secondary guardrails
# ---------------------------------------------------------------------------


def test_f02_scalability_policy_alignment_and_secondary_guardrails():
    p8_rules = build_default_target_rules()
    p9_rules = build_default_acceptance_rules()
    assert set(p8_rules.keys()) == set(p9_rules.keys())
    for tgt in p8_rules:
        assert p9_rules[tgt].r2_min_strict == p8_rules[tgt].r2_min
        assert p9_rules[tgt].r2_min_floor == p8_rules[tgt].r2_conditional_min

    # Exact scalability report scenario: R²=0.5112 (<0.70 strict), MAE=-0.75%, WAPE=-0.75%, SMAPE=-3.54%, MAPE=-25.70%
    scal_rule = p9_rules["scalability"]
    scal_comp = _make_comparison(
        target_name="scalability",
        primary_metric="rmse",
        val_r2=0.6852,
        test_r2=0.5112,
        val_prim_imp=14.66,
        rmse_imp=8.55,
        mae_imp=-0.75,
        wape_imp=-0.75,
        smape_imp=-3.54,
        mape_imp=-25.70,
        cv_gap=-0.109,
        sym_drift=40.5,
        test_imp=40.5,
    )
    st_scal, reasons_scal = evaluate_optimization_acceptance(scal_comp, _sr_done("scalability"), scal_rule)
    assert st_scal != OptimizationAcceptanceStatus.ACCEPTED
    assert st_scal == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED
    joined = " ".join(reasons_scal).lower()
    assert "strict phase 8 threshold" in joined
    assert "secondary error trade-off" in joined
    assert "mape" in joined

    # Excessive secondary degradation (> 5%) -> REJECTED
    bad_sec = scal_comp.model_copy(update={"mae_improvement_pct": -6.2})
    st_rej, reasons_rej = evaluate_optimization_acceptance(bad_sec, _sr_done("scalability"), scal_rule)
    assert st_rej == OptimizationAcceptanceStatus.REJECTED
    assert any("secondary guardrail" in r.lower() for r in reasons_rej)


# ---------------------------------------------------------------------------
# PART 3 (F-03): Symmetric primary-metric drift & distribution shift
# ---------------------------------------------------------------------------


def test_f03_symmetric_drift_math_edge_cases_and_target_specificity():
    # Equal magnitude positive vs negative drift
    s_pos, mag_pos, deg_pos, imp_pos = compute_symmetric_drift(100.0, 200.0)
    s_neg, mag_neg, deg_neg, imp_neg = compute_symmetric_drift(200.0, 100.0)
    assert s_pos == pytest.approx(66.6667)
    assert s_neg == pytest.approx(-66.6667)
    assert mag_pos == mag_neg == pytest.approx(66.6667)
    assert deg_pos == pytest.approx(66.6667) and imp_pos == 0.0
    assert deg_neg == 0.0 and imp_neg == pytest.approx(66.6667)

    # Zero, near-zero, None, NaN, Inf denominators -> safely None
    for v_e, t_e in [(0.0, 0.0), (1e-12, 1e-12), (None, 5.0), (float("nan"), 5.0), (5.0, float("inf"))]:
        assert compute_symmetric_drift(v_e, t_e) == (None, None, None, None)

    # Throughput-like favorable variance vs Cost-like degradation acceptance wording
    tp_rule = build_default_acceptance_rules()["throughput"]
    tp_comp = _make_comparison(
        target_name="throughput",
        primary_metric="rmse",
        val_r2=0.9571,
        test_r2=0.9924,
        val_rmse=239.894,
        test_rmse=118.533,
        sym_drift=-67.7186,
        test_deg=0.0,
        test_imp=67.7186,
    )
    st_tp, r_tp = evaluate_optimization_acceptance(tp_comp, _sr_done("throughput"), tp_rule)
    assert st_tp == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED
    assert any("favorable val-to-test" in r.lower() for r in r_tp)
    assert not any("degradation" in r.lower() for r in r_tp)

    cost_rule = build_default_acceptance_rules()["cost"]
    cost_comp = _make_comparison(
        target_name="cost",
        primary_metric="mae",
        val_r2=0.9589,
        test_r2=0.9500,
        val_mae=112.52,
        test_mae=205.55,
        sym_drift=58.4966,
        test_deg=58.4966,
        test_imp=0.0,
    )
    st_cost, r_cost = evaluate_optimization_acceptance(cost_comp, _sr_done("cost"), cost_rule)
    assert st_cost == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED
    assert any("degradation" in r.lower() and "'mae'" in r.lower() for r in r_cost)

    # Verify cost distribution shift summary records val vs test mean & bias end-to-end
    import pandas as pd

    val_df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "architecture_id": ["a1", "a2", "a3"], "monthly_cost": [500.0, 520.0, 540.0]})
    test_df = pd.DataFrame({"x": [4.0, 5.0, 6.0], "architecture_id": ["a4", "a5", "a6"], "monthly_cost": [1400.0, 1500.0, 1600.0]})
    t_rule = TargetAcceptanceRule(target_name="cost", target_col="monthly_cost", unit="USD/month")
    rep = compare_baseline_and_optimized(
        target_rule=t_rule,
        opt_rule=cost_rule,
        baseline_model_name="xgb",
        baseline_pipe=_PicklableConstPipe(400.0),
        baseline_train_time_sec=0.1,
        optimized_model_name="xgb_opt",
        optimized_pipe=_PicklableConstPipe(500.0),
        optimized_train_time_sec=0.1,
        search_result=_sr_done("cost"),
        val_df=val_df,
        test_df=test_df,
        feature_cols=["x"],
        evaluator_fn=evaluate_optimization_acceptance,
    )
    assert rep.primary_metric == "mae"
    assert rep.distribution_shift is not None
    assert rep.distribution_shift.shift_detected is True
    assert rep.distribution_shift.test_mean_residual == pytest.approx(-1000.0)
    assert rep.distribution_shift.test_underprediction_pct == pytest.approx(100.0)
    assert rep.validation_test_variance_warning is True


# ---------------------------------------------------------------------------
# PART 4 & PART 6 (F-04, F-06): Cost bounds + upfront custom validation
# ---------------------------------------------------------------------------


def test_f04_and_f06_cost_search_space_bounds_and_upfront_grid_validation():
    cost_space = build_default_search_spaces()["cost"]
    assert cost_space.parameters["n_estimators"].low == 50
    assert cost_space.parameters["n_estimators"].high == 225
    assert cost_space.parameters["n_estimators"].step == 25
    dists = build_random_search_distributions(cost_space)
    assert dists["regressor__n_estimators"] == [50, 75, 100, 125, 150, 175, 200, 225]

    # Upfront custom grid validation errors
    with pytest.raises(ValueError, match="empty"):
        validate_custom_param_grid({})
    with pytest.raises(ValueError, match="non-empty list"):
        validate_custom_param_grid({"learning_rate": []})
    with pytest.raises(ValueError, match="Unsupported"):
        validate_custom_param_grid({"bad_param": [1, 2]})
    with pytest.raises(ValueError, match="max_depth"):
        validate_custom_param_grid({"max_depth": [2.5]})
    with pytest.raises(ValueError, match="learning_rate"):
        validate_custom_param_grid({"learning_rate": [True]})
    with pytest.raises(ValueError, match="tree_method"):
        validate_custom_param_grid({"tree_method": ["quantum"]})
    with pytest.raises(ValueError, match="gblinear"):
        validate_custom_param_grid({"booster": ["gblinear"], "max_depth": [3]})
    with pytest.raises(ValueError, match="not divisible"):
        bad_space = cost_space.model_copy(
            update={
                "parameters": {
                    **cost_space.parameters,
                    "n_estimators": NumericHyperparamSpec(
                        name="n_estimators", param_type="int", low=50, high=220, step=25, grid_values=[75, 150]
                    ),
                }
            }
        )
        validate_search_space(bad_space)

    # Upfront rejection occurs BEFORE running optimizer fit
    df = make_opt_dataset(n_archs=9, reps_per_arch=3, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.GRID_SEARCH,
        budget=SearchBudgetConfig(max_grid_candidates=12, cv_folds=3, random_seed=42),
    )
    with pytest.raises(ValueError, match="subsample"):
        Phase9OptimizationRunner(config=cfg).run(
            df,
            targets=["latency"],
            custom_param_grids={"latency": {"subsample": [1.5]}},
            persist_artifacts=False,
        )


# ---------------------------------------------------------------------------
# PART 5 (F-05): Optional phase8_champion baseline mode
# ---------------------------------------------------------------------------


def test_f05_phase8_champion_baseline_mode_and_failure_checks(tmp_path):
    df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42)
    p8_dir = tmp_path / "p8_models"
    p8 = Phase8EvaluationPipeline(random_state=42, fast_mode=True)
    p8_rep, _ = p8.run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency"],
        models_to_train=["linear_regression", "random_forest"],
        inspect_disk=False,
        artifact_dir=str(p8_dir),
    )
    expected_champ = p8_rep.target_reports["latency"].selected_model

    # 1. Valid phase8_champion run
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.OPTUNA,
        budget=SearchBudgetConfig(max_trials=3, timeout_sec=30.0, cv_folds=3, random_seed=42),
        artifact_root=str(tmp_path / "p9_opt"),
    )
    runner = Phase9OptimizationRunner(config=cfg)
    summary = runner.run(
        df,
        targets=["latency"],
        baseline_mode="phase8_champion",
        phase8_artifact_dir=str(p8_dir),
        persist_artifacts=True,
    )
    rec = summary.target_experiments["latency"]
    assert rec.baseline_mode == "phase8_champion"
    assert rec.baseline_model_id == f"phase8_champion_{expected_champ}"
    assert rec.baseline_lineage["selected_model"] == expected_champ
    assert rec.comparison.baseline_model_name == expected_champ

    # 2. Missing champion directory -> explicit FileNotFoundError
    with pytest.raises(FileNotFoundError):
        runner.run(
            df,
            targets=["latency"],
            baseline_mode="phase8_champion",
            phase8_artifact_dir=str(tmp_path / "does_not_exist"),
            persist_artifacts=False,
        )

    # 3. Incompatible feature schema -> explicit ValueError
    with pytest.raises(ValueError, match="Incompatible feature schema"):
        runner.run(
            df,
            targets=["latency"],
            feature_cols=["architecture_pattern", "service_count", "rps"],
            baseline_mode="phase8_champion",
            phase8_artifact_dir=str(p8_dir),
            persist_artifacts=False,
        )

    # 4. Incompatible target metadata -> explicit ValueError
    rep_file = p8_dir / "latency" / "evaluation_report.json"
    bad_rep = json.loads(rep_file.read_text(encoding="utf-8"))
    bad_rep["target_col"] = "wrong_col"
    rep_file.write_text(json.dumps(bad_rep), encoding="utf-8")
    with pytest.raises(ValueError, match="Target mismatch"):
        runner.run(
            df,
            targets=["latency"],
            baseline_mode="phase8_champion",
            phase8_artifact_dir=str(p8_dir),
            persist_artifacts=False,
        )


# ---------------------------------------------------------------------------
# PART 7 & PART 8 (F-07, F-08): Pruned trials, MAPE formatting, Timeout, Early Stopping, Grid Failures, Determinism
# ---------------------------------------------------------------------------


def test_f07_and_f08a_pruned_trials_backward_compat_and_mape_markdown(tmp_path):
    # Backward compatibility: legacy JSON missing pruned_trials/baseline_mode parses cleanly as defaults
    df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.GRID_SEARCH,
        budget=SearchBudgetConfig(max_grid_candidates=8, cv_folds=3, random_seed=42),
        artifact_root=str(tmp_path / "p9_grid"),
    )
    summary = Phase9OptimizationRunner(config=cfg).run(
        df,
        targets=["latency"],
        custom_param_grids={"latency": {"n_estimators": [30], "max_depth": [3], "learning_rate": [0.1]}},
        persist_artifacts=True,
    )
    rec = summary.target_experiments["latency"]
    assert rec.pruned_trials == 0
    assert rec.effective_n_estimators == 30

    raw_json = json.loads(Path(rec.artifact_paths["experiment_record"]).read_text(encoding="utf-8"))
    raw_json.pop("pruned_trials", None)
    raw_json.pop("baseline_mode", None)
    raw_json.pop("effective_n_estimators", None)
    reloaded = ExperimentRecord.model_validate(raw_json)
    assert reloaded.pruned_trials == 0
    assert reloaded.baseline_mode == "default"

    # Markdown MAPE formatting: numeric in JSON, formatted with '%' or 'omitted' in Markdown
    for mape_val, expect_str in [(12.34, "12.34%"), (-25.7, "-25.7%"), (0.0, "0.0%"), (None, "omitted")]:
        c_mod = rec.comparison.model_copy(update={"mape_improvement_pct": mape_val})
        rec_mod = rec.model_copy(update={"comparison": c_mod})
        md = OptimizationArtifactManager.render_target_markdown(rec_mod)
        assert expect_str in md
        assert isinstance(rec_mod.comparison.mape_improvement_pct, (float, type(None)))


def test_f08b_optuna_timeout_limits_duration_and_preserves_partial_trials(monkeypatch):
    df = make_opt_dataset(n_archs=9, reps_per_arch=3, seed=42)
    splitter = LeakageSafeSplitter(random_seed=42)
    train_df, _, _, _ = splitter.split(df, scenario=SplitScenario.UNSEEN_ARCHITECTURES)
    cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
        train_df, SplitScenario.UNSEEN_ARCHITECTURES, n_splits=3
    )
    feature_cols = ["architecture_pattern", "database", "cache", "service_count", "rps"]
    X_train = train_df[feature_cols].copy()
    y_train = train_df["p99"].to_numpy(dtype=float)

    from ml.src.models.optimization import optuna_optimizer

    def slow_eval(*args, **kwargs):
        time.sleep(0.25)
        return (-10.0, 8.0, 10.0, 0.85, False)

    monkeypatch.setattr(optuna_optimizer, "evaluate_cv_folds", slow_eval)

    res = OptunaXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=build_default_search_spaces()["latency"],
        budget=SearchBudgetConfig(max_trials=20, timeout_sec=0.6, cv_folds=3, random_seed=42, enable_pruning=False),
    )
    assert res.status == OptimizationRunStatus.PARTIALLY_COMPLETED
    assert 1 <= res.total_trials_attempted < 20
    assert res.successful_trials >= 1
    assert res.search_duration_sec < 3.0
    assert any("timeout" in w.lower() for w in res.warnings)


def test_f08c_early_stopping_refit_and_effective_estimators(tmp_path):
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.GRID_SEARCH,
        budget=SearchBudgetConfig(
            max_grid_candidates=4,
            cv_folds=3,
            early_stopping_rounds=2,
            random_seed=42,
        ),
        artifact_root=str(tmp_path / "p9_es"),
    )
    runner = Phase9OptimizationRunner(config=cfg)

    # Grouped early stopping (uses grouped internal train holdout)
    sum_grp = runner.run(
        df,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency"],
        custom_param_grids={"latency": {"n_estimators": [80], "max_depth": [3], "learning_rate": [0.15]}},
        persist_artifacts=False,
    )
    rec_grp = sum_grp.target_experiments["latency"]
    assert rec_grp.effective_n_estimators is not None
    assert 1 <= rec_grp.effective_n_estimators <= 80
    assert any("early stopping enabled" in n.lower() and "grouped" in n.lower() for n in rec_grp.reproducibility_notes)

    # Temporal early stopping (uses chronological tail train holdout)
    sum_tmp = runner.run(
        df,
        split_scenario=SplitScenario.FUTURE_OBSERVATIONS,
        targets=["latency"],
        custom_param_grids={"latency": {"n_estimators": [60], "max_depth": [3], "learning_rate": [0.15]}},
        persist_artifacts=False,
    )
    rec_tmp = sum_tmp.target_experiments["latency"]
    assert rec_tmp.effective_n_estimators is not None
    assert any("temporal train-internal tail holdout" in n.lower() for n in rec_tmp.reproducibility_notes)


def test_f08d_grid_search_failed_candidates_tracking(monkeypatch):
    df = make_opt_dataset(n_archs=9, reps_per_arch=3, seed=42)
    splitter = LeakageSafeSplitter(random_seed=42)
    train_df, _, _, _ = splitter.split(df, scenario=SplitScenario.UNSEEN_ARCHITECTURES)
    cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
        train_df, SplitScenario.UNSEEN_ARCHITECTURES, n_splits=3
    )
    feature_cols = ["architecture_pattern", "database", "cache", "service_count", "rps"]
    X_train = train_df[feature_cols].copy()
    y_train = train_df["p99"].to_numpy(dtype=float)

    from xgboost import XGBRegressor

    orig_fit = XGBRegressor.fit

    def flaky_fit(self, X, y, *args, **kwargs):
        if getattr(self, "max_depth", None) == 6:
            raise RuntimeError("Simulated candidate fit error at max_depth=6")
        return orig_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", flaky_fit)

    # Partial failure -> max_depth=6 fails, max_depth=3 succeeds
    res_part = GridSearchXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=build_default_search_spaces()["latency"],
        budget=SearchBudgetConfig(max_grid_candidates=8, cv_folds=3, random_seed=42),
        custom_param_grid={"max_depth": [3, 6], "n_estimators": [20], "learning_rate": [0.1]},
    )
    assert res_part.status == OptimizationRunStatus.PARTIALLY_COMPLETED
    assert res_part.failed_trials == 1
    assert res_part.successful_trials == 1
    assert res_part.best_params["max_depth"] == 3

    # Complete failure -> FAILED, best_params None
    res_fail = GridSearchXGBoostOptimizer().optimize(
        target_name="latency",
        feature_cols=feature_cols,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        cv_groups=cv_groups,
        cv_strategy_desc=cv_desc,
        search_space=build_default_search_spaces()["latency"],
        budget=SearchBudgetConfig(max_grid_candidates=8, cv_folds=3, random_seed=42),
        custom_param_grid={"max_depth": [6], "n_estimators": [20], "learning_rate": [0.1]},
    )
    assert res_fail.status == OptimizationRunStatus.FAILED
    assert res_fail.best_params is None
    assert res_fail.failed_trials == 1


def test_f08e_and_f08f_pruned_trial_metadata_and_runner_same_seed_determinism(tmp_path):
    df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42)
    cfg = OptimizationConfig(
        strategy=OptimizationStrategy.OPTUNA,
        budget=SearchBudgetConfig(max_trials=6, timeout_sec=180.0, cv_folds=3, random_seed=42, enable_pruning=True),
        artifact_root=str(tmp_path / "run_1"),
    )
    runner1 = Phase9OptimizationRunner(config=cfg)
    s1 = runner1.run(df, targets=["latency", "cost"], persist_artifacts=True)

    cfg2 = cfg.model_copy(update={"artifact_root": str(tmp_path / "run_2")})
    runner2 = Phase9OptimizationRunner(config=cfg2)
    s2 = runner2.run(df, targets=["latency", "cost"], persist_artifacts=True)

    assert s1.dataset_fingerprint == s2.dataset_fingerprint
    for tgt in ("latency", "cost"):
        r1 = s1.target_experiments[tgt]
        r2 = s2.target_experiments[tgt]
        assert r1.best_params == r2.best_params
        assert r1.pruned_trials == r2.pruned_trials == sum(1 for t in r1.trials if t.status == "PRUNED")
        assert r1.failed_trials == r2.failed_trials == sum(1 for t in r1.trials if t.status == "FAIL")
        assert r1.successful_trials == r2.successful_trials == sum(1 for t in r1.trials if t.status == "COMPLETE")
        assert r1.cv_scores == r2.cv_scores
        assert r1.test_scores == r2.test_scores
        assert r1.acceptance_status == r2.acceptance_status

        disk_rec = ExperimentRecord.model_validate_json(
            Path(r1.artifact_paths["experiment_record"]).read_text(encoding="utf-8")
        )
        assert disk_rec.pruned_trials == r1.pruned_trials
