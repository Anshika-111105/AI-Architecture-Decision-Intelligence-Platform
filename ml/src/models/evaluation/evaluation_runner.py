from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models.evaluation.acceptance import evaluate_candidate_acceptance
from ml.src.models.evaluation.config import (
    Phase10EvaluationConfig,
    build_default_phase10_acceptance_rules,
)
from ml.src.models.evaluation.cross_validation import (
    _build_candidate_pipeline,
    fit_frozen_candidate,
    run_identical_fold_cv,
)
from ml.src.models.evaluation.model_comparison import build_target_comparison_matrix
from ml.src.models.evaluation.optimization_review import (
    extract_phase9_best_params_by_target,
    load_phase9_summary_and_experiments,
    review_phase9_experiments,
)
from ml.src.models.evaluation.model_selection import select_final_model_for_target
from ml.src.models.evaluation.reporting import save_phase10_artifacts
from ml.src.models.evaluation.reproducibility import (
    audit_test_set_integrity,
    build_reproducibility_record,
    log_phase10_to_mlflow,
)
from ml.src.models.evaluation.schemas import (
    CandidateAcceptanceAssessment,
    Phase10AcceptanceStatus,
    Phase10EvaluationReport,
    Phase10TargetAcceptanceRule,
    SelectionOutcomeStatus,
    TargetComparisonMatrix,
    TargetSelectionDecision,
    TestSetIntegrityStatus,
)
from ml.src.models.optimization.experiment_tracker import ExperimentTracker
from ml.src.models.preprocessing import PHASE8_TARGETS, assert_no_target_leakage, compute_derived_targets
from ml.src.models.provenance import EvaluationScenario, prepare_source_aware_splits
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario
from ml.src.models.target_evaluator import (
    TargetAcceptanceRule,
    _filter_valid_target_rows,
    build_default_target_rules,
    compute_residual_summary,
    compute_safe_target_metrics,
)


class Phase10EvaluationRunner:
    """
    End-to-end Phase 10 evaluation & model selection orchestrator enforcing:
      1. Test-set integrity verification before selection / threshold locking
      2. Frozen pre-test acceptance rules aligned with Phase 8/9 policies
      3. Identical grouped/temporal CV folds across all candidate models
      4. Paired fold-level statistical comparison + simplicity/latency tie-breaking
      5. Phase 9 hyperparameter optimization audit without modifying Phase 9 artifacts
      6. Single-use final holdout evaluation ONLY when test integrity is verified fresh
    """

    def __init__(
        self,
        config: Optional[Phase10EvaluationConfig] = None,
        target_rules: Optional[Dict[str, TargetAcceptanceRule]] = None,
        acceptance_rules: Optional[Dict[str, Phase10TargetAcceptanceRule]] = None,
    ):
        self.config = config or Phase10EvaluationConfig()
        self.target_rules = target_rules or build_default_target_rules()
        self.acceptance_rules = acceptance_rules or build_default_phase10_acceptance_rules(
            practical_thresholds_team_approved=self.config.practical_thresholds_team_approved,
            require_real_data_for_full_approval=self.config.require_real_data_for_full_approval,
        )

    @staticmethod
    def inspect_anshika_dependencies() -> Dict[str, Any]:
        """Verifies which Phase 10 Anshika evaluation/error modules actually exist in the repo."""
        shap_path = Path("ml/src/explainability/shap_explainer.py")
        shap_nonempty = shap_path.exists() and shap_path.stat().st_size > 10
        return {
            "target_metrics_and_residuals_verified": True,
            "target_metrics_provider": "ml/src/models/target_evaluator.py::compute_safe_target_metrics",
            "residual_summary_provider": "ml/src/models/target_evaluator.py::compute_residual_summary",
            "standalone_segment_error_analysis_present": False,
            "segment_fallback_adapter": "ml/src/models/evaluation/cross_validation.py::analyze_oof_segments",
            "shap_explainer_implemented": bool(shap_nonempty),
            "pending_dependencies": [
                "Standalone Anshika prediction error & residual pattern diagnostics module (currently interfaced via Phase 8 residual summary + OOF segment adapter).",
                "SHAP implementation (`ml/src/explainability/shap_explainer.py` is currently empty; scheduled for later phase).",
            ],
        }

    def run(
        self,
        df: pd.DataFrame,
        evaluation_scenario: EvaluationScenario = EvaluationScenario.SIMULATION_ONLY,
        split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        targets: Optional[Sequence[str]] = None,
        feature_cols: Optional[List[str]] = None,
        min_real_holdout_samples: int = 3,
        fresh_holdout_df: Optional[pd.DataFrame] = None,
        anshika_segment_diagnostics: Optional[Dict[str, Any]] = None,
        persist_artifacts: bool = True,
        report_dir: Optional[str] = None,
    ) -> Phase10EvaluationReport:
        run_id = f"p10eval_{uuid.uuid4().hex[:8]}"
        work_df = df.copy()
        if {"throughput", "p99"}.issubset(work_df.columns) and "scalability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)
        elif "error_rate" in work_df.columns and "reliability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)

        dataset_fp = ExperimentTracker.compute_dataset_fingerprint(work_df)
        target_list = list(targets) if targets is not None else list(PHASE8_TARGETS)
        splitter = LeakageSafeSplitter(random_seed=self.config.random_seed)

        train_df, val_df, test_df, split_rep, prov_summary = prepare_source_aware_splits(
            df=work_df,
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            splitter=splitter,
            min_real_holdout_samples=min_real_holdout_samples,
        )

        # Verify test-set integrity BEFORE running evaluation/selection
        dev_combined = (
            pd.concat([train_df, val_df], ignore_index=True)
            if train_df is not None and val_df is not None
            else train_df
        )
        test_audit = audit_test_set_integrity(
            dataset_fingerprint=dataset_fp,
            optimization_artifact_root=self.config.optimization_artifact_root,
            fresh_holdout_df=fresh_holdout_df,
            dev_df=dev_combined,
        )
        anshika_status = self.inspect_anshika_dependencies()

        if not prov_summary.feasible or train_df is None or val_df is None:
            status = (
                "INSUFFICIENT_REAL_DATA"
                if evaluation_scenario == EvaluationScenario.REAL_EXPERIMENT_HOLDOUT
                else "INFEASIBLE"
            )
            decisions = {
                tgt: TargetSelectionDecision(
                    target_name=tgt,
                    target_col=self.target_rules[tgt].target_col if tgt in self.target_rules else tgt,
                    unit=self.target_rules[tgt].unit if tgt in self.target_rules else "unknown",
                    selection_status=SelectionOutcomeStatus.INSUFFICIENT_EVIDENCE,
                    selected_model=None,
                    acceptance_status=Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE,
                    primary_metric=self.acceptance_rules[tgt].primary_metric if tgt in self.acceptance_rules else "rmse",
                    selection_justification=prov_summary.feasibility_reason or "Insufficient data for scenario.",
                    known_limitations=[prov_summary.feasibility_reason or "Infeasible provenance split."],
                    final_test_status="NOT_EVALUATED",
                )
                for tgt in target_list
            }
            report = Phase10EvaluationReport(
                report_id=run_id,
                evaluation_scenario=evaluation_scenario,
                split_scenario=split_scenario,
                test_integrity_audit=test_audit,
                provenance_summary=prov_summary,
                split_validation=split_rep,
                anshika_dependency_status=anshika_status,
                acceptance_rules={k: v for k, v in self.acceptance_rules.items() if k in target_list},
                selection_decisions=decisions,
                pipeline_status=status,
                limitations=[prov_summary.feasibility_reason or "Scenario infeasible."],
            )
            if persist_artifacts:
                save_phase10_artifacts(report, artifact_root=self.config.evaluation_artifact_root, report_dir=report_dir)
            return report

        feats = feature_cols or [c for c in ALL_FEATURE_COLUMNS if c in train_df.columns and c in val_df.columns]
        assert_no_target_leakage(feats)

        # Read Phase 9 optimization experiments strictly read-only
        p9_summary = load_phase9_summary_and_experiments(self.config.optimization_artifact_root)
        p9_best_params = extract_phase9_best_params_by_target(p9_summary)

        matrices: Dict[str, TargetComparisonMatrix] = {}
        assessments_by_target: Dict[str, Dict[str, CandidateAcceptanceAssessment]] = {}
        cv_candidates_by_target: Dict[str, Dict[str, Any]] = {}
        val_r2_by_target: Dict[str, Dict[str, Optional[float]]] = {}
        all_fold_ids: List[int] = []

        # Step A: Identical-fold CV across candidates strictly inside train_df, plus unseen validation check on val_df
        for tgt in target_list:
            t_rule = self.target_rules.get(tgt)
            acc_rule = self.acceptance_rules.get(tgt)
            if t_rule is None or acc_rule is None or t_rule.target_col not in train_df.columns or t_rule.target_col not in val_df.columns:
                continue

            clean_tr, _ = _filter_valid_target_rows(train_df, t_rule)
            clean_va, _ = _filter_valid_target_rows(val_df, t_rule)
            if len(clean_tr) < max(t_rule.min_train_samples, self.config.cv_folds * 2) or len(clean_va) < 2:
                continue

            summaries, missing, cv_desc, fold_ids = run_identical_fold_cv(
                dev_df=clean_tr,
                target_rule=t_rule,
                feature_cols=feats,
                candidate_names=list(self.config.candidate_models),
                split_scenario=split_scenario,
                cv_folds=self.config.cv_folds,
                random_state=self.config.random_seed,
                fast_mode=self.config.fast_mode,
                optimized_xgb_params=p9_best_params.get(tgt),
                anshika_segment_diagnostics=anshika_segment_diagnostics,
            )
            if not all_fold_ids:
                all_fold_ids = fold_ids

            # Optional naive_mean CV anchor so no model below trivial mean gets accepted
            naive_sum, _, _, _ = run_identical_fold_cv(
                dev_df=clean_tr,
                target_rule=t_rule,
                feature_cols=feats,
                candidate_names=["naive_mean"],
                split_scenario=split_scenario,
                cv_folds=self.config.cv_folds,
                random_state=self.config.random_seed,
                fast_mode=self.config.fast_mode,
            )
            naive_rmse = naive_sum["naive_mean"].rmse_stats.mean if "naive_mean" in naive_sum else None

            # Evaluate val_df (fitted on clean_tr only, NEVER test_df) for pre-selection validation R² check (F-01 guard)
            X_tr_all = clean_tr[feats].copy()
            y_tr_all = clean_tr[t_rule.target_col].to_numpy(dtype=np.float64)
            X_va_all = clean_va[feats].copy()
            y_va_all = clean_va[t_rule.target_col].to_numpy(dtype=np.float64)
            val_r2_map: Dict[str, Optional[float]] = {}
            for m_name in summaries:
                try:
                    pipe_v = _build_candidate_pipeline(
                        model_name=m_name,
                        feature_cols=feats,
                        X_sample=X_tr_all,
                        random_state=self.config.random_seed,
                        fast_mode=self.config.fast_mode,
                        optimized_xgb_params=p9_best_params.get(tgt),
                    )
                    pipe_v.fit(X_tr_all, y_tr_all)
                    pred_v = pipe_v.predict(X_va_all)
                    vm = compute_safe_target_metrics(
                        y_va_all, pred_v, unit=t_rule.unit, mape_min_denominator=t_rule.mape_min_denominator
                    )
                    val_r2_map[m_name] = vm.r2
                except Exception:
                    val_r2_map[m_name] = None
            val_r2_by_target[tgt] = val_r2_map

            matrix = build_target_comparison_matrix(
                target_name=tgt,
                target_col=t_rule.target_col,
                unit=t_rule.unit,
                primary_metric=acc_rule.primary_metric,
                cv_strategy=cv_desc,
                n_folds=len(fold_ids),
                candidates=summaries,
                missing_candidates=missing,
            )
            matrices[tgt] = matrix
            cv_candidates_by_target[tgt] = summaries

        # Step B: Review Phase 9 optimization experiments alongside identical-fold CV results
        p9_reviews = review_phase9_experiments(
            targets=target_list,
            p9_summary=p9_summary,
            cv_candidates_by_target=cv_candidates_by_target,
        )

        # Step C: Acceptance evaluation & pre-test selection per target
        decisions: Dict[str, TargetSelectionDecision] = {}
        for tgt in target_list:
            if tgt not in matrices:
                t_rule = self.target_rules.get(tgt)
                acc_rule = self.acceptance_rules.get(tgt)
                decisions[tgt] = TargetSelectionDecision(
                    target_name=tgt,
                    target_col=t_rule.target_col if t_rule else tgt,
                    unit=t_rule.unit if t_rule else "unknown",
                    selection_status=SelectionOutcomeStatus.INSUFFICIENT_EVIDENCE,
                    selected_model=None,
                    acceptance_status=Phase10AcceptanceStatus.INSUFFICIENT_EVIDENCE,
                    primary_metric=acc_rule.primary_metric if acc_rule else "rmse",
                    selection_justification=f"Target '{tgt}' missing columns or insufficient clean development rows.",
                    known_limitations=["Target excluded without fabricating missing observations."],
                    final_test_status="NOT_EVALUATED",
                )
                continue

            acc_rule = self.acceptance_rules[tgt]
            p9_rev = p9_reviews.get(tgt)
            naive_s, _, _, _ = run_identical_fold_cv(
                dev_df=_filter_valid_target_rows(train_df, self.target_rules[tgt])[0],
                target_rule=self.target_rules[tgt],
                feature_cols=feats,
                candidate_names=["naive_mean"],
                split_scenario=split_scenario,
                cv_folds=self.config.cv_folds,
                random_state=self.config.random_seed,
                fast_mode=True,
            )
            naive_rmse = naive_s["naive_mean"].rmse_stats.mean if "naive_mean" in naive_s else None

            tgt_ass: Dict[str, CandidateAcceptanceAssessment] = {}
            for m_name, cand_sum in matrices[tgt].candidates.items():
                tgt_ass[m_name] = evaluate_candidate_acceptance(
                    candidate=cand_sum,
                    rule=acc_rule,
                    provenance=prov_summary,
                    val_r2=val_r2_by_target.get(tgt, {}).get(m_name),
                    p9_review=p9_rev,
                    naive_cv_rmse=naive_rmse,
                )
            assessments_by_target[tgt] = tgt_ass

            decision = select_final_model_for_target(
                matrix=matrices[tgt],
                assessments=tgt_ass,
                rule=acc_rule,
                comparable_std_multiplier=self.config.comparable_std_multiplier,
            )

            # Step D: Single-use Final Holdout Evaluation ONLY after selection is frozen & ONLY if fresh untouched!
            active_holdout = fresh_holdout_df if (fresh_holdout_df is not None and not fresh_holdout_df.empty) else test_df
            if (
                decision.selected_model is not None
                and test_audit.status == TestSetIntegrityStatus.FRESH_UNTOUCHED_SINGLE_USE
                and active_holdout is not None
                and not active_holdout.empty
                and self.target_rules[tgt].target_col in active_holdout.columns
            ):
                t_rule = self.target_rules[tgt]
                clean_dev_all, _ = _filter_valid_target_rows(pd.concat([train_df, val_df], ignore_index=True), t_rule)
                clean_holdout, _ = _filter_valid_target_rows(active_holdout, t_rule)
                if len(clean_holdout) >= t_rule.min_test_samples:
                    frozen_pipe = fit_frozen_candidate(
                        model_name=decision.selected_model,
                        dev_df=clean_dev_all,
                        target_rule=t_rule,
                        feature_cols=feats,
                        random_state=self.config.random_seed,
                        fast_mode=self.config.fast_mode,
                        optimized_xgb_params=p9_best_params.get(tgt),
                    )
                    X_te = clean_holdout[feats].copy()
                    y_te = clean_holdout[t_rule.target_col].to_numpy(dtype=np.float64)
                    pred_te = frozen_pipe.predict(X_te)
                    fin_m = compute_safe_target_metrics(
                        y_te, pred_te, unit=t_rule.unit, mape_min_denominator=t_rule.mape_min_denominator
                    )
                    fin_res = compute_residual_summary(y_te, pred_te, unit=t_rule.unit)
                    src_te: Dict[str, Any] = {}
                    if "source_classification" in clean_holdout.columns:
                        for src_val in sorted(clean_holdout["source_classification"].dropna().astype(str).unique()):
                            msk = (clean_holdout["source_classification"].astype(str) == src_val).to_numpy()
                            src_te[src_val] = compute_safe_target_metrics(
                                y_te[msk], pred_te[msk], unit=t_rule.unit, mape_min_denominator=t_rule.mape_min_denominator
                            )
                    decision = decision.model_copy(
                        update={
                            "final_test_status": "EVALUATED_SINGLE_USE",
                            "final_test_metrics": fin_m,
                            "final_test_residuals": fin_res,
                            "final_source_test_metrics": src_te,
                        }
                    )
            elif decision.selected_model is not None and test_audit.status == TestSetIntegrityStatus.COMPROMISED_REPEATED_EXAMINATION:
                decision = decision.model_copy(
                    update={
                        "final_test_status": "PENDING_FRESH_UNSEEN_DATA (EXISTING_HOLD_COMPROMISED)",
                    }
                )

            decisions[tgt] = decision

        model_identities: Dict[str, Dict[str, str]] = {}
        for tgt, rev in p9_reviews.items():
            if rev.experiment_found:
                model_identities[tgt] = {
                    "phase9_experiment_id": str(rev.experiment_id),
                    "baseline_model": str(rev.baseline_model),
                    "optimized_model": str(rev.optimized_model),
                }

        mlflow_status = log_phase10_to_mlflow(run_id, self.config, dataset_fp, decisions)
        repro = build_reproducibility_record(
            run_id=run_id,
            config=self.config,
            dataset_fingerprint=dataset_fp,
            split_scenario=split_scenario,
            evaluation_scenario=evaluation_scenario,
            split_validation=split_rep,
            provenance=prov_summary,
            fold_ids=all_fold_ids,
            model_identities=model_identities,
            mlflow_status=mlflow_status,
        )

        limitations = list(prov_summary.disclosures)
        limitations.extend(test_audit.findings)
        limitations.extend(anshika_status["pending_dependencies"])
        if not self.config.practical_thresholds_team_approved:
            limitations.append(
                "Practical architecture-decision unit error limits and interactive latency SLAs have not yet received formal team sign-off (status=`PENDING_TEAM_APPROVAL`)."
            )

        report = Phase10EvaluationReport(
            report_id=run_id,
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            test_integrity_audit=test_audit,
            provenance_summary=prov_summary,
            split_validation=split_rep,
            anshika_dependency_status=anshika_status,
            comparison_matrices=matrices,
            optimization_reviews=p9_reviews,
            acceptance_rules={k: v for k, v in self.acceptance_rules.items() if k in target_list},
            candidate_assessments=assessments_by_target,
            selection_decisions=decisions,
            reproducibility=repro,
            pipeline_status="COMPLETED",
            limitations=limitations,
        )

        if persist_artifacts:
            save_phase10_artifacts(
                report,
                artifact_root=self.config.evaluation_artifact_root,
                report_dir=report_dir,
            )

        return report
