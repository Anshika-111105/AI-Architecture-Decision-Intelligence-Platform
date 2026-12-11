from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models.optimization._base import build_xgb_pipeline
from ml.src.models.optimization.acceptance import evaluate_optimization_acceptance
from ml.src.models.optimization.artifacts import OptimizationArtifactManager
from ml.src.models.optimization.comparison import compare_baseline_and_optimized
from ml.src.models.optimization.config import OptimizationConfig
from ml.src.models.optimization.experiment_tracker import ExperimentTracker
from ml.src.models.optimization.grid_search_optimizer import GridSearchXGBoostOptimizer
from ml.src.models.optimization.optuna_optimizer import OptunaXGBoostOptimizer
from ml.src.models.optimization.random_search_optimizer import RandomSearchXGBoostOptimizer
from ml.src.models.optimization.schemas import (
    ExperimentRecord,
    OptimizationAcceptanceStatus,
    OptimizationRunStatus,
    OptimizationStrategy,
    Phase9OptimizationSummary,
    TargetSearchSpace,
    utc_now_iso,
)
from ml.src.models.optimization.search_spaces import (
    build_default_search_spaces,
    validate_custom_param_grid,
    validate_search_space,
)
from ml.src.models.preprocessing import PHASE8_TARGETS, assert_no_target_leakage, compute_derived_targets
from ml.src.models.provenance import EvaluationScenario, prepare_source_aware_splits
from ml.src.models.splitting import LeakageSafeSplitter, SplitScenario
from ml.src.models.target_evaluator import (
    IndependentTargetEvaluationReport,
    TargetAcceptanceRule,
    _build_adaptive_preprocessor,
    _filter_valid_target_rows,
    build_default_target_rules,
)
from ml.src.models.train import get_model_candidates

logger = logging.getLogger("ADIP_Phase9_Runner")


class Phase9OptimizationRunner:
    """
    Orchestrates reproducible, leakage-safe, target-independent hyperparameter
    optimization extending Phase 8's splitting, provenance, preprocessing, and evaluation.
    """

    def __init__(
        self,
        config: Optional[OptimizationConfig] = None,
        search_spaces: Optional[Dict[str, TargetSearchSpace]] = None,
        target_rules: Optional[Dict[str, TargetAcceptanceRule]] = None,
    ):
        self.config = config or OptimizationConfig()
        self.search_spaces = search_spaces or build_default_search_spaces()
        self.target_rules = target_rules or build_default_target_rules()
        self.tracker = ExperimentTracker(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
        )
        self.artifacts = OptimizationArtifactManager(artifact_root=self.config.artifact_root)

    def _get_optimizer(self, strategy: OptimizationStrategy):
        if strategy == OptimizationStrategy.OPTUNA:
            return OptunaXGBoostOptimizer()
        if strategy == OptimizationStrategy.GRID_SEARCH:
            return GridSearchXGBoostOptimizer()
        if strategy == OptimizationStrategy.RANDOM_SEARCH:
            return RandomSearchXGBoostOptimizer()
        raise ValueError(f"Unsupported optimization strategy: {strategy}")

    def run(
        self,
        df: pd.DataFrame,
        strategy: Optional[OptimizationStrategy] = None,
        evaluation_scenario: EvaluationScenario = EvaluationScenario.SIMULATION_ONLY,
        split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        targets: Optional[Sequence[str]] = None,
        feature_cols: Optional[List[str]] = None,
        baseline_model_name: str = "xgboost",
        baseline_mode: str = "default",
        phase8_artifact_dir: Optional[str] = "ml/artifacts/phase8_evaluated",
        persist_artifacts: bool = True,
        min_real_holdout_samples: int = 3,
        custom_param_grids: Optional[Dict[str, Dict[str, List[Any]]]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Phase9OptimizationSummary:
        """
        Executes independent hyperparameter optimization across requested Phase 8 targets.
        Hyperparameter search uses ONLY `train_df` with Phase 8 grouped/temporal CV;
        `val_df` informs acceptance checks; `test_df` is touched once for final comparison.
        Supports `baseline_mode="default"` (fits `baseline_model_name` on train) or
        `baseline_mode="phase8_champion"` (loads and validates saved Phase 8 champion artifact).
        """
        if baseline_mode not in ("default", "phase8_champion"):
            raise ValueError(
                f"Unsupported baseline_mode='{baseline_mode}'. Expected 'default' or 'phase8_champion'."
            )

        chosen_strategy = strategy or self.config.strategy
        budget = self.config.budget
        summary_id = f"p9opt_{uuid.uuid4().hex[:8]}"

        # Upfront search-space & custom grid validation before any expensive work
        target_list = list(targets) if targets is not None else list(PHASE8_TARGETS)
        for tgt in target_list:
            if tgt in self.search_spaces:
                validate_search_space(self.search_spaces[tgt])
            if custom_param_grids and tgt in custom_param_grids:
                validate_custom_param_grid(
                    custom_param_grids[tgt],
                    max_candidates=budget.max_grid_candidates,
                    prefixed_for_pipeline=True,
                )

        work_df = df.copy()
        if {"throughput", "p99"}.issubset(work_df.columns) and "scalability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)
        elif "error_rate" in work_df.columns and "reliability_score" not in work_df.columns:
            work_df = compute_derived_targets(work_df)

        dataset_fp = self.tracker.compute_dataset_fingerprint(work_df)
        splitter = LeakageSafeSplitter(random_seed=budget.random_seed)

        train_df, val_df, test_df, split_rep, prov_summary = prepare_source_aware_splits(
            df=work_df,
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            splitter=splitter,
            min_real_holdout_samples=min_real_holdout_samples,
        )

        experiments: Dict[str, ExperimentRecord] = {}
        accepted, cond_accepted, rejected, insuff, failed = [], [], [], [], []

        if not prov_summary.feasible or train_df is None or val_df is None or test_df is None:
            status = (
                "INSUFFICIENT_REAL_DATA"
                if evaluation_scenario == EvaluationScenario.REAL_EXPERIMENT_HOLDOUT
                else "INFEASIBLE"
            )
            summary = Phase9OptimizationSummary(
                summary_id=summary_id,
                optimization_strategy=chosen_strategy,
                evaluation_scenario=evaluation_scenario,
                split_scenario=split_scenario,
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                provenance_summary=prov_summary,
                split_validation=split_rep,
                target_experiments={},
                insufficient_data_targets=target_list,
                pipeline_status=status,
                limitations=[prov_summary.feasibility_reason or "Insufficient data for requested evaluation scenario."],
            )
            if persist_artifacts:
                self.artifacts.save_overall_summary(summary)
            return summary

        feats = feature_cols or [c for c in ALL_FEATURE_COLUMNS if c in train_df.columns and c in test_df.columns]
        assert_no_target_leakage(feats)

        for tgt in target_list:
            rec = self._optimize_single_target(
                target_name=tgt,
                strategy=chosen_strategy,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                feature_cols=feats,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                prov_summary=prov_summary,
                dataset_fp=dataset_fp,
                baseline_model_name=baseline_model_name,
                baseline_mode=baseline_mode,
                phase8_artifact_dir=phase8_artifact_dir,
                persist_artifacts=persist_artifacts,
                custom_param_grid=(custom_param_grids or {}).get(tgt),
                cancel_event=cancel_event,
            )
            experiments[tgt] = rec
            if rec.run_status == OptimizationRunStatus.FAILED:
                failed.append(tgt)
            if rec.acceptance_status == OptimizationAcceptanceStatus.ACCEPTED:
                accepted.append(tgt)
            elif rec.acceptance_status == OptimizationAcceptanceStatus.CONDITIONALLY_ACCEPTED:
                cond_accepted.append(tgt)
            elif rec.acceptance_status == OptimizationAcceptanceStatus.INSUFFICIENT_DATA:
                insuff.append(tgt)
            else:
                rejected.append(tgt)

        limitations = list(prov_summary.disclosures)
        limitations.append(
            "Phase 9 models are NOT automatically promoted to production; review acceptance status and provenance disclosures before deployment."
        )

        summary = Phase9OptimizationSummary(
            summary_id=summary_id,
            optimization_strategy=chosen_strategy,
            evaluation_scenario=evaluation_scenario,
            split_scenario=split_scenario,
            dataset_version=self.config.dataset_version,
            dataset_fingerprint=dataset_fp,
            provenance_summary=prov_summary,
            split_validation=split_rep,
            target_experiments=experiments,
            accepted_targets=accepted,
            conditionally_accepted_targets=cond_accepted,
            rejected_targets=rejected,
            insufficient_data_targets=insuff,
            failed_targets=failed,
            pipeline_status="COMPLETED",
            limitations=limitations,
        )
        if persist_artifacts:
            self.artifacts.save_overall_summary(summary)
        return summary

    @staticmethod
    def load_phase8_champion_baseline(
        target_name: str,
        target_rule: TargetAcceptanceRule,
        feature_cols: List[str],
        phase8_artifact_dir: Optional[str],
        X_sample: pd.DataFrame,
    ) -> Tuple[Pipeline, str, str, Dict[str, Any]]:
        """
        Loads and strictly validates a saved Phase 8 champion artifact for `target_name`.
        Validates artifact existence, integrity, target identity/unit, preprocessor presence,
        and feature schema compatibility. Never silently falls back to another model.
        """
        if not phase8_artifact_dir:
            raise ValueError("baseline_mode='phase8_champion' requires a valid phase8_artifact_dir.")
        base_dir = Path(phase8_artifact_dir)
        if not base_dir.exists():
            raise FileNotFoundError(
                f"Phase 8 artifact directory does not exist for target '{target_name}': {base_dir}"
            )

        tgt_dir = base_dir / target_name
        rep_path = tgt_dir / "evaluation_report.json"
        if not rep_path.exists():
            raise FileNotFoundError(
                f"Missing Phase 8 evaluation report for target '{target_name}': {rep_path}"
            )

        try:
            rep = IndependentTargetEvaluationReport.model_validate_json(
                rep_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise ValueError(
                f"Corrupted Phase 8 evaluation report at {rep_path} for target '{target_name}': {exc}"
            ) from exc

        if rep.target_name != target_name or rep.target_col != target_rule.target_col or rep.unit != target_rule.unit:
            raise ValueError(
                f"Target mismatch in Phase 8 champion report for '{target_name}': "
                f"report=(target={rep.target_name}, col={rep.target_col}, unit={rep.unit}) vs "
                f"expected=(target={target_name}, col={target_rule.target_col}, unit={target_rule.unit})."
            )

        if not rep.selected_model:
            raise ValueError(
                f"Phase 8 evaluation report for '{target_name}' has no selected_model champion."
            )

        model_path = tgt_dir / f"{rep.selected_model}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing Phase 8 champion model artifact for '{target_name}': {model_path}"
            )

        try:
            pipe = joblib.load(model_path)
        except Exception as exc:
            raise ValueError(
                f"Corrupted Phase 8 champion artifact for '{target_name}' at {model_path}: {exc}"
            ) from exc

        if not isinstance(pipe, Pipeline) or "preprocessor" not in pipe.named_steps or not hasattr(pipe, "predict"):
            raise ValueError(
                f"Invalid Phase 8 champion artifact for '{target_name}': expected fitted sklearn Pipeline "
                f"with 'preprocessor' step and predict(); got {type(pipe).__name__}."
            )

        prep = pipe.named_steps["preprocessor"]
        if not hasattr(prep, "transform"):
            raise ValueError(
                f"Incompatible Phase 8 preprocessor for '{target_name}': missing transform() method."
            )

        expected_features: Optional[List[str]] = None
        if hasattr(pipe, "feature_names_in_"):
            expected_features = [str(c) for c in pipe.feature_names_in_]
        elif hasattr(prep, "feature_names_in_"):
            expected_features = [str(c) for c in prep.feature_names_in_]

        if expected_features is not None and set(expected_features) != set(feature_cols):
            missing = sorted(set(expected_features) - set(feature_cols))
            extra = sorted(set(feature_cols) - set(expected_features))
            raise ValueError(
                f"Incompatible feature schema for Phase 8 champion '{target_name}': "
                f"missing={missing}, unexpected={extra}."
            )

        try:
            probe_X = X_sample.iloc[: min(2, len(X_sample))][feature_cols]
            probe_pred = pipe.predict(probe_X)
            if len(probe_pred) != len(probe_X) or not np.all(np.isfinite(probe_pred)):
                raise ValueError("Champion dry-run prediction returned invalid or non-finite values.")
        except Exception as exc:
            raise ValueError(
                f"Phase 8 champion preprocessing/prediction compatibility check failed for '{target_name}': {exc}"
            ) from exc

        lineage = {
            "baseline_mode": "phase8_champion",
            "phase8_report_path": str(rep_path),
            "phase8_model_path": str(model_path),
            "selected_model": rep.selected_model,
            "target_col": rep.target_col,
            "unit": rep.unit,
            "phase8_acceptance_status": rep.acceptance_status.value,
            "expected_features": expected_features or list(feature_cols),
            "preprocessor_type": type(prep).__name__,
        }
        return pipe, rep.selected_model, f"phase8_champion_{rep.selected_model}", lineage

    def _optimize_single_target(
        self,
        target_name: str,
        strategy: OptimizationStrategy,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: List[str],
        split_scenario: SplitScenario,
        evaluation_scenario: EvaluationScenario,
        prov_summary: Any,
        dataset_fp: str,
        baseline_model_name: str,
        baseline_mode: str,
        phase8_artifact_dir: Optional[str],
        persist_artifacts: bool,
        custom_param_grid: Optional[Dict[str, List[Any]]],
        cancel_event: Optional[threading.Event],
    ) -> ExperimentRecord:
        started_at = utc_now_iso()
        exp_id = f"exp_{target_name}_{strategy.value}_{uuid.uuid4().hex[:8]}"
        budget = self.config.budget

        if target_name not in self.target_rules or target_name not in self.search_spaces:
            return self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=baseline_model_name,
                candidate_model_id="xgboost_optimized",
                strategy=strategy,
                run_status=OptimizationRunStatus.INSUFFICIENT_DATA,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=self.search_spaces.get(target_name, build_default_search_spaces()["latency"]),
                budget=budget,
                search_result=None,
                comparison=None,
                acceptance_status=OptimizationAcceptanceStatus.INSUFFICIENT_DATA,
                acceptance_reasons=[f"Unsupported target '{target_name}'."],
                artifact_paths={},
            )

        t_rule = self.target_rules[target_name]
        opt_rule = self.config.acceptance_rules[target_name]
        s_space = self.search_spaces[target_name]
        primary_metric = self.config.primary_metrics.get(target_name, opt_rule.primary_metric)

        # Check target presence & filter invalid rows per partition without fabricating labels
        missing_cols = [
            name for name, frame in (("train", train_df), ("val", val_df), ("test", test_df))
            if t_rule.target_col not in frame.columns
        ]
        if missing_cols or not feature_cols:
            return self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=baseline_model_name,
                candidate_model_id="xgboost_optimized",
                strategy=strategy,
                run_status=OptimizationRunStatus.INSUFFICIENT_DATA,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=s_space,
                budget=budget,
                search_result=None,
                comparison=None,
                acceptance_status=OptimizationAcceptanceStatus.INSUFFICIENT_DATA,
                acceptance_reasons=[
                    f"Target column '{t_rule.target_col}' missing in {missing_cols} or empty feature set."
                ],
                artifact_paths={},
            )

        clean_train, _ = _filter_valid_target_rows(train_df, t_rule)
        clean_val, _ = _filter_valid_target_rows(val_df, t_rule)
        clean_test, _ = _filter_valid_target_rows(test_df, t_rule)

        if len(clean_train) < max(t_rule.min_train_samples, 6) or len(clean_val) < 2 or len(clean_test) < t_rule.min_test_samples:
            return self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=baseline_model_name,
                candidate_model_id="xgboost_optimized",
                strategy=strategy,
                run_status=OptimizationRunStatus.INSUFFICIENT_DATA,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=s_space,
                budget=budget,
                search_result=None,
                comparison=None,
                acceptance_status=OptimizationAcceptanceStatus.INSUFFICIENT_DATA,
                acceptance_reasons=[
                    f"Insufficient valid rows for '{target_name}': "
                    f"train={len(clean_train)}, val={len(clean_val)}, test={len(clean_test)}."
                ],
                artifact_paths={},
            )

        try:
            cv_splitter, cv_groups, cv_desc = LeakageSafeSplitter.build_cv_splitter(
                clean_train, scenario=split_scenario, n_splits=budget.cv_folds
            )

            X_train = clean_train[feature_cols].copy()
            y_train = clean_train[t_rule.target_col].to_numpy(dtype=np.float64)

            # 1. Resolve baseline strictly without target/val/test leakage
            if baseline_mode == "phase8_champion":
                base_pipe, resolved_base_name, base_model_id, base_lineage = self.load_phase8_champion_baseline(
                    target_name=target_name,
                    target_rule=t_rule,
                    feature_cols=feature_cols,
                    phase8_artifact_dir=phase8_artifact_dir,
                    X_sample=X_train,
                )
                base_train_time = 0.0
            else:
                candidates = get_model_candidates(random_state=budget.random_seed, fast_mode=False)
                if baseline_model_name not in candidates:
                    raise ValueError(f"Unknown baseline_model_name='{baseline_model_name}'.")
                from sklearn.pipeline import Pipeline

                t_base = time.perf_counter()
                base_pipe = Pipeline(
                    steps=[
                        ("preprocessor", _build_adaptive_preprocessor(feature_cols, X_train)),
                        ("regressor", candidates[baseline_model_name]),
                    ]
                )
                base_pipe.fit(X_train, y_train)
                base_train_time = time.perf_counter() - t_base
                resolved_base_name = baseline_model_name
                base_model_id = f"{baseline_model_name}_baseline"
                base_lineage = {"baseline_mode": "default", "baseline_model_name": baseline_model_name}

            # 2. Execute selected hyperparameter search ONLY on X_train / y_train
            optimizer = self._get_optimizer(strategy)
            if strategy == OptimizationStrategy.OPTUNA:
                search_res = optimizer.optimize(
                    target_name=target_name,
                    feature_cols=feature_cols,
                    X_train=X_train,
                    y_train=y_train,
                    cv_splitter=cv_splitter,
                    cv_groups=cv_groups,
                    cv_strategy_desc=cv_desc,
                    search_space=s_space,
                    budget=budget,
                    primary_metric=primary_metric,
                    cancel_event=cancel_event,
                )
            elif strategy == OptimizationStrategy.GRID_SEARCH:
                search_res = optimizer.optimize(
                    target_name=target_name,
                    feature_cols=feature_cols,
                    X_train=X_train,
                    y_train=y_train,
                    cv_splitter=cv_splitter,
                    cv_groups=cv_groups,
                    cv_strategy_desc=cv_desc,
                    search_space=s_space,
                    budget=budget,
                    primary_metric=primary_metric,
                    custom_param_grid=custom_param_grid,
                )
            else:
                search_res = optimizer.optimize(
                    target_name=target_name,
                    feature_cols=feature_cols,
                    X_train=X_train,
                    y_train=y_train,
                    cv_splitter=cv_splitter,
                    cv_groups=cv_groups,
                    cv_strategy_desc=cv_desc,
                    search_space=s_space,
                    budget=budget,
                    primary_metric=primary_metric,
                )

            if search_res.best_params is None or search_res.status in (
                OptimizationRunStatus.FAILED,
                OptimizationRunStatus.CANCELLED,
            ):
                rec = self.tracker.build_record(
                    experiment_id=exp_id,
                    target_name=target_name,
                    baseline_model_id=base_model_id,
                    baseline_mode=baseline_mode,
                    baseline_lineage=base_lineage,
                    candidate_model_id=f"xgboost_{strategy.value}",
                    strategy=strategy,
                    run_status=search_res.status,
                    started_at=started_at,
                    completed_at=utc_now_iso(),
                    dataset_version=self.config.dataset_version,
                    dataset_fingerprint=dataset_fp,
                    feature_schema_version=self.config.feature_schema_version,
                    split_scenario=split_scenario,
                    evaluation_scenario=evaluation_scenario,
                    random_seed=budget.random_seed,
                    provenance=prov_summary,
                    search_space=s_space,
                    budget=budget,
                    search_result=search_res,
                    comparison=None,
                    acceptance_status=OptimizationAcceptanceStatus.REJECTED,
                    acceptance_reasons=[search_res.error_message or f"Optimization ended with status {search_res.status.value}."],
                    artifact_paths={},
                )
                if persist_artifacts:
                    self.artifacts.save_target_experiment(rec, base_pipe, None)
                return rec

            # 3. Refit optimized XGBoost strictly on training data (with optional train-internal early stopping)
            t_opt = time.perf_counter()
            opt_pipe, eff_n_est, es_notes = self._fit_optimized_pipeline(
                feature_cols=feature_cols,
                clean_train=clean_train,
                X_train=X_train,
                y_train=y_train,
                best_params=search_res.best_params,
                cv_groups=cv_groups,
                early_stopping_rounds=budget.early_stopping_rounds,
                random_state=budget.random_seed,
                n_jobs=budget.n_jobs,
            )
            opt_train_time = time.perf_counter() - t_opt

            # 4. Compare baseline vs optimized on validation & untouched test set + evaluate acceptance
            comparison = compare_baseline_and_optimized(
                target_rule=t_rule,
                opt_rule=opt_rule,
                baseline_model_name=resolved_base_name,
                baseline_pipe=base_pipe,
                baseline_train_time_sec=base_train_time,
                optimized_model_name=f"xgboost_{strategy.value}",
                optimized_pipe=opt_pipe,
                optimized_train_time_sec=opt_train_time,
                search_result=search_res,
                val_df=clean_val,
                test_df=clean_test,
                feature_cols=feature_cols,
                evaluator_fn=evaluate_optimization_acceptance,
            )

            rec = self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=base_model_id,
                baseline_mode=baseline_mode,
                baseline_lineage=base_lineage,
                candidate_model_id=f"xgboost_{strategy.value}_{exp_id}",
                strategy=strategy,
                run_status=search_res.status,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=s_space,
                budget=budget,
                search_result=search_res,
                comparison=comparison,
                acceptance_status=comparison.acceptance_status,
                acceptance_reasons=comparison.acceptance_reasons,
                artifact_paths={},
                effective_n_estimators=eff_n_est,
                extra_reproducibility_notes=es_notes,
            )

            if persist_artifacts:
                saved_paths = self.artifacts.save_target_experiment(rec, base_pipe, opt_pipe)
                rec = rec.model_copy(update={"artifact_paths": saved_paths})

            return rec

        except (FileNotFoundError, ValueError):
            if baseline_mode == "phase8_champion":
                raise
            logger.exception("Target '%s' optimization validation failed", target_name)
            return self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=baseline_model_name,
                baseline_mode=baseline_mode,
                candidate_model_id=f"xgboost_{strategy.value}",
                strategy=strategy,
                run_status=OptimizationRunStatus.FAILED,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=s_space,
                budget=budget,
                search_result=None,
                comparison=None,
                acceptance_status=OptimizationAcceptanceStatus.REJECTED,
                acceptance_reasons=["Optimization validation failed."],
                artifact_paths={},
            )
        except Exception as exc:
            logger.exception("Target '%s' optimization failed: %s", target_name, exc)
            return self.tracker.build_record(
                experiment_id=exp_id,
                target_name=target_name,
                baseline_model_id=baseline_model_name,
                baseline_mode=baseline_mode,
                candidate_model_id=f"xgboost_{strategy.value}",
                strategy=strategy,
                run_status=OptimizationRunStatus.FAILED,
                started_at=started_at,
                completed_at=utc_now_iso(),
                dataset_version=self.config.dataset_version,
                dataset_fingerprint=dataset_fp,
                feature_schema_version=self.config.feature_schema_version,
                split_scenario=split_scenario,
                evaluation_scenario=evaluation_scenario,
                random_seed=budget.random_seed,
                provenance=prov_summary,
                search_space=s_space,
                budget=budget,
                search_result=None,
                comparison=None,
                acceptance_status=OptimizationAcceptanceStatus.REJECTED,
                acceptance_reasons=[f"Optimization failed with error: {exc}"],
                artifact_paths={},
            )

    @staticmethod
    def _fit_optimized_pipeline(
        feature_cols: List[str],
        clean_train: pd.DataFrame,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        best_params: Dict[str, Any],
        cv_groups: Optional[np.ndarray],
        early_stopping_rounds: Optional[int],
        random_state: int,
        n_jobs: int,
    ) -> Tuple[Pipeline, int, List[str]]:
        """
        Refits the winning hyperparameters strictly inside `clean_train`.
        If early stopping is enabled, uses an internal train-only grouped holdout
        (or chronological tail split when `cv_groups is None`), never touching val_df or test_df.
        Returns: (fitted_pipeline, effective_n_estimators, notes).
        """
        notes: List[str] = []
        configured_n = int(best_params.get("n_estimators", 100))

        if early_stopping_rounds is not None:
            sub_split: Optional[Tuple[np.ndarray, np.ndarray]] = None
            split_mode = ""
            if cv_groups is not None and len(np.unique(cv_groups)) >= 3:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
                sub_split = next(gss.split(X_train, y_train, groups=cv_groups))
                split_mode = "grouped train-internal holdout"
            elif cv_groups is None and len(X_train) >= 12:
                split_at = max(8, int(len(X_train) * 0.85))
                if split_at < len(X_train):
                    idx_all = np.arange(len(X_train))
                    sub_split = (idx_all[:split_at], idx_all[split_at:])
                    split_mode = "temporal train-internal tail holdout"

            if sub_split is not None:
                sub_tr_idx, sub_es_idx = sub_split
                X_sub_tr = X_train.iloc[sub_tr_idx]
                y_sub_tr = y_train[sub_tr_idx]
                X_sub_es = X_train.iloc[sub_es_idx]
                y_sub_es = y_train[sub_es_idx]

                pipe = build_xgb_pipeline(
                    feature_cols=feature_cols,
                    X_sample=X_sub_tr,
                    xgb_params=best_params,
                    random_state=random_state,
                    n_jobs=n_jobs,
                    early_stopping_rounds=early_stopping_rounds,
                )
                prep = pipe.named_steps["preprocessor"]
                reg = pipe.named_steps["regressor"]
                X_sub_tr_t = prep.fit_transform(X_sub_tr)
                X_sub_es_t = prep.transform(X_sub_es)
                reg.fit(X_sub_tr_t, y_sub_tr, eval_set=[(X_sub_es_t, y_sub_es)], verbose=False)
                best_iter = getattr(reg, "best_iteration", None)
                effective_n = int(best_iter) + 1 if best_iter is not None else configured_n
                notes.append(
                    f"Early stopping enabled ({early_stopping_rounds} rounds on {split_mode}; "
                    f"train={len(X_sub_tr)}, es_holdout={len(X_sub_es)}, effective_n_estimators={effective_n}/{configured_n})."
                )
                return pipe, effective_n, notes

            notes.append(
                f"Early stopping requested ({early_stopping_rounds} rounds) but skipped cleanly: "
                f"insufficient internal train groups/samples (rows={len(X_train)}); fell back to full train refit ({configured_n} estimators)."
            )

        pipe = build_xgb_pipeline(
            feature_cols=feature_cols,
            X_sample=X_train,
            xgb_params=best_params,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipe.fit(X_train, y_train)
        return pipe, configured_n, notes
