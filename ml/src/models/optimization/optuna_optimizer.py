from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd

from ml.src.models.optimization._base import evaluate_cv_folds
from ml.src.models.optimization.schemas import (
    OptimizationRunStatus,
    OptimizationStrategy,
    OptimizerSearchResult,
    SearchBudgetConfig,
    TargetSearchSpace,
    TrialRecord,
)
from ml.src.models.optimization.search_spaces import suggest_optuna_params, validate_search_space

logger = logging.getLogger("ADIP_Phase9_Optuna")


class OptunaXGBoostOptimizer:
    """
    Optuna TPE hyperparameter optimizer using training-only grouped or temporal CV.
    Never touches validation or test partitions.
    """

    def optimize(
        self,
        target_name: str,
        feature_cols: List[str],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        cv_splitter: Any,
        cv_groups: Optional[np.ndarray],
        cv_strategy_desc: str,
        search_space: TargetSearchSpace,
        budget: SearchBudgetConfig,
        primary_metric: str = "rmse",
        cancel_event: Optional[threading.Event] = None,
    ) -> OptimizerSearchResult:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        validate_search_space(search_space)
        start_t = time.perf_counter()
        trial_records: List[TrialRecord] = []
        warnings: List[str] = []

        sampler = optuna.samplers.TPESampler(seed=budget.random_seed)
        pruner = (
            optuna.pruners.MedianPruner(n_startup_trials=max(3, min(5, budget.max_trials // 3)), n_warmup_steps=1)
            if budget.enable_pruning
            else optuna.pruners.NopPruner()
        )
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

        cancelled = False

        def objective(trial: optuna.Trial) -> float:
            nonlocal cancelled
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                study.stop()
                raise optuna.TrialPruned("Optimization cancelled via cancel_event.")

            t0 = time.perf_counter()
            params: Dict[str, Any] = {}
            try:
                params = suggest_optuna_params(trial, search_space)
                score, cv_mae, cv_rmse, cv_r2, pruned = evaluate_cv_folds(
                    feature_cols=feature_cols,
                    X_train=X_train,
                    y_train=y_train,
                    xgb_params=params,
                    cv_splitter=cv_splitter,
                    cv_groups=cv_groups,
                    primary_metric=primary_metric,
                    random_state=budget.random_seed,
                    n_jobs=budget.n_jobs,
                    trial_for_pruning=trial if budget.enable_pruning else None,
                )
                dur = round(time.perf_counter() - t0, 4)
                if pruned:
                    trial_records.append(
                        TrialRecord(
                            trial_number=trial.number,
                            params=params,
                            status="PRUNED",
                            primary_cv_score=round(score, 6),
                            cv_mae=round(cv_mae, 4),
                            cv_rmse=round(cv_rmse, 4),
                            cv_r2=round(cv_r2, 4),
                            duration_sec=dur,
                        )
                    )
                    raise optuna.TrialPruned()

                trial.set_user_attr("cv_mae", round(cv_mae, 4))
                trial.set_user_attr("cv_rmse", round(cv_rmse, 4))
                trial.set_user_attr("cv_r2", round(cv_r2, 4))
                trial_records.append(
                    TrialRecord(
                        trial_number=trial.number,
                        params=params,
                        status="COMPLETE",
                        primary_cv_score=round(score, 6),
                        cv_mae=round(cv_mae, 4),
                        cv_rmse=round(cv_rmse, 4),
                        cv_r2=round(cv_r2, 4),
                        duration_sec=dur,
                    )
                )
                return score
            except optuna.TrialPruned:
                raise
            except Exception as exc:
                dur = round(time.perf_counter() - t0, 4)
                trial_records.append(
                    TrialRecord(
                        trial_number=trial.number,
                        params=params,
                        status="FAIL",
                        duration_sec=dur,
                        error_message=str(exc),
                    )
                )
                raise

        try:
            study.optimize(
                objective,
                n_trials=budget.max_trials,
                timeout=budget.timeout_sec,
                catch=(Exception,),
            )
        except Exception as exc:
            warnings.append(f"Optuna study interrupted: {exc}")

        elapsed = round(time.perf_counter() - start_t, 4)
        completed = [t for t in trial_records if t.status == "COMPLETE"]
        failed = [t for t in trial_records if t.status == "FAIL"]
        pruned = [t for t in trial_records if t.status == "PRUNED"]

        if not completed:
            status = OptimizationRunStatus.CANCELLED if cancelled else OptimizationRunStatus.FAILED
            return OptimizerSearchResult(
                strategy=OptimizationStrategy.OPTUNA,
                target_name=target_name,
                status=status,
                scoring_metric=f"neg_{primary_metric}",
                cv_strategy=cv_strategy_desc,
                total_trials_attempted=len(trial_records),
                successful_trials=0,
                failed_trials=len(failed),
                pruned_trials=len(pruned),
                search_duration_sec=elapsed,
                trials=trial_records,
                warnings=warnings,
                error_message="No Optuna trials completed successfully.",
            )

        best_trial = study.best_trial
        if cancelled:
            status = OptimizationRunStatus.CANCELLED
            warnings.append("Search stopped early due to cancellation.")
        elif failed or len(trial_records) < budget.max_trials:
            status = OptimizationRunStatus.PARTIALLY_COMPLETED
            if failed:
                warnings.append(f"{len(failed)} trial(s) failed during Optuna search.")
            if len(trial_records) < budget.max_trials:
                warnings.append(
                    f"Timeout reached after {len(trial_records)}/{budget.max_trials} trials (elapsed={elapsed:.2f}s, timeout={budget.timeout_sec:.2f}s)."
                )
        else:
            status = OptimizationRunStatus.COMPLETED

        return OptimizerSearchResult(
            strategy=OptimizationStrategy.OPTUNA,
            target_name=target_name,
            status=status,
            scoring_metric=f"neg_{primary_metric}",
            cv_strategy=cv_strategy_desc,
            best_params=dict(best_trial.params),
            best_cv_score=round(float(best_trial.value), 6),
            best_cv_mae=best_trial.user_attrs.get("cv_mae"),
            best_cv_rmse=best_trial.user_attrs.get("cv_rmse"),
            best_cv_r2=best_trial.user_attrs.get("cv_r2"),
            total_trials_attempted=len(trial_records),
            successful_trials=len(completed),
            failed_trials=len(failed),
            pruned_trials=len(pruned),
            search_duration_sec=elapsed,
            trials=trial_records,
            warnings=warnings,
        )
