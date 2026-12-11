from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml.src.models.optimization.schemas import (
    OptimizationRunStatus,
    OptimizationStrategy,
    OptimizerSearchResult,
    SearchBudgetConfig,
    TargetSearchSpace,
    TrialRecord,
)
from ml.src.models.optimization.search_spaces import (
    build_random_search_distributions,
    validate_search_space,
    validate_xgboost_params,
)
from ml.src.models.target_evaluator import _build_adaptive_preprocessor

logger = logging.getLogger("ADIP_Phase9_RandomSearch")


class RandomSearchXGBoostOptimizer:
    """
    RandomizedSearchCV hyperparameter optimizer over continuous/discrete SciPy
    distributions using Phase 8 grouped or temporal CV strictly on training data.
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
    ) -> OptimizerSearchResult:
        start_t = time.perf_counter()
        warnings: List[str] = []

        validate_search_space(search_space)
        param_dists = build_random_search_distributions(
            search_space=search_space,
            prefixed_for_pipeline=True,
        )
        if not param_dists:
            raise ValueError(f"RandomizedSearchCV parameter distributions for '{target_name}' cannot be empty.")
        scoring_map = {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }
        refit_key = "mae" if primary_metric == "mae" else "rmse"

        base_pipe = Pipeline(
            steps=[
                ("preprocessor", _build_adaptive_preprocessor(feature_cols, X_train)),
                ("regressor", XGBRegressor(random_state=budget.random_seed, n_jobs=1, verbosity=0)),
            ]
        )

        rs = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_dists,
            n_iter=budget.n_iter,
            scoring=scoring_map,
            refit=refit_key,
            cv=cv_splitter,
            n_jobs=budget.n_jobs,
            random_state=budget.random_seed,
            error_score=np.nan,
            return_train_score=False,
        )

        try:
            rs.fit(X_train, y_train, groups=cv_groups)
        except Exception as exc:
            elapsed = round(time.perf_counter() - start_t, 4)
            return OptimizerSearchResult(
                strategy=OptimizationStrategy.RANDOM_SEARCH,
                target_name=target_name,
                status=OptimizationRunStatus.FAILED,
                scoring_metric=scoring_map[refit_key],
                cv_strategy=cv_strategy_desc,
                search_duration_sec=elapsed,
                error_message=f"RandomizedSearchCV failed: {exc}",
            )

        elapsed = round(time.perf_counter() - start_t, 4)
        cv_res = rs.cv_results_
        n_cands = len(cv_res["params"])
        trial_records: List[TrialRecord] = []

        for idx in range(n_cands):
            raw_p = {
                k.replace("regressor__", ""): (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
                for k, v in cv_res["params"][idx].items()
            }
            mean_mae_neg = float(cv_res["mean_test_mae"][idx])
            mean_rmse_neg = float(cv_res["mean_test_rmse"][idx])
            mean_r2 = float(cv_res["mean_test_r2"][idx])
            mean_fit = float(cv_res["mean_fit_time"][idx])
            prim_val = mean_mae_neg if refit_key == "mae" else mean_rmse_neg

            if not np.isfinite(prim_val):
                trial_records.append(
                    TrialRecord(
                        trial_number=idx,
                        params=raw_p,
                        status="FAIL",
                        duration_sec=round(mean_fit, 4),
                        error_message="Candidate produced non-finite CV score.",
                    )
                )
            else:
                trial_records.append(
                    TrialRecord(
                        trial_number=idx,
                        params=raw_p,
                        status="COMPLETE",
                        primary_cv_score=round(prim_val, 6),
                        cv_mae=round(-mean_mae_neg, 4),
                        cv_rmse=round(-mean_rmse_neg, 4),
                        cv_r2=round(mean_r2, 4),
                        duration_sec=round(mean_fit, 4),
                    )
                )

        completed = [t for t in trial_records if t.status == "COMPLETE"]
        failed = [t for t in trial_records if t.status == "FAIL"]

        if not completed:
            return OptimizerSearchResult(
                strategy=OptimizationStrategy.RANDOM_SEARCH,
                target_name=target_name,
                status=OptimizationRunStatus.FAILED,
                scoring_metric=scoring_map[refit_key],
                cv_strategy=cv_strategy_desc,
                total_trials_attempted=n_cands,
                successful_trials=0,
                failed_trials=len(failed),
                search_duration_sec=elapsed,
                trials=trial_records,
                error_message="All RandomizedSearchCV candidates failed.",
            )

        best_params = validate_xgboost_params({k.replace("regressor__", ""): v for k, v in rs.best_params_.items()})
        best_rec = trial_records[int(rs.best_index_)]
        status = OptimizationRunStatus.PARTIALLY_COMPLETED if failed else OptimizationRunStatus.COMPLETED
        if failed:
            warnings.append(f"{len(failed)}/{n_cands} RandomizedSearchCV candidate(s) failed.")

        return OptimizerSearchResult(
            strategy=OptimizationStrategy.RANDOM_SEARCH,
            target_name=target_name,
            status=status,
            scoring_metric=scoring_map[refit_key],
            cv_strategy=cv_strategy_desc,
            best_params=best_params,
            best_cv_score=best_rec.primary_cv_score,
            best_cv_mae=best_rec.cv_mae,
            best_cv_rmse=best_rec.cv_rmse,
            best_cv_r2=best_rec.cv_r2,
            total_trials_attempted=n_cands,
            successful_trials=len(completed),
            failed_trials=len(failed),
            pruned_trials=0,
            search_duration_sec=elapsed,
            trials=trial_records,
            warnings=warnings,
        )
