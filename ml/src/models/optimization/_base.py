from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml.src.models.optimization.search_spaces import validate_xgboost_params
from ml.src.models.target_evaluator import _build_adaptive_preprocessor

logger = logging.getLogger("ADIP_Phase9_Base")


def build_xgb_pipeline(
    feature_cols: List[str],
    X_sample: pd.DataFrame,
    xgb_params: Dict[str, Any],
    random_state: int = 42,
    n_jobs: int = 1,
    early_stopping_rounds: Optional[int] = None,
) -> Pipeline:
    """
    Constructs a leakage-safe sklearn Pipeline combining Phase 8 preprocessing
    with an XGBRegressor configured from validated hyperparameters.
    """
    clean_params = validate_xgboost_params(xgb_params)
    estimator_kwargs: Dict[str, Any] = {
        **clean_params,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "verbosity": 0,
    }
    if early_stopping_rounds is not None:
        estimator_kwargs["early_stopping_rounds"] = early_stopping_rounds

    return Pipeline(
        steps=[
            ("preprocessor", _build_adaptive_preprocessor(feature_cols, X_sample)),
            ("regressor", XGBRegressor(**estimator_kwargs)),
        ]
    )


def evaluate_cv_folds(
    feature_cols: List[str],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    xgb_params: Dict[str, Any],
    cv_splitter: Any,
    cv_groups: Optional[np.ndarray],
    primary_metric: str = "rmse",
    random_state: int = 42,
    n_jobs: int = 1,
    trial_for_pruning: Optional[Any] = None,
) -> Tuple[float, float, float, float, bool]:
    """
    Evaluates candidate XGBoost parameters across all CV folds strictly inside `X_train`/`y_train`.
    Preprocessing is fitted inside each training fold only (zero fold leakage).
    Returns: (primary_score_for_maximization, mean_mae, mean_rmse, mean_r2, was_pruned).
    """
    maes: List[float] = []
    rmses: List[float] = []
    r2s: List[float] = []

    split_iter = cv_splitter.split(X_train, y_train, groups=cv_groups)
    for fold_idx, (tr_idx, va_idx) in enumerate(split_iter):
        X_tr = X_train.iloc[tr_idx]
        y_tr = y_train[tr_idx]
        X_va = X_train.iloc[va_idx]
        y_va = y_train[va_idx]

        pipe = build_xgb_pipeline(
            feature_cols=feature_cols,
            X_sample=X_tr,
            xgb_params=xgb_params,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_va)

        mae = float(mean_absolute_error(y_va, preds))
        rmse = float(root_mean_squared_error(y_va, preds))
        r2 = float(r2_score(y_va, preds)) if len(y_va) > 1 and np.var(y_va) > 1e-12 else 0.0

        maes.append(mae)
        rmses.append(rmse)
        r2s.append(r2)

        if trial_for_pruning is not None:
            running_obj = -float(np.mean(maes)) if primary_metric == "mae" else -float(np.mean(rmses))
            trial_for_pruning.report(running_obj, step=fold_idx)
            if trial_for_pruning.should_prune():
                return running_obj, float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s)), True

    mean_mae = float(np.mean(maes))
    mean_rmse = float(np.mean(rmses))
    mean_r2 = float(np.mean(r2s))
    primary_score = -mean_mae if primary_metric == "mae" else -mean_rmse
    return primary_score, mean_mae, mean_rmse, mean_r2, False
