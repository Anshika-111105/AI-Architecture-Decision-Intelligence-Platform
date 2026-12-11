from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models.preprocessing import TARGET_COLUMN_MAP


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Computes Mean Absolute Percentage Error (%) safely avoiding division by zero."""
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MAE, RMSE, R2, and MAPE for a prediction array."""
    if len(y_true) == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0, "n_samples": 0}

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    mape = safe_mape(y_true, y_pred)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
        "n_samples": int(len(y_true)),
    }


def evaluate_target(
    models_dict: Dict[str, Pipeline],
    test_df: pd.DataFrame,
    target_name: str,
) -> pd.DataFrame:
    """
    Evaluates all models for a single target across:
      - overall test set
      - real rows only (data_origin == 'real')
      - simulated rows only (data_origin == 'simulated')
    """
    target_col = TARGET_COLUMN_MAP[target_name]
    X_test = test_df[ALL_FEATURE_COLUMNS].copy()
    y_test = test_df[target_col].astype(float).values

    has_origin = "data_origin" in test_df.columns
    real_mask = (test_df["data_origin"] == "real").values if has_origin else np.ones(len(test_df), dtype=bool)
    sim_mask = (test_df["data_origin"] == "simulated").values if has_origin else np.zeros(len(test_df), dtype=bool)

    records: List[Dict[str, Any]] = []
    for model_name, pipe in models_dict.items():
        y_pred = pipe.predict(X_test)

        overall = compute_regression_metrics(y_test, y_pred)
        real_metrics = compute_regression_metrics(y_test[real_mask], y_pred[real_mask]) if real_mask.any() else None
        sim_metrics = compute_regression_metrics(y_test[sim_mask], y_pred[sim_mask]) if sim_mask.any() else None

        records.append({
            "target": target_name,
            "model": model_name,
            "test_mae": overall["mae"],
            "test_rmse": overall["rmse"],
            "test_r2": overall["r2"],
            "test_mape": overall["mape"],
            "real_rmse": real_metrics["rmse"] if real_metrics else None,
            "real_r2": real_metrics["r2"] if real_metrics else None,
            "sim_rmse": sim_metrics["rmse"] if sim_metrics else None,
            "sim_r2": sim_metrics["r2"] if sim_metrics else None,
            "n_test": overall["n_samples"],
            "n_real": real_metrics["n_samples"] if real_metrics else 0,
            "n_sim": sim_metrics["n_samples"] if sim_metrics else 0,
        })

    return pd.DataFrame(records)


def evaluate_all_targets(
    models_by_target: Dict[str, Dict[str, Pipeline]],
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Evaluates all trained models across all targets on the held-out test set.
    Returns (eval_df, champion_model_per_target).
    """
    frames: List[pd.DataFrame] = []
    for tgt, m_dict in models_by_target.items():
        frames.append(evaluate_target(m_dict, test_df, tgt))

    eval_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    champion_map = select_champion_per_target(eval_df)
    return eval_df, champion_map


def select_champion_per_target(eval_df: pd.DataFrame) -> Dict[str, str]:
    """
    Selects the best model per target (lowest test_rmse among trained models,
    preferring non-naive models when tied).
    """
    champions: Dict[str, str] = {}
    if eval_df.empty:
        return champions

    for tgt, grp in eval_df.groupby("target"):
        non_naive = grp[grp["model"] != "naive_mean"]
        pool = non_naive if not non_naive.empty else grp
        best_row = pool.sort_values(by=["test_rmse", "test_mae"], ascending=[True, True]).iloc[0]
        champions[str(tgt)] = str(best_row["model"])

    return champions
