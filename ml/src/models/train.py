import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.optimization.dataset_versioning import DatasetVersionManager
from ml.src.models.preprocessing import (
    FEATURE_SCHEMA_VERSION,
    PHASE8_TARGETS,
    TARGET_COLUMN_MAP,
    assert_no_target_leakage,
    build_feature_preprocessor,
    get_feature_pipeline_spec,
)

logger = logging.getLogger("ADIP_Phase8_Train")

MODEL_NAMES: List[str] = [
    "naive_mean",
    "linear_regression",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]


def get_model_candidates(random_state: int = 42, fast_mode: bool = False) -> Dict[str, Any]:
    """
    Returns baseline + 4 candidate model instances for Phase 8 (Table 7).
    """
    n_est = 40 if fast_mode else 120
    return {
        "naive_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=n_est,
            max_depth=12,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=n_est,
            learning_rate=0.08,
            max_depth=5,
            random_state=random_state,
        ),
        "xgboost": XGBRegressor(
            n_estimators=n_est,
            learning_rate=0.08,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbosity=0,
            n_jobs=1,
        ),
    }


def _log_mlflow_run(
    target_name: str,
    model_name: str,
    cv_metrics: Dict[str, float],
    dataset_rows: int,
    pipeline: Optional[Pipeline] = None,
    dataset_version: Optional[str] = None,
    random_state: int = 42,
    tracking_uri: Optional[str] = None,
    experiment_name: str = "ADIP_Phase11_Model_Lifecycle",
    register_model: bool = False,
) -> Optional[str]:
    """
    Logs training parameters, CV metrics, unified model+preprocessing pipeline artifact,
    and versioned feature schema to MLflow (Phase 11).
    """
    try:
        import mlflow
        import mlflow.sklearn

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=f"{target_name}__{model_name}") as run:
            mlflow.log_params({
                "target": target_name,
                "model_type": model_name,
                "train_rows": dataset_rows,
                "feature_count": len(ALL_FEATURE_COLUMNS),
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "dataset_version": dataset_version or "unversioned",
                "random_state": random_state,
            })
            mlflow.log_metrics(cv_metrics)
            mlflow.log_dict(get_feature_pipeline_spec(), "feature_schema.json")

            if pipeline is not None:
                reg_name = f"adip_{target_name}" if register_model else None
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                    serialization_format="cloudpickle",
                    registered_model_name=reg_name,
                )

            return run.info.run_id
    except Exception as exc:
        logger.warning(f"MLflow logging skipped for {target_name}/{model_name}: {exc}")
        return None


def train_target_models(
    train_df: pd.DataFrame,
    target_name: str,
    models_to_train: Optional[List[str]] = None,
    cv_folds: int = 3,
    random_state: int = 42,
    fast_mode: bool = False,
    log_mlflow: bool = False,
    mlflow_tracking_uri: Optional[str] = None,
) -> Tuple[Dict[str, Pipeline], pd.DataFrame]:
    """
    Trains baseline + candidate models for a single target using GroupKFold CV
    and train-only preprocessing inside each pipeline.
    """
    if target_name not in TARGET_COLUMN_MAP:
        raise ValueError(f"Unknown target '{target_name}'. Expected one of {PHASE8_TARGETS}")

    target_col = TARGET_COLUMN_MAP[target_name]
    assert_no_target_leakage(ALL_FEATURE_COLUMNS)

    X_train = train_df[ALL_FEATURE_COLUMNS].copy()
    y_train = train_df[target_col].astype(float).values
    groups = train_df["architecture_id"].values

    unique_groups = len(np.unique(groups))
    n_splits = min(cv_folds, max(2, unique_groups))
    gkf = GroupKFold(n_splits=n_splits)
    dataset_version = DatasetVersionManager.compute_dataframe_hash(train_df)[:12]

    candidates = get_model_candidates(random_state=random_state, fast_mode=fast_mode)
    if models_to_train is not None:
        candidates = {k: v for k, v in candidates.items() if k in models_to_train}

    trained_pipelines: Dict[str, Pipeline] = {}
    cv_records: List[Dict[str, Any]] = []

    for model_name, estimator in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("regressor", estimator),
        ])

        # Grouped CV on training set only
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            groups=groups,
            cv=gkf,
            scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
            n_jobs=1,
        )

        cv_mae = float(-np.mean(scores["test_neg_mean_absolute_error"]))
        cv_rmse = float(-np.mean(scores["test_neg_root_mean_squared_error"]))
        cv_r2 = float(np.mean(scores["test_r2"]))

        # Fit final pipeline on full training split
        pipe.fit(X_train, y_train)
        trained_pipelines[model_name] = pipe

        mlflow_run_id = None
        if log_mlflow:
            mlflow_run_id = _log_mlflow_run(
                target_name=target_name,
                model_name=model_name,
                cv_metrics={"cv_mae": cv_mae, "cv_rmse": cv_rmse, "cv_r2": cv_r2},
                dataset_rows=len(train_df),
                pipeline=pipe,
                dataset_version=dataset_version,
                random_state=random_state,
                tracking_uri=mlflow_tracking_uri,
            )

        cv_records.append({
            "target": target_name,
            "target_col": target_col,
            "model": model_name,
            "cv_mae": round(cv_mae, 4),
            "cv_rmse": round(cv_rmse, 4),
            "cv_r2": round(cv_r2, 4),
            "mlflow_run_id": mlflow_run_id,
        })

    return trained_pipelines, pd.DataFrame(cv_records)


def train_all_targets(
    train_df: pd.DataFrame,
    targets: Optional[List[str]] = None,
    models_to_train: Optional[List[str]] = None,
    cv_folds: int = 3,
    random_state: int = 42,
    fast_mode: bool = False,
    log_mlflow: bool = False,
    mlflow_tracking_uri: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Pipeline]], pd.DataFrame]:
    """
    Trains all requested models independently across all 7 targets (Section 5.5).
    Returns (models_by_target, combined_cv_summary_df).
    """
    target_list = targets or PHASE8_TARGETS
    all_models: Dict[str, Dict[str, Pipeline]] = {}
    all_cv_dfs: List[pd.DataFrame] = []

    for tgt in target_list:
        logger.info(f"Training models for target: {tgt}")
        pipes, cv_df = train_target_models(
            train_df=train_df,
            target_name=tgt,
            models_to_train=models_to_train,
            cv_folds=cv_folds,
            random_state=random_state,
            fast_mode=fast_mode,
            log_mlflow=log_mlflow,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )
        all_models[tgt] = pipes
        all_cv_dfs.append(cv_df)

    combined_cv = pd.concat(all_cv_dfs, ignore_index=True) if all_cv_dfs else pd.DataFrame()
    return all_models, combined_cv


def save_trained_models(
    models_by_target: Dict[str, Dict[str, Pipeline]],
    champion_map: Dict[str, str],
    artifact_dir: str = "ml/artifacts/phase8_models",
    dataset_version: Optional[str] = None,
) -> Path:
    """
    Serializes trained pipelines, versioned feature schema, and champion manifest
    to disk for Phase 11/12 model registration and predict.py.
    """
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema_path = out_dir / "feature_schema.json"
    schema_path.write_text(json.dumps(get_feature_pipeline_spec(), indent=2), encoding="utf-8")

    manifest: Dict[str, Any] = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_version": dataset_version or "unversioned",
        "feature_schema_path": str(schema_path),
        "champions": champion_map,
        "models": {},
    }
    for tgt, model_dict in models_by_target.items():
        tgt_dir = out_dir / tgt
        tgt_dir.mkdir(parents=True, exist_ok=True)
        manifest["models"][tgt] = {}
        for m_name, pipe in model_dict.items():
            model_path = tgt_dir / f"{m_name}.joblib"
            joblib.dump(pipe, model_path)
            manifest["models"][tgt][m_name] = str(model_path)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(f"Saved trained models, feature schema & manifest to {out_dir}")
    return manifest_path
