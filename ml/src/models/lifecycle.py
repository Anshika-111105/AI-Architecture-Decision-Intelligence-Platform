from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.models.preprocessing import (
    FEATURE_SCHEMA_VERSION,
    PHASE8_TARGETS,
    get_feature_pipeline_spec,
)

TARGET_VALID_BOUNDS: Dict[str, tuple[float, float]] = {
    "latency": (0.0, 600_000.0),
    "throughput": (0.0, 1_000_000.0),
    "cost": (0.0, 10_000_000.0),
    "cpu": (-5.0, 110.0),
    "memory": (-5.0, 110.0),
    "scalability": (-10.0, 1_000_000.0),
    "reliability": (0.0, 105.0),
}


def validate_model_artifact(pipeline: Pipeline, target_name: str, sample_df: pd.DataFrame,) -> Dict[str, Any]:
    
    errors: List[str] = []

    if target_name not in PHASE8_TARGETS:
        errors.append(f"Unsupported target '{target_name}'.")

    # 1. Verify unified Pipeline contains preprocessor + regressor
    if not isinstance(pipeline, Pipeline):
        errors.append("Artifact must be a scikit-learn Pipeline bundling preprocessing and model.")
    else:
        if "preprocessor" not in pipeline.named_steps:
            errors.append("Pipeline is missing the fitted 'preprocessor' step.")
        if "regressor" not in pipeline.named_steps:
            errors.append("Pipeline is missing the 'regressor' step.")

    # 2. Verify feature schema completeness
    missing_cols = [c for c in ALL_FEATURE_COLUMNS if c not in sample_df.columns]
    if missing_cols:
        errors.append(f"Sample input is missing required feature columns: {missing_cols}")

    if errors:
        return {
            "passed": False,
            "target": target_name,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "errors": errors,
        }

    X_sample = sample_df[ALL_FEATURE_COLUMNS].iloc[:5].copy()

    # 3. Verify clean prediction & physical bounds
    try:
        preds = np.asarray(pipeline.predict(X_sample), dtype=np.float64)
        if not np.isfinite(preds).all():
            errors.append("Model produced NaN or Inf predictions.")
        elif target_name in TARGET_VALID_BOUNDS:
            low, high = TARGET_VALID_BOUNDS[target_name]
            if (preds < low).any() or (preds > high).any():
                errors.append(
                    f"Predictions {preds.tolist()} fell outside valid bounds [{low}, {high}] for '{target_name}'."
                )
    except Exception as exc:
        errors.append(f"Prediction execution failed: {exc}")

    # 4. Verify unseen category safety
    try:
        unseen_df = X_sample.iloc[[0]].copy()
        unseen_df["database"] = "__unseen_db_probe__"
        unseen_pred = np.asarray(pipeline.predict(unseen_df), dtype=np.float64)
        if not np.isfinite(unseen_pred).all():
            errors.append("Unseen category probe produced non-finite prediction.")
    except Exception as exc:
        errors.append(f"Unseen category handling failed: {exc}")

    return {
        "passed": len(errors) == 0,
        "target": target_name,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": get_feature_pipeline_spec()["feature_count"],
        "errors": errors,
    }
