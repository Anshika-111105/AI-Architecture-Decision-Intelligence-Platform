import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.src.features.feature_registry import ALL_FEATURE_COLUMNS
from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.architecture.schemas import ArchitectureGraph
from ml.src.architecture.representation import MLArchitectureRepresentation
from ml.src.models.preprocessing import PHASE8_TARGETS

logger = logging.getLogger("ADIP_Phase8_Predict")


def _clamp_prediction(target: str, value: float) -> float:
    """Enforces physical output bounds on predicted target values."""
    if target == "latency":
        return round(max(1.0, float(value)), 3)
    if target == "throughput":
        return round(max(0.1, float(value)), 2)
    if target == "cost":
        return round(max(0.0, float(value)), 2)
    if target in ("cpu", "memory", "reliability"):
        return round(float(np.clip(value, 0.0, 100.0)), 2)
    if target == "scalability":
        return round(max(0.0, float(value)), 3)
    return round(float(value), 4)


class ArchitecturePredictor:
    """
    Loads Phase 8 champion models per target and runs fast predictions
    for candidate architectures without needing a full simulation each time.
    """

    def __init__(
        self,
        champion_models: Optional[Dict[str, Pipeline]] = None,
        champion_names: Optional[Dict[str, str]] = None,
    ):
        self.champion_models: Dict[str, Pipeline] = champion_models or {}
        self.champion_names: Dict[str, str] = champion_names or {}
        self.representation = MLArchitectureRepresentation()

    @classmethod
    def from_artifacts(cls, artifact_dir: str = "ml/artifacts/phase8_models") -> "ArchitecturePredictor":
        """Loads saved champion pipelines from disk manifest.json."""
        manifest_path = Path(artifact_dir) / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Model manifest not found at {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        champions = manifest.get("champions", {})
        models_map = manifest.get("models", {})

        loaded: Dict[str, Pipeline] = {}
        for tgt, m_name in champions.items():
            model_path = Path(models_map[tgt][m_name])
            loaded[tgt] = joblib.load(model_path)

        return cls(champion_models=loaded, champion_names=champions)

    @classmethod
    def from_trained_dict(
        cls,
        models_by_target: Dict[str, Dict[str, Pipeline]],
        champion_map: Dict[str, str],
    ) -> "ArchitecturePredictor":
        """Constructs predictor directly from in-memory trained models."""
        selected: Dict[str, Pipeline] = {}
        for tgt, m_name in champion_map.items():
            if tgt in models_by_target and m_name in models_by_target[tgt]:
                selected[tgt] = models_by_target[tgt][m_name]
        return cls(champion_models=selected, champion_names=champion_map)

    def predict_from_dataframe(self, X_df: pd.DataFrame) -> Dict[str, float]:
        """Predicts all available targets from a feature DataFrame (1 row)."""
        if X_df.empty:
            raise ValueError("Input feature DataFrame is empty.")

        X_aligned = X_df[ALL_FEATURE_COLUMNS].iloc[[0]]
        predictions: Dict[str, float] = {}

        for tgt in PHASE8_TARGETS:
            if tgt in self.champion_models:
                raw_val = float(self.champion_models[tgt].predict(X_aligned)[0])
                predictions[tgt] = _clamp_prediction(tgt, raw_val)

        return predictions

    def predict_architecture(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end prediction from Phase 6 ArchitectureGraph + Phase 5 NormalizedRequirement.
        Returns predicted metrics and model lineage.
        """
        feat_df = self.representation.build_feature_dataframe(architecture, requirements)
        preds = self.predict_from_dataframe(feat_df)

        return {
            "predictions": preds,
            "model_lineage": dict(self.champion_names),
            "feature_count": len(ALL_FEATURE_COLUMNS),
        }
