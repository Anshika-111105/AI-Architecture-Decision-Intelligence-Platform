from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ml.src.models.evaluation.schemas import Phase10TargetAcceptanceRule
from ml.src.models.optimization.config import DEFAULT_PRIMARY_METRIC_BY_TARGET, OptimizationConfig
from ml.src.models.target_evaluator import build_default_target_rules

PHASE10_POLICY_VERSION = "1.0.0"
PHASE10_SELECTION_POLICY_VERSION = "1.0.0"
ENCODER_VERSION = "phase6_ordinal_v1"

CANDIDATE_COMPLEXITY_RANK: Dict[str, int] = {
    "linear_regression": 1,
    "gradient_boosting": 2,
    "random_forest": 3,
    "xgboost": 4,
    "xgboost_optimized": 5,
}

CANDIDATE_EXPLAINABILITY_COMPAT: Dict[str, Dict[str, object]] = {
    "linear_regression": {
        "shap_compatible": True,
        "recommended_explainer": "shap.LinearExplainer",
        "shap_implemented_in_repo": False,
        "interpretability_tier": "high_intrinsic_linear",
    },
    "random_forest": {
        "shap_compatible": True,
        "recommended_explainer": "shap.TreeExplainer",
        "shap_implemented_in_repo": False,
        "interpretability_tier": "high_tree_ensemble",
    },
    "gradient_boosting": {
        "shap_compatible": True,
        "recommended_explainer": "shap.TreeExplainer",
        "shap_implemented_in_repo": False,
        "interpretability_tier": "high_tree_boosting",
    },
    "xgboost": {
        "shap_compatible": True,
        "recommended_explainer": "shap.TreeExplainer",
        "shap_implemented_in_repo": False,
        "interpretability_tier": "high_tree_boosting",
    },
    "xgboost_optimized": {
        "shap_compatible": True,
        "recommended_explainer": "shap.TreeExplainer",
        "shap_implemented_in_repo": False,
        "interpretability_tier": "high_tree_boosting",
    },
}


def build_default_phase10_acceptance_rules(
    practical_thresholds_team_approved: bool = False,
    team_practical_limits: Optional[Dict[str, Dict[str, float]]] = None,
    require_real_data_for_full_approval: bool = True,
) -> Dict[str, Phase10TargetAcceptanceRule]:
    """
    Constructs frozen pre-test Phase 10 acceptance policies synchronized with
    Phase 8 (`build_default_target_rules`) and Phase 9 corrected acceptance rules.
    Does NOT invent arbitrary practical unit error tolerances when the team has
    not formally signed them off (`practical_thresholds_team_approved=False`).
    """
    p8_rules = build_default_target_rules()
    opt_rules = OptimizationConfig().acceptance_rules

    rules: Dict[str, Phase10TargetAcceptanceRule] = {}
    for tgt_name, p8 in p8_rules.items():
        p9 = opt_rules[tgt_name]
        overrides = (team_practical_limits or {}).get(tgt_name, {})

        provenance = {
            "min_r2_cv": "phase8_target_evaluator.r2_min",
            "min_r2_conditional": "phase8_target_evaluator.r2_conditional_min",
            "min_val_r2_floor": "phase9_corrected_policy.val_r2_min_floor",
            "max_secondary_degradation_pct": "phase9_corrected_policy.max_secondary_degradation_pct",
            "max_cv_r2_std": "phase10_cv_stability_guardrail",
        }

        mae_lim = overrides.get("max_mae_practical", p8.mae_max if practical_thresholds_team_approved else None)
        rmse_lim = overrides.get("max_rmse_practical", p8.rmse_max if practical_thresholds_team_approved else None)
        wape_lim = overrides.get("max_wape_pct", p8.wape_max_pct)
        inf_lim = overrides.get("max_inference_ms_per_sample", p9.max_inference_ms_per_sample if practical_thresholds_team_approved else None)

        if mae_lim is not None and practical_thresholds_team_approved:
            provenance["max_mae_practical"] = "team_approved_practical_limit"
        else:
            provenance["max_mae_practical"] = "pending_team_approval"

        if rmse_lim is not None and practical_thresholds_team_approved:
            provenance["max_rmse_practical"] = "team_approved_practical_limit"
        else:
            provenance["max_rmse_practical"] = "pending_team_approval"

        if inf_lim is not None and practical_thresholds_team_approved:
            provenance["max_inference_ms_per_sample"] = "team_approved_interactive_sla"
        else:
            provenance["max_inference_ms_per_sample"] = "pending_team_approval"

        rules[tgt_name] = Phase10TargetAcceptanceRule(
            policy_version=PHASE10_POLICY_VERSION,
            target_name=tgt_name,
            target_col=p8.target_col,
            unit=p8.unit,
            primary_metric=DEFAULT_PRIMARY_METRIC_BY_TARGET[tgt_name],
            min_r2_cv=p8.r2_min,
            min_r2_conditional=p8.r2_conditional_min,
            min_val_r2_floor=p9.val_r2_min_floor,
            max_mae_practical=mae_lim,
            max_rmse_practical=rmse_lim,
            max_wape_pct=wape_lim,
            max_cv_r2_std=0.15,
            max_cv_val_r2_gap=p9.max_cv_test_r2_gap,
            max_secondary_degradation_pct=p9.max_secondary_degradation_pct,
            max_inference_ms_per_sample=inf_lim,
            require_real_data_for_full_approval=require_real_data_for_full_approval,
            practical_thresholds_team_approved=practical_thresholds_team_approved,
            threshold_provenance=provenance,
        )
    return rules


class Phase10EvaluationConfig(BaseModel):
    """Top-level reproducible configuration for Phase 10 evaluation & selection."""
    cv_folds: int = Field(default=3, ge=2, le=10)
    random_seed: int = Field(default=42, ge=0)
    dataset_version: str = "v1.0_clean"
    feature_schema_version: str = "1.0.0"
    encoder_version: str = ENCODER_VERSION
    optimization_artifact_root: str = "ml/artifacts/optimization"
    evaluation_artifact_root: str = "ml/artifacts/evaluation"
    candidate_models: List[str] = Field(
        default_factory=lambda: [
            "linear_regression",
            "random_forest",
            "gradient_boosting",
            "xgboost",
            "xgboost_optimized",
        ]
    )
    fast_mode: bool = False
    enable_mlflow: bool = False
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_name: str = "ADIP_Phase10_Model_Evaluation_Selection"
    practical_thresholds_team_approved: bool = False
    require_real_data_for_full_approval: bool = True
    comparable_std_multiplier: float = Field(
        default=0.5,
        ge=0.0,
        le=3.0,
        description="Simpler candidate is preferred when primary CV mean gap <= multiplier * paired diff std (or fold std).",
    )
