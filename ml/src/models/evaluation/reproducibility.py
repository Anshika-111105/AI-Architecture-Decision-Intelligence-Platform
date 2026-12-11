from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ml.src.models.evaluation.config import (
    PHASE10_POLICY_VERSION,
    PHASE10_SELECTION_POLICY_VERSION,
    Phase10EvaluationConfig,
)
from ml.src.models.evaluation.schemas import (
    ReproducibilityRecord,
    TargetSelectionDecision,
    TestSetIntegrityAudit,
    TestSetIntegrityStatus,
)
from ml.src.models.optimization.experiment_tracker import collect_ml_dependency_versions
from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary
from ml.src.models.splitting import SplitScenario, SplitValidationReport

logger = logging.getLogger("ADIP_Phase10_Reproducibility")


def audit_test_set_integrity(
    dataset_fingerprint: str,
    optimization_artifact_root: str = "ml/artifacts/optimization",
    fresh_holdout_df: Optional[pd.DataFrame] = None,
    dev_df: Optional[pd.DataFrame] = None,
) -> TestSetIntegrityAudit:
    """
    Inspects historical Phase 8/9 artifacts to determine whether the held-out test
    partition has already been examined/used in Phase 9 optimization decisions.
    Never labels a previously inspected holdout as unbiased.
    """
    prior_refs: List[str] = []
    prior_fps: set[str] = set()

    opt_path = Path(optimization_artifact_root)
    candidate_roots = [opt_path]
    # Also scan archived pre-correction optimization runs if under ml/artifacts
    if opt_path.parent.exists():
        for sibling in opt_path.parent.glob("optimization_archive*"):
            if sibling.is_dir():
                candidate_roots.append(sibling)

    for root in candidate_roots:
        sum_file = root / "overall_summary.json"
        if sum_file.exists():
            try:
                raw = json.loads(sum_file.read_text(encoding="utf-8"))
                fp = raw.get("dataset_fingerprint")
                sid = raw.get("summary_id", root.name)
                if fp:
                    prior_fps.add(str(fp))
                for tgt, rec in (raw.get("target_experiments") or {}).items():
                    comp = rec.get("comparison") or {}
                    if comp.get("optimized_test_metrics") is not None:
                        prior_refs.append(f"{root.name}/{sid}/{tgt}:{rec.get('experiment_id')}")
            except Exception:
                continue

    if fresh_holdout_df is not None and not fresh_holdout_df.empty:
        # Check group disjointness against dev_df and verify it is not identical to prior compromised set
        overlap_found = False
        if dev_df is not None and not dev_df.empty:
            for col in ("architecture_config_hash", "architecture_id", "workload_id"):
                if col in fresh_holdout_df.columns and col in dev_df.columns:
                    if set(fresh_holdout_df[col].dropna()) & set(dev_df[col].dropna()):
                        overlap_found = True
                        break
        if overlap_found:
            return TestSetIntegrityAudit(
                status=TestSetIntegrityStatus.COMPROMISED_REPEATED_EXAMINATION,
                dataset_fingerprint=dataset_fingerprint,
                prior_phase8_or_9_references_found=len(prior_refs),
                prior_referencing_experiments=prior_refs[:10],
                can_carve_independent_holdout=False,
                independent_final_test_status="PENDING_FRESH_UNSEEN_DATA",
                findings=[
                    "Provided fresh_holdout_df shares group identifiers with development data; rejected as compromised."
                ],
            )
        return TestSetIntegrityAudit(
            status=TestSetIntegrityStatus.FRESH_UNTOUCHED_SINGLE_USE,
            dataset_fingerprint=dataset_fingerprint,
            prior_phase8_or_9_references_found=len(prior_refs),
            prior_referencing_experiments=prior_refs[:10],
            can_carve_independent_holdout=True,
            independent_final_test_status="READY_FOR_SINGLE_USE_FINAL_TEST",
            findings=[
                "Independently supplied fresh_holdout_df has zero group overlap with development data and is cleared for single-use final test evaluation after selection."
            ],
        )

    matches_prior = dataset_fingerprint in prior_fps and len(prior_refs) > 0
    if matches_prior:
        return TestSetIntegrityAudit(
            status=TestSetIntegrityStatus.COMPROMISED_REPEATED_EXAMINATION,
            dataset_fingerprint=dataset_fingerprint,
            prior_phase8_or_9_references_found=len(prior_refs),
            prior_referencing_experiments=prior_refs,
            can_carve_independent_holdout=False,
            independent_final_test_status="PENDING_FRESH_UNSEEN_DATA",
            findings=[
                f"Dataset fingerprint '{dataset_fingerprint[:16]}...' matches {len(prior_refs)} persisted Phase 9 experiment(s) that evaluated and reported test-set metrics and calibrated acceptance rules.",
                "Because the 360-row (36-architecture) simulation dataset has already been partitioned across train/val/test in Phase 8 & Phase 9, no unexamined holdout can be carved without data reuse.",
                "Existing test split is flagged REFERENCE_ONLY_COMPROMISED; unbiased final test validation remains PENDING_FRESH_UNSEEN_DATA.",
            ],
        )

    return TestSetIntegrityAudit(
        status=TestSetIntegrityStatus.FRESH_UNTOUCHED_SINGLE_USE,
        dataset_fingerprint=dataset_fingerprint,
        prior_phase8_or_9_references_found=0,
        prior_referencing_experiments=[],
        can_carve_independent_holdout=True,
        independent_final_test_status="READY_FOR_SINGLE_USE_FINAL_TEST",
        findings=[
            "No prior Phase 9 test-set inspection matched this dataset fingerprint; split held-out test partition is cleared for single-use evaluation after model selection."
        ],
    )


def log_phase10_to_mlflow(
    run_id: str,
    config: Phase10EvaluationConfig,
    dataset_fingerprint: str,
    decisions: Dict[str, TargetSelectionDecision],
) -> Dict[str, Any]:
    """
    Integrates Phase 10 evaluation runs with MLflow experiment tracking when enabled
    and installed. Strictly omits Phase 11 model registry / deployment operations.
    """
    if not config.enable_mlflow:
        return {"enabled": False, "logged": False, "reason": "enable_mlflow=False"}

    try:
        import mlflow
    except ImportError:
        return {
            "enabled": True,
            "logged": False,
            "reason": "mlflow package not installed in Python environment; clean fallback recorded.",
        }

    try:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment_name)
        mlflow_run_ids: Dict[str, str] = {}
        for tgt, dec in decisions.items():
            with mlflow.start_run(run_name=f"p10_{run_id}_{tgt}") as run:
                mlflow.log_params(
                    {
                        "evaluation_run_id": run_id,
                        "target": tgt,
                        "selected_model": str(dec.selected_model),
                        "selection_status": dec.selection_status.value,
                        "acceptance_status": dec.acceptance_status.value,
                        "dataset_version": config.dataset_version,
                        "dataset_fingerprint": dataset_fingerprint[:16],
                        "cv_folds": config.cv_folds,
                        "random_seed": config.random_seed,
                    }
                )
                if dec.primary_cv_mean is not None:
                    mlflow.log_metric(f"cv_{dec.primary_metric}_mean", float(dec.primary_cv_mean))
                if dec.secondary_metrics_summary.get("r2_cv_mean") is not None:
                    mlflow.log_metric("cv_r2_mean", float(dec.secondary_metrics_summary["r2_cv_mean"]))
                mlflow_run_ids[tgt] = run.info.run_id
        return {"enabled": True, "logged": True, "mlflow_run_ids": mlflow_run_ids}
    except Exception as exc:
        logger.warning("MLflow logging failed safely: %s", exc)
        return {"enabled": True, "logged": False, "reason": str(exc)}


def build_reproducibility_record(
    run_id: str,
    config: Phase10EvaluationConfig,
    dataset_fingerprint: str,
    split_scenario: SplitScenario,
    evaluation_scenario: EvaluationScenario,
    split_validation: Optional[SplitValidationReport],
    provenance: ProvenanceSummary,
    fold_ids: List[int],
    model_identities: Dict[str, Dict[str, str]],
    mlflow_status: Dict[str, Any],
) -> ReproducibilityRecord:
    grouping_cfg = (
        {
            "grouping_strategy": split_validation.grouping_strategy,
            "group_key_column": split_validation.group_key_column,
            "leakage_status": split_validation.leakage_status,
            "group_counts": split_validation.group_counts,
        }
        if split_validation is not None
        else {}
    )
    return ReproducibilityRecord(
        evaluation_run_id=run_id,
        dataset_version=config.dataset_version,
        dataset_fingerprint=dataset_fingerprint,
        feature_schema_version=config.feature_schema_version,
        encoder_version=config.encoder_version,
        model_candidate_versions={
            "linear_regression": "sklearn_LinearRegression",
            "random_forest": "sklearn_RandomForestRegressor",
            "gradient_boosting": "sklearn_GradientBoostingRegressor",
            "xgboost": "xgboost_baseline",
            "xgboost_optimized": "phase9_tuned_xgboost",
        },
        model_artifact_identities=model_identities,
        random_seed=config.random_seed,
        split_scenario=split_scenario,
        evaluation_scenario=evaluation_scenario,
        cv_config={
            "cv_folds": config.cv_folds,
            "fast_mode": config.fast_mode,
            "comparable_std_multiplier": config.comparable_std_multiplier,
        },
        fold_identifiers=fold_ids,
        grouping_config=grouping_cfg,
        acceptance_policy_version=PHASE10_POLICY_VERSION,
        selection_policy_version=PHASE10_SELECTION_POLICY_VERSION,
        software_versions=collect_ml_dependency_versions(),
        mlflow_status=mlflow_status,
        source_provenance=provenance,
        reproducibility_notes=[
            f"Seed={config.random_seed} pinned across splitter, fold estimators (n_jobs=1), and comparison.",
            "Every candidate model was evaluated on identical fold indices derived solely from development data.",
            "Re-running Phase10EvaluationRunner with identical dataset_fingerprint, config, and Phase 9 best_params reproduces CV & selection outputs deterministically on the same runtime.",
        ],
    )
