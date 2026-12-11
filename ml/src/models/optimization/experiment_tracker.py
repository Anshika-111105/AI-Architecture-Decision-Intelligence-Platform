from __future__ import annotations

import importlib.metadata
import logging
import platform
from typing import Any, Dict, List, Optional

import pandas as pd

from ml.src.models.optimization.schemas import (
    ExperimentRecord,
    OptimizationAcceptanceStatus,
    OptimizationRunStatus,
    OptimizationStrategy,
    OptimizerSearchResult,
    SearchBudgetConfig,
    TargetComparisonReport,
    TargetSearchSpace,
)
from ml.src.models.provenance import EvaluationScenario, ProvenanceSummary
from ml.src.models.splitting import SplitScenario
from ml.src.optimization.dataset_versioning import DatasetVersionManager

logger = logging.getLogger("ADIP_Phase9_Tracker")


def collect_ml_dependency_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg in ("xgboost", "optuna", "scikit-learn", "pandas", "numpy", "scipy", "joblib", "pydantic"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


class ExperimentTracker:
    """
    Constructs complete Phase 9 ExperimentRecord lineages reusing DatasetVersionManager
    cryptographic fingerprinting and optional MLflow experiment logging.
    """

    def __init__(
        self,
        enable_mlflow: bool = False,
        tracking_uri: str = "mlruns",
        experiment_name: str = "ADIP_Phase9_Hyperparameter_Optimization",
    ):
        self.enable_mlflow = enable_mlflow
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name

    @staticmethod
    def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
        if df.empty:
            return "empty_dataset"
        return DatasetVersionManager.compute_dataframe_hash(df)

    def build_record(
        self,
        experiment_id: str,
        target_name: str,
        baseline_model_id: str,
        candidate_model_id: str,
        strategy: OptimizationStrategy,
        run_status: OptimizationRunStatus,
        started_at: str,
        completed_at: str,
        dataset_version: str,
        dataset_fingerprint: str,
        feature_schema_version: str,
        split_scenario: SplitScenario,
        evaluation_scenario: EvaluationScenario,
        random_seed: int,
        provenance: ProvenanceSummary,
        search_space: TargetSearchSpace,
        budget: SearchBudgetConfig,
        search_result: Optional[OptimizerSearchResult],
        comparison: Optional[TargetComparisonReport],
        acceptance_status: OptimizationAcceptanceStatus,
        acceptance_reasons: List[str],
        artifact_paths: Dict[str, str],
        baseline_mode: str = "default",
        baseline_lineage: Optional[Dict[str, Any]] = None,
        effective_n_estimators: Optional[int] = None,
        extra_reproducibility_notes: Optional[List[str]] = None,
    ) -> ExperimentRecord:
        cv_scores = (
            {
                "best_cv_score": search_result.best_cv_score,
                "cv_mae": search_result.best_cv_mae,
                "cv_rmse": search_result.best_cv_rmse,
                "cv_r2": search_result.best_cv_r2,
            }
            if search_result is not None
            else {}
        )
        val_scores = comparison.optimized_val_metrics.model_dump() if comparison is not None else {}
        test_scores = comparison.optimized_test_metrics.model_dump() if comparison is not None else {}
        baseline_scores = comparison.baseline_test_metrics.model_dump() if comparison is not None else {}

        repro_notes = [
            f"Seed={random_seed} propagated to splitter, optimizer sampler, and XGBRegressor.",
            "Exact cross-machine determinism is not guaranteed by multi-threaded XGBoost; n_jobs=1 is used by default for reproducible fits.",
        ]
        if extra_reproducibility_notes:
            repro_notes.extend(extra_reproducibility_notes)

        record = ExperimentRecord(
            experiment_id=experiment_id,
            target_name=target_name,
            baseline_model_id=baseline_model_id,
            baseline_mode=baseline_mode,
            baseline_lineage=baseline_lineage or {},
            candidate_model_id=candidate_model_id,
            optimization_strategy=strategy,
            run_status=run_status,
            started_at=started_at,
            completed_at=completed_at,
            dataset_version=dataset_version,
            dataset_fingerprint=dataset_fingerprint,
            feature_schema_version=feature_schema_version,
            split_scenario=split_scenario,
            evaluation_scenario=evaluation_scenario,
            random_seed=random_seed,
            source_provenance=provenance,
            dependency_versions=collect_ml_dependency_versions(),
            search_space_version=search_space.search_space_version,
            search_space=search_space.model_dump(mode="json"),
            budget=budget,
            best_params=search_result.best_params if search_result else None,
            effective_n_estimators=effective_n_estimators,
            total_trials_attempted=search_result.total_trials_attempted if search_result else 0,
            successful_trials=search_result.successful_trials if search_result else 0,
            failed_trials=search_result.failed_trials if search_result else 0,
            pruned_trials=search_result.pruned_trials if search_result else 0,
            trials=search_result.trials if search_result else [],
            cv_scores=cv_scores,
            val_scores=val_scores,
            test_scores=test_scores,
            baseline_scores=baseline_scores,
            comparison=comparison,
            acceptance_status=acceptance_status,
            acceptance_reasons=acceptance_reasons,
            artifact_paths=artifact_paths,
            promoted_to_production=False,
            reproducibility_notes=repro_notes,
        )

        if self.enable_mlflow:
            self._log_to_mlflow(record)

        return record

    def _log_to_mlflow(self, record: ExperimentRecord) -> None:
        try:
            import mlflow

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            with mlflow.start_run(run_name=record.experiment_id):
                mlflow.set_tags(
                    {
                        "target": record.target_name,
                        "strategy": record.optimization_strategy.value,
                        "acceptance_status": record.acceptance_status.value,
                        "dataset_version": record.dataset_version,
                        "dataset_fingerprint": record.dataset_fingerprint[:16],
                        "split_scenario": record.split_scenario.value,
                        "domain_claim_scope": record.source_provenance.domain_claim_scope,
                    }
                )
                if record.best_params:
                    mlflow.log_params(record.best_params)
                if record.comparison:
                    mlflow.log_metrics(
                        {
                            "baseline_test_rmse": record.comparison.baseline_test_metrics.rmse,
                            "optimized_test_rmse": record.comparison.optimized_test_metrics.rmse,
                            "baseline_test_mae": record.comparison.baseline_test_metrics.mae,
                            "optimized_test_mae": record.comparison.optimized_test_metrics.mae,
                        }
                    )
        except Exception as exc:
            logger.warning("MLflow logging skipped for %s: %s", record.experiment_id, exc)
