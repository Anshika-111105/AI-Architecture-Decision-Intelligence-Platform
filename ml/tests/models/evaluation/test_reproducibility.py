import json
from pathlib import Path

from ml.src.models.evaluation.config import Phase10EvaluationConfig
from ml.src.models.evaluation.evaluation_runner import Phase10EvaluationRunner
from ml.src.models.evaluation.schemas import Phase10EvaluationReport
from ml.src.models.provenance import EvaluationScenario
from ml.src.models.splitting import SplitScenario
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def test_reproducibility_metadata_persistence_and_repeated_run_consistency(tmp_path):
    df = make_opt_dataset(n_archs=12, reps_per_arch=4, seed=42)
    cfg1 = Phase10EvaluationConfig(
        cv_folds=3,
        random_seed=42,
        fast_mode=True,
        enable_mlflow=True,
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        optimization_artifact_root=str(tmp_path / "no_p9"),
        evaluation_artifact_root=str(tmp_path / "eval_1"),
        candidate_models=["linear_regression", "random_forest", "gradient_boosting", "xgboost"],
    )
    r1 = Phase10EvaluationRunner(config=cfg1).run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency", "cost"],
        persist_artifacts=True,
        report_dir=str(tmp_path / "reports_1"),
    )

    cfg2 = cfg1.model_copy(update={"evaluation_artifact_root": str(tmp_path / "eval_2")})
    r2 = Phase10EvaluationRunner(config=cfg2).run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency", "cost"],
        persist_artifacts=True,
        report_dir=str(tmp_path / "reports_2"),
    )

    assert r1.reproducibility is not None
    assert r1.reproducibility.dataset_fingerprint == r2.reproducibility.dataset_fingerprint
    assert r1.reproducibility.random_seed == 42
    assert r1.reproducibility.fold_identifiers == [0, 1, 2]
    assert "sklearn" in r1.reproducibility.software_versions or "scikit-learn" in r1.reproducibility.software_versions

    for tgt in ("latency", "cost"):
        assert r1.selection_decisions[tgt].selected_model == r2.selection_decisions[tgt].selected_model
        assert r1.selection_decisions[tgt].primary_cv_mean == r2.selection_decisions[tgt].primary_cv_mean
        assert r1.comparison_matrices[tgt].candidates["xgboost"].rmse_stats.mean == r2.comparison_matrices[tgt].candidates["xgboost"].rmse_stats.mean

        meta_file = tmp_path / "eval_1" / tgt / "metadata" / "reproducibility.json"
        assert meta_file.exists()
        _ = json.loads(meta_file.read_text(encoding="utf-8"))

    loaded_overall = Phase10EvaluationReport.model_validate_json(
        (tmp_path / "eval_1" / "phase10_evaluation_report.json").read_text(encoding="utf-8")
    )
    assert loaded_overall.report_id == r1.report_id
