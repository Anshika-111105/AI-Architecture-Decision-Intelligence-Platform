import json
from pathlib import Path

from ml.src.models.evaluation import Phase10EvaluationConfig, Phase10EvaluationRunner
from ml.src.models.provenance import EvaluationScenario
from ml.src.models.splitting import SplitScenario
from ml.tests.models.optimization.test_optimizers_and_search_spaces import make_opt_dataset


def test_end_to_end_runner_handles_missing_target_and_writes_all_reports(tmp_path):
    df = make_opt_dataset(n_archs=10, reps_per_arch=4, seed=42).drop(columns=["memory"])
    cfg = Phase10EvaluationConfig(
        cv_folds=3,
        random_seed=42,
        fast_mode=True,
        optimization_artifact_root=str(tmp_path / "none"),
        evaluation_artifact_root=str(tmp_path / "eval_artifacts"),
        candidate_models=["linear_regression", "random_forest", "gradient_boosting", "xgboost", "xgboost_optimized"],
    )
    rep = Phase10EvaluationRunner(config=cfg).run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency", "cost", "memory"],
        persist_artifacts=True,
        report_dir=str(tmp_path / "reports"),
    )

    assert rep.pipeline_status == "COMPLETED"
    # Missing xgboost_optimized never fabricated
    assert "xgboost_optimized" in rep.comparison_matrices["latency"].missing_candidates
    # Missing target reported honestly as INSUFFICIENT_EVIDENCE
    assert rep.selection_decisions["memory"].acceptance_status.value == "INSUFFICIENT_EVIDENCE"
    assert rep.selection_decisions["memory"].selected_model is None
    # Anshika pending dependency honestly disclosed
    assert rep.anshika_dependency_status["shap_explainer_implemented"] is False
    assert rep.anshika_dependency_status["standalone_segment_error_analysis_present"] is False

    # Required directories & all 4 Markdown reports written
    for sub in ("cross_validation/cv_results.json", "comparison/comparison_matrix.json", "selection/selection_decision.json", "final_evaluation/final_test_evaluation.json", "metadata/reproducibility.json"):
        p = tmp_path / "eval_artifacts" / "latency" / sub
        assert p.exists(), f"Missing expected artifact: {p}"
        _ = json.loads(p.read_text(encoding="utf-8"))

    for md_name in (
        "phase10_model_comparison_report.md",
        "phase10_model_selection_report.md",
        "phase10_acceptance_criteria.md",
        "phase10_reproducibility_report.md",
    ):
        assert (tmp_path / "reports" / md_name).exists()
