from ml.src.models.evaluation.optimization_review import (
    extract_phase9_best_params_by_target,
    load_phase9_summary_and_experiments,
    review_phase9_experiments,
)


def test_review_consumes_regenerated_phase9_artifacts_read_only():
    summary = load_phase9_summary_and_experiments("ml/artifacts/optimization")
    assert summary is not None
    assert "latency" in summary.target_experiments
    assert "reliability" in summary.target_experiments

    best_params = extract_phase9_best_params_by_target(summary)
    assert set(best_params.keys()) == {
        "latency",
        "throughput",
        "cost",
        "cpu",
        "memory",
        "scalability",
        "reliability",
    }

    reviews = review_phase9_experiments(list(best_params.keys()), summary)
    # Latency and Reliability were rejected in regenerated p9opt_54a5ba25 -> review reflects honest rejection
    assert reviews["latency"].experiment_found is True
    assert reviews["latency"].phase9_acceptance_status == "REJECTED"
    assert reviews["latency"].actually_better_than_baseline is False

    assert reviews["reliability"].phase9_acceptance_status == "REJECTED"
    assert reviews["reliability"].did_optimization_improve is False
    assert reviews["reliability"].actually_better_than_baseline is False

    # Scalability metric trade-off explicitly detected
    assert reviews["scalability"].metric_tradeoff_detected is True


def test_missing_phase9_directory_handled_cleanly(tmp_path):
    assert load_phase9_summary_and_experiments(str(tmp_path / "missing")) is None
    reviews = review_phase9_experiments(["latency", "cost"], None)
    assert reviews["latency"].experiment_found is False
    assert reviews["cost"].experiment_found is False
