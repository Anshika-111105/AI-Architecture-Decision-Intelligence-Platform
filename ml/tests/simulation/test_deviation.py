import json
import pytest

from ml.src.simulation.validation import (
    ComparisonValidityStatus,
    DeviationToleranceConfig,
    MetricToleranceRule,
    SimulationDeviationAnalyzer,
)


def _synthetic_sim_record(**overrides):
    base = {
        "run_id": "sim_arch1_synthetic_001",
        "architecture_id": "arch_ms_01",
        "architecture_pattern": "microservices",
        "database": "postgres",
        "cache": "redis",
        "messaging": "none",
        "replica_count": 4,
        "cpu_limit": 4.0,
        "memory_limit": 8.0,
        "workload_id": "wl_01",
        "workload_type": "oltp",
        "scenario": "steady",
        "rps": 200.0,
        "concurrency": 50,
        "read_write_ratio": 0.80,
        "request_size": 2.0,
        "data_size": 10.0,
        "duration_sec": 60.0,
        "data_origin": "simulated",
        "is_simulated": True,
        "metrics": {
            "p50": 18.0,
            "p90": 30.0,
            "p95": 38.0,
            "p99": 55.0,
            "throughput": 195.0,
            "error_rate": 0.002,
            "cpu": 45.0,
            "memory": 40.0,
            "db_latency": 12.0,
            "cache_hit_rate": 0.80,
            "network_latency": 4.5,
        },
    }
    base.update(overrides)
    return base


def _synthetic_experiment_record(**overrides):
    # Clearly labeled synthetic fixture for unit testing ONLY (never saved under ml/data/experiments/)
    base = {
        "experiment_id": "exp_synthetic_fixture_001",
        "architecture_id": "arch_ms_01",
        "architecture_pattern": "microservices",
        "database": "postgres",
        "cache": "redis",
        "messaging": "none",
        "replica_count": 4,
        "cpu_limit": 4.0,
        "memory_limit": 8.0,
        "workload_id": "wl_01",
        "workload_type": "oltp",
        "scenario": "steady",
        "rps": 200.0,
        "concurrency": 50,
        "read_write_ratio": 0.80,
        "request_size": 2.0,
        "data_size": 10.0,
        "duration_sec": 60.0,
        "data_origin": "controlled_experiment",
        "is_simulated": False,
        "is_synthetic_test_fixture": True,
        "metrics": {
            "p50": 20.0,
            "p90": 32.0,
            "p95": 40.0,
            "p99": 60.0,
            "throughput": 190.0,
            "error_rate": 0.0,  # Zero real value tests safe handling!
            "cpu": 48.0,
            "memory": 42.0,
            "db_latency": 10.0,
            "cache_hit_rate": 0.78,
            "network_latency": 5.0,
        },
    }
    base.update(overrides)
    return base


def test_matched_observations_deviation_and_zero_real_handling(tmp_path):
    analyzer = SimulationDeviationAnalyzer()
    sim = _synthetic_sim_record()
    exp = _synthetic_experiment_record()

    report = analyzer.compare_observation(sim, exp)
    assert report.comparison_validity == ComparisonValidityStatus.VALID
    assert report.is_validation_report is True
    assert report.total_comparable_metrics == 11
    assert len(report.mismatched_conditions) == 0
    assert len(report.missing_matching_fields) == 0

    # Verify p50 math: |18 - 20| = 2.0, rel = 2 / 20 = 0.1, pct = 10.0%
    p50_item = next(m for m in report.metrics_compared if m.metric_name == "p50")
    assert p50_item.absolute_error == pytest.approx(2.0)
    assert p50_item.relative_error == pytest.approx(0.1)
    assert p50_item.percentage_error == pytest.approx(10.0)
    assert p50_item.within_tolerance is True

    # Verify zero real-value handling on error_rate=0.0
    err_item = next(m for m in report.metrics_compared if m.metric_name == "error_rate")
    assert err_item.absolute_error == pytest.approx(0.002)
    assert err_item.relative_error_defined is False
    assert err_item.relative_error is None
    assert err_item.percentage_error is None
    assert err_item.within_tolerance is True  # 0.002 <= 0.02 absolute tolerance

    # Verify aggregate MAE = mean of the 11 AEs:
    # [2, 2, 2, 5, 5, 0.002, 3, 2, 2, 0.02, 0.5] -> sum = 23.522 / 11
    assert report.aggregate_mae == pytest.approx(23.522 / 11.0, rel=1e-4)

    json_p, md_p = analyzer.save_report(report, output_dir=str(tmp_path))
    assert json_p.exists() and md_p.exists()


def test_incomplete_matching_conditions_flagged_partially_valid():
    analyzer = SimulationDeviationAnalyzer()
    sim = _synthetic_sim_record()
    exp = _synthetic_experiment_record()
    # Remove secondary matching metadata in experiment
    del exp["concurrency"]
    del exp["request_size"]

    report = analyzer.compare_observation(sim, exp)
    assert report.comparison_validity == ComparisonValidityStatus.PARTIALLY_VALID
    assert "concurrency" in report.missing_matching_fields
    assert "request_size" in report.missing_matching_fields


def test_unmatched_or_mixed_origin_flagged_invalid():
    analyzer = SimulationDeviationAnalyzer()

    # 1. Critical RPS mismatch -> INVALID
    sim = _synthetic_sim_record(rps=200.0)
    exp = _synthetic_experiment_record(rps=1000.0)
    rep_mismatch = analyzer.compare_observation(sim, exp)
    assert rep_mismatch.comparison_validity == ComparisonValidityStatus.INVALID
    assert "rps" in rep_mismatch.mismatched_conditions

    # 2. Database mismatch -> INVALID
    exp_db = _synthetic_experiment_record(database="mongodb")
    rep_db = analyzer.compare_observation(sim, exp_db)
    assert rep_db.comparison_validity == ComparisonValidityStatus.INVALID
    assert "database" in rep_db.mismatched_conditions

    # 3. Simulated record masquerading as experiment -> INVALID
    fake_exp = _synthetic_experiment_record(data_origin="simulated", is_simulated=True)
    rep_origin = analyzer.compare_observation(sim, fake_exp)
    assert rep_origin.comparison_validity == ComparisonValidityStatus.INVALID


def test_unit_mismatch_and_missing_metric_handling():
    analyzer = SimulationDeviationAnalyzer()
    sim = _synthetic_sim_record()
    exp = _synthetic_experiment_record(
        units={"memory": "mb", "p95": "s"},
    )
    del exp["metrics"]["network_latency"]

    report = analyzer.compare_observation(sim, exp)
    assert "memory" in report.skipped_metrics
    assert "Incompatible units" in report.skipped_metrics["memory"]
    assert "p95" in report.skipped_metrics
    assert "Incompatible units" in report.skipped_metrics["p95"]
    assert "network_latency" in report.skipped_metrics
    assert report.total_comparable_metrics == 8


def test_configurable_tolerances_and_batch_mae():
    strict_cfg = DeviationToleranceConfig(
        metric_tolerances={
            "p50": MetricToleranceRule(metric_name="p50", absolute_tolerance=0.5),
        }
    )
    analyzer = SimulationDeviationAnalyzer(tolerance_config=strict_cfg)
    sim = _synthetic_sim_record()
    exp = _synthetic_experiment_record()

    batch = analyzer.compare_matched_batch([(sim, exp)])
    assert batch["total_pairs"] == 1
    assert batch["valid_count"] == 1
    assert batch["aggregate_mae_by_metric"]["p50"] == pytest.approx(2.0)
    assert batch["reports"][0]["metrics_within_tolerance"] == 0


def test_directory_separation_loaders_reject_mixed_files(tmp_path):
    sim_dir = tmp_path / "simulation"
    exp_dir = tmp_path / "experiments"
    sim_dir.mkdir()
    exp_dir.mkdir()

    # Put a simulated file inside experiments directory -> must raise
    (exp_dir / "bad.json").write_text(json.dumps({"data_origin": "simulated", "is_simulated": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        SimulationDeviationAnalyzer.load_experiment_records(str(exp_dir))

    # Put a real file inside simulation directory -> must raise
    (sim_dir / "bad.json").write_text(json.dumps({"data_origin": "real", "is_simulated": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-simulated"):
        SimulationDeviationAnalyzer.load_simulation_records(str(sim_dir))
