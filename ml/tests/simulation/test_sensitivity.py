import pytest

from ml.src.simulation import SimulationRunConfig
from ml.src.simulation.validation import (
    OATSensitivityAnalyzer,
    compute_sensitivity_metrics,
)


@pytest.fixture
def sample_arch():
    return {
        "architecture_id": "arch_sens_test",
        "architecture_pattern": "microservices",
        "components": [
            {"id": "gw", "type": "api_gateway", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 2.0},
            {"id": "app", "type": "service", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 4.0},
            {"id": "rd", "type": "cache", "technology": "redis", "replicas": 1, "cpu_limit": 1.0, "memory_limit": 2.0},
            {"id": "db", "type": "database", "technology": "postgres", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 8.0},
        ],
        "dependencies": [
            {"from": "gw", "to": "app"},
            {"from": "app", "to": "rd"},
            {"from": "app", "to": "db"},
        ],
    }


def test_sensitivity_calculations_and_zero_handling():
    # Normal positive change: baseline output=100, changed=150; baseline input=10, changed=15 (+50% input -> +50% output => sens=1.0)
    abs_c, pct_c, pct_def, sens, sens_def, reason = compute_sensitivity_metrics(
        baseline_output=100.0,
        changed_output=150.0,
        baseline_input=10.0,
        changed_input=15.0,
    )
    assert abs_c == pytest.approx(50.0)
    assert pct_def is True and pct_c == pytest.approx(50.0)
    assert sens_def is True and sens == pytest.approx(1.0)
    assert reason is None

    # Zero baseline output B=0 -> percentage change & sensitivity safely undefined
    abs_z, pct_z, pct_def_z, sens_z, sens_def_z, reason_z = compute_sensitivity_metrics(
        baseline_output=0.0,
        changed_output=0.05,
        baseline_input=0.01,
        changed_input=0.10,
    )
    assert abs_z == pytest.approx(0.05)
    assert pct_def_z is False and pct_z is None
    assert sens_def_z is False and sens_z is None
    assert reason_z is not None

    # Zero input change -> sensitivity undefined
    abs_i, pct_i, pct_def_i, sens_i, sens_def_i, reason_i = compute_sensitivity_metrics(
        baseline_output=50.0,
        changed_output=50.0,
        baseline_input=100.0,
        changed_input=100.0,
    )
    assert abs_i == 0.0
    assert pct_def_i is True and pct_i == 0.0
    assert sens_def_i is False and sens_i is None
    assert "Zero" in reason_i or "zero" in reason_i


def test_oat_sensitivity_analysis_runs_and_ranks_parameters(sample_arch, tmp_path):
    analyzer = OATSensitivityAnalyzer(max_total_runs=25)
    cfg = SimulationRunConfig(duration_sec=3.0, replications=2, random_seed=42)
    req = {"rps": 150.0, "read_write_ratio": 0.8}

    report = analyzer.analyze(
        architecture=sample_arch,
        requirements=req,
        parameter_grid={
            "rps": [150.0, 300.0],
            "db_service_time_ms": [15.0, 40.0],
            "cache_hit_rate": [0.20, 0.80],
        },
        config=cfg,
    )

    assert report.is_validation_report is True
    assert report.data_origin == "simulated"
    assert report.replications == 2
    assert set(report.parameters_analyzed) == {"rps", "db_service_time_ms", "cache_hit_rate"}
    assert "p95" in report.parameter_ranking
    assert len(report.parameter_ranking["p95"]) == 3

    # Increasing DB service time should increase db_latency
    db_res = next(r for r in report.results if r.parameter_name == "db_service_time_ms")
    db_lat_points = db_res.metric_results["db_latency"]
    assert db_lat_points[1].changed_metric_mean > db_lat_points[0].changed_metric_mean
    assert db_lat_points[1].absolute_change > 0.0
    assert db_lat_points[1].changed_ci_lower <= db_lat_points[1].changed_metric_mean <= db_lat_points[1].changed_ci_upper

    # Dropping cache hit rate from 0.80 to 0.20 should lower simulated cache_hit_rate
    cache_res = next(r for r in report.results if r.parameter_name == "cache_hit_rate")
    hit_points = cache_res.metric_results["cache_hit_rate"]
    assert hit_points[0].absolute_change < 0.0

    # Baseline value point (150.0 RPS) should have zero change and undefined sensitivity
    rps_res = next(r for r in report.results if r.parameter_name == "rps")
    p95_at_base = rps_res.metric_results["p95"][0]
    assert p95_at_base.absolute_change == 0.0
    assert p95_at_base.sensitivity_coefficient_defined is False

    # Persistence to JSON and Markdown
    json_p, md_p = analyzer.save_report(report, output_dir=str(tmp_path))
    assert json_p.exists() and md_p.exists()
    assert "Parameter Sensitivity Report" in md_p.read_text(encoding="utf-8")


def test_sensitivity_rejects_unsupported_and_invalid_inputs(sample_arch):
    analyzer = OATSensitivityAnalyzer(max_total_runs=10)
    cfg = SimulationRunConfig(duration_sec=2.0, replications=1, random_seed=42)
    req = {"rps": 100.0, "read_write_ratio": 0.8}

    # Unsupported engine parameter in v1.0.0 must be rejected explicitly
    with pytest.raises(ValueError, match="not supported"):
        analyzer.analyze(sample_arch, req, {"request_size": [1.0, 4.0]}, cfg)

    with pytest.raises(ValueError, match="not supported"):
        analyzer.analyze(sample_arch, req, {"network_hop_ms": [1.0, 5.0]}, cfg)

    # Unknown parameter
    with pytest.raises(ValueError, match="Unknown"):
        analyzer.analyze(sample_arch, req, {"magic_knob": [1.0, 2.0]}, cfg)

    # Out-of-bounds parameter value
    with pytest.raises(ValueError):
        analyzer.analyze(sample_arch, req, {"cache_hit_rate": [1.5]}, cfg)

    # Non-integer replicas
    with pytest.raises(ValueError):
        analyzer.analyze(sample_arch, req, {"app_replicas": [1.5]}, cfg)

    # Exceeding run budget cap
    with pytest.raises(ValueError, match="max_total_runs"):
        analyzer.analyze(sample_arch, req, {"rps": [float(x) for x in range(10, 120, 10)]}, cfg)


def test_oat_sensitivity_applies_to_monolith_and_alias_component_types():
    mono_arch = {
        "architecture_id": "arch_mono_sens",
        "architecture_pattern": "monolith",
        "components": [
            {"id": "mono", "type": "monolith", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 4.0},
            {"id": "db", "type": "database", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 8.0},
        ],
        "dependencies": [{"from": "mono", "to": "db"}],
    }
    analyzer = OATSensitivityAnalyzer(max_total_runs=10)
    cfg = SimulationRunConfig(duration_sec=3.0, replications=2, random_seed=42)
    rep = analyzer.analyze(mono_arch, {"rps": 100.0}, {"app_service_time_ms": [5.0, 45.0]}, cfg)

    res = rep.results[0]
    assert res.baseline_value == 18.0  # DEFAULT_COMPONENT_PARAMS["monolith"].base_service_time_ms
    p95_pts = res.metric_results["p95"]
    assert p95_pts[1].changed_metric_mean > p95_pts[0].changed_metric_mean

