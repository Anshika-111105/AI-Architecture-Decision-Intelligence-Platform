import pytest
import numpy as np
import pandas as pd

from ml.src.simulation import (
    ArchitectureSimulator,
    SimulationRunConfig,
    SimulationResult,
    ScenarioType,
    ComponentParamConfig,
    WorkloadGenerator,
    compute_uncertainty_summary,
    build_scenario_profile,
    list_scenarios,
)
from ml.src.requirements.schemas import NormalizedRequirement


@pytest.fixture
def microservices_with_cache():
    return {
        "architecture_id": "arch_ms_cache",
        "architecture_pattern": "microservices",
        "components": [
            {"id": "gw", "type": "api_gateway", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 2.0},
            {"id": "app", "type": "service", "replicas": 2, "cpu_limit": 2.0, "memory_limit": 4.0},
            {"id": "rd", "type": "cache", "technology": "redis", "replicas": 1, "cpu_limit": 1.0, "memory_limit": 2.0},
            {"id": "db", "type": "database", "technology": "postgres", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 8.0},
        ],
        "dependencies": [
            {"from": "gw", "to": "app"},
            {"from": "app", "to": "rd"},
            {"from": "app", "to": "db"},
        ],
    }


@pytest.fixture
def monolith_no_cache():
    return {
        "architecture_id": "arch_mono_nocache",
        "architecture_pattern": "monolith",
        "components": [
            {"id": "mono", "type": "monolith", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 4.0},
            {"id": "db", "type": "database", "technology": "postgres", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 8.0},
        ],
        "dependencies": [
            {"from": "mono", "to": "db"},
        ],
    }


@pytest.fixture
def sample_requirements():
    return NormalizedRequirement(
        domain="ecommerce",
        users=100_000,
        rps=150.0,
        peak_rps=300.0,
        read_write_ratio=0.85,
        latency_sla=200.0,
        availability_sla=99.9,
        workload_type="transactional",
    )


class TestWorkloadAndScenarios:
    """Verifies NumPy/SciPy stochastic generators and workload scenarios."""

    def test_workload_generator_reproducibility(self):
        w1 = WorkloadGenerator(seed=123, read_write_ratio=0.8)
        w2 = WorkloadGenerator(seed=123, read_write_ratio=0.8)

        samples1 = [w1.sample_service_time_ms(12.0, 0.35) for _ in range(10)]
        samples2 = [w2.sample_service_time_ms(12.0, 0.35) for _ in range(10)]
        assert samples1 == samples2

    def test_uncertainty_summary_confidence_interval(self):
        vals = [10.0, 12.0, 11.5, 10.5, 11.0]
        summary = compute_uncertainty_summary(vals)
        assert summary.mean == pytest.approx(11.0, abs=1e-4)
        assert summary.ci_lower < summary.mean < summary.ci_upper
        assert summary.min_val == 10.0
        assert summary.max_val == 12.0

    @pytest.mark.parametrize("scenario", list(ScenarioType))
    def test_all_scenarios_produce_valid_profiles(self, scenario):
        rps_fn, burstiness, note = build_scenario_profile(
            scenario_type=scenario,
            base_rps=100.0,
            duration_sec=20.0,
            spike_multiplier=3.0,
            growth_rate=0.5,
        )
        assert callable(rps_fn)
        assert burstiness >= 1.0
        assert len(note) > 0
        # Evaluate at start, midpoint, and end
        assert rps_fn(0.0) > 0.0
        assert rps_fn(10.0) > 0.0
        assert rps_fn(20.0) > 0.0

    def test_list_scenarios_catalog(self):
        catalog = list_scenarios()
        assert "steady" in catalog
        assert "traffic_spike" in catalog
        assert "gradual_growth" in catalog


class TestArchitectureSimulator:
    """Verifies SimPy discrete-event simulation engine behavior and Dataset D outputs."""

    def test_end_to_end_simulation_dataset_d_outputs(self, microservices_with_cache, sample_requirements):
        sim = ArchitectureSimulator()
        cfg = SimulationRunConfig(duration_sec=5.0, replications=3, random_seed=42)
        result = sim.run(microservices_with_cache, sample_requirements, cfg)

        assert isinstance(result, SimulationResult)
        assert result.data_origin == "simulated"
        assert result.is_simulated is True
        assert result.replications == 3
        assert len(result.replication_runs) == 3

        # Dataset D required metric keys
        expected_keys = {
            "p50", "p90", "p95", "p99",
            "throughput", "error_rate",
            "cpu", "memory",
            "db_latency", "cache_hit_rate", "network_latency",
        }
        assert expected_keys.issubset(set(result.metrics.keys()))
        assert expected_keys.issubset(set(result.uncertainty.keys()))

        # Percentile monotonicity: p50 <= p90 <= p95 <= p99
        m = result.metrics
        assert m["p50"] <= m["p90"] <= m["p95"] <= m["p99"]
        assert m["throughput"] > 0.0
        assert 0.0 < m["cache_hit_rate"] <= 1.0
        assert m["network_latency"] > 0.0

    def test_reproducibility_same_seed(self, microservices_with_cache, sample_requirements):
        """Section 10.1: Identical inputs and seed produce identical simulation results."""
        sim = ArchitectureSimulator()
        cfg = SimulationRunConfig(duration_sec=4.0, replications=3, random_seed=99)

        res1 = sim.run(microservices_with_cache, sample_requirements, cfg)
        res2 = sim.run(microservices_with_cache, sample_requirements, cfg)

        assert res1.metrics == res2.metrics
        assert res1.bottleneck.primary_bottleneck_id == res2.bottleneck.primary_bottleneck_id

    def test_cache_reduces_db_load_and_improves_hit_rate(self, microservices_with_cache, monolith_no_cache, sample_requirements):
        """Table 7: Cache hits skip DB; architecture with cache exhibits positive cache_hit_rate."""
        sim = ArchitectureSimulator()
        cfg = SimulationRunConfig(duration_sec=5.0, replications=2, random_seed=42)

        res_cached = sim.run(microservices_with_cache, sample_requirements, cfg)
        res_nocache = sim.run(monolith_no_cache, sample_requirements, cfg)

        assert res_cached.metrics["cache_hit_rate"] > 0.5
        assert res_nocache.metrics["cache_hit_rate"] == 0.0

    def test_failure_injection_increases_error_rate(self, microservices_with_cache, sample_requirements):
        """Table 7: Higher component failure_rate raises simulated error_rate."""
        sim = ArchitectureSimulator()
        cfg_fail = SimulationRunConfig(
            duration_sec=4.0,
            replications=2,
            random_seed=7,
            component_overrides={
                "app": ComponentParamConfig(base_service_time_ms=10.0, failure_rate=0.25)
            },
        )
        res = sim.run(microservices_with_cache, sample_requirements, cfg_fail)
        assert res.metrics["error_rate"] > 0.10

    def test_bottleneck_detection_under_heavy_load(self, monolith_no_cache):
        """Identifies saturated component when workload exceeds capacity."""
        sim = ArchitectureSimulator()
        heavy_req = {"rps": 400.0, "read_write_ratio": 0.5}
        cfg = SimulationRunConfig(
            duration_sec=4.0,
            replications=2,
            random_seed=42,
            component_overrides={
                "database": ComponentParamConfig(base_service_time_ms=40.0, concurrency_per_cpu=2)
            },
        )
        res = sim.run(monolith_no_cache, heavy_req, cfg)
        assert res.bottleneck.primary_bottleneck_id == "db"
        assert res.bottleneck.max_utilization_pct > 50.0

    def test_autoscaling_increases_replicas(self, microservices_with_cache):
        """Table 7: Auto-scaling adds replicas after scale_out_delay_sec when threshold is crossed."""
        sim = ArchitectureSimulator()
        heavy_req = {"rps": 500.0, "read_write_ratio": 0.7}
        cfg = SimulationRunConfig(
            duration_sec=8.0,
            replications=1,
            random_seed=42,
            component_overrides={
                "app": ComponentParamConfig(
                    base_service_time_ms=25.0,
                    concurrency_per_cpu=2,
                    scaling_enabled=True,
                    max_replicas=6,
                    scale_up_threshold_util=0.40,
                    scale_out_delay_sec=1.0,
                )
            },
        )
        res = sim.run(microservices_with_cache, heavy_req, cfg)
        app_metric = next(c for c in res.bottleneck.component_metrics if c.component_id == "app")
        assert app_metric.replicas_final > app_metric.replicas_initial

    def test_high_rps_rate_scaling(self, microservices_with_cache):
        """High-RPS workloads (e.g. 5000 RPS) complete fast using proportional rate scaling."""
        sim = ArchitectureSimulator()
        high_req = {"rps": 5000.0, "read_write_ratio": 0.85}
        cfg = SimulationRunConfig(duration_sec=4.0, replications=2, random_seed=42, max_arrival_rate_cap=1000.0)
        res = sim.run(microservices_with_cache, high_req, cfg)

        assert res.scale_factor > 1.0
        assert res.metrics["throughput"] > 1000.0

    def test_type_e_export_and_save(self, tmp_path, microservices_with_cache, sample_requirements):
        """Section 10: Saves Type E simulated data cleanly under data/simulation/."""
        sim = ArchitectureSimulator()
        cfg = SimulationRunConfig(duration_sec=3.0, replications=2, random_seed=42)
        res = sim.run(microservices_with_cache, sample_requirements, cfg)

        df = sim.export_to_type_e_dataframe(res)
        assert len(df) == 2
        assert (df["data_origin"] == "simulated").all()
        assert (df["is_simulated"] == True).all()

        json_path, csv_path = sim.save_simulation_output(res, output_dir=str(tmp_path))
        assert json_path.exists()
        assert csv_path.exists()
