import asyncio
import pytest

from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.simulation import (
    ScenarioType,
    SimulationRunConfig,
    SimulationValidationService,
    ValidatedSimulationResponse,
)


@pytest.fixture
def integration_arch():
    return {
        "architecture_id": "arch_int_01",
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
def integration_req():
    return NormalizedRequirement(
        domain="ecommerce",
        users=50_000,
        concurrency=100,
        rps=120.0,
        peak_rps=240.0,
        data_size=25.0,
        read_write_ratio=0.85,
        latency_sla=150.0,
        availability_sla=99.9,
        workload_type="transactional",
    )


def test_end_to_end_validation_service_workflow(integration_arch, integration_req, tmp_path):
    sim_dir = tmp_path / "simulation"
    val_dir = tmp_path / "validation"

    service = SimulationValidationService(validation_output_dir=str(val_dir), max_sensitivity_runs=15)
    cfg = SimulationRunConfig(
        duration_sec=3.0,
        replications=2,
        random_seed=42,
        scenario_type=ScenarioType.STEADY,
    )

    # 1. Validated simulation run + persistence
    response = service.run_validated_simulation(
        architecture=integration_arch,
        requirements=integration_req,
        config=cfg,
        persist=True,
        simulation_output_dir=str(sim_dir),
    )
    assert isinstance(response, ValidatedSimulationResponse)
    assert response.is_validation_metadata is True
    assert response.quality_report.passed is True
    assert response.simulation_result.is_simulated is True
    assert response.reproducibility.base_seed == 42
    assert (sim_dir / f"{response.simulation_result.run_id}.json").exists()
    assert (val_dir / "reproducibility" / f"{response.simulation_result.run_id}_reproducibility.json").exists()
    assert (val_dir / "quality" / f"{response.quality_report.report_id}.json").exists()

    # 2. Reproducibility check
    repro_check = service.verify_reproducibility(integration_arch, integration_req, cfg)
    assert repro_check.passed is True
    assert repro_check.max_abs_diff == 0.0

    # 3. Sensitivity analysis + persistence
    sens_report = service.run_sensitivity_analysis(
        architecture=integration_arch,
        requirements=integration_req,
        parameter_grid={"rps": [120.0, 240.0]},
        config=cfg,
        persist=True,
    )
    assert (val_dir / "sensitivity" / f"{sens_report.report_id}.json").exists()
    assert (val_dir / "sensitivity" / f"{sens_report.report_id}.md").exists()

    # 4. Deviation comparison with a clearly labeled synthetic experiment fixture
    synthetic_exp = {
        "experiment_id": "exp_synthetic_int_01",
        "architecture_id": "arch_int_01",
        "architecture_pattern": "microservices",
        "database": "postgres",
        "cache": "redis",
        "messaging": "none",
        "replica_count": 5,
        "workload_type": "oltp",
        "scenario": "steady",
        "rps": 120.0,
        "read_write_ratio": 0.85,
        "duration_sec": 3.0,
        "data_origin": "controlled_experiment",
        "is_simulated": False,
        "is_synthetic_test_fixture": True,
        "metrics": dict(response.simulation_result.metrics),
    }
    dev_report = service.compare_with_experiment(
        simulation_record=response.simulation_result,
        experiment_record=synthetic_exp,
        architecture_metadata={"architecture_pattern": "microservices", "database": "postgres", "cache": "redis", "messaging": "none"},
        workload_metadata={"workload_type": "oltp", "read_write_ratio": 0.85},
        persist=True,
    )
    assert dev_report.aggregate_mae == 0.0
    assert (val_dir / "deviation" / f"{dev_report.report_id}.json").exists()


def test_async_service_wrappers_for_fastapi(integration_arch, integration_req, tmp_path):
    service = SimulationValidationService(validation_output_dir=str(tmp_path), max_sensitivity_runs=10)
    cfg = SimulationRunConfig(duration_sec=2.0, replications=2, random_seed=7)

    async def _run():
        sim_resp = await service.run_validated_simulation_async(integration_arch, integration_req, cfg)
        sens_resp = await service.run_sensitivity_analysis_async(
            integration_arch, integration_req, {"cache_hit_rate": [0.5, 0.9]}, cfg
        )
        return sim_resp, sens_resp

    sim_resp, sens_resp = asyncio.run(_run())
    assert sim_resp.quality_report.passed is True
    assert sens_resp.report_id.startswith("sens_")
