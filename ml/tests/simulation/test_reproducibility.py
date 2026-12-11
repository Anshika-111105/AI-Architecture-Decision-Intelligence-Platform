import pytest

from ml.src.simulation import SimulationRunConfig
from ml.src.simulation.validation import (
    ReproducibilityManager,
    SeedManager,
    SeedStrategy,
)


@pytest.fixture
def sample_arch():
    return {
        "architecture_id": "arch_repro_test",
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
def sample_req():
    return {"rps": 120.0, "read_write_ratio": 0.8}


def test_seed_validation_missing_and_invalid():
    with pytest.raises(ValueError):
        SeedManager.validate_seed(None)
    with pytest.raises(ValueError):
        SeedManager.validate_seed(-1)
    with pytest.raises(ValueError):
        SeedManager.validate_seed(True)
    with pytest.raises(ValueError):
        SeedManager.validate_seed(3.14)
    with pytest.raises(ValueError):
        SeedManager.validate_seed("42")
    assert SeedManager.validate_seed(0) == 0
    assert SeedManager.validate_seed(42) == 42


def test_replication_seed_generation_strategies():
    seq_seeds = SeedManager.derive_replication_seeds(100, 4, SeedStrategy.SEQUENTIAL_OFFSET)
    assert seq_seeds == [100, 101, 102, 103]

    ss_seeds_1 = SeedManager.derive_replication_seeds(100, 4, SeedStrategy.SEED_SEQUENCE)
    ss_seeds_2 = SeedManager.derive_replication_seeds(100, 4, SeedStrategy.SEED_SEQUENCE)
    assert ss_seeds_1 == ss_seeds_2
    assert len(set(ss_seeds_1)) == 4

    with pytest.raises(ValueError):
        SeedManager.derive_replication_seeds(42, 0)


def test_same_seed_determinism_and_metadata_capture(sample_arch, sample_req, tmp_path):
    mgr = ReproducibilityManager()
    cfg = SimulationRunConfig(duration_sec=3.0, replications=3, random_seed=77)

    comp = mgr.verify_determinism(sample_arch, sample_req, cfg, tolerance=1e-9)
    assert comp.passed is True
    assert comp.same_seed is True
    assert comp.same_config_hash is True
    assert comp.max_abs_diff == 0.0
    assert comp.bottleneck_match is True

    # Metadata persistence and exact reproduction from saved file
    res1, meta1 = mgr.run_with_metadata(sample_arch, sample_req, cfg)
    saved_path = mgr.save_metadata(meta1, output_dir=str(tmp_path))
    assert saved_path.exists()

    loaded_meta = mgr.load_metadata(saved_path)
    assert loaded_meta.config_hash == meta1.config_hash
    assert loaded_meta.replication_seeds == [77, 78, 79]
    assert "simpy" in loaded_meta.dependency_versions

    res_repro, meta_repro = mgr.reproduce_from_metadata(loaded_meta)
    assert meta_repro.config_hash == loaded_meta.config_hash
    assert res_repro.metrics == res1.metrics
    assert [r.model_dump() for r in res_repro.replication_runs] == [r.model_dump() for r in res1.replication_runs]


def test_different_seed_propagation(sample_arch, sample_req):
    mgr = ReproducibilityManager()
    cfg = SimulationRunConfig(duration_sec=4.0, replications=3, random_seed=11)

    report = mgr.verify_different_seed_execution(sample_arch, sample_req, cfg, alt_seed=555)
    assert report.same_seed is False
    assert report.seed_a == 11
    assert report.seed_b == 555
    # With stochastic Poisson/Lognormal arrivals, distinct seeds produce measurable variation
    assert report.max_abs_diff > 0.0


def test_mismatched_seed_strategy_rejected_for_simulator_v1(sample_arch, sample_req):
    mgr = ReproducibilityManager()
    cfg = SimulationRunConfig(duration_sec=2.0, replications=2, random_seed=42)
    with pytest.raises(ValueError, match="SEQUENTIAL_OFFSET"):
        mgr.run_with_metadata(sample_arch, sample_req, cfg, seed_strategy=SeedStrategy.SEED_SEQUENCE)
