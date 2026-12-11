import numpy as np
import pandas as pd
import pytest

from ml.src.simulation import ArchitectureSimulator, SimulationRunConfig
from ml.src.simulation.validation import SimulationDataQualityValidator


def _valid_sim_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": ["sim_a_001", "sim_a_001"],
            "architecture_id": ["arch_a", "arch_a"],
            "replication_index": [0, 1],
            "seed": [42, 43],
            "engine_version": ["1.0.0", "1.0.0"],
            "data_origin": ["simulated", "simulated"],
            "is_simulated": [True, True],
            "p50": [10.0, 11.0],
            "p90": [20.0, 22.0],
            "p95": [25.0, 27.0],
            "p99": [40.0, 42.0],
            "throughput": [195.0, 198.0],
            "error_rate": [0.001, 0.002],
            "cpu": [45.0, 46.0],
            "memory": [38.0, 39.0],
            "db_latency": [12.0, 12.5],
            "cache_hit_rate": [0.80, 0.79],
            "network_latency": [4.5, 4.6],
            "total_requests": [1000, 1000],
            "failed_requests": [1, 2],
        }
    )


def test_valid_simulation_dataframe_and_storage_path_checks():
    validator = SimulationDataQualityValidator()
    df = _valid_sim_df()

    rep = validator.validate_dataframe(df, expected_origin="simulated", storage_path="ml/data/simulation/run1.csv")
    assert rep.passed is True
    assert rep.data_origin_valid is True
    assert rep.storage_path_valid is True
    assert rep.percentile_ordering_valid is True
    assert rep.rate_bounds_valid is True
    assert rep.finite_metrics_valid is True
    assert rep.metadata_complete is True


def test_rejects_inverted_percentiles_invalid_rates_and_non_finite_values():
    validator = SimulationDataQualityValidator()

    # 1. Percentile ordering violation (p90 > p95)
    df_pct = _valid_sim_df()
    df_pct.loc[0, "p90"] = 30.0  # > p95 (25.0)
    rep_pct = validator.validate_dataframe(df_pct, expected_origin="simulated")
    assert rep_pct.passed is False
    assert rep_pct.percentile_ordering_valid is False

    # 2. Invalid rate (> 1.0)
    df_rate = _valid_sim_df()
    df_rate.loc[1, "cache_hit_rate"] = 1.25
    rep_rate = validator.validate_dataframe(df_rate, expected_origin="simulated")
    assert rep_rate.passed is False
    assert rep_rate.rate_bounds_valid is False

    # 3. Non-finite (NaN / Inf)
    df_inf = _valid_sim_df()
    df_inf.loc[0, "p99"] = np.inf
    rep_inf = validator.validate_dataframe(df_inf, expected_origin="simulated")
    assert rep_inf.passed is False
    assert rep_inf.finite_metrics_valid is False


def test_rejects_mixed_origin_labels_and_wrong_storage_directory():
    validator = SimulationDataQualityValidator()

    # Experiment row mixed into simulated dataset
    df_mixed = _valid_sim_df()
    df_mixed.loc[1, "data_origin"] = "real"
    df_mixed.loc[1, "is_simulated"] = False
    rep = validator.validate_dataframe(df_mixed, expected_origin="simulated")
    assert rep.passed is False
    assert rep.data_origin_valid is False

    # Simulation file placed under experiments directory
    rep_path = validator.validate_dataframe(
        _valid_sim_df(),
        expected_origin="simulated",
        storage_path="ml/data/experiments/leak.csv",
    )
    assert rep_path.passed is False
    assert rep_path.storage_path_valid is False

    # Simulated row mixed into experiment dataset
    exp_df = pd.DataFrame(
        {
            "experiment_id": ["exp_1", "exp_2"],
            "architecture_id": ["arch_a", "arch_b"],
            "data_origin": ["controlled_experiment", "simulated"],
            "is_simulated": [False, True],
            "p50": [10.0, 12.0],
            "p95": [20.0, 22.0],
            "p99": [30.0, 32.0],
        }
    )
    rep_exp = validator.validate_dataframe(exp_df, expected_origin="experiment")
    assert rep_exp.passed is False
    assert rep_exp.data_origin_valid is False


def test_run_and_seed_partition_leakage_detection():
    validator = SimulationDataQualityValidator()
    df_a = _valid_sim_df()
    df_b = _valid_sim_df()
    df_b["run_id"] = "sim_b_002"
    df_b["architecture_id"] = "arch_b"
    df_b["seed"] = [100, 101]

    # Clean disjoint split
    clean_audit = validator.check_partition_leakage(train_df=df_a, test_df=df_b)
    assert clean_audit["passed"] is True
    assert clean_audit["run_id_overlap_count"] == 0
    assert clean_audit["seed_group_overlap_count"] == 0

    # Leaked split (same run_id and seed across train and test)
    leaked_audit = validator.check_partition_leakage(
        train_df=df_a.iloc[[0]],
        test_df=df_a.iloc[[1]],
    )
    assert leaked_audit["passed"] is False


def test_live_simulator_output_passes_phase4_quality_checks():
    sim = ArchitectureSimulator()
    arch = {
        "architecture_id": "arch_dq_live",
        "components": [
            {"id": "app", "type": "service", "replicas": 2, "cpu_limit": 2.0, "memory_limit": 4.0},
            {"id": "db", "type": "database", "replicas": 1, "cpu_limit": 2.0, "memory_limit": 8.0},
        ],
        "dependencies": [{"from": "app", "to": "db"}],
    }
    res = sim.run(arch, {"rps": 100.0}, SimulationRunConfig(duration_sec=3.0, replications=2, random_seed=42))
    validator = SimulationDataQualityValidator()
    rep = validator.validate_simulation_result(res)
    assert rep.passed is True
