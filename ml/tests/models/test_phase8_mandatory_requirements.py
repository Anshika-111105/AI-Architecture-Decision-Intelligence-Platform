import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ml.src.features.feature_registry import CATEGORICAL_FEATURES
from ml.src.models import (
    EvaluationScenario,
    IndependentTargetEvaluator,
    LeakageSafeSplitter,
    Phase8EvaluationPipeline,
    SourceClassification,
    SplitScenario,
    TargetAcceptanceRule,
    TargetAcceptanceStatus,
    attach_canonical_source,
    classify_observation_source,
    compute_safe_target_metrics,
    inspect_disk_data_availability,
)


def _make_structured_dataset(
    n_archs: int = 12,
    reps_per_arch: int = 4,
    seed: int = 42,
    include_real_experiments: bool = False,
) -> pd.DataFrame:
    """Builds a deterministic test DataFrame with full architecture, workload, run, seed, timestamp, and provenance columns."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    idx = 0

    for a_idx in range(n_archs):
        arch_id = f"arch_{a_idx:03d}"
        pattern = CATEGORICAL_FEATURES["architecture_pattern"][a_idx % len(CATEGORICAL_FEATURES["architecture_pattern"])]
        style = CATEGORICAL_FEATURES["architecture_style"][a_idx % len(CATEGORICAL_FEATURES["architecture_style"])]
        db = CATEGORICAL_FEATURES["database"][a_idx % len(CATEGORICAL_FEATURES["database"])]
        cache = "redis" if a_idx % 2 == 0 else "none"
        msg = "kafka" if a_idx % 3 == 0 else "none"
        service_count = 1 if pattern == "monolith" else (2 + (a_idx % 5))
        replica_count = service_count * (1 + (a_idx % 3))
        cpu_limit = float(replica_count * 2.0)
        memory_limit = float(replica_count * 4.0)
        node_count = service_count + 2
        edge_count = node_count + 1
        cfg_hash = f"cfg_hash_{a_idx:03d}"

        # Put last 2 architectures as controlled_experiment test fixtures when requested
        is_real_group = include_real_experiments and (a_idx >= n_archs - 2)
        origin = "controlled_experiment" if is_real_group else "simulated"
        is_sim = not is_real_group

        for rep in range(reps_per_arch):
            wl_group = rep // 2
            wl_id = f"wl_{a_idx:03d}_{wl_group}"
            run_id = f"run_{a_idx:03d}_{wl_group}"
            exp_id = f"exp_{a_idx:03d}_{rep}" if is_real_group else None
            rps = float(100.0 + a_idx * 40.0 + wl_group * 25.0)
            concurrency = float(rps * 0.4)
            rw = 0.8 if wl_group % 2 == 0 else 0.6
            data_size = 50.0 + a_idx * 10.0
            req_size = 2.0
            ts = (base_ts + timedelta(hours=idx)).isoformat()

            # Strong physical relationships for latency/throughput/cost, noisy random target for scalability
            p99 = 15.0 + 0.08 * rps + (12.0 if cache == "none" else 0.0) + rng.normal(0, 1.5)
            throughput = max(10.0, rps * 0.96 + rng.normal(0, 2.0))
            monthly_cost = 40.0 + cpu_limit * 20.0 + memory_limit * 5.0 + (80.0 if cache == "redis" else 0.0)
            cpu = float(np.clip(10.0 + (rps / max(cpu_limit * 30.0, 1.0)) * 50.0, 1.0, 99.0))
            memory = float(np.clip(20.0 + (concurrency / max(memory_limit * 10.0, 1.0)) * 40.0, 5.0, 95.0))
            error_rate = float(np.clip(0.001 + (0.01 if cpu > 70 else 0.0), 0.0, 1.0))

            rows.append(
                {
                    "architecture_id": arch_id,
                    "architecture_config_hash": cfg_hash,
                    "workload_id": wl_id,
                    "simulation_run_id": run_id if is_sim else None,
                    "replication_index": rep,
                    "experiment_id": exp_id,
                    "random_seed": 42 + (rep // 2),
                    "timestamp": ts,
                    "data_origin": origin,
                    "is_simulated": is_sim,
                    "is_synthetic": False,
                    # Features
                    "architecture_pattern": pattern,
                    "architecture_style": style,
                    "database": db,
                    "cache": cache,
                    "messaging": msg,
                    "api_style": "rest",
                    "deployment": "kubernetes",
                    "cloud": "aws",
                    "workload_type": "oltp",
                    "traffic_pattern": "steady",
                    "service_count": service_count,
                    "replica_count": replica_count,
                    "cpu_limit": cpu_limit,
                    "memory_limit": memory_limit,
                    "node_count": node_count,
                    "edge_count": edge_count,
                    "rps": rps,
                    "concurrency": concurrency,
                    "read_write_ratio": rw,
                    "data_size": data_size,
                    "request_size": req_size,
                    "graph_depth": 3,
                    "average_degree": 1.5,
                    "max_fan_in": 2,
                    "max_fan_out": 2,
                    "critical_path_length": 4.5,
                    "architecture_complexity_score": 5.0 + service_count * 0.5,
                    "rps_per_service": rps / service_count,
                    "concurrency_per_replica": concurrency / replica_count,
                    "data_per_request_ratio": (data_size * 1024.0) / rps,
                    "cache_capacity_coverage": 0.0 if cache == "none" else 1.0,
                    # Targets
                    "p99": round(max(1.0, p99), 3),
                    "throughput": round(throughput, 2),
                    "monthly_cost": round(monthly_cost, 2),
                    "cpu": round(cpu, 2),
                    "memory": round(memory, 2),
                    "error_rate": error_rate,
                }
            )
            idx += 1

    return pd.DataFrame(rows)


# =============================================================================
# 1. Group Splitting Tests
# =============================================================================


def test_group_split_prevents_identical_config_leakage_across_different_arch_ids():
    df = _make_structured_dataset(n_archs=10, reps_per_arch=3, seed=7)
    # Give arch_000 and arch_001 identical structural configuration & config_hash but different architecture_ids
    mask1 = df["architecture_id"] == "arch_001"
    template = df[df["architecture_id"] == "arch_000"].iloc[0]
    for col in ("architecture_config_hash", "architecture_pattern", "architecture_style", "database", "cache", "messaging", "service_count", "replica_count", "cpu_limit", "memory_limit"):
        df.loc[mask1, col] = template[col]

    splitter = LeakageSafeSplitter(random_seed=42)
    tr, va, te, report = splitter.split(df, scenario=SplitScenario.UNSEEN_ARCHITECTURES)

    assert report.leakage_status == "PASSED"
    assert report.config_hash_overlap.total == 0
    assert report.architecture_overlap.total == 0
    assert report.simulation_run_overlap.total == 0

    # Confirm arch_000 and arch_001 landed in the exact same partition
    in_tr = {"arch_000", "arch_001"} & set(tr["architecture_id"])
    in_va = {"arch_000", "arch_001"} & set(va["architecture_id"])
    in_te = {"arch_000", "arch_001"} & set(te["architecture_id"])
    non_empty = [s for s in (in_tr, in_va, in_te) if s]
    assert len(non_empty) == 1
    assert non_empty[0] == {"arch_000", "arch_001"}


def test_repeated_simulation_replications_stay_in_same_group_and_seed_reproducibility():
    df = _make_structured_dataset(n_archs=9, reps_per_arch=4, seed=11)

    sp1 = LeakageSafeSplitter(random_seed=42)
    tr1, va1, te1, rep1 = sp1.split(df, scenario=SplitScenario.NEW_SIMULATION_RUNS)
    sp2 = LeakageSafeSplitter(random_seed=42)
    tr2, va2, te2, rep2 = sp2.split(df, scenario=SplitScenario.NEW_SIMULATION_RUNS)

    assert rep1.leakage_status == "PASSED"
    assert rep1.simulation_run_overlap.total == 0
    assert list(tr1.index) == list(tr2.index)
    assert rep1.partition_group_ids == rep2.partition_group_ids

    # Different seed produces a different partition assignment
    sp_alt = LeakageSafeSplitter(random_seed=99)
    tr_alt, _, _, rep_alt = sp_alt.split(df, scenario=SplitScenario.NEW_SIMULATION_RUNS)
    assert rep_alt.leakage_status == "PASSED"
    assert rep_alt.partition_group_ids != rep1.partition_group_ids


def test_temporal_split_prevents_future_to_past_leakage_and_rejects_invalid_configs():
    df = _make_structured_dataset(n_archs=8, reps_per_arch=4, seed=3)
    # Shuffle rows first to prove temporal splitter sorts chronologically
    df_shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)

    splitter = LeakageSafeSplitter(random_seed=42)
    tr, va, te, rep = splitter.split(df_shuffled, scenario=SplitScenario.FUTURE_OBSERVATIONS)

    assert rep.leakage_status == "PASSED"
    assert rep.temporal_overlap is False
    assert pd.to_datetime(tr["timestamp"]).max() <= pd.to_datetime(va["timestamp"]).min()
    assert pd.to_datetime(va["timestamp"]).max() <= pd.to_datetime(te["timestamp"]).min()

    # Invalid configs fail clearly
    with pytest.raises(ValueError, match="sum to 1.0"):
        LeakageSafeSplitter(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    df_no_ts = df.drop(columns=["timestamp"])
    with pytest.raises(ValueError, match="temporal"):
        splitter.split(df_no_ts, scenario=SplitScenario.FUTURE_OBSERVATIONS)


# =============================================================================
# 2. Source Separation & Provenance Tests
# =============================================================================


def test_source_provenance_preservation_and_contradiction_rejection():
    assert classify_observation_source({"data_origin": "simulated", "is_simulated": True}) == SourceClassification.SIMULATION
    assert classify_observation_source({"data_origin": "controlled_experiment", "is_simulated": False}) == SourceClassification.CONTROLLED_EXPERIMENT
    assert classify_observation_source({"data_origin": "real", "is_simulated": False, "is_synthetic": True}) == SourceClassification.SYNTHETIC_FIXTURE

    with pytest.raises(ValueError, match="Contradictory provenance"):
        classify_observation_source({"data_origin": "real", "is_simulated": True})


def test_disk_availability_honestly_reports_missing_real_experiments():
    disk = inspect_disk_data_availability()
    assert disk.real_experiments_available is False
    assert disk.controlled_experiment_records == 0
    assert "No controlled-experiment" in disk.disclosure


def test_simulation_only_and_insufficient_real_holdout_disclosures():
    sim_only_df = _make_structured_dataset(n_archs=10, reps_per_arch=4, include_real_experiments=False)
    pipeline = Phase8EvaluationPipeline(random_state=42, fast_mode=True)

    # Scenario A: Simulation-only evaluation succeeds and discloses limitation
    report_a, _ = pipeline.run(
        sim_only_df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency", "cost"],
        models_to_train=["linear_regression", "random_forest"],
        inspect_disk=False,
    )
    assert report_a.pipeline_status == "COMPLETED"
    assert report_a.provenance_summary.real_experiment_record_count == 0
    assert report_a.provenance_summary.real_world_validation_possible is False
    assert report_a.provenance_summary.supports_real_world_generalization is False
    assert report_a.provenance_summary.domain_claim_scope == "simulation_domain_only"

    # Scenario C: Real experiment holdout MUST NOT substitute simulation rows when real data is missing
    report_c, models_c = pipeline.run(
        sim_only_df,
        evaluation_scenario=EvaluationScenario.REAL_EXPERIMENT_HOLDOUT,
        targets=["latency"],
        inspect_disk=False,
    )
    assert report_c.pipeline_status == "INSUFFICIENT_REAL_DATA"
    assert report_c.provenance_summary.feasible is False
    assert models_c == {}
    assert "NOT substituted" in report_c.provenance_summary.feasibility_reason


def test_mixed_source_and_real_holdout_preserve_source_wise_metrics():
    mixed_df = _make_structured_dataset(n_archs=14, reps_per_arch=4, include_real_experiments=True)
    tagged = attach_canonical_source(mixed_df)
    assert set(tagged["source_classification"].unique()) == {"simulation", "controlled_experiment"}

    pipeline = Phase8EvaluationPipeline(random_state=42, fast_mode=True)

    # Scenario C with synthetic-free labeled fixture rows representing controlled experiments
    report_c, _ = pipeline.run(
        mixed_df,
        evaluation_scenario=EvaluationScenario.REAL_EXPERIMENT_HOLDOUT,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["latency", "cost"],
        models_to_train=["linear_regression", "random_forest"],
        min_real_holdout_samples=4,
        inspect_disk=False,
    )
    assert report_c.pipeline_status == "COMPLETED"
    assert report_c.split_validation is not None
    assert report_c.split_validation.leakage_status == "PASSED"
    assert report_c.provenance_summary.test_source_composition == {"controlled_experiment": 8}
    assert report_c.provenance_summary.real_world_validation_possible is True

    # Source-wise breakdown present in target comparison entries
    champ_entry = report_c.target_reports["latency"].model_comparisons[0]
    assert "controlled_experiment" in champ_entry.source_metrics

    # Scenario B: Mixed-source evaluation reports source-wise metrics separately & prevents group overlap
    report_b, _ = pipeline.run(
        mixed_df,
        evaluation_scenario=EvaluationScenario.MIXED_SOURCE,
        split_scenario=SplitScenario.UNSEEN_WORKLOADS,
        targets=["latency"],
        models_to_train=["linear_regression", "random_forest"],
        inspect_disk=False,
    )
    assert report_b.pipeline_status == "COMPLETED"
    assert report_b.split_validation is not None
    assert report_b.split_validation.leakage_status == "PASSED"
    assert report_b.split_validation.workload_overlap.total == 0
    assert report_b.provenance_summary.simulation_record_count > 0
    assert report_b.provenance_summary.real_experiment_record_count > 0


# =============================================================================
# 3. Multi-Target Independent Evaluation & Acceptance Tests
# =============================================================================


def test_zero_safe_mape_and_missing_target_handling():
    # Zero values present -> MAPE omitted safely, WAPE/SMAPE computed
    m_zero = compute_safe_target_metrics(
        y_true=np.array([0.0, 10.0, 20.0]),
        y_pred=np.array([1.0, 11.0, 19.0]),
        unit="ms",
        mape_min_denominator=1e-2,
    )
    assert m_zero.mape_defined is False
    assert m_zero.mape_pct is None
    assert m_zero.wape_pct is not None
    assert m_zero.smape_pct is not None

    # All values well above threshold -> MAPE defined
    m_nz = compute_safe_target_metrics(
        y_true=np.array([10.0, 20.0, 40.0]),
        y_pred=np.array([11.0, 22.0, 36.0]),
        unit="ms",
        mape_min_denominator=1e-2,
    )
    assert m_nz.mape_defined is True
    assert m_nz.mape_pct == pytest.approx(10.0, abs=1e-4)


def test_independent_per_target_evaluation_acceptance_and_storage(tmp_path):
    df = _make_structured_dataset(n_archs=12, reps_per_arch=4, seed=42)
    # Inject NaN into 'cpu' for 2 rows (should drop only for cpu, not for cost!)
    df.loc[0:1, "cpu"] = np.nan
    # Drop 'memory' column entirely -> memory must report INSUFFICIENT_DATA cleanly
    df = df.drop(columns=["memory"])
    # Make 'scalability' pure unpredictable noise so scalability model is REJECTED while cost is ACCEPTED
    rng = np.random.default_rng(101)
    df["scalability_score"] = rng.uniform(10.0, 500.0, size=len(df))

    custom_rules = {
        "cost": TargetAcceptanceRule(
            target_name="cost",
            target_col="monthly_cost",
            unit="USD/month",
            r2_min=0.80,
            r2_conditional_min=0.50,
            min_train_samples=10,
            min_test_samples=4,
        ),
        "cpu": TargetAcceptanceRule(
            target_name="cpu",
            target_col="cpu",
            unit="percentage [0, 100]",
            min_valid_value=0.0,
            max_valid_value=100.0,
            r2_min=0.50,
            r2_conditional_min=0.20,
            min_train_samples=10,
            min_test_samples=4,
        ),
        "memory": TargetAcceptanceRule(
            target_name="memory",
            target_col="memory",
            unit="percentage [0, 100]",
            min_train_samples=10,
            min_test_samples=4,
        ),
        "scalability": TargetAcceptanceRule(
            target_name="scalability",
            target_col="scalability_score",
            unit="effective_RPS_per_replica",
            r2_min=0.70,
            r2_conditional_min=0.40,
            min_train_samples=10,
            min_test_samples=4,
        ),
    }

    pipeline = Phase8EvaluationPipeline(target_rules=custom_rules, random_state=42, fast_mode=True)
    report, champ_pipes = pipeline.run(
        df,
        evaluation_scenario=EvaluationScenario.SIMULATION_ONLY,
        split_scenario=SplitScenario.UNSEEN_ARCHITECTURES,
        targets=["cost", "cpu", "memory", "scalability"],
        models_to_train=["linear_regression", "random_forest", "gradient_boosting"],
        inspect_disk=False,
        artifact_dir=str(tmp_path / "phase8_eval_artifacts"),
    )

    assert report.pipeline_status == "COMPLETED"
    # Cost is deterministic linear function -> ACCEPTED
    assert report.target_reports["cost"].acceptance_status == TargetAcceptanceStatus.ACCEPTED
    assert report.target_reports["cost"].unit == "USD/month"
    assert "cost" in report.accepted_targets

    # Missing memory column -> INSUFFICIENT_DATA (never fabricated)
    assert report.target_reports["memory"].acceptance_status == TargetAcceptanceStatus.INSUFFICIENT_DATA
    assert report.target_reports["memory"].supported is False
    assert "memory" in report.insufficient_data_targets

    # Random noise scalability -> REJECTED independently without affecting cost!
    assert report.target_reports["scalability"].acceptance_status == TargetAcceptanceStatus.REJECTED
    assert "scalability" in report.rejected_targets

    # CPU had 2 NaNs dropped cleanly without touching cost's row counts
    total_cpu_rows = (
        report.target_reports["cpu"].train_valid_rows
        + report.target_reports["cpu"].train_dropped_rows
        + report.target_reports["cpu"].test_valid_rows
        + report.target_reports["cpu"].test_dropped_rows
    )
    total_cost_rows = (
        report.target_reports["cost"].train_valid_rows
        + report.target_reports["cost"].test_valid_rows
    )
    assert report.target_reports["cpu"].train_dropped_rows + report.target_reports["cpu"].test_dropped_rows <= 2
    assert total_cost_rows >= total_cpu_rows - report.target_reports["cpu"].train_dropped_rows

    # Independent per-target artifact storage + report generation
    assert (tmp_path / "phase8_eval_artifacts" / "cost" / "evaluation_report.json").exists()
    assert (tmp_path / "phase8_eval_artifacts" / "scalability" / "evaluation_report.json").exists()
    cost_json = json.loads((tmp_path / "phase8_eval_artifacts" / "cost" / "evaluation_report.json").read_text(encoding="utf-8"))
    assert cost_json["unit"] == "USD/month"
    assert cost_json["acceptance_status"] == "ACCEPTED"

    json_p, md_p = pipeline.save_report(report, output_dir=str(tmp_path / "reports"))
    assert json_p.exists() and md_p.exists()
    md_text = md_p.read_text(encoding="utf-8")
    assert "simulation_domain_only" in md_text
    assert "USD/month" in md_text
