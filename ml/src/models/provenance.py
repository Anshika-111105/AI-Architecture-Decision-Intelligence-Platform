from __future__ import annotations

import json
import logging
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from ml.src.models.splitting import (
    LeakageSafeSplitter,
    SplitScenario,
    SplitValidationReport,
    derive_composite_group_keys,
    inspect_dataset_structure,
)

logger = logging.getLogger("ADIP_Phase8_Provenance")


class SourceClassification(str, Enum):
    """Canonical Phase 8 source provenance categories."""
    SIMULATION = "simulation"
    CONTROLLED_EXPERIMENT = "controlled_experiment"
    BENCHMARK = "benchmark"
    PRODUCTION_TRACE = "production_trace"
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    OTHER_DOCUMENTED = "other_documented"
    UNKNOWN = "unknown"


class EvaluationScenario(str, Enum):
    """Supported Phase 8 source-aware evaluation regimes."""
    SIMULATION_ONLY = "simulation_only"            # Scenario A
    MIXED_SOURCE = "mixed_source"                  # Scenario B
    REAL_EXPERIMENT_HOLDOUT = "real_experiment_holdout"  # Scenario C


class DiskDataAvailabilityReport(BaseModel):
    """Truthful inventory of simulation vs controlled-experiment data on disk."""
    simulation_files: int = 0
    simulation_records: int = 0
    experiment_files: int = 0
    controlled_experiment_records: int = 0
    unified_dataset_exists: bool = False
    unified_records: int = 0
    real_experiments_available: bool = False
    disclosure: str


class ProvenanceSummary(BaseModel):
    """Source composition and real-world validation disclosure for an evaluation run."""
    evaluation_scenario: EvaluationScenario
    feasible: bool = True
    feasibility_reason: str = ""
    train_source_composition: Dict[str, int] = Field(default_factory=dict)
    val_source_composition: Dict[str, int] = Field(default_factory=dict)
    test_source_composition: Dict[str, int] = Field(default_factory=dict)
    real_experiment_record_count: int = 0
    simulation_record_count: int = 0
    benchmark_record_count: int = 0
    synthetic_fixture_record_count: int = 0
    real_world_validation_possible: bool = False
    supports_real_world_generalization: bool = False
    domain_claim_scope: str = "simulation_domain_only"
    disclosures: List[str] = Field(default_factory=list)


def classify_observation_source(row: Dict[str, Any]) -> SourceClassification:
    """
    Determines canonical source classification while enforcing strict consistency
    between boolean provenance flags and string labels.
    """
    origin = str(row.get("source_classification") or row.get("data_origin") or row.get("data_source") or "").strip().lower()
    ev_type = str(row.get("evidence_type") or "").strip().lower()
    is_sim = row.get("is_simulated")
    is_syn = row.get("is_synthetic")
    is_bench = row.get("is_benchmark")
    is_real = row.get("is_real")

    # Guard against contradictory labels (e.g. simulated data tagged as real/experiment)
    if is_sim is True and origin in {"real", "controlled_experiment", "experiment"}:
        raise ValueError(
            f"Contradictory provenance: is_simulated=True cannot carry data_origin='{origin}'."
        )
    if is_sim is False and origin in {"simulated", "simulation"}:
        raise ValueError(
            f"Contradictory provenance: is_simulated=False cannot carry data_origin='{origin}'."
        )

    if is_syn is True or origin in {"synthetic", "synthetic_fixture", "synthetic_calibration"}:
        return SourceClassification.SYNTHETIC_FIXTURE

    if is_sim is True or origin in {"simulated", "simulation", "type_e_simulation"}:
        return SourceClassification.SIMULATION

    if origin in {"controlled_experiment", "experiment", "type_e_adip_experiments"}:
        return SourceClassification.CONTROLLED_EXPERIMENT

    if origin == "real" or is_real is True:
        if "type_a" in ev_type or "production" in origin:
            return SourceClassification.PRODUCTION_TRACE
        return SourceClassification.CONTROLLED_EXPERIMENT

    if is_bench is True or origin in {"benchmark", "type_b_controlled_benchmark"} or "benchmark" in ev_type:
        return SourceClassification.BENCHMARK

    if origin in {"production_trace", "type_a_production_trace"}:
        return SourceClassification.PRODUCTION_TRACE

    if origin:
        return SourceClassification.OTHER_DOCUMENTED

    return SourceClassification.UNKNOWN


def attach_canonical_source(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates provenance across all rows and attaches `source_classification`
    without mutating or erasing original provenance fields.
    """
    if df.empty:
        out = df.copy()
        out["source_classification"] = pd.Series(dtype="object")
        return out

    records = df.to_dict(orient="records")
    classified = [classify_observation_source(r).value for r in records]
    out = df.copy()
    out["source_classification"] = classified
    return out


def inspect_disk_data_availability(
    sim_dir: str = "ml/data/simulation",
    exp_dir: str = "ml/data/experiments",
    unified_path: str = "ml/data/processed/unified/unified_dataset.csv",
) -> DiskDataAvailabilityReport:
    """
    Inspects actual disk directories to determine whether real controlled-experiment
    measurements exist. Never fabricates data when experiments are absent.
    """
    sim_path = Path(sim_dir)
    exp_path = Path(exp_dir)
    uni_path = Path(unified_path)

    sim_files = 0
    sim_records = 0
    if sim_path.exists():
        for csv_f in sorted(sim_path.glob("*_replications.csv")):
            sim_files += 1
            sim_records += len(pd.read_csv(csv_f))
        if sim_files == 0:
            for json_f in sorted(sim_path.glob("*.json")):
                sim_files += 1
                data = json.loads(json_f.read_text(encoding="utf-8"))
                sim_records += max(1, len(data.get("replication_runs", [])))

    exp_files = 0
    exp_records = 0
    if exp_path.exists():
        for p in sorted(list(exp_path.glob("*.json")) + list(exp_path.glob("*.csv"))):
            exp_files += 1
            if p.suffix.lower() == ".csv":
                df_exp = pd.read_csv(p)
                if "is_simulated" in df_exp.columns and df_exp["is_simulated"].astype(bool).any():
                    raise ValueError(f"Simulated rows found in experiments file {p}.")
                exp_records += len(df_exp)
            else:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("is_simulated") is True or str(data.get("data_origin", "")).lower() == "simulated":
                    raise ValueError(f"Simulated JSON found in experiments file {p}.")
                exp_records += 1

    uni_exists = uni_path.exists()
    uni_records = 0
    if uni_exists:
        df_u = attach_canonical_source(pd.read_csv(uni_path))
        uni_records = len(df_u)
        exp_records += int((df_u["source_classification"] == SourceClassification.CONTROLLED_EXPERIMENT.value).sum())
        sim_records += int((df_u["source_classification"] == SourceClassification.SIMULATION.value).sum())

    real_avail = exp_records > 0
    if real_avail:
        disclosure = (
            f"Found {exp_records} controlled-experiment record(s) and {sim_records} simulation record(s) on disk."
        )
    else:
        disclosure = (
            "No controlled-experiment (Locust/k6) measurement records exist in ml/data/experiments/ or unified_dataset.csv. "
            f"Only simulation data ({sim_records} record(s)) is available; real-world experimental validation cannot be claimed."
        )

    return DiskDataAvailabilityReport(
        simulation_files=sim_files,
        simulation_records=sim_records,
        experiment_files=exp_files,
        controlled_experiment_records=exp_records,
        unified_dataset_exists=uni_exists,
        unified_records=uni_records,
        real_experiments_available=real_avail,
        disclosure=disclosure,
    )


def _count_sources(df: pd.DataFrame) -> Dict[str, int]:
    if df.empty or "source_classification" not in df.columns:
        return {}
    counts = Counter(df["source_classification"].astype(str).tolist())
    return dict(sorted(counts.items()))


def build_provenance_summary(
    evaluation_scenario: EvaluationScenario,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feasible: bool = True,
    feasibility_reason: str = "",
) -> ProvenanceSummary:
    """Builds a mandatory disclosure summary of source composition and claim scope."""
    tr_src = _count_sources(train_df)
    va_src = _count_sources(val_df)
    te_src = _count_sources(test_df)

    real_key = SourceClassification.CONTROLLED_EXPERIMENT.value
    sim_key = SourceClassification.SIMULATION.value
    bench_key = SourceClassification.BENCHMARK.value
    syn_key = SourceClassification.SYNTHETIC_FIXTURE.value

    real_total = tr_src.get(real_key, 0) + va_src.get(real_key, 0) + te_src.get(real_key, 0)
    sim_total = tr_src.get(sim_key, 0) + va_src.get(sim_key, 0) + te_src.get(sim_key, 0)
    bench_total = tr_src.get(bench_key, 0) + va_src.get(bench_key, 0) + te_src.get(bench_key, 0)
    syn_total = tr_src.get(syn_key, 0) + va_src.get(syn_key, 0) + te_src.get(syn_key, 0)

    test_real = te_src.get(real_key, 0)
    real_val_possible = bool(feasible and test_real > 0 and syn_total == 0)
    supports_real_world = bool(real_val_possible and evaluation_scenario in (EvaluationScenario.MIXED_SOURCE, EvaluationScenario.REAL_EXPERIMENT_HOLDOUT))

    disclosures: List[str] = []
    if not feasible:
        domain_scope = "insufficient_data"
        disclosures.append(feasibility_reason or "Evaluation scenario could not be executed due to insufficient data.")
    elif evaluation_scenario == EvaluationScenario.SIMULATION_ONLY:
        domain_scope = "simulation_domain_only"
        disclosures.append(
            "Scenario A (Simulation-Only): All training, validation, and test observations are simulation-generated. "
            "Reported metrics reflect simulation-domain accuracy only and MUST NOT be interpreted as real-world validation."
        )
    elif test_real == 0:
        domain_scope = "simulation_domain_only"
        disclosures.append(
            "No held-out real controlled-experiment observations were present in the test split. "
            "Real-world generalization cannot be claimed from this evaluation."
        )
    elif syn_total > 0:
        domain_scope = "synthetic_or_simulation_only"
        disclosures.append(
            f"Dataset includes {syn_total} synthetic_fixture record(s); results do NOT constitute real experimental validation."
        )
    else:
        domain_scope = "real_world_and_simulation" if sim_total > 0 else "real_world_controlled_experiments"
        disclosures.append(
            f"Held-out test set includes {test_real} real controlled-experiment observation(s) evaluated separately from simulation rows."
        )

    return ProvenanceSummary(
        evaluation_scenario=evaluation_scenario,
        feasible=feasible,
        feasibility_reason=feasibility_reason,
        train_source_composition=tr_src,
        val_source_composition=va_src,
        test_source_composition=te_src,
        real_experiment_record_count=real_total,
        simulation_record_count=sim_total,
        benchmark_record_count=bench_total,
        synthetic_fixture_record_count=syn_total,
        real_world_validation_possible=real_val_possible,
        supports_real_world_generalization=supports_real_world,
        domain_claim_scope=domain_scope,
        disclosures=disclosures,
    )


def prepare_source_aware_splits(
    df: pd.DataFrame,
    evaluation_scenario: EvaluationScenario,
    split_scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
    splitter: Optional[LeakageSafeSplitter] = None,
    min_real_holdout_samples: int = 3,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[SplitValidationReport], ProvenanceSummary]:
    """
    Prepares leakage-safe Train / Val / Test splits according to the source evaluation scenario:
      - Scenario A (SIMULATION_ONLY): filters to simulation rows only.
      - Scenario B (MIXED_SOURCE): retains all source classifications and splits by group.
      - Scenario C (REAL_EXPERIMENT_HOLDOUT): trains/validates on development data (simulation/benchmark)
        and evaluates strictly on held-out controlled-experiment rows without group overlap.
    """
    tagged = attach_canonical_source(df)
    sp = splitter or LeakageSafeSplitter()

    if evaluation_scenario == EvaluationScenario.SIMULATION_ONLY:
        sim_df = tagged[tagged["source_classification"] == SourceClassification.SIMULATION.value].copy()
        if sim_df.empty:
            summary = build_provenance_summary(
                evaluation_scenario,
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                feasible=False,
                feasibility_reason="Scenario A (simulation_only) requested, but dataset contains 0 simulation records.",
            )
            return None, None, None, None, summary

        train_df, val_df, test_df, split_rep = sp.split(sim_df, scenario=split_scenario)
        summary = build_provenance_summary(evaluation_scenario, train_df, val_df, test_df, feasible=True)
        return train_df, val_df, test_df, split_rep, summary

    if evaluation_scenario == EvaluationScenario.MIXED_SOURCE:
        train_df, val_df, test_df, split_rep = sp.split(tagged, scenario=split_scenario)
        summary = build_provenance_summary(evaluation_scenario, train_df, val_df, test_df, feasible=True)
        return train_df, val_df, test_df, split_rep, summary

    if evaluation_scenario == EvaluationScenario.REAL_EXPERIMENT_HOLDOUT:
        real_df = tagged[tagged["source_classification"] == SourceClassification.CONTROLLED_EXPERIMENT.value].copy()
        dev_df = tagged[
            tagged["source_classification"].isin(
                [
                    SourceClassification.SIMULATION.value,
                    SourceClassification.BENCHMARK.value,
                    SourceClassification.PRODUCTION_TRACE.value,
                ]
            )
        ].copy()

        if len(real_df) < min_real_holdout_samples:
            reason = (
                f"Scenario C (real_experiment_holdout) requires at least {min_real_holdout_samples} real "
                f"controlled-experiment observations; found {len(real_df)}. Simulation data was NOT substituted."
            )
            summary = build_provenance_summary(
                evaluation_scenario, dev_df, pd.DataFrame(), real_df, feasible=False, feasibility_reason=reason
            )
            return None, None, None, None, summary

        if dev_df.empty:
            reason = "Scenario C (real_experiment_holdout) has no development (simulation/benchmark) training data."
            summary = build_provenance_summary(
                evaluation_scenario, dev_df, pd.DataFrame(), real_df, feasible=False, feasibility_reason=reason
            )
            return None, None, None, None, summary

        # Exclude any dev rows sharing composite group keys or architecture_id with held-out real experiments
        combined_for_keys = pd.concat([dev_df, real_df], ignore_index=True)
        group_keys_all, group_col_name, strategy_name = derive_composite_group_keys(
            combined_for_keys, scenario=split_scenario
        )
        dev_keys = group_keys_all.iloc[: len(dev_df)]
        real_keys = set(group_keys_all.iloc[len(dev_df) :].dropna().astype(str).unique())
        mask_disjoint = ~dev_keys.astype(str).isin(real_keys)
        if "architecture_id" in dev_df.columns and "architecture_id" in real_df.columns:
            holdout_archs = set(real_df["architecture_id"].dropna().astype(str).unique())
            mask_disjoint = mask_disjoint & (~dev_df["architecture_id"].astype(str).isin(holdout_archs))
        dev_filtered = dev_df[mask_disjoint.to_numpy()].copy()

        if len(dev_filtered) < 3:
            reason = (
                "Insufficient non-overlapping development rows remain after isolating held-out real experiment groups."
            )
            summary = build_provenance_summary(
                evaluation_scenario, dev_filtered, pd.DataFrame(), real_df, feasible=False, feasibility_reason=reason
            )
            return None, None, None, None, summary

        # Split development data into Train & Val using a 2-way group split (no val/test overlap with real_df)
        dev_splitter = LeakageSafeSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=sp.random_seed)
        tr_df, va1, va2, _ = dev_splitter.split(dev_filtered, scenario=split_scenario, raise_on_leakage=False)
        va_df = pd.concat([va1, va2], ignore_index=True)

        tr_keys, _, _ = derive_composite_group_keys(tr_df, scenario=split_scenario)
        va_keys, _, _ = derive_composite_group_keys(va_df, scenario=split_scenario)
        re_keys, _, _ = derive_composite_group_keys(real_df, scenario=split_scenario)

        split_rep = sp._validate_splits(
            train_df=tr_df,
            val_df=va_df,
            test_df=real_df,
            scenario=split_scenario,
            strategy_name=f"real_experiment_holdout::{strategy_name}",
            group_col_name=group_col_name,
            inspection=inspect_dataset_structure(pd.concat([tr_df, va_df, real_df], ignore_index=True)),
            derived_struct_col=None,
            derived_run_col=None,
            group_sets={
                "train": sorted(tr_keys.astype(str).unique().tolist()),
                "val": sorted(va_keys.astype(str).unique().tolist()),
                "test": sorted(re_keys.astype(str).unique().tolist()),
            },
        )
        summary = build_provenance_summary(evaluation_scenario, tr_df, va_df, real_df, feasible=True)
        return tr_df, va_df, real_df, split_rep, summary

    raise ValueError(f"Unsupported evaluation scenario: {evaluation_scenario}")
