from __future__ import annotations

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ml.src.simulation.schemas import SimulationResult
from ml.src.simulation.validation.schemas import (
    ComparisonValidityStatus,
    ConditionMatchResult,
    DeviationComparisonReport,
    DeviationToleranceConfig,
    MetricComparisonItem,
    MetricToleranceRule,
)

logger = logging.getLogger("ADIP_SimulationDeviation")

DEFAULT_SIM_UNITS: Dict[str, str] = {
    "p50": "ms",
    "p90": "ms",
    "p95": "ms",
    "p99": "ms",
    "throughput": "rps",
    "error_rate": "ratio",
    "cpu": "pct",
    "memory": "pct",
    "db_latency": "ms",
    "cache_hit_rate": "ratio",
    "network_latency": "ms",
}

COMPARABLE_METRICS: Tuple[str, ...] = tuple(DEFAULT_SIM_UNITS.keys())

UNIT_ALIASES: Dict[str, str] = {
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "rps": "rps",
    "req/s": "rps",
    "requests_per_second": "rps",
    "requests/sec": "rps",
    "ratio": "ratio",
    "fraction": "ratio",
    "[0,1]": "ratio",
    "pct": "pct",
    "%": "pct",
    "percent": "pct",
    "percentage": "pct",
    "mb": "mb",
    "megabytes": "mb",
    "gb": "gb",
    "gigabytes": "gb",
}

CRITICAL_MATCH_FIELDS: Tuple[str, ...] = (
    "architecture_pattern",
    "database",
    "cache",
    "rps",
    "replica_count",
)

IMPORTANT_MATCH_FIELDS: Tuple[str, ...] = (
    "architecture_id",
    "messaging",
    "workload_type",
    "scenario",
    "read_write_ratio",
    "concurrency",
    "cpu_limit",
    "memory_limit",
    "request_size",
    "data_size",
    "duration_sec",
)

ALL_REAL_ORIGIN_TAGS = {
    "real",
    "experiment",
    "controlled_experiment",
    "benchmark",
    "type_a_production_trace",
    "type_b_controlled_benchmark",
}


def build_default_tolerance_config() -> DeviationToleranceConfig:
    """
    Constructs a configurable starting tolerance configuration.
    These values are explicitly configurable defaults—not universal thresholds—and
    should be adjusted per domain SLA and workload regime.
    """
    rules = {
        "p50": MetricToleranceRule(metric_name="p50", relative_tolerance_pct=20.0, absolute_tolerance=5.0, rationale="Median latency configurable band"),
        "p90": MetricToleranceRule(metric_name="p90", relative_tolerance_pct=25.0, absolute_tolerance=10.0, rationale="90th percentile tail latency band"),
        "p95": MetricToleranceRule(metric_name="p95", relative_tolerance_pct=25.0, absolute_tolerance=15.0, rationale="95th percentile tail latency band"),
        "p99": MetricToleranceRule(metric_name="p99", relative_tolerance_pct=30.0, absolute_tolerance=25.0, rationale="99th percentile extreme tail band"),
        "throughput": MetricToleranceRule(metric_name="throughput", relative_tolerance_pct=15.0, rationale="Throughput RPS relative tolerance"),
        "error_rate": MetricToleranceRule(metric_name="error_rate", absolute_tolerance=0.02, rationale="Absolute tolerance used because real error_rate is often 0"),
        "cpu": MetricToleranceRule(metric_name="cpu", absolute_tolerance=10.0, rationale="Percentage-point CPU utilization tolerance"),
        "memory": MetricToleranceRule(metric_name="memory", absolute_tolerance=15.0, rationale="Percentage-point memory utilization tolerance"),
        "db_latency": MetricToleranceRule(metric_name="db_latency", relative_tolerance_pct=25.0, absolute_tolerance=5.0, rationale="Database operation latency band"),
        "cache_hit_rate": MetricToleranceRule(metric_name="cache_hit_rate", absolute_tolerance=0.10, rationale="Absolute hit-rate fraction tolerance"),
        "network_latency": MetricToleranceRule(metric_name="network_latency", relative_tolerance_pct=30.0, absolute_tolerance=3.0, rationale="Network hop latency band"),
    }
    return DeviationToleranceConfig(metric_tolerances=rules)


def canonicalize_unit(unit: Optional[str]) -> Optional[str]:
    if unit is None:
        return None
    return UNIT_ALIASES.get(str(unit).strip().lower(), str(unit).strip().lower())


def _normalize_simulation_record(
    sim_input: Union[SimulationResult, Dict[str, Any]],
    architecture_metadata: Optional[Dict[str, Any]] = None,
    workload_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Converts a SimulationResult or dict into a unified comparison record preserving origin metadata."""
    if isinstance(sim_input, SimulationResult):
        rec: Dict[str, Any] = {
            "run_id": sim_input.run_id,
            "architecture_id": sim_input.architecture_id,
            "scenario": sim_input.scenario,
            "duration_sec": sim_input.duration_sec,
            "rps": sim_input.target_rps,
            "data_origin": sim_input.data_origin,
            "is_simulated": sim_input.is_simulated,
            "metrics": dict(sim_input.metrics),
            "uncertainty": {
                k: {
                    "std": v.std,
                    "ci_lower": v.ci_lower,
                    "ci_upper": v.ci_upper,
                }
                for k, v in sim_input.uncertainty.items()
            },
            "units": dict(DEFAULT_SIM_UNITS),
        }
        if sim_input.bottleneck and sim_input.bottleneck.component_metrics:
            rec["replica_count"] = sum(c.replicas_initial for c in sim_input.bottleneck.component_metrics)
    elif isinstance(sim_input, dict):
        rec = dict(sim_input)
        if "metrics" not in rec:
            rec["metrics"] = {m: rec[m] for m in COMPARABLE_METRICS if m in rec and rec[m] is not None}
        rec.setdefault("units", dict(DEFAULT_SIM_UNITS))
        if "rps" not in rec and "target_rps" in rec:
            rec["rps"] = rec["target_rps"]
    else:
        raise TypeError(f"Unsupported simulation record type: {type(sim_input)}")

    if architecture_metadata:
        for k in ("architecture_id", "architecture_pattern", "database", "cache", "messaging", "replica_count", "cpu_limit", "memory_limit"):
            if k in architecture_metadata and architecture_metadata[k] is not None:
                rec.setdefault(k, architecture_metadata[k])
    if workload_metadata:
        for k in ("workload_id", "workload_type", "rps", "concurrency", "read_write_ratio", "request_size", "data_size", "scenario", "traffic_pattern"):
            if k in workload_metadata and workload_metadata[k] is not None:
                rec.setdefault(k, workload_metadata[k])

    return rec


def _normalize_experiment_record(exp_input: Dict[str, Any]) -> Dict[str, Any]:
    rec = dict(exp_input)
    if "metrics" not in rec:
        rec["metrics"] = {m: rec[m] for m in COMPARABLE_METRICS if m in rec and rec[m] is not None}
    rec.setdefault("units", {})
    return rec


class SimulationDeviationAnalyzer:
    """
    Evaluates simulation accuracy against real controlled-experiment measurements.
    Enforces strict source separation, matching-condition verification, unit checks,
    safe zero-value handling, and non-mutating calibration guidance.
    """

    def __init__(self, tolerance_config: Optional[DeviationToleranceConfig] = None):
        self.tolerance_config = tolerance_config or build_default_tolerance_config()

    @staticmethod
    def _verify_source_separation(sim_rec: Dict[str, Any], exp_rec: Dict[str, Any]) -> List[str]:
        issues: List[str] = []
        sim_origin = str(sim_rec.get("data_origin", "")).strip().lower()
        sim_flag = sim_rec.get("is_simulated")
        if sim_origin != "simulated" and sim_flag is not True:
            issues.append(
                f"Simulation record '{sim_rec.get('run_id', 'unknown')}' is not explicitly labeled as simulated "
                f"(data_origin='{sim_origin}', is_simulated={sim_flag})."
            )

        exp_origin = str(exp_rec.get("data_origin", "")).strip().lower()
        exp_sim_flag = exp_rec.get("is_simulated", False)
        if exp_origin == "simulated" or exp_sim_flag is True:
            issues.append(
                f"Experiment record '{exp_rec.get('experiment_id', 'unknown')}' is labeled as simulated; "
                "cannot compare simulated data against simulated data as real ground truth."
            )
        if not exp_origin:
            issues.append("Experiment record is missing explicit `data_origin` provenance metadata.")
        elif exp_origin not in ALL_REAL_ORIGIN_TAGS:
            issues.append(
                f"Experiment record has unrecognized data_origin '{exp_origin}'. "
                f"Expected one of {sorted(ALL_REAL_ORIGIN_TAGS)}."
            )
        return issues

    def verify_matching_conditions(
        self,
        sim_rec: Dict[str, Any],
        exp_rec: Dict[str, Any],
    ) -> Tuple[List[ConditionMatchResult], List[str], List[str]]:
        """
        Verifies whether simulation and controlled-experiment records share comparable
        architecture and workload conditions before metric comparison.
        """
        checks: List[ConditionMatchResult] = []
        missing_fields: List[str] = []
        mismatched_fields: List[str] = []

        fields_to_check: List[Tuple[str, bool]] = [(f, True) for f in CRITICAL_MATCH_FIELDS] + [
            (f, False) for f in IMPORTANT_MATCH_FIELDS
        ]

        for field_name, is_required in fields_to_check:
            s_val = sim_rec.get(field_name)
            r_val = exp_rec.get(field_name)

            # Handle scenario vs traffic_pattern synonym
            if field_name == "scenario" and r_val is None:
                r_val = exp_rec.get("traffic_pattern")

            if s_val is None and r_val is None:
                status = "missing_in_both"
                missing_fields.append(field_name)
                checks.append(
                    ConditionMatchResult(
                        field_name=field_name,
                        sim_value=None,
                        real_value=None,
                        matched=False,
                        required=is_required,
                        status=status,
                        detail="Missing in both simulation and experiment records.",
                    )
                )
                continue
            if s_val is None:
                missing_fields.append(field_name)
                checks.append(
                    ConditionMatchResult(
                        field_name=field_name,
                        sim_value=None,
                        real_value=r_val,
                        matched=False,
                        required=is_required,
                        status="missing_in_sim",
                        detail=f"Present in experiment ({r_val}) but missing/unmodeled in simulation.",
                    )
                )
                continue
            if r_val is None:
                missing_fields.append(field_name)
                checks.append(
                    ConditionMatchResult(
                        field_name=field_name,
                        sim_value=s_val,
                        real_value=None,
                        matched=False,
                        required=is_required,
                        status="missing_in_real",
                        detail=f"Present in simulation ({s_val}) but missing in experiment.",
                    )
                )
                continue

            # Compare values
            if isinstance(s_val, (int, float)) and not isinstance(s_val, bool) and isinstance(r_val, (int, float)) and not isinstance(r_val, bool):
                sf, rf = float(s_val), float(r_val)
                tol_pct = (
                    self.tolerance_config.duration_match_rel_tol_pct
                    if field_name == "duration_sec"
                    else self.tolerance_config.numeric_match_rel_tol_pct
                )
                if abs(rf) <= self.tolerance_config.zero_denominator_epsilon:
                    matched = abs(sf - rf) <= self.tolerance_config.zero_denominator_epsilon
                    rel_diff = 0.0 if matched else None
                else:
                    rel_diff = round((abs(sf - rf) / abs(rf)) * 100.0, 4)
                    matched = rel_diff <= tol_pct
                detail = f"Numeric diff {rel_diff}% (tolerance {tol_pct}%)." if rel_diff is not None else "Real reference is 0."
            else:
                s_str = str(s_val).strip().lower()
                r_str = str(r_val).strip().lower()
                # Normalize transactional/oltp equivalence from Phase 5/6
                if field_name == "workload_type":
                    s_str = "oltp" if s_str == "transactional" else s_str
                    r_str = "oltp" if r_str == "transactional" else r_str
                matched = s_str == r_str
                rel_diff = None
                detail = "Exact categorical match." if matched else f"Mismatch: sim='{s_val}' vs real='{r_val}'."

            if not matched:
                mismatched_fields.append(field_name)

            checks.append(
                ConditionMatchResult(
                    field_name=field_name,
                    sim_value=s_val,
                    real_value=r_val,
                    matched=matched,
                    required=is_required,
                    status="matched" if matched else "mismatched",
                    relative_diff_pct=rel_diff,
                    detail=detail,
                )
            )

        return checks, missing_fields, mismatched_fields

    def compare_observation(
        self,
        simulation_record: Union[SimulationResult, Dict[str, Any]],
        experiment_record: Dict[str, Any],
        architecture_metadata: Optional[Dict[str, Any]] = None,
        workload_metadata: Optional[Dict[str, Any]] = None,
    ) -> DeviationComparisonReport:
        """
        Compares a single simulation run against a single controlled-experiment record.
        Never mutates simulation parameters; outputs evaluation diagnostics and validity status.
        """
        sim_rec = _normalize_simulation_record(
            simulation_record,
            architecture_metadata=architecture_metadata,
            workload_metadata=workload_metadata,
        )
        exp_rec = _normalize_experiment_record(experiment_record)

        sim_run_id = str(sim_rec.get("run_id") or "unknown_sim_run")
        exp_id = str(exp_rec.get("experiment_id") or "unknown_experiment")
        arch_id = str(sim_rec.get("architecture_id") or exp_rec.get("architecture_id") or "unknown_arch")
        workload_id = exp_rec.get("workload_id") or sim_rec.get("workload_id")

        source_issues = self._verify_source_separation(sim_rec, exp_rec)
        checks, missing_fields, mismatched_fields = self.verify_matching_conditions(sim_rec, exp_rec)

        sim_metrics: Dict[str, Any] = sim_rec.get("metrics", {}) or {}
        exp_metrics: Dict[str, Any] = exp_rec.get("metrics", {}) or {}
        sim_units: Dict[str, str] = sim_rec.get("units", {}) or {}
        exp_units: Dict[str, str] = exp_rec.get("units", {}) or {}
        sim_unc: Dict[str, Dict[str, Any]] = sim_rec.get("uncertainty", {}) or {}
        exp_unc: Dict[str, Dict[str, Any]] = exp_rec.get("uncertainty", {}) or {}

        compared: List[MetricComparisonItem] = []
        skipped: Dict[str, str] = {}
        abs_errors: List[float] = []
        pct_errors: List[float] = []
        within_tol_count = 0

        for metric_name in COMPARABLE_METRICS:
            s_raw = sim_metrics.get(metric_name)
            r_raw = exp_metrics.get(metric_name)
            if s_raw is None or r_raw is None:
                if s_raw is not None or r_raw is not None:
                    skipped[metric_name] = "Present in only one dataset; omitted from comparison."
                continue

            try:
                s_val = float(s_raw)
                r_val = float(r_raw)
            except (TypeError, ValueError):
                skipped[metric_name] = f"Non-numeric metric value (sim={s_raw!r}, real={r_raw!r})."
                continue

            if not (math.isfinite(s_val) and math.isfinite(r_val)):
                skipped[metric_name] = f"Non-finite metric value (sim={s_val}, real={r_val})."
                continue

            u_sim = canonicalize_unit(sim_units.get(metric_name, DEFAULT_SIM_UNITS.get(metric_name)))
            u_real = canonicalize_unit(exp_units.get(metric_name)) if metric_name in exp_units else u_sim
            if u_sim != u_real:
                skipped[metric_name] = f"Incompatible units: simulated='{u_sim}' vs real='{u_real}'."
                continue

            ae = abs(s_val - r_val)
            abs_errors.append(ae)

            eps = self.tolerance_config.zero_denominator_epsilon
            if abs(r_val) <= eps:
                rel_err = None
                pct_err = None
                rel_defined = False
                undef_reason = "Real measured value is zero or near zero; relative/percentage error is undefined."
            else:
                rel_err = ae / abs(r_val)
                pct_err = rel_err * 100.0
                rel_defined = True
                undef_reason = None
                pct_errors.append(pct_err)

            tol_rule_obj = self.tolerance_config.metric_tolerances.get(metric_name)
            within_tol: Optional[bool] = None
            tol_desc: Optional[str] = None
            if tol_rule_obj is not None:
                checks_tol: List[bool] = []
                parts: List[str] = []
                if tol_rule_obj.absolute_tolerance is not None:
                    checks_tol.append(ae <= tol_rule_obj.absolute_tolerance)
                    parts.append(f"AE <= {tol_rule_obj.absolute_tolerance}")
                if tol_rule_obj.relative_tolerance_pct is not None and pct_err is not None:
                    checks_tol.append(pct_err <= tol_rule_obj.relative_tolerance_pct)
                    parts.append(f"PE <= {tol_rule_obj.relative_tolerance_pct}%")
                if checks_tol:
                    # Passes if within configured absolute OR relative tolerance when both provided, or single rule
                    within_tol = any(checks_tol)
                    tol_desc = " OR ".join(parts)
                    if within_tol:
                        within_tol_count += 1

            s_u = sim_unc.get(metric_name, {})
            r_u = exp_unc.get(metric_name, {})

            compared.append(
                MetricComparisonItem(
                    metric_name=metric_name,
                    unit_sim=u_sim,
                    unit_real=u_real,
                    unit_compatible=True,
                    simulated_value=round(s_val, 6),
                    real_value=round(r_val, 6),
                    sim_std=float(s_u["std"]) if "std" in s_u and s_u["std"] is not None else None,
                    sim_ci_lower=float(s_u["ci_lower"]) if "ci_lower" in s_u and s_u["ci_lower"] is not None else None,
                    sim_ci_upper=float(s_u["ci_upper"]) if "ci_upper" in s_u and s_u["ci_upper"] is not None else None,
                    real_std=float(r_u["std"]) if "std" in r_u and r_u["std"] is not None else None,
                    absolute_error=round(ae, 6),
                    relative_error=round(rel_err, 6) if rel_err is not None else None,
                    percentage_error=round(pct_err, 4) if pct_err is not None else None,
                    relative_error_defined=rel_defined,
                    undefined_reason=undef_reason,
                    within_tolerance=within_tol,
                    tolerance_rule=tol_desc,
                )
            )

        agg_mae = round(float(np.mean(abs_errors)), 6) if abs_errors else None
        agg_mpe = round(float(np.mean(pct_errors)), 4) if pct_errors else None

        # Determine Comparison Validity Status
        critical_checks = [c for c in checks if c.required]
        critical_mismatches = [c.field_name for c in critical_checks if c.status == "mismatched"]
        critical_missing = [c.field_name for c in critical_checks if c.status != "matched" and c.status != "mismatched"]
        important_mismatches = [c.field_name for c in checks if not c.required and c.status == "mismatched"]
        important_missing = [c.field_name for c in checks if not c.required and c.status.startswith("missing")]

        validity_reasons: List[str] = []
        if source_issues:
            validity_reasons.extend(source_issues)
        if not compared:
            validity_reasons.append("No compatible metrics were present in both simulation and experiment records.")
        if critical_mismatches:
            validity_reasons.append(f"Critical matching conditions mismatched: {critical_mismatches}.")
        if critical_missing:
            validity_reasons.append(f"Critical matching conditions missing: {critical_missing}.")
        if important_mismatches:
            validity_reasons.append(f"Secondary matching conditions mismatched: {important_mismatches}.")
        if important_missing:
            validity_reasons.append(f"Secondary matching conditions missing: {important_missing}.")

        if source_issues or not compared or critical_mismatches or len(critical_missing) >= 3:
            validity = ComparisonValidityStatus.INVALID
        elif critical_missing or important_mismatches or important_missing:
            validity = ComparisonValidityStatus.PARTIALLY_VALID
        else:
            validity = ComparisonValidityStatus.VALID
            validity_reasons.append("All required architecture and workload matching conditions verified.")

        calibration_guidance = self._build_calibration_guidance(compared, validity)

        return DeviationComparisonReport(
            report_id=f"dev_{arch_id}_{uuid.uuid4().hex[:8]}",
            simulation_run_id=sim_run_id,
            experiment_id=exp_id,
            architecture_id=arch_id,
            workload_id=str(workload_id) if workload_id is not None else None,
            sim_data_origin=str(sim_rec.get("data_origin", "simulated")),
            real_data_origin=str(exp_rec.get("data_origin", "unknown")),
            comparison_validity=validity,
            validity_reasons=validity_reasons,
            condition_checks=checks,
            missing_matching_fields=missing_fields,
            mismatched_conditions=mismatched_fields,
            metrics_compared=compared,
            skipped_metrics=skipped,
            aggregate_mae=agg_mae,
            aggregate_mean_percentage_error=agg_mpe,
            metrics_within_tolerance=within_tol_count,
            total_comparable_metrics=len(compared),
            tolerance_config=self.tolerance_config,
            calibration_guidance=calibration_guidance,
            limitations=[
                "Deviation metrics reflect comparison for this single matched configuration and do not establish global model accuracy.",
                "Tolerances are configurable evaluation benchmarks, not universal thresholds.",
                "Calibration is intentionally separated from evaluation; simulation parameters were not modified automatically.",
            ],
        )

    def compare_matched_batch(
        self,
        pairs: Sequence[Tuple[Union[SimulationResult, Dict[str, Any]], Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """
        Evaluates multiple (simulation, experiment) pairs and summarizes aggregate MAE
        across valid and partially valid comparisons without mutating simulator config.
        """
        reports = [self.compare_observation(sim, exp) for sim, exp in pairs]
        per_metric_aes: Dict[str, List[float]] = {m: [] for m in COMPARABLE_METRICS}
        valid_reports = [
            r for r in reports if r.comparison_validity in (ComparisonValidityStatus.VALID, ComparisonValidityStatus.PARTIALLY_VALID)
        ]

        for rep in valid_reports:
            for item in rep.metrics_compared:
                per_metric_aes[item.metric_name].append(item.absolute_error)

        aggregate_mae_by_metric = {
            m: round(float(np.mean(vals)), 6) for m, vals in per_metric_aes.items() if vals
        }

        return {
            "total_pairs": len(reports),
            "valid_count": sum(1 for r in reports if r.comparison_validity == ComparisonValidityStatus.VALID),
            "partially_valid_count": sum(1 for r in reports if r.comparison_validity == ComparisonValidityStatus.PARTIALLY_VALID),
            "invalid_count": sum(1 for r in reports if r.comparison_validity == ComparisonValidityStatus.INVALID),
            "aggregate_mae_by_metric": aggregate_mae_by_metric,
            "reports": [r.model_dump(mode="json") for r in reports],
        }

    @staticmethod
    def _build_calibration_guidance(
        compared: List[MetricComparisonItem],
        validity: ComparisonValidityStatus,
    ) -> List[str]:
        if validity == ComparisonValidityStatus.INVALID:
            return [
                "Comparison is INVALID due to unmatched conditions or source/metric issues; do NOT calibrate parameters from this pair."
            ]
        guidance: List[str] = []
        for item in compared:
            if item.within_tolerance is False:
                if item.metric_name == "db_latency":
                    guidance.append(
                        f"db_latency exceeded tolerance (sim={item.simulated_value}, real={item.real_value}, AE={item.absolute_error}); "
                        "inspect database base_service_time_ms and write multiplier."
                    )
                elif item.metric_name == "cache_hit_rate":
                    guidance.append(
                        f"cache_hit_rate exceeded tolerance (sim={item.simulated_value}, real={item.real_value}); "
                        "re-calibrate cache_hit_rate from controlled testbed Redis/Memcached telemetry."
                    )
                elif item.metric_name in {"p95", "p99"}:
                    guidance.append(
                        f"{item.metric_name} exceeded tolerance (sim={item.simulated_value}, real={item.real_value}); "
                        "review service_time_cv, concurrency_per_cpu, and network hop overhead."
                    )
                else:
                    guidance.append(
                        f"{item.metric_name} exceeded tolerance (sim={item.simulated_value}, real={item.real_value}, AE={item.absolute_error})."
                    )
        if not guidance:
            guidance.append("All comparable metrics fell within configured tolerances; no immediate recalibration flagged.")
        return guidance

    @staticmethod
    def load_simulation_records(sim_dir: str = "ml/data/simulation") -> List[Dict[str, Any]]:
        """Loads simulation JSON records strictly from ml/data/simulation/."""
        base = Path(sim_dir)
        if not base.exists():
            return []
        records: List[Dict[str, Any]] = []
        for p in sorted(base.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if str(data.get("data_origin", "")).lower() != "simulated" and data.get("is_simulated") is not True:
                raise ValueError(f"Non-simulated record found inside simulation directory {p}.")
            records.append(data)
        return records

    @staticmethod
    def load_experiment_records(exp_dir: str = "ml/data/experiments") -> List[Dict[str, Any]]:
        """Loads controlled experiment JSON/CSV records strictly from ml/data/experiments/."""
        base = Path(exp_dir)
        if not base.exists():
            return []
        records: List[Dict[str, Any]] = []
        for p in sorted(base.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("is_simulated") is True or str(data.get("data_origin", "")).lower() == "simulated":
                raise ValueError(f"Simulated record found inside experiments directory {p} — forbidden by Phase 4 separation.")
            records.append(data)
        for p in sorted(base.glob("*.csv")):
            df = pd.read_csv(p)
            if "is_simulated" in df.columns and df["is_simulated"].astype(bool).any():
                raise ValueError(f"Simulated rows found inside experiment CSV {p}.")
            if "data_origin" in df.columns and (df["data_origin"].astype(str).str.lower() == "simulated").any():
                raise ValueError(f"Simulated data_origin rows found inside experiment CSV {p}.")
            records.extend(df.to_dict(orient="records"))
        return records

    @staticmethod
    def render_markdown(report: DeviationComparisonReport) -> str:
        lines = [
            f"# ADIP Phase 7 — Simulation-to-Real Deviation Report (`{report.report_id}`)",
            "",
            f"- **Comparison Validity:** `{report.comparison_validity.value.upper()}`",
            f"- **Simulation Run ID:** `{report.simulation_run_id}` (`data_origin={report.sim_data_origin}`)",
            f"- **Experiment ID:** `{report.experiment_id}` (`data_origin={report.real_data_origin}`)",
            f"- **Architecture ID:** `{report.architecture_id}` | **Workload ID:** `{report.workload_id or 'N/A'}`",
            f"- **Aggregate MAE (across comparable metrics):** `{report.aggregate_mae}`",
            f"- **Metrics Within Tolerance:** `{report.metrics_within_tolerance} / {report.total_comparable_metrics}`",
            f"- **Generated At:** `{report.generated_at}`",
            "",
            "## Validity Assessment",
            "",
        ]
        for r in report.validity_reasons:
            lines.append(f"- {r}")

        lines.extend(
            [
                "",
                "## Matching-Condition Verification",
                "",
                "| Field | Required | Simulated | Real | Status | Rel Diff % | Detail |",
                "| :--- | :---: | :--- | :--- | :---: | :---: | :--- |",
            ]
        )
        for c in report.condition_checks:
            rd = f"{c.relative_diff_pct:.2f}%" if c.relative_diff_pct is not None else "—"
            lines.append(
                f"| `{c.field_name}` | `{c.required}` | `{c.sim_value}` | `{c.real_value}` | `{c.status}` | {rd} | {c.detail} |"
            )

        lines.extend(
            [
                "",
                "## Metric Deviation Comparison",
                "",
                "| Metric | Unit | Simulated | Real | Abs Error | % Error | Tolerance | Within Tolerance |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
            ]
        )
        for m in report.metrics_compared:
            pe_str = f"{m.percentage_error:.2f}%" if m.relative_error_defined and m.percentage_error is not None else "undefined"
            lines.append(
                f"| `{m.metric_name}` | `{m.unit_sim}` | {m.simulated_value} | {m.real_value} | "
                f"{m.absolute_error} | {pe_str} | `{m.tolerance_rule or 'none'}` | `{m.within_tolerance}` |"
            )

        if report.skipped_metrics:
            lines.extend(["", "## Skipped Metrics", ""])
            for k, v in report.skipped_metrics.items():
                lines.append(f"- `{k}`: {v}")

        lines.extend(["", "## Calibration Guidance & Limitations", ""])
        for g in report.calibration_guidance:
            lines.append(f"- **Guidance:** {g}")
        for lim in report.limitations:
            lines.append(f"- **Limitation:** {lim}")
        lines.append("")
        return "\n".join(lines)

    @classmethod
    def save_report(
        cls,
        report: DeviationComparisonReport,
        output_dir: str = "ml/data/validation/deviation",
    ) -> Tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{report.report_id}.json"
        md_path = out / f"{report.report_id}.md"
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(cls.render_markdown(report), encoding="utf-8")
        logger.info("Saved deviation comparison report to %s and %s", json_path, md_path)
        return json_path, md_path
