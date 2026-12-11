from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ml.src.data.leakage_guard import LeakageGuard
from ml.src.data.quality_checker import DataQualityChecker
from ml.src.simulation.architecture_simulator import ArchitectureSimulator
from ml.src.simulation.schemas import SimulationResult
from ml.src.simulation.validation.schemas import SimulationQualityReport

logger = logging.getLogger("ADIP_SimulationDataQuality")

SIMULATION_NUMERIC_METRICS: Tuple[str, ...] = (
    "p50",
    "p90",
    "p95",
    "p99",
    "throughput",
    "error_rate",
    "cpu",
    "memory",
    "db_latency",
    "cache_hit_rate",
    "network_latency",
)

REQUIRED_SIMULATION_METADATA_COLS: Tuple[str, ...] = (
    "run_id",
    "architecture_id",
    "seed",
    "data_origin",
    "is_simulated",
    "engine_version",
)


class SimulationDataQualityValidator:
    """
    Phase 4-compliant data-quality and leakage-prevention validator for Phase 7
    simulation results and controlled experiment datasets.
    Delegates core checks to Phase 4 DataQualityChecker and LeakageGuard while
    enforcing simulation-specific origin, finiteness, percentile, and run/seed isolation rules.
    """

    def __init__(
        self,
        quality_checker: Optional[DataQualityChecker] = None,
        leakage_guard: Optional[LeakageGuard] = None,
        sim_storage_root: str = "ml/data/simulation",
        exp_storage_root: str = "ml/data/experiments",
    ):
        self.quality_checker = quality_checker or DataQualityChecker()
        self.leakage_guard = leakage_guard or LeakageGuard()
        self.sim_storage_root = Path(sim_storage_root)
        self.exp_storage_root = Path(exp_storage_root)

    def validate_storage_path(self, file_path: Union[str, Path], expected_kind: str) -> Tuple[bool, Optional[str]]:
        """
        Ensures simulation data stays under simulation storage and experiment data
        stays under experiment storage (Phase 4/7 separation).
        """
        p = Path(file_path)
        parts_lower = [part.lower() for part in p.parts]
        kind = expected_kind.strip().lower()

        if kind == "simulated":
            if "experiments" in parts_lower and "simulation" not in parts_lower:
                return False, f"Simulation file '{p}' must not be stored under an experiments directory."
            return True, None

        if kind in {"experiment", "real"}:
            if "simulation" in parts_lower and "experiments" not in parts_lower:
                return False, f"Experiment file '{p}' must not be stored under a simulation directory."
            return True, None

        return False, f"Unknown expected_kind '{expected_kind}'; expected 'simulated' or 'experiment'."

    def validate_simulation_result(
        self,
        result: SimulationResult,
        storage_path: Optional[Union[str, Path]] = None,
    ) -> SimulationQualityReport:
        """Validates an in-memory SimulationResult (and its replication dataframe)."""
        df = ArchitectureSimulator.export_to_type_e_dataframe(result)
        # Attach aggregate row metadata check too
        report = self.validate_dataframe(
            df=df,
            expected_origin="simulated",
            storage_path=storage_path,
        )

        # Also verify top-level SimulationResult aggregate metrics
        extra_issues: List[str] = []
        extra_violations: Dict[str, int] = dict(report.violations_by_rule)
        finite_ok = report.finite_metrics_valid
        pct_ok = report.percentile_ordering_valid
        rate_ok = report.rate_bounds_valid
        origin_ok = report.data_origin_valid

        if result.data_origin != "simulated" or result.is_simulated is not True:
            origin_ok = False
            extra_issues.append(
                f"SimulationResult top-level origin invalid: data_origin={result.data_origin!r}, is_simulated={result.is_simulated!r}."
            )
            extra_violations["top_level_origin"] = 1

        m = result.metrics
        for k, v in m.items():
            if not np.isfinite(float(v)):
                finite_ok = False
                extra_issues.append(f"Top-level metric '{k}' is non-finite ({v}).")
                extra_violations["top_level_non_finite"] = extra_violations.get("top_level_non_finite", 0) + 1

        if all(k in m for k in ("p50", "p90", "p95", "p99")):
            if not (m["p50"] <= m["p90"] <= m["p95"] <= m["p99"]):
                pct_ok = False
                extra_issues.append(
                    f"Top-level percentile ordering violated: p50={m['p50']}, p90={m['p90']}, p95={m['p95']}, p99={m['p99']}."
                )
                extra_violations["top_level_percentile_order"] = 1

        for rk in ("error_rate", "cache_hit_rate"):
            if rk in m and (m[rk] < 0.0 or m[rk] > 1.0):
                rate_ok = False
                extra_issues.append(f"Top-level rate metric '{rk}'={m[rk]} outside [0.0, 1.0].")
                extra_violations[f"top_level_{rk}_bounds"] = 1

        all_issues = report.issues + extra_issues
        passed = (
            report.passed
            and origin_ok
            and finite_ok
            and pct_ok
            and rate_ok
            and not extra_issues
        )

        return report.model_copy(
            update={
                "passed": passed,
                "data_origin_valid": origin_ok,
                "finite_metrics_valid": finite_ok,
                "percentile_ordering_valid": pct_ok,
                "rate_bounds_valid": rate_ok,
                "violations_by_rule": extra_violations,
                "issues": all_issues,
            }
        )

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        expected_origin: str = "simulated",
        storage_path: Optional[Union[str, Path]] = None,
    ) -> SimulationQualityReport:
        """
        Validates a simulation or experiment DataFrame against Phase 4 + Phase 7 rules.
        Never silently coerces invalid rows.
        """
        issues: List[str] = []
        warnings: List[str] = []
        violations: Dict[str, int] = {}

        if df.empty:
            issues.append("Dataset is empty (0 rows).")
            return SimulationQualityReport(
                report_id=f"dq_{uuid.uuid4().hex[:8]}",
                passed=False,
                record_count=0,
                data_origin_valid=False,
                storage_path_valid=True,
                finite_metrics_valid=False,
                percentile_ordering_valid=False,
                rate_bounds_valid=False,
                positivity_valid=False,
                metadata_complete=False,
                leakage_group_safe=True,
                violations_by_rule={"empty_dataset": 1},
                issues=issues,
            )

        # 1. Storage path validation
        storage_ok = True
        if storage_path is not None:
            storage_ok, path_err = self.validate_storage_path(storage_path, expected_origin)
            if not storage_ok and path_err:
                issues.append(path_err)
                violations["storage_path_violation"] = 1

        # 2. Origin & label separation validation
        origin_ok = True
        exp_kind = expected_origin.strip().lower()
        if "data_origin" not in df.columns:
            origin_ok = False
            issues.append("Missing mandatory 'data_origin' column.")
            violations["missing_data_origin"] = len(df)
        if "is_simulated" not in df.columns:
            origin_ok = False
            issues.append("Missing mandatory 'is_simulated' column.")
            violations["missing_is_simulated"] = len(df)

        if origin_ok:
            origins = df["data_origin"].astype(str).str.strip().str.lower()
            sim_flags = df["is_simulated"]
            if exp_kind == "simulated":
                bad_origin = origins != "simulated"
                bad_flag = sim_flags != True  # noqa: E712
                if bad_origin.any():
                    cnt = int(bad_origin.sum())
                    origin_ok = False
                    issues.append(f"Found {cnt} rows in simulation dataset with data_origin != 'simulated'.")
                    violations["non_simulated_origin_in_sim"] = cnt
                if bad_flag.any():
                    cnt = int(bad_flag.sum())
                    origin_ok = False
                    issues.append(f"Found {cnt} rows in simulation dataset with is_simulated != True.")
                    violations["is_simulated_false_in_sim"] = cnt
            else:
                bad_origin = origins == "simulated"
                bad_flag = sim_flags == True  # noqa: E712
                if bad_origin.any():
                    cnt = int(bad_origin.sum())
                    origin_ok = False
                    issues.append(f"Found {cnt} simulated rows mixed into experiment dataset (data_origin == 'simulated').")
                    violations["simulated_origin_in_experiment"] = cnt
                if bad_flag.any():
                    cnt = int(bad_flag.sum())
                    origin_ok = False
                    issues.append(f"Found {cnt} rows with is_simulated=True mixed into experiment dataset.")
                    violations["is_simulated_true_in_experiment"] = cnt

        # 3. Metadata completeness
        metadata_ok = True
        req_meta = REQUIRED_SIMULATION_METADATA_COLS if exp_kind == "simulated" else ("experiment_id", "architecture_id", "data_origin", "is_simulated")
        for col in req_meta:
            if col not in df.columns:
                metadata_ok = False
                issues.append(f"Missing required metadata column '{col}'.")
                violations[f"missing_col_{col}"] = len(df)
            else:
                null_cnt = int(df[col].isnull().sum())
                if null_cnt > 0:
                    metadata_ok = False
                    issues.append(f"Metadata column '{col}' contains {null_cnt} null values.")
                    violations[f"null_{col}"] = null_cnt

        # 4. Finite numeric metric checks
        finite_ok = True
        present_metrics = [c for c in SIMULATION_NUMERIC_METRICS if c in df.columns]
        for col in present_metrics:
            series = pd.to_numeric(df[col], errors="coerce")
            non_finite_mask = ~np.isfinite(series.to_numpy(dtype=np.float64, na_value=np.nan))
            if non_finite_mask.any():
                cnt = int(non_finite_mask.sum())
                finite_ok = False
                issues.append(f"Metric '{col}' contains {cnt} NaN/Inf/non-numeric values.")
                violations[f"non_finite_{col}"] = cnt

        # 5. Latency percentile ordering: p50 <= p90 <= p95 <= p99
        percentile_ok = True
        if all(c in df.columns for c in ("p50", "p90", "p95", "p99")):
            p50_gt_p90 = df["p50"] > df["p90"]
            p90_gt_p95 = df["p90"] > df["p95"]
            p95_gt_p99 = df["p95"] > df["p99"]
            for name, mask in (("p50_gt_p90", p50_gt_p90), ("p90_gt_p95", p90_gt_p95), ("p95_gt_p99", p95_gt_p99)):
                cnt = int(mask.fillna(False).sum())
                if cnt > 0:
                    percentile_ok = False
                    issues.append(f"Percentile ordering violated ({name}): {cnt} rows.")
                    violations[name] = cnt
        else:
            # Delegate partial checks (e.g. p50 <= p95 <= p99) to Phase 4 DataQualityChecker
            inv_res = self.quality_checker.check_physical_invariants(df)
            for rule, cnt in inv_res.get("violations", {}).items():
                if "p50" in rule or "p90" in rule or "p95" in rule:
                    percentile_ok = False
                    violations[rule] = cnt
                    issues.append(f"Percentile ordering violated ({rule}): {cnt} rows.")

        # 6. Rate & percentage bounds
        rate_ok = True
        for rate_col in ("error_rate", "cache_hit_rate", "read_write_ratio"):
            if rate_col in df.columns:
                vals = pd.to_numeric(df[rate_col], errors="coerce")
                bad = (vals < 0.0) | (vals > 1.0)
                cnt = int(bad.fillna(False).sum())
                if cnt > 0:
                    rate_ok = False
                    issues.append(f"Rate metric '{rate_col}' out of [0.0, 1.0] bounds in {cnt} rows.")
                    violations[f"{rate_col}_out_of_bounds"] = cnt

        for pct_col in ("cpu", "memory"):
            if pct_col in df.columns:
                vals = pd.to_numeric(df[pct_col], errors="coerce")
                bad = (vals < 0.0) | (vals > 100.0)
                cnt = int(bad.fillna(False).sum())
                if cnt > 0:
                    rate_ok = False
                    issues.append(f"Utilization metric '{pct_col}' out of [0.0, 100.0]% bounds in {cnt} rows.")
                    violations[f"{pct_col}_out_of_bounds"] = cnt

        # 7. Positivity / Non-negativity & request count integrity
        positivity_ok = True
        for nn_col in ("p50", "p90", "p95", "p99", "throughput", "db_latency", "network_latency"):
            if nn_col in df.columns:
                vals = pd.to_numeric(df[nn_col], errors="coerce")
                bad = vals < 0.0
                cnt = int(bad.fillna(False).sum())
                if cnt > 0:
                    positivity_ok = False
                    issues.append(f"Non-negative metric '{nn_col}' has {cnt} negative values.")
                    violations[f"{nn_col}_negative"] = cnt

        if "total_requests" in df.columns and "failed_requests" in df.columns:
            bad_req = (df["total_requests"] < 0) | (df["failed_requests"] < 0) | (df["failed_requests"] > df["total_requests"])
            cnt = int(bad_req.fillna(False).sum())
            if cnt > 0:
                positivity_ok = False
                issues.append(f"Malformed request counts (failed_requests > total_requests or negative) in {cnt} rows.")
                violations["malformed_request_counts"] = cnt

        passed = (
            origin_ok
            and storage_ok
            and finite_ok
            and percentile_ok
            and rate_ok
            and positivity_ok
            and metadata_ok
        )

        return SimulationQualityReport(
            report_id=f"dq_{uuid.uuid4().hex[:8]}",
            passed=passed,
            record_count=len(df),
            data_origin_valid=origin_ok,
            storage_path_valid=storage_ok,
            finite_metrics_valid=finite_ok,
            percentile_ordering_valid=percentile_ok,
            rate_bounds_valid=rate_ok,
            positivity_valid=positivity_ok,
            metadata_complete=metadata_ok,
            leakage_group_safe=True,
            violations_by_rule=violations,
            issues=issues,
            warnings=warnings,
        )

    def check_partition_leakage(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Enforces Phase 4 leakage rules for simulation data:
          - No architecture_id crosses train/val/test boundaries (via LeakageGuard)
          - No simulation run_id crosses train/val/test boundaries
          - No (architecture_id, seed) pair crosses train/val/test boundaries
        """
        arch_audit = self.leakage_guard.audit_train_test_contamination(
            train_df=train_df,
            test_df=test_df,
            val_df=val_df,
            group_col="architecture_id",
        )
        issues: List[str] = list(arch_audit.get("issues", []))

        run_id_overlap = 0
        if "run_id" in train_df.columns and "run_id" in test_df.columns:
            run_audit = self.leakage_guard.audit_train_test_contamination(
                train_df=train_df,
                test_df=test_df,
                val_df=val_df,
                group_col="run_id",
            )
            run_id_overlap = (
                run_audit.get("overlap_train_test_count", 0)
                + run_audit.get("overlap_train_val_count", 0)
            )
            issues.extend(run_audit.get("issues", []))

        seed_group_overlap = 0
        if "seed" in train_df.columns and "seed" in test_df.columns and "architecture_id" in train_df.columns and "architecture_id" in test_df.columns:
            tr_pairs = set(zip(train_df["architecture_id"], train_df["seed"]))
            te_pairs = set(zip(test_df["architecture_id"], test_df["seed"]))
            val_pairs = set(zip(val_df["architecture_id"], val_df["seed"])) if val_df is not None and {"architecture_id", "seed"}.issubset(val_df.columns) else set()
            overlap_pairs = tr_pairs.intersection(te_pairs) | tr_pairs.intersection(val_pairs) | val_pairs.intersection(te_pairs)
            seed_group_overlap = len(overlap_pairs)
            if seed_group_overlap > 0:
                issues.append(
                    f"Seed Leakage Detected: {seed_group_overlap} (architecture_id, seed) pairs span train/val/test partitions."
                )

        passed = arch_audit.get("passed", True) and run_id_overlap == 0 and seed_group_overlap == 0
        return {
            "passed": passed,
            "architecture_contamination_passed": arch_audit.get("passed", True),
            "run_id_overlap_count": run_id_overlap,
            "seed_group_overlap_count": seed_group_overlap,
            "issues": issues,
        }
