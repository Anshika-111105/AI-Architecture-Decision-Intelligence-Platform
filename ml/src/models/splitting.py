from __future__ import annotations

import hashlib
import json
import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, TimeSeriesSplit

logger = logging.getLogger("ADIP_Phase8_Splitting")

STRUCTURAL_CONFIG_COLS: Tuple[str, ...] = (
    "architecture_pattern",
    "architecture_style",
    "database",
    "cache",
    "messaging",
    "api_style",
    "deployment",
    "cloud",
    "service_count",
    "replica_count",
    "cpu_limit",
    "memory_limit",
    "node_count",
    "edge_count",
)

WORKLOAD_CONFIG_COLS: Tuple[str, ...] = (
    "workload_type",
    "traffic_pattern",
    "scenario",
    "rps",
    "concurrency",
    "read_write_ratio",
    "data_size",
    "request_size",
)

TIMESTAMP_CANDIDATE_COLS: Tuple[str, ...] = (
    "timestamp",
    "collection_timestamp",
    "execution_timestamp",
    "created_at",
)


class SplitScenario(str, Enum):
    """Supported evaluation splitting scenarios for Phase 8."""
    UNSEEN_ARCHITECTURES = "unseen_architectures"
    UNSEEN_WORKLOADS = "unseen_workloads"
    FUTURE_OBSERVATIONS = "future_observations"
    NEW_SIMULATION_RUNS = "new_simulation_runs"


class DatasetStructureInspection(BaseModel):
    """Summary of grouping, lineage, and temporal columns present in a dataset."""
    row_count: int
    has_architecture_id: bool
    has_architecture_config_hash: bool
    structural_config_cols_present: List[str] = Field(default_factory=list)
    has_workload_id: bool
    workload_config_cols_present: List[str] = Field(default_factory=list)
    simulation_run_col: Optional[str] = None
    replication_col: Optional[str] = None
    has_experiment_id: bool
    seed_col: Optional[str] = None
    timestamp_col: Optional[str] = None
    data_source_col: Optional[str] = None
    unique_architecture_ids: int = 0
    unique_config_hashes: int = 0
    unique_workloads: int = 0
    unique_simulation_runs: int = 0
    unique_experiments: int = 0


class OverlapSummary(BaseModel):
    """Pairwise group overlap counts across Train, Validation, and Test splits."""
    train_val: int = 0
    train_test: int = 0
    val_test: int = 0

    @property
    def total(self) -> int:
        return self.train_val + self.train_test + self.val_test


class SplitValidationReport(BaseModel):
    """Mandatory audit report verifying leakage-free train/val/test partitioning."""
    scenario: SplitScenario
    grouping_strategy: str
    group_key_column: str
    random_seed: int
    record_counts: Dict[str, int]
    group_counts: Dict[str, int]
    architecture_overlap: OverlapSummary
    config_hash_overlap: OverlapSummary
    workload_overlap: OverlapSummary
    simulation_run_overlap: OverlapSummary
    experiment_overlap: OverlapSummary
    temporal_overlap: bool = False
    temporal_bounds: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    leakage_status: str  # "PASSED" | "FAILED"
    violations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    partition_group_ids: Dict[str, List[str]] = Field(default_factory=dict)


def _row_hash(row_dict: Dict[str, Any]) -> str:
    canonical = json.dumps(row_dict, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _union_group_series(series_list: List[pd.Series]) -> pd.Series:
    """
    Merges multiple categorical group Series via union-find so rows sharing an ID
    in ANY of the supplied keys are assigned to the same composite group.
    """
    n = len(series_list[0])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for s in series_list:
        first_seen: Dict[str, int] = {}
        for idx, val in enumerate(s.tolist()):
            if pd.isna(val):
                continue
            key = str(val)
            if key in first_seen:
                union(first_seen[key], idx)
            else:
                first_seen[key] = idx

    roots = [f"grp_{find(i)}" for i in range(n)]
    return pd.Series(roots, index=series_list[0].index, dtype="object")


def inspect_dataset_structure(df: pd.DataFrame) -> DatasetStructureInspection:
    """Inspects available identifiers, structural columns, seeds, timestamps, and sources."""
    struct_cols = [c for c in STRUCTURAL_CONFIG_COLS if c in df.columns]
    wl_cols = [c for c in WORKLOAD_CONFIG_COLS if c in df.columns]

    sim_run_col = next((c for c in ("simulation_run_id", "run_id") if c in df.columns), None)
    rep_col = next((c for c in ("replication_id", "replication_index") if c in df.columns), None)
    seed_col = next((c for c in ("random_seed", "seed") if c in df.columns), None)
    ts_col = next((c for c in TIMESTAMP_CANDIDATE_COLS if c in df.columns), None)
    src_col = next((c for c in ("source_classification", "data_origin", "data_source") if c in df.columns), None)

    has_arch_id = "architecture_id" in df.columns
    has_cfg_hash = "architecture_config_hash" in df.columns
    has_wl_id = "workload_id" in df.columns
    has_exp_id = "experiment_id" in df.columns

    return DatasetStructureInspection(
        row_count=len(df),
        has_architecture_id=has_arch_id,
        has_architecture_config_hash=has_cfg_hash,
        structural_config_cols_present=struct_cols,
        has_workload_id=has_wl_id,
        workload_config_cols_present=wl_cols,
        simulation_run_col=sim_run_col,
        replication_col=rep_col,
        has_experiment_id=has_exp_id,
        seed_col=seed_col,
        timestamp_col=ts_col,
        data_source_col=src_col,
        unique_architecture_ids=int(df["architecture_id"].nunique(dropna=True)) if has_arch_id else 0,
        unique_config_hashes=int(df["architecture_config_hash"].nunique(dropna=True)) if has_cfg_hash else 0,
        unique_workloads=int(df["workload_id"].nunique(dropna=True)) if has_wl_id else 0,
        unique_simulation_runs=int(df[sim_run_col].nunique(dropna=True)) if sim_run_col else 0,
        unique_experiments=int(df["experiment_id"].nunique(dropna=True)) if has_exp_id else 0,
    )


def derive_composite_group_keys(
    df: pd.DataFrame,
    scenario: SplitScenario,
    inspection: Optional[DatasetStructureInspection] = None,
) -> Tuple[pd.Series, str, str]:
    """
    Derives precise grouping keys appropriate for the chosen evaluation scenario.
    Never naively groups only by architecture_id if structural config hashes,
    workload signatures, or run/seed keys provide stronger leakage protection.
    """
    info = inspection or inspect_dataset_structure(df)

    if scenario == SplitScenario.UNSEEN_ARCHITECTURES:
        parts: List[pd.Series] = []
        names: List[str] = []
        if info.has_architecture_id:
            parts.append(df["architecture_id"])
            names.append("architecture_id")
        if info.has_architecture_config_hash:
            parts.append(df["architecture_config_hash"])
            names.append("architecture_config_hash")
        elif len(info.structural_config_cols_present) >= 4:
            struct_df = df[info.structural_config_cols_present].fillna("__MISSING__")
            parts.append(struct_df.apply(lambda r: _row_hash(r.to_dict()), axis=1))
            names.append("_derived_arch_config_hash")

        if not parts:
            raise ValueError(
                "Cannot split for UNSEEN_ARCHITECTURES: dataset lacks architecture_config_hash, "
                "structural config columns, and architecture_id."
            )
        if len(parts) == 1:
            return parts[0].astype(str), names[0], f"group_by_{names[0]}"
        return _union_group_series(parts), "+".join(names), "group_by_composite_architecture_key"

    if scenario == SplitScenario.UNSEEN_WORKLOADS:
        parts = []
        names = []
        if info.has_workload_id:
            parts.append(df["workload_id"])
            names.append("workload_id")
        if len(info.workload_config_cols_present) >= 2:
            wl_df = df[info.workload_config_cols_present].fillna("__MISSING__")
            parts.append(wl_df.apply(lambda r: _row_hash(r.to_dict()), axis=1))
            names.append("_derived_workload_hash")

        if not parts:
            raise ValueError(
                "Cannot split for UNSEEN_WORKLOADS: dataset lacks workload_id and workload configuration columns."
            )
        if len(parts) == 1:
            return parts[0].astype(str), names[0], f"group_by_{names[0]}"
        return _union_group_series(parts), "+".join(names), "group_by_composite_workload_key"

    if scenario == SplitScenario.NEW_SIMULATION_RUNS:
        if info.simulation_run_col:
            return df[info.simulation_run_col].astype(str), info.simulation_run_col, f"group_by_{info.simulation_run_col}"
        if info.has_architecture_id and info.seed_col:
            keys = df["architecture_id"].astype(str) + "::seed=" + df[info.seed_col].astype(str)
            return keys, "_arch_seed_run_key", "group_by_architecture_and_seed"
        if info.has_experiment_id:
            return df["experiment_id"].astype(str), "experiment_id", "group_by_experiment_id"
        raise ValueError(
            "Cannot split for NEW_SIMULATION_RUNS: dataset lacks run_id/simulation_run_id, "
            "(architecture_id + seed), and experiment_id."
        )

    if scenario == SplitScenario.FUTURE_OBSERVATIONS:
        if not info.timestamp_col:
            raise ValueError(
                f"Cannot perform FUTURE_OBSERVATIONS temporal split: none of {TIMESTAMP_CANDIDATE_COLS} found."
            )
        return df[info.timestamp_col].astype(str), info.timestamp_col, f"temporal_sort_by_{info.timestamp_col}"

    raise ValueError(f"Unsupported split scenario: {scenario}")


def _compute_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    col: Optional[str],
) -> OverlapSummary:
    if not col or col not in train_df.columns or col not in val_df.columns or col not in test_df.columns:
        return OverlapSummary()
    tr = set(train_df[col].dropna().astype(str).unique())
    va = set(val_df[col].dropna().astype(str).unique())
    te = set(test_df[col].dropna().astype(str).unique())
    return OverlapSummary(
        train_val=len(tr & va),
        train_test=len(tr & te),
        val_test=len(va & te),
    )


class LeakageSafeSplitter:
    """
    Phase 8 leakage-safe dataset splitter supporting group-based and temporal
    evaluation scenarios with full split validation reporting.
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):
        if any(r <= 0.0 for r in (train_ratio, val_ratio, test_ratio)):
            raise ValueError("train_ratio, val_ratio, and test_ratio must all be strictly positive.")
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
            raise ValueError(
                f"Split ratios must sum to 1.0; got {train_ratio + val_ratio + test_ratio:.6f}."
            )
        if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
            raise ValueError(f"Invalid random_seed={random_seed!r}: expected non-negative int.")

        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.random_seed = int(random_seed)

    def split(
        self,
        df: pd.DataFrame,
        scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        raise_on_leakage: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitValidationReport]:
        """
        Splits `df` into (train_df, val_df, test_df, report) according to `scenario`.
        """
        if df.empty:
            raise ValueError("Cannot split an empty DataFrame.")

        work_df = df.copy().reset_index(drop=True)
        inspection = inspect_dataset_structure(work_df)
        group_series, group_col_name, strategy_name = derive_composite_group_keys(
            work_df, scenario=scenario, inspection=inspection
        )

        # Attach derived helper columns transiently for overlap auditing (not model features)
        derived_struct_col: Optional[str] = None
        if len(inspection.structural_config_cols_present) >= 4:
            derived_struct_col = "_audit_arch_config_hash"
            work_df[derived_struct_col] = (
                work_df[inspection.structural_config_cols_present]
                .fillna("__MISSING__")
                .apply(lambda r: _row_hash(r.to_dict()), axis=1)
            )

        derived_run_col: Optional[str] = None
        if inspection.simulation_run_col:
            derived_run_col = inspection.simulation_run_col
        elif inspection.has_architecture_id and inspection.seed_col:
            derived_run_col = "_audit_sim_run_key"
            work_df[derived_run_col] = (
                work_df["architecture_id"].astype(str) + "::seed=" + work_df[inspection.seed_col].astype(str)
            )

        if scenario == SplitScenario.FUTURE_OBSERVATIONS:
            train_df, val_df, test_df = self._temporal_split(work_df, inspection.timestamp_col)
            group_series_tr = train_df[group_col_name].astype(str)
            group_series_va = val_df[group_col_name].astype(str)
            group_series_te = test_df[group_col_name].astype(str)
        else:
            unique_groups = int(group_series.nunique(dropna=True))
            if unique_groups < 3:
                raise ValueError(
                    f"Scenario '{scenario.value}' requires at least 3 distinct groups on '{group_col_name}' "
                    f"to form Train/Val/Test splits; found {unique_groups}."
                )

            gss_test = GroupShuffleSplit(
                n_splits=1,
                test_size=self.test_ratio,
                random_state=self.random_seed,
            )
            train_val_idx, test_idx = next(gss_test.split(work_df, groups=group_series))
            train_val_df = work_df.iloc[train_val_idx].copy()
            test_df = work_df.iloc[test_idx].copy()
            tv_groups = group_series.iloc[train_val_idx]

            if tv_groups.nunique(dropna=True) < 2:
                raise ValueError(
                    f"Insufficient remaining groups ({tv_groups.nunique()}) in Train+Val to split Train and Validation."
                )

            rel_val_size = self.val_ratio / (self.train_ratio + self.val_ratio)
            gss_val = GroupShuffleSplit(
                n_splits=1,
                test_size=rel_val_size,
                random_state=self.random_seed,
            )
            tr_sub_idx, va_sub_idx = next(gss_val.split(train_val_df, groups=tv_groups))
            train_df = train_val_df.iloc[tr_sub_idx].copy()
            val_df = train_val_df.iloc[va_sub_idx].copy()

            group_series_tr = tv_groups.iloc[tr_sub_idx].astype(str)
            group_series_va = tv_groups.iloc[va_sub_idx].astype(str)
            group_series_te = group_series.iloc[test_idx].astype(str)

        report = self._validate_splits(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            scenario=scenario,
            strategy_name=strategy_name,
            group_col_name=group_col_name,
            inspection=inspection,
            derived_struct_col=derived_struct_col,
            derived_run_col=derived_run_col,
            group_sets={
                "train": sorted(group_series_tr.unique().tolist()),
                "val": sorted(group_series_va.unique().tolist()),
                "test": sorted(group_series_te.unique().tolist()),
            },
        )

        # Clean transient audit columns so feature/target schemas remain pure
        for helper_col in ("_audit_arch_config_hash", "_audit_sim_run_key"):
            for part in (train_df, val_df, test_df):
                if helper_col in part.columns:
                    part.drop(columns=[helper_col], inplace=True)

        if raise_on_leakage and report.leakage_status != "PASSED":
            raise ValueError(f"Split leakage detected for scenario '{scenario.value}': {report.violations}")

        return train_df, val_df, test_df, report

    def _temporal_split(
        self,
        df: pd.DataFrame,
        ts_col: Optional[str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if not ts_col or ts_col not in df.columns:
            raise ValueError("Timestamp column missing for temporal split.")
        parsed = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        if parsed.isnull().any():
            bad_cnt = int(parsed.isnull().sum())
            raise ValueError(f"Temporal split aborted: {bad_cnt} rows have unparseable '{ts_col}' timestamps.")

        ordered = df.assign(_parsed_ts=parsed).sort_values("_parsed_ts", kind="mergesort").reset_index(drop=True)
        n = len(ordered)
        if n < 3:
            raise ValueError(f"Temporal split requires at least 3 rows; got {n}.")

        n_train = max(1, int(round(n * self.train_ratio)))
        n_val = max(1, int(round(n * self.val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        # Push boundary forward if equal timestamps cross cutoffs to prevent same-timestamp splitting
        train_end_ts = ordered.loc[n_train - 1, "_parsed_ts"]
        while n_train < n - 2 and ordered.loc[n_train, "_parsed_ts"] == train_end_ts:
            n_train += 1

        val_end_idx = min(n - 2, n_train + n_val - 1)
        val_end_ts = ordered.loc[val_end_idx, "_parsed_ts"]
        while val_end_idx < n - 2 and ordered.loc[val_end_idx + 1, "_parsed_ts"] == val_end_ts:
            val_end_idx += 1

        train_df = ordered.iloc[:n_train].drop(columns=["_parsed_ts"]).copy()
        val_df = ordered.iloc[n_train : val_end_idx + 1].drop(columns=["_parsed_ts"]).copy()
        test_df = ordered.iloc[val_end_idx + 1 :].drop(columns=["_parsed_ts"]).copy()

        if train_df.empty or val_df.empty or test_df.empty:
            raise ValueError(
                "Temporal split failed to produce non-empty Train/Val/Test partitions without splitting equal timestamps."
            )
        return train_df, val_df, test_df

    def _validate_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        scenario: SplitScenario,
        strategy_name: str,
        group_col_name: str,
        inspection: DatasetStructureInspection,
        derived_struct_col: Optional[str],
        derived_run_col: Optional[str],
        group_sets: Dict[str, List[str]],
    ) -> SplitValidationReport:
        arch_ov = _compute_overlap(train_df, val_df, test_df, "architecture_id" if inspection.has_architecture_id else None)
        cfg_col = "architecture_config_hash" if inspection.has_architecture_config_hash else derived_struct_col
        cfg_ov = _compute_overlap(train_df, val_df, test_df, cfg_col)
        wl_ov = _compute_overlap(train_df, val_df, test_df, "workload_id" if inspection.has_workload_id else None)
        run_ov = _compute_overlap(train_df, val_df, test_df, derived_run_col)
        exp_ov = _compute_overlap(train_df, val_df, test_df, "experiment_id" if inspection.has_experiment_id else None)

        temporal_overlap = False
        temporal_bounds: Dict[str, Dict[str, str]] = {}
        if inspection.timestamp_col and inspection.timestamp_col in train_df.columns:
            tr_ts = pd.to_datetime(train_df[inspection.timestamp_col], errors="coerce", utc=True).dropna()
            va_ts = pd.to_datetime(val_df[inspection.timestamp_col], errors="coerce", utc=True).dropna()
            te_ts = pd.to_datetime(test_df[inspection.timestamp_col], errors="coerce", utc=True).dropna()
            if not tr_ts.empty and not va_ts.empty and not te_ts.empty:
                temporal_bounds = {
                    "train": {"min": str(tr_ts.min()), "max": str(tr_ts.max())},
                    "val": {"min": str(va_ts.min()), "max": str(va_ts.max())},
                    "test": {"min": str(te_ts.min()), "max": str(te_ts.max())},
                }
                if tr_ts.max() > va_ts.min() or va_ts.max() > te_ts.min() or tr_ts.max() > te_ts.min():
                    temporal_overlap = True

        violations: List[str] = []
        warnings: List[str] = []

        if scenario == SplitScenario.UNSEEN_ARCHITECTURES:
            if arch_ov.total > 0:
                violations.append(f"Architecture ID overlap detected across splits: {arch_ov.model_dump()}.")
            if cfg_ov.total > 0:
                violations.append(f"Architecture configuration hash overlap detected across splits: {cfg_ov.model_dump()}.")
            if run_ov.total > 0:
                violations.append(f"Simulation run overlap detected across splits: {run_ov.model_dump()}.")
            if exp_ov.total > 0:
                violations.append(f"Experiment ID overlap detected across splits: {exp_ov.model_dump()}.")
        elif scenario == SplitScenario.UNSEEN_WORKLOADS:
            if wl_ov.total > 0:
                violations.append(f"Workload ID overlap detected across splits: {wl_ov.model_dump()}.")
            if run_ov.total > 0:
                violations.append(f"Simulation run overlap detected across splits: {run_ov.model_dump()}.")
        elif scenario == SplitScenario.NEW_SIMULATION_RUNS:
            if run_ov.total > 0:
                violations.append(f"Simulation run / seed group overlap detected across splits: {run_ov.model_dump()}.")
            if exp_ov.total > 0:
                violations.append(f"Experiment ID overlap detected across splits: {exp_ov.model_dump()}.")
            if arch_ov.total > 0:
                warnings.append("Architecture IDs appear across splits (expected under NEW_SIMULATION_RUNS scenario).")
        elif scenario == SplitScenario.FUTURE_OBSERVATIONS:
            if temporal_overlap:
                violations.append("Temporal ordering violated: future timestamps leaked into earlier partitions.")
            if run_ov.total > 0:
                warnings.append("Same simulation run spans temporal boundaries; review if independent runs are required.")

        all_unique = len(set(group_sets["train"]) | set(group_sets["val"]) | set(group_sets["test"]))
        return SplitValidationReport(
            scenario=scenario,
            grouping_strategy=strategy_name,
            group_key_column=group_col_name,
            random_seed=self.random_seed,
            record_counts={
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
                "total": len(train_df) + len(val_df) + len(test_df),
            },
            group_counts={
                "train": len(group_sets["train"]),
                "val": len(group_sets["val"]),
                "test": len(group_sets["test"]),
                "total_unique": all_unique,
            },
            architecture_overlap=arch_ov,
            config_hash_overlap=cfg_ov,
            workload_overlap=wl_ov,
            simulation_run_overlap=run_ov,
            experiment_overlap=exp_ov,
            temporal_overlap=temporal_overlap,
            temporal_bounds=temporal_bounds,
            leakage_status="PASSED" if not violations else "FAILED",
            violations=violations,
            warnings=warnings,
            partition_group_ids=group_sets,
        )

    @staticmethod
    def build_cv_splitter(
        train_df: pd.DataFrame,
        scenario: SplitScenario = SplitScenario.UNSEEN_ARCHITECTURES,
        n_splits: int = 3,
    ) -> Tuple[Any, Optional[np.ndarray], str]:
        """
        Builds a leakage-safe cross-validation splitter (GroupKFold or TimeSeriesSplit)
        aligned with the evaluation scenario.
        """
        inspection = inspect_dataset_structure(train_df)
        if scenario == SplitScenario.FUTURE_OBSERVATIONS:
            n_eff = min(n_splits, max(2, len(train_df) - 1))
            return TimeSeriesSplit(n_splits=n_eff), None, f"TimeSeriesSplit(n_splits={n_eff})"

        groups_series, group_col, _ = derive_composite_group_keys(train_df, scenario=scenario, inspection=inspection)
        n_unique = int(groups_series.nunique(dropna=True))
        if n_unique < 2:
            raise ValueError(
                f"GroupKFold CV requires at least 2 unique groups on '{group_col}'; found {n_unique}."
            )
        n_eff = min(n_splits, n_unique)
        return GroupKFold(n_splits=n_eff), groups_series.to_numpy(), f"GroupKFold(n_splits={n_eff}, group={group_col})"
