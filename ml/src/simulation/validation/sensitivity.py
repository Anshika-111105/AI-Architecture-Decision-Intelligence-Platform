from __future__ import annotations

import copy
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ml.src.architecture.graph_extractor import ArchitectureGraphExtractor
from ml.src.architecture.schemas import ArchitectureGraph
from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.simulation.architecture_simulator import DEFAULT_COMPONENT_PARAMS, ArchitectureSimulator
from ml.src.simulation.schemas import ComponentParamConfig, SimulationResult, SimulationRunConfig
from ml.src.simulation.validation.schemas import (
    MetricSensitivityPoint,
    ParameterInfluenceRank,
    ParameterSensitivityResult,
    SensitivityAnalysisReport,
    SensitivityParameterSpec,
)

logger = logging.getLogger("ADIP_SimulationSensitivity")

PHASE7_OUTPUT_METRICS: Tuple[str, ...] = (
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


@dataclass(frozen=True)
class SupportedParameterDef:
    """Metadata and validation bounds for an engine-supported sensitivity parameter."""
    name: str
    display_name: str
    scope: str  # 'requirement' | 'config' | 'component' | 'arch_component'
    target_key: str  # field name on requirement/config/component
    target_component_type: Optional[str]
    unit: str
    min_val: float
    max_val: Optional[float]
    is_int: bool = False
    default_baseline: float = 1.0


SUPPORTED_SENSITIVITY_PARAMETERS: Dict[str, SupportedParameterDef] = {
    "rps": SupportedParameterDef(
        name="rps",
        display_name="Request Arrival Rate (RPS)",
        scope="requirement",
        target_key="rps",
        target_component_type=None,
        unit="requests/sec",
        min_val=0.1,
        max_val=500000.0,
        default_baseline=200.0,
    ),
    "read_write_ratio": SupportedParameterDef(
        name="read_write_ratio",
        display_name="Read/Write Ratio",
        scope="requirement",
        target_key="read_write_ratio",
        target_component_type=None,
        unit="ratio [0, 1]",
        min_val=0.0,
        max_val=1.0,
        default_baseline=0.80,
    ),
    "app_service_time_ms": SupportedParameterDef(
        name="app_service_time_ms",
        display_name="Application Service Time",
        scope="component",
        target_key="base_service_time_ms",
        target_component_type="service",
        unit="ms",
        min_val=0.01,
        max_val=60000.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["service"].base_service_time_ms,
    ),
    "db_service_time_ms": SupportedParameterDef(
        name="db_service_time_ms",
        display_name="Database Service Time",
        scope="component",
        target_key="base_service_time_ms",
        target_component_type="database",
        unit="ms",
        min_val=0.01,
        max_val=60000.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["database"].base_service_time_ms,
    ),
    "cache_service_time_ms": SupportedParameterDef(
        name="cache_service_time_ms",
        display_name="Cache Lookup Overhead",
        scope="component",
        target_key="base_service_time_ms",
        target_component_type="cache",
        unit="ms",
        min_val=0.01,
        max_val=10000.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["cache"].base_service_time_ms,
    ),
    "cache_hit_rate": SupportedParameterDef(
        name="cache_hit_rate",
        display_name="Cache Hit Rate",
        scope="component",
        target_key="cache_hit_rate",
        target_component_type="cache",
        unit="ratio [0, 1]",
        min_val=0.0,
        max_val=1.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["cache"].cache_hit_rate,
    ),
    "app_concurrency_per_cpu": SupportedParameterDef(
        name="app_concurrency_per_cpu",
        display_name="Application Concurrency per vCPU",
        scope="component",
        target_key="concurrency_per_cpu",
        target_component_type="service",
        unit="slots/vCPU",
        min_val=1.0,
        max_val=1000.0,
        is_int=True,
        default_baseline=float(DEFAULT_COMPONENT_PARAMS["service"].concurrency_per_cpu),
    ),
    "db_concurrency_per_cpu": SupportedParameterDef(
        name="db_concurrency_per_cpu",
        display_name="Database Concurrency per vCPU",
        scope="component",
        target_key="concurrency_per_cpu",
        target_component_type="database",
        unit="slots/vCPU",
        min_val=1.0,
        max_val=1000.0,
        is_int=True,
        default_baseline=float(DEFAULT_COMPONENT_PARAMS["database"].concurrency_per_cpu),
    ),
    "app_failure_rate": SupportedParameterDef(
        name="app_failure_rate",
        display_name="Application Failure Probability",
        scope="component",
        target_key="failure_rate",
        target_component_type="service",
        unit="probability [0, 1]",
        min_val=0.0,
        max_val=1.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["service"].failure_rate,
    ),
    "db_failure_rate": SupportedParameterDef(
        name="db_failure_rate",
        display_name="Database Failure Probability",
        scope="component",
        target_key="failure_rate",
        target_component_type="database",
        unit="probability [0, 1]",
        min_val=0.0,
        max_val=1.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["database"].failure_rate,
    ),
    "service_time_cv": SupportedParameterDef(
        name="service_time_cv",
        display_name="Service Time Coefficient of Variation",
        scope="component",
        target_key="service_time_cv",
        target_component_type="service",
        unit="dimensionless CV",
        min_val=0.0,
        max_val=2.0,
        default_baseline=DEFAULT_COMPONENT_PARAMS["service"].service_time_cv,
    ),
    "app_replicas": SupportedParameterDef(
        name="app_replicas",
        display_name="Application Replicas",
        scope="arch_component",
        target_key="replicas",
        target_component_type="service",
        unit="replicas",
        min_val=1.0,
        max_val=256.0,
        is_int=True,
        default_baseline=1.0,
    ),
    "db_replicas": SupportedParameterDef(
        name="db_replicas",
        display_name="Database Replicas",
        scope="arch_component",
        target_key="replicas",
        target_component_type="database",
        unit="replicas",
        min_val=1.0,
        max_val=64.0,
        is_int=True,
        default_baseline=1.0,
    ),
    "app_cpu_limit": SupportedParameterDef(
        name="app_cpu_limit",
        display_name="Application CPU Capacity per Replica",
        scope="arch_component",
        target_key="cpu_limit",
        target_component_type="service",
        unit="vCPU",
        min_val=0.1,
        max_val=256.0,
        default_baseline=1.0,
    ),
    "db_cpu_limit": SupportedParameterDef(
        name="db_cpu_limit",
        display_name="Database CPU Capacity per Replica",
        scope="arch_component",
        target_key="cpu_limit",
        target_component_type="database",
        unit="vCPU",
        min_val=0.1,
        max_val=256.0,
        default_baseline=1.0,
    ),
    "spike_multiplier": SupportedParameterDef(
        name="spike_multiplier",
        display_name="Traffic Spike Multiplier",
        scope="config",
        target_key="spike_multiplier",
        target_component_type=None,
        unit="multiplier",
        min_val=1.0,
        max_val=20.0,
        default_baseline=2.5,
    ),
    "growth_rate": SupportedParameterDef(
        name="growth_rate",
        display_name="Traffic Growth Rate",
        scope="config",
        target_key="growth_rate",
        target_component_type=None,
        unit="fraction",
        min_val=0.0,
        max_val=5.0,
        default_baseline=0.5,
    ),
}

UNSUPPORTED_ENGINE_PARAMETERS: Dict[str, str] = {
    "concurrency": "ArchitectureSimulator v1.0.0 does not consume workload `concurrency` (uses arrival rate & per-CPU slot capacity).",
    "request_size": "ArchitectureSimulator v1.0.0 does not model payload `request_size` in network or CPU processing.",
    "data_size": "ArchitectureSimulator v1.0.0 does not model `data_size` in database latency or cache eviction.",
    "network_hop_ms": "ArchitectureSimulator v1.0.0 hardcodes `hop_ms = 1.5` in handle_request rather than reading ComponentParamConfig.network_hop_ms.",
    "network_latency": "Output metric; input `network_hop_ms` is currently hardcoded in ArchitectureSimulator v1.0.0.",
    "memory_limit": "ArchitectureComponent.memory_limit is stored on runtime state in v1.0.0 but does not affect simulated memory utilization %.",
}


def compute_sensitivity_metrics(
    baseline_output: float,
    changed_output: float,
    baseline_input: float,
    changed_input: float,
    zero_eps: float = 1e-12,
) -> Tuple[float, Optional[float], bool, Optional[float], bool, Optional[str]]:
    """
    Computes:
      - Absolute Change = C - B
      - Percentage Change = ((C - B) / |B|) * 100
      - Normalized Sensitivity = (% change in output) / (% change in input)
    Explicitly flags undefined values when B == 0 or input delta == 0 or baseline input == 0.
    """
    abs_change = float(changed_output) - float(baseline_output)

    pct_change: Optional[float] = None
    pct_defined = False
    reason: Optional[str] = None

    if abs(baseline_output) <= zero_eps:
        reason = "Baseline output metric B is zero; percentage change is undefined."
    else:
        pct_change = (abs_change / abs(baseline_output)) * 100.0
        pct_defined = True

    sens_coeff: Optional[float] = None
    sens_defined = False

    input_delta = float(changed_input) - float(baseline_input)
    if abs(input_delta) <= zero_eps:
        reason = reason or "Input parameter change is zero; normalized sensitivity is undefined."
    elif abs(baseline_input) <= zero_eps:
        reason = reason or "Baseline input parameter is zero; normalized sensitivity is undefined."
    elif not pct_defined or pct_change is None:
        reason = reason or "Output percentage change is undefined."
    else:
        input_pct_change = (input_delta / abs(baseline_input)) * 100.0
        if abs(input_pct_change) <= zero_eps:
            reason = reason or "Input percentage change is effectively zero."
        else:
            sens_coeff = pct_change / input_pct_change
            sens_defined = True

    return (
        round(abs_change, 6),
        round(pct_change, 4) if pct_change is not None else None,
        pct_defined,
        round(sens_coeff, 4) if sens_coeff is not None else None,
        sens_defined,
        reason,
    )


class BaseSensitivityAnalyzer(ABC):
    """Abstract base class so additional sensitivity methods (e.g. Morris, Sobol) can be added cleanly."""

    @abstractmethod
    def analyze(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
        parameter_grid: Dict[str, Sequence[float]],
        config: Optional[SimulationRunConfig] = None,
        metrics: Optional[Sequence[str]] = None,
    ) -> SensitivityAnalysisReport:
        """Executes sensitivity analysis and returns a structured report."""


class OATSensitivityAnalyzer(BaseSensitivityAnalyzer):
    """
    Controlled One-at-a-Time (OAT) sensitivity analyzer for ADIP Phase 7.
    Uses identical base random seeds and workload/architecture baselines across
    all parameter variations (Common Random Numbers) for low-variance comparisons.
    """

    def __init__(
        self,
        simulator: Optional[ArchitectureSimulator] = None,
        max_total_runs: int = 60,
        max_values_per_parameter: int = 12,
        zero_eps: float = 1e-12,
    ):
        self.simulator = simulator or ArchitectureSimulator()
        self.max_total_runs = max_total_runs
        self.max_values_per_parameter = max_values_per_parameter
        self.zero_eps = zero_eps

    @staticmethod
    def list_supported_parameters() -> Dict[str, Dict[str, Any]]:
        """Returns metadata for all engine-supported sensitivity parameters."""
        return {
            k: {
                "display_name": v.display_name,
                "scope": v.scope,
                "unit": v.unit,
                "min_val": v.min_val,
                "max_val": v.max_val,
                "is_int": v.is_int,
            }
            for k, v in SUPPORTED_SENSITIVITY_PARAMETERS.items()
        }

    def _validate_parameter_grid(
        self,
        parameter_grid: Dict[str, Sequence[float]],
        arch_model: ArchitectureGraph,
    ) -> None:
        if not parameter_grid:
            raise ValueError("parameter_grid must contain at least one parameter to analyze.")

        total_runs = 1  # baseline
        for param_name, values in parameter_grid.items():
            if param_name in UNSUPPORTED_ENGINE_PARAMETERS:
                raise ValueError(
                    f"Parameter '{param_name}' is not supported by ArchitectureSimulator v{self.simulator.ENGINE_VERSION}: "
                    f"{UNSUPPORTED_ENGINE_PARAMETERS[param_name]}"
                )
            if param_name not in SUPPORTED_SENSITIVITY_PARAMETERS:
                raise ValueError(
                    f"Unknown or unsupported sensitivity parameter '{param_name}'. "
                    f"Supported parameters: {sorted(SUPPORTED_SENSITIVITY_PARAMETERS.keys())}"
                )
            if not values:
                raise ValueError(f"Parameter '{param_name}' has an empty values list.")
            if len(values) > self.max_values_per_parameter:
                raise ValueError(
                    f"Parameter '{param_name}' has {len(values)} values, exceeding max_values_per_parameter={self.max_values_per_parameter}."
                )

            pdef = SUPPORTED_SENSITIVITY_PARAMETERS[param_name]
            for v in values:
                fv = float(v)
                if fv < pdef.min_val:
                    raise ValueError(f"Value {fv} for '{param_name}' is below minimum {pdef.min_val}.")
                if pdef.max_val is not None and fv > pdef.max_val:
                    raise ValueError(f"Value {fv} for '{param_name}' exceeds maximum {pdef.max_val}.")
                if pdef.is_int and abs(fv - round(fv)) > 1e-9:
                    raise ValueError(f"Parameter '{param_name}' requires integer values; got {v}.")

            # Ensure relevant component exists in architecture when varying component/arch parameters
            if pdef.target_component_type is not None:
                matching = self._find_matching_components(arch_model, pdef.target_component_type)
                if not matching:
                    raise ValueError(
                        f"Cannot vary '{param_name}': architecture '{arch_model.architecture_id}' "
                        f"has no component matching type '{pdef.target_component_type}'."
                    )

            total_runs += len(values)

        if total_runs > self.max_total_runs:
            raise ValueError(
                f"Total requested simulation runs ({total_runs}) exceeds safety cap max_total_runs={self.max_total_runs}."
            )

    @staticmethod
    def _find_matching_components(arch_model: ArchitectureGraph, target_type: str) -> List[Any]:
        t = target_type.lower()
        if t == "service":
            return [c for c in arch_model.components if c.type.lower() in {"service", "monolith", "worker"} or c.category == "application"]
        if t == "database":
            return [c for c in arch_model.components if c.type.lower() in {"database", "db", "storage"} or c.category == "data"]
        if t == "cache":
            return [c for c in arch_model.components if c.type.lower() in {"cache", "redis", "memcached"} or c.category == "performance"]
        return [c for c in arch_model.components if c.type.lower() == t]

    @staticmethod
    def _extract_baseline_value(
        pdef: SupportedParameterDef,
        arch_model: ArchitectureGraph,
        req_dict: Dict[str, Any],
        cfg: SimulationRunConfig,
    ) -> float:
        if pdef.scope == "requirement":
            if pdef.target_key == "rps":
                return float(req_dict.get("rps") or req_dict.get("peak_rps") or pdef.default_baseline)
            if pdef.target_key == "read_write_ratio":
                val = req_dict.get("read_write_ratio")
                return float(val if val is not None else pdef.default_baseline)
            return float(req_dict.get(pdef.target_key, pdef.default_baseline))

        if pdef.scope == "config":
            return float(getattr(cfg, pdef.target_key))

        if pdef.scope == "component":
            assert pdef.target_component_type is not None
            matching = OATSensitivityAnalyzer._find_matching_components(arch_model, pdef.target_component_type)
            # Priority: specific comp.id override -> component's own type override -> target_component_type override -> defaults
            for c in matching:
                if c.id in cfg.component_overrides:
                    return float(getattr(cfg.component_overrides[c.id], pdef.target_key))
                c_type_key = c.type.lower()
                if c_type_key in cfg.component_overrides:
                    return float(getattr(cfg.component_overrides[c_type_key], pdef.target_key))
            tkey = pdef.target_component_type.lower()
            if tkey in cfg.component_overrides:
                return float(getattr(cfg.component_overrides[tkey], pdef.target_key))
            if matching:
                c_type_key = matching[0].type.lower()
                if c_type_key in DEFAULT_COMPONENT_PARAMS:
                    return float(getattr(DEFAULT_COMPONENT_PARAMS[c_type_key], pdef.target_key))
            if tkey in DEFAULT_COMPONENT_PARAMS:
                return float(getattr(DEFAULT_COMPONENT_PARAMS[tkey], pdef.target_key))
            return float(getattr(ComponentParamConfig(), pdef.target_key))

        if pdef.scope == "arch_component":
            assert pdef.target_component_type is not None
            matching = OATSensitivityAnalyzer._find_matching_components(arch_model, pdef.target_component_type)
            if not matching:
                return pdef.default_baseline
            return float(getattr(matching[0], pdef.target_key))

        return pdef.default_baseline

    @staticmethod
    def _apply_parameter_value(
        pdef: SupportedParameterDef,
        val: float,
        arch_model: ArchitectureGraph,
        req_dict: Dict[str, Any],
        cfg: SimulationRunConfig,
    ) -> Tuple[ArchitectureGraph, Dict[str, Any], SimulationRunConfig]:
        new_arch = arch_model.model_copy(deep=True)
        new_req = copy.deepcopy(req_dict)
        new_cfg = cfg.model_copy(deep=True)
        typed_val: Any = int(round(val)) if pdef.is_int else float(val)

        if pdef.scope == "requirement":
            new_req[pdef.target_key] = typed_val
            if pdef.target_key == "rps" and "peak_rps" in new_req and new_req["peak_rps"] is not None:
                # Keep peak_rps consistent if requirement had peak_rps
                new_req["peak_rps"] = max(float(new_req["peak_rps"]), float(typed_val))
        elif pdef.scope == "config":
            setattr(new_cfg, pdef.target_key, typed_val)
        elif pdef.scope == "component":
            assert pdef.target_component_type is not None
            tkey = pdef.target_component_type.lower()
            matching = OATSensitivityAnalyzer._find_matching_components(new_arch, tkey)
            for comp in matching:
                c_type_key = comp.type.lower()
                base_param = (
                    new_cfg.component_overrides.get(comp.id)
                    or new_cfg.component_overrides.get(c_type_key)
                    or new_cfg.component_overrides.get(tkey)
                    or DEFAULT_COMPONENT_PARAMS.get(c_type_key)
                    or DEFAULT_COMPONENT_PARAMS.get(tkey)
                    or ComponentParamConfig()
                )
                new_cfg.component_overrides[comp.id] = base_param.model_copy(
                    update={pdef.target_key: typed_val}
                )
        elif pdef.scope == "arch_component":
            assert pdef.target_component_type is not None
            for comp in OATSensitivityAnalyzer._find_matching_components(new_arch, pdef.target_component_type):
                setattr(comp, pdef.target_key, typed_val)
            new_arch = ArchitectureGraph.model_validate(new_arch.model_dump())

        return new_arch, new_req, new_cfg

    def analyze(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]],
        parameter_grid: Dict[str, Sequence[float]],
        config: Optional[SimulationRunConfig] = None,
        metrics: Optional[Sequence[str]] = None,
    ) -> SensitivityAnalysisReport:
        cfg = (config or SimulationRunConfig()).model_copy(deep=True)
        _, arch_model = ArchitectureGraphExtractor.to_networkx(architecture)
        req_dict = self.simulator._extract_req_dict(requirements)

        self._validate_parameter_grid(parameter_grid, arch_model)

        target_metrics = list(metrics) if metrics is not None else list(PHASE7_OUTPUT_METRICS)
        invalid_metrics = [m for m in target_metrics if m not in PHASE7_OUTPUT_METRICS]
        if invalid_metrics:
            raise ValueError(f"Unsupported output metrics requested: {invalid_metrics}. Valid: {PHASE7_OUTPUT_METRICS}")

        # 1. Run controlled baseline simulation
        baseline_result: SimulationResult = self.simulator.run(
            architecture=arch_model,
            requirements=req_dict,
            config=cfg,
        )

        param_results: List[ParameterSensitivityResult] = []
        calibration_notes: List[str] = []

        # 2. Run controlled OAT sweeps
        for param_name, values in parameter_grid.items():
            pdef = SUPPORTED_SENSITIVITY_PARAMETERS[param_name]
            baseline_val = self._extract_baseline_value(pdef, arch_model, req_dict, cfg)
            tested_vals = [int(round(v)) if pdef.is_int else float(v) for v in values]

            metric_points: Dict[str, List[MetricSensitivityPoint]] = {m: [] for m in target_metrics}
            max_abs_sens: Dict[str, Optional[float]] = {}
            max_abs_pct: Dict[str, Optional[float]] = {}

            for val in tested_vals:
                mod_arch, mod_req, mod_cfg = self._apply_parameter_value(pdef, float(val), arch_model, req_dict, cfg)
                changed_res = self.simulator.run(
                    architecture=mod_arch,
                    requirements=mod_req,
                    config=mod_cfg,
                )

                for m in target_metrics:
                    b_mean = float(baseline_result.metrics.get(m, 0.0))
                    c_mean = float(changed_res.metrics.get(m, 0.0))
                    u = changed_res.uncertainty.get(m)
                    c_std = float(u.std) if u else 0.0
                    c_low = float(u.ci_lower) if u else c_mean
                    c_high = float(u.ci_upper) if u else c_mean

                    abs_chg, pct_chg, pct_def, sens, sens_def, reason = compute_sensitivity_metrics(
                        baseline_output=b_mean,
                        changed_output=c_mean,
                        baseline_input=baseline_val,
                        changed_input=float(val),
                        zero_eps=self.zero_eps,
                    )

                    metric_points[m].append(
                        MetricSensitivityPoint(
                            parameter_value=float(val),
                            replication_count=changed_res.replications,
                            baseline_metric_mean=b_mean,
                            changed_metric_mean=c_mean,
                            changed_metric_std=c_std,
                            changed_ci_lower=c_low,
                            changed_ci_upper=c_high,
                            absolute_change=abs_chg,
                            percentage_change=pct_chg,
                            percentage_change_defined=pct_def,
                            sensitivity_coefficient=sens,
                            sensitivity_coefficient_defined=sens_def,
                            undefined_reason=reason,
                        )
                    )

            for m in target_metrics:
                sens_vals = [abs(p.sensitivity_coefficient) for p in metric_points[m] if p.sensitivity_coefficient is not None]
                pct_vals = [abs(p.percentage_change) for p in metric_points[m] if p.percentage_change is not None]
                max_abs_sens[m] = round(max(sens_vals), 4) if sens_vals else None
                max_abs_pct[m] = round(max(pct_vals), 4) if pct_vals else None

            interpretation = self._interpret_parameter(pdef, max_abs_sens, max_abs_pct)
            if any((v is not None and v >= 1.0) for v in max_abs_sens.values()):
                calibration_notes.append(
                    f"Parameter '{param_name}' exhibits high local sensitivity (|elasticity| >= 1.0) "
                    "on at least one KPI; prioritize calibrating this assumption with controlled experiments."
                )

            param_results.append(
                ParameterSensitivityResult(
                    parameter_name=param_name,
                    display_name=pdef.display_name,
                    scope=pdef.scope,
                    target_component=pdef.target_component_type,
                    unit=pdef.unit,
                    baseline_value=baseline_val,
                    tested_values=[float(v) for v in tested_vals],
                    replications=cfg.replications,
                    seed_strategy="sequential_offset (common random numbers across runs)",
                    metric_results=metric_points,
                    max_abs_sensitivity_by_metric=max_abs_sens,
                    max_abs_pct_change_by_metric=max_abs_pct,
                    interpretation=interpretation,
                    limitations=[
                        "One-at-a-Time (OAT) sensitivity varies one parameter while holding all others fixed and does not capture multi-parameter interactions.",
                        "Sensitivity coefficients reflect model behavior under ArchitectureSimulator v1.0.0 assumptions, not causal proof of real-world production behavior.",
                    ],
                )
            )

        # Rank parameters per key metric
        ranking: Dict[str, List[ParameterInfluenceRank]] = {}
        for m in ("p95", "p99", "throughput", "error_rate", "cpu"):
            if m not in target_metrics:
                continue
            ranked_items = [
                ParameterInfluenceRank(
                    parameter_name=pr.parameter_name,
                    target_metric=m,
                    max_abs_percentage_change=pr.max_abs_pct_change_by_metric.get(m),
                    max_abs_sensitivity_coefficient=pr.max_abs_sensitivity_by_metric.get(m),
                )
                for pr in param_results
            ]
            ranked_items.sort(
                key=lambda x: (
                    x.max_abs_sensitivity_coefficient if x.max_abs_sensitivity_coefficient is not None else -1.0,
                    x.max_abs_percentage_change if x.max_abs_percentage_change is not None else -1.0,
                ),
                reverse=True,
            )
            ranking[m] = ranked_items

        baseline_unc_dict = {
            k: {
                "mean": v.mean,
                "std": v.std,
                "ci_lower": v.ci_lower,
                "ci_upper": v.ci_upper,
                "min_val": v.min_val,
                "max_val": v.max_val,
            }
            for k, v in baseline_result.uncertainty.items()
        }

        if not calibration_notes:
            calibration_notes.append(
                "No tested parameter exceeded |sensitivity| >= 1.0 under the selected baseline; review absolute metric deltas against SLA margins."
            )

        return SensitivityAnalysisReport(
            report_id=f"sens_{arch_model.architecture_id}_{uuid.uuid4().hex[:8]}",
            architecture_id=arch_model.architecture_id,
            engine_version=self.simulator.ENGINE_VERSION,
            replications=cfg.replications,
            seed_strategy="sequential_offset (common random numbers)",
            base_seed=cfg.random_seed,
            baseline_config={
                "architecture_id": arch_model.architecture_id,
                "requirements": req_dict,
                "simulation_config": cfg.model_dump(mode="json"),
            },
            baseline_metrics=baseline_result.metrics,
            baseline_uncertainty=baseline_unc_dict,
            parameters_analyzed=list(parameter_grid.keys()),
            results=param_results,
            parameter_ranking=ranking,
            calibration_recommendations=calibration_notes,
            limitations=[
                "Local OAT method evaluates single-parameter perturbations around the chosen baseline.",
                "Non-linear queuing knees (saturation) make normalized sensitivity strongly dependent on baseline utilization.",
                "Sensitivity values are internal to the SimPy discrete-event model and require experimental validation.",
            ],
        )

    @staticmethod
    def _interpret_parameter(
        pdef: SupportedParameterDef,
        max_abs_sens: Dict[str, Optional[float]],
        max_abs_pct: Dict[str, Optional[float]],
    ) -> str:
        # Summarize strongest impacted metrics
        scored = [
            (m, max_abs_sens.get(m), max_abs_pct.get(m))
            for m in ("p95", "p99", "throughput", "error_rate", "cpu", "db_latency")
            if max_abs_pct.get(m) is not None
        ]
        if not scored:
            return f"Varying {pdef.display_name} produced undefined percentage changes due to zero baseline outputs."
        scored.sort(key=lambda x: x[2] if x[2] is not None else 0.0, reverse=True)
        top_m, top_s, top_p = scored[0]
        sens_str = f", max |sensitivity|={top_s:.2f}" if top_s is not None else ""
        return (
            f"Under controlled OAT perturbation of {pdef.display_name} ({pdef.unit}), "
            f"the largest relative response occurred on '{top_m}' (max |% change|={top_p:.2f}%{sens_str})."
        )

    @staticmethod
    def render_markdown(report: SensitivityAnalysisReport) -> str:
        lines = [
            f"# ADIP Phase 7 — Parameter Sensitivity Report (`{report.report_id}`)",
            "",
            f"- **Architecture ID:** `{report.architecture_id}`",
            f"- **Engine Version:** `{report.engine_version}`",
            f"- **Method:** `{report.method}`",
            f"- **Replications:** `{report.replications}` | **Base Seed:** `{report.base_seed}` (`{report.seed_strategy}`)",
            f"- **Generated At:** `{report.generated_at}`",
            "",
            "## Baseline Output Metrics",
            "",
            "| Metric | Mean | Std | 95% CI |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for k, mean_v in report.baseline_metrics.items():
            u = report.baseline_uncertainty.get(k, {})
            std_v = u.get("std", 0.0)
            ci_str = f"[{u.get('ci_lower', mean_v)}, {u.get('ci_upper', mean_v)}]"
            lines.append(f"| `{k}` | {mean_v} | {std_v} | {ci_str} |")

        lines.extend(["", "## Parameter Ranking (by p95 / p99 / throughput)", ""])
        for metric_name, ranks in report.parameter_ranking.items():
            lines.append(f"### Target Metric: `{metric_name}`")
            lines.append("")
            lines.append("| Rank | Parameter | Max |% Change| | Max |Sensitivity| |")
            lines.append("| :---: | :--- | :---: | :---: |")
            for idx, r in enumerate(ranks, start=1):
                pct_s = f"{r.max_abs_percentage_change:.2f}%" if r.max_abs_percentage_change is not None else "undefined"
                sen_s = f"{r.max_abs_sensitivity_coefficient:.4f}" if r.max_abs_sensitivity_coefficient is not None else "undefined"
                lines.append(f"| {idx} | `{r.parameter_name}` | {pct_s} | {sen_s} |")
            lines.append("")

        lines.extend(["## Detailed Per-Parameter Sweeps", ""])
        for pr in report.results:
            lines.append(f"### `{pr.parameter_name}` ({pr.display_name}, baseline={pr.baseline_value} {pr.unit})")
            lines.append(f"- **Interpretation:** {pr.interpretation}")
            lines.append("")
            lines.append("| Metric | Param Value | Baseline | Changed (Mean ± Std) | Abs Change | % Change | Sensitivity Coeff |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m in ("p50", "p95", "p99", "throughput", "error_rate", "cpu"):
                for pt in pr.metric_results.get(m, []):
                    pct_s = f"{pt.percentage_change:.2f}%" if pt.percentage_change_defined and pt.percentage_change is not None else "undefined"
                    sen_s = f"{pt.sensitivity_coefficient:.4f}" if pt.sensitivity_coefficient_defined and pt.sensitivity_coefficient is not None else "undefined"
                    lines.append(
                        f"| `{m}` | {pt.parameter_value} | {pt.baseline_metric_mean:.4f} | "
                        f"{pt.changed_metric_mean:.4f} ± {pt.changed_metric_std:.4f} | "
                        f"{pt.absolute_change:+.4f} | {pct_s} | {sen_s} |"
                    )
            lines.append("")

        lines.extend(["## Calibration Recommendations & Limitations", ""])
        for rec in report.calibration_recommendations:
            lines.append(f"- **Calibration:** {rec}")
        for lim in report.limitations:
            lines.append(f"- **Limitation:** {lim}")
        lines.append("")
        return "\n".join(lines)

    @classmethod
    def save_report(
        cls,
        report: SensitivityAnalysisReport,
        output_dir: str = "ml/data/validation/sensitivity",
    ) -> Tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{report.report_id}.json"
        md_path = out / f"{report.report_id}.md"
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(cls.render_markdown(report), encoding="utf-8")
        logger.info("Saved sensitivity report to %s and %s", json_path, md_path)
        return json_path, md_path
