from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ml.src.simulation.architecture_simulator import DEFAULT_COMPONENT_PARAMS, ArchitectureSimulator
from ml.src.simulation.scenarios import SCENARIO_CATALOG
from ml.src.simulation.schemas import ComponentParamConfig, SimulationRunConfig
from ml.src.simulation.validation.schemas import (
    AssumptionSourceType,
    AssumptionsRegister,
    EvidenceStatus,
    SimulationAssumption,
    ValidationStatus,
)

logger = logging.getLogger("ADIP_SimulationAssumptions")


def _engine_limitations() -> List[str]:
    """Documented structural limitations observed in ArchitectureSimulator v1.0.0."""
    return [
        (
            "Network hop latency: ComponentParamConfig defines `network_hop_ms`, "
            "but ArchitectureSimulator._run_single_replication v1.0.0 currently uses a "
            "fixed `hop_ms = 1.5` ms per traversed hop."
        ),
        (
            "Memory utilization model: _run_single_replication computes memory % as "
            "`20.0 + (peak_in_flight / max(capacity, 1)) * 65.0`, which does not yet "
            "depend on Component.memory_limit or request_size/data_size."
        ),
        (
            "Unmodeled requirement fields in v1.0.0: `concurrency`, `request_size`, and "
            "`data_size` are part of Dataset C / NormalizedRequirement but are not "
            "currently consumed inside ArchitectureSimulator.run()."
        ),
        (
            "Auto-scaling asymmetry: Scale-out is modeled (up to max_replicas after "
            "scale_out_delay_sec), while scale-in / cool-down is not modeled within "
            "short interactive simulation windows."
        ),
        (
            "Failure model: Component failures are independent Bernoulli trials per "
            "request that immediately fail the request without retry storms, circuit "
            "breakers, or correlated multi-node outages."
        ),
        (
            "Experimental calibration status: Default component timings are "
            "benchmark-derived / assumed baselines and require controlled-experiment "
            "validation against ml/data/experiments/ before claiming real-world accuracy."
        ),
    ]


def build_default_assumptions_register(
    engine_version: str = ArchitectureSimulator.ENGINE_VERSION,
) -> AssumptionsRegister:
    """
    Constructs the canonical Phase 7 Simulation Assumptions Register directly
    from the live simulation engine defaults, scenarios, and modeling equations.
    """
    assumptions: List[SimulationAssumption] = []
    default_cfg = SimulationRunConfig()

    # 1. Request Arrival & Traffic Pattern Assumptions
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="arr_steady_poisson",
                component_name="request_arrivals",
                parameter_name="steady_interarrival_distribution",
                description="Inter-arrival times for steady traffic follow an exponential distribution (homogeneous Poisson process).",
                assumed_value_or_distribution="Exponential(mean = 1 / instant_rps), burstiness = 1.0",
                unit="seconds",
                source_of_assumption="ml/src/simulation/workload.py (WorkloadGenerator.sample_interarrival_sec) & scenarios.py",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.LITERATURE_INFORMED,
                limitations="Ignores temporal autocorrelation and client retry bursts.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(SCENARIO_CATALOG["steady"]["default_burstiness"]),
                min_valid_value=0.1,
                max_valid_value=10.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="arr_bursty_gamma",
                component_name="request_arrivals",
                parameter_name="bursty_interarrival_distribution",
                description="Non-steady scenarios (gradual_growth, traffic_spike, peak_hour, diurnal) modulate inter-arrivals with a Gamma distribution.",
                assumed_value_or_distribution=(
                    f"Gamma(shape = 1 / burstiness, scale = mean_ia / shape); "
                    f"burstiness in [1.1, {SCENARIO_CATALOG['traffic_spike']['default_burstiness']}]"
                ),
                unit="dimensionless burstiness factor",
                source_of_assumption="ml/src/simulation/scenarios.py (SCENARIO_CATALOG) & workload.py",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Burstiness constants (1.1 to 1.6) are modeling heuristics not yet fit to Alibaba/Locust trace inter-arrivals.",
                validation_status=ValidationStatus.UNVALIDATED,
                numeric_value=float(SCENARIO_CATALOG["traffic_spike"]["default_burstiness"]),
                min_valid_value=0.1,
                max_valid_value=10.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="arr_default_rps",
                component_name="request_arrivals",
                parameter_name="default_base_rps",
                description="Fallback request arrival rate when requirements omit `rps` and `peak_rps`.",
                assumed_value_or_distribution="200.0",
                unit="requests/sec (RPS)",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (ArchitectureSimulator.run)",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Only used when caller supplies no workload RPS; real evaluations must provide explicit RPS.",
                validation_status=ValidationStatus.UNVALIDATED,
                numeric_value=200.0,
                min_valid_value=0.1,
                max_valid_value=500000.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="arr_spike_window",
                component_name="request_arrivals",
                parameter_name="traffic_spike_window_and_multiplier",
                description="Sudden traffic spike applies spike_multiplier between 30% and 60% of the simulation duration.",
                assumed_value_or_distribution=f"spike_multiplier={default_cfg.spike_multiplier}x over [0.30*T, 0.60*T]",
                unit="multiplier / fraction of duration",
                source_of_assumption="ml/src/simulation/scenarios.py (build_scenario_profile) & schemas.py",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Step-function spike boundary assumes instantaneous ramp-up and ramp-down.",
                validation_status=ValidationStatus.UNVALIDATED,
                numeric_value=float(default_cfg.spike_multiplier),
                min_valid_value=1.0,
                max_valid_value=20.0,
                engine_version=engine_version,
            ),
        ]
    )

    # 2. Processing & Service-Time Distribution Assumptions
    default_param = ComponentParamConfig()
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="proc_service_time_dist",
                component_name="processing",
                parameter_name="service_time_distribution",
                description="Per-component service times are sampled from a Lognormal distribution parameterized by mean and CV.",
                assumed_value_or_distribution=f"Lognormal(mean=base_service_time_ms, cv={default_param.service_time_cv})",
                unit="milliseconds (ms)",
                source_of_assumption="ml/src/simulation/workload.py (WorkloadGenerator.sample_service_time_ms) & schemas.py",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.LITERATURE_INFORMED,
                limitations="Assumes independent identically distributed service times with fixed CV across load levels (no GC pauses or CPU throttling curvature).",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(default_param.service_time_cv),
                min_valid_value=0.0,
                max_valid_value=2.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="proc_capacity_formula",
                component_name="processing",
                parameter_name="effective_concurrency_capacity",
                description="SimPy Resource slot capacity per component derived from replicas, CPU limit, concurrency_per_cpu, and rate scaling.",
                assumed_value_or_distribution="max(1, round(replicas * cpu_limit * concurrency_per_cpu * capacity_scale))",
                unit="concurrent request slots",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (_ComponentRuntime.__init__)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Treats CPU sharing as fixed discrete concurrency slots rather than processor-sharing (M/G/1-PS) slowdown.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                engine_version=engine_version,
            ),
        ]
    )

    # 3. Component-Level Calibrated Baselines (Gateway, LB, Service, Monolith, Worker, Cache, DB, Broker)
    benchmark_components = {"api_gateway", "load_balancer", "service", "monolith", "worker", "cache", "database", "message_broker", "queue", "client"}
    for comp_name, p in DEFAULT_COMPONENT_PARAMS.items():
        src_type = AssumptionSourceType.BENCHMARK_DERIVED if comp_name in benchmark_components else AssumptionSourceType.CONFIGURED
        ev_status = EvidenceStatus.BENCHMARK_BACKED if comp_name in {"service", "database", "cache", "api_gateway"} else EvidenceStatus.HEURISTIC
        ev_refs = (
            ["ml/configs/data.yaml#zenodo_microservices", "ml/configs/data.yaml#techempower_frameworks", "ml/configs/data.yaml#ycsb_benchmarks"]
            if ev_status == EvidenceStatus.BENCHMARK_BACKED
            else []
        )

        assumptions.append(
            SimulationAssumption(
                assumption_id=f"comp_{comp_name}_service_time",
                component_name=comp_name,
                parameter_name="base_service_time_ms",
                description=f"Mean baseline processing time for '{comp_name}' component before queueing.",
                assumed_value_or_distribution=f"{p.base_service_time_ms}",
                unit="milliseconds (ms)",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (DEFAULT_COMPONENT_PARAMS)",
                source_type=src_type,
                confidence_or_evidence_status=ev_status,
                limitations="Baseline calibrated from public benchmark ranges; does not reflect application-specific business logic or cold starts without overrides.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(p.base_service_time_ms),
                min_valid_value=0.01,
                max_valid_value=10000.0,
                supporting_evidence_refs=ev_refs,
                engine_version=engine_version,
            )
        )
        assumptions.append(
            SimulationAssumption(
                assumption_id=f"comp_{comp_name}_concurrency_per_cpu",
                component_name=comp_name,
                parameter_name="concurrency_per_cpu",
                description=f"Effective concurrent execution slots per vCPU for '{comp_name}'.",
                assumed_value_or_distribution=f"{p.concurrency_per_cpu}",
                unit="slots/vCPU",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (DEFAULT_COMPONENT_PARAMS)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Depends heavily on thread-pool / async I/O runtime model (sync workers vs event-loop).",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(p.concurrency_per_cpu),
                min_valid_value=1.0,
                max_valid_value=500.0,
                engine_version=engine_version,
            )
        )
        assumptions.append(
            SimulationAssumption(
                assumption_id=f"comp_{comp_name}_failure_rate",
                component_name=comp_name,
                parameter_name="failure_rate",
                description=f"Per-request Bernoulli failure probability at '{comp_name}'.",
                assumed_value_or_distribution=f"Bernoulli(p={p.failure_rate})",
                unit="probability [0, 1]",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (DEFAULT_COMPONENT_PARAMS)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Static per-request probability; ignores load-induced timeout failures and correlated outages.",
                validation_status=ValidationStatus.UNVALIDATED,
                numeric_value=float(p.failure_rate),
                min_valid_value=0.0,
                max_valid_value=1.0,
                engine_version=engine_version,
            )
        )

    # 4. Database-Specific Assumptions
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="db_read_write_ratio_default",
                component_name="database",
                parameter_name="read_write_ratio",
                description="Fraction of incoming requests classified as read operations when requirements omit read_write_ratio.",
                assumed_value_or_distribution="0.80 (80% reads / 20% writes)",
                unit="ratio [0, 1]",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (ArchitectureSimulator.run) & workload.py",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.BENCHMARK_BACKED,
                limitations="Constant per-request Bernoulli split; ignores read-after-write transaction sessions.",
                validation_status=ValidationStatus.PARTIALLY_VALIDATED,
                numeric_value=0.80,
                min_valid_value=0.0,
                max_valid_value=1.0,
                supporting_evidence_refs=["ml/configs/data.yaml#ycsb_benchmarks"],
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="db_write_penalty_multiplier",
                component_name="database",
                parameter_name="write_service_time_multiplier",
                description="Database write operations incur a 1.4x service-time multiplier relative to reads to approximate lock/WAL overhead.",
                assumed_value_or_distribution="1.4 * base_service_time_ms for DATA category writes",
                unit="multiplier",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (process_component line 272)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Fixed 1.4x factor does not differentiate SQL ACID transactions vs NoSQL eventual writes or index contention.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=1.4,
                min_valid_value=1.0,
                max_valid_value=10.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="db_contention_model",
                component_name="database",
                parameter_name="contention_queue_model",
                description="Database contention is modeled as FCFS queueing on a finite SimPy Resource slot pool.",
                assumed_value_or_distribution="FCFS SimPy Resource(capacity = replicas * cpu_limit * 8 * capacity_scale)",
                unit="concurrent slots",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (_ComponentRuntime & process_component)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.LITERATURE_INFORMED,
                limitations="Models connection/CPU queueing only; omits row-level lock contention, deadlocks, and disk IOPS saturation.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                engine_version=engine_version,
            ),
        ]
    )

    # 5. Cache-Specific Assumptions
    cache_default = DEFAULT_COMPONENT_PARAMS["cache"]
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="cache_hit_rate_default",
                component_name="cache",
                parameter_name="cache_hit_rate",
                description="Probability that a read operation hits the cache when a cache component is present.",
                assumed_value_or_distribution=f"Bernoulli(p={cache_default.cache_hit_rate})",
                unit="ratio [0, 1]",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (DEFAULT_COMPONENT_PARAMS['cache'])",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Static hit probability independent of working-set size, TTL, eviction policy, or cache memory_limit.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(cache_default.cache_hit_rate),
                min_valid_value=0.0,
                max_valid_value=1.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="cache_db_bypass_rule",
                component_name="cache",
                parameter_name="database_requests_avoided_on_hit",
                description="Cache hits bypass downstream database execution; cache misses and all writes proceed to the database.",
                assumed_value_or_distribution="db_needed = False on read cache hit; True on miss or write",
                unit="boolean routing rule",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (handle_request lines 314-327)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.LITERATURE_INFORMED,
                limitations="Models look-aside read caching; write-behind caching and cache stampede synchronization are not modeled.",
                validation_status=ValidationStatus.UNVALIDATED,
                engine_version=engine_version,
            ),
        ]
    )

    # 6. Network Assumptions
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="net_hop_delay_distribution",
                component_name="network",
                parameter_name="network_hop_delay_ms",
                description="End-to-end network overhead is sampled once per completed request across traversed component hops.",
                assumed_value_or_distribution="Gamma(shape=4.0, scale=(max(hops, 1) * 1.5) / 4.0)",
                unit="milliseconds (ms)",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (line 353) & workload.py (sample_network_delay_ms)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations=(
                    "ArchitectureSimulator v1.0.0 hardcodes hop_ms=1.5 rather than reading ComponentParamConfig.network_hop_ms "
                    "or dependency bandwidth_mbps / request_size; failed requests exit before network timeout accounting."
                ),
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=1.5,
                min_valid_value=0.0,
                max_valid_value=1000.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="net_hop_counting",
                component_name="network",
                parameter_name="component_hop_count",
                description="Hops equal the count of sequential component stages visited (entry, app, cache, broker, db).",
                assumed_value_or_distribution="1 hop per visited stage (round-robin within tier)",
                unit="hops",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (handle_request lines 293-351)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Simplifies arbitrary ArchitectureGraph edges into tiered sequential stage hops; ignores fan-out parallel RPCs.",
                validation_status=ValidationStatus.UNVALIDATED,
                engine_version=engine_version,
            ),
        ]
    )

    # 7. Scaling & Resource Utilization & Rate Scaling Assumptions
    assumptions.extend(
        [
            SimulationAssumption(
                assumption_id="scale_autoscaling_policy",
                component_name="scaling",
                parameter_name="autoscaling_monitor_and_warmup",
                description="When scaling_enabled=True, utilization is polled every 2.0s; exceeding scale_up_threshold_util schedules +1 replica after scale_out_delay_sec.",
                assumed_value_or_distribution=(
                    f"poll=2.0s, threshold={default_param.scale_up_threshold_util}, "
                    f"delay={default_param.scale_out_delay_sec}s, max_replicas={default_param.max_replicas}"
                ),
                unit="seconds / ratio",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (autoscaler_monitor & perform_scale_out) & schemas.py",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="No scale-down cooldown, no horizontal pod autoscaler stabilization window, and no cold-start latency spike on first requests.",
                validation_status=ValidationStatus.UNVALIDATED,
                numeric_value=float(default_param.scale_up_threshold_util),
                min_valid_value=0.1,
                max_valid_value=1.0,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="res_memory_utilization_formula",
                component_name="resource_utilization",
                parameter_name="memory_utilization_pct",
                description="Component memory utilization is estimated from baseline runtime overhead plus peak concurrent in-flight ratio.",
                assumed_value_or_distribution="min(100.0, 20.0 + (peak_in_flight / max(capacity, 1)) * 65.0)",
                unit="percentage [0, 100]",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (_run_single_replication line 427)",
                source_type=AssumptionSourceType.ASSUMED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Does not incorporate component memory_limit (GB), payload size, or JVM/GC heap curves.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                engine_version=engine_version,
            ),
            SimulationAssumption(
                assumption_id="sim_high_rps_rate_scaling",
                component_name="rate_scaling",
                parameter_name="max_arrival_rate_cap_scaling",
                description="Peak RPS above max_arrival_rate_cap is downscaled proportionally with component concurrency capacity for interactive runtime speed.",
                assumed_value_or_distribution=f"scale_factor = peak_expected_rps / {default_cfg.max_arrival_rate_cap} when peak > cap",
                unit="requests/sec cap",
                source_of_assumption="ml/src/simulation/architecture_simulator.py (lines 128-132)",
                source_type=AssumptionSourceType.CONFIGURED,
                confidence_or_evidence_status=EvidenceStatus.HEURISTIC,
                limitations="Preserves mean utilization ratio, but integer rounding of scaled slot capacity (`max(1, round(raw_cap))`) can introduce discretization error at low slot counts.",
                validation_status=ValidationStatus.NEEDS_CALIBRATION,
                numeric_value=float(default_cfg.max_arrival_rate_cap),
                min_valid_value=10.0,
                max_valid_value=1000000.0,
                engine_version=engine_version,
            ),
        ]
    )

    counts_source = dict(Counter(a.source_type.value for a in assumptions))
    counts_status = dict(Counter(a.validation_status.value for a in assumptions))

    return AssumptionsRegister(
        register_version="1.0.0",
        engine_version=engine_version,
        assumptions=assumptions,
        counts_by_source_type=counts_source,
        counts_by_validation_status=counts_status,
        engine_limitations=_engine_limitations(),
    )


class AssumptionsRegistry:
    """Manages, validates, queries, and persists simulation assumptions."""

    def __init__(self, register: Optional[AssumptionsRegister] = None):
        self._register = register or build_default_assumptions_register()

    @property
    def register(self) -> AssumptionsRegister:
        return self._register

    def list_assumptions(
        self,
        component_name: Optional[str] = None,
        source_type: Optional[AssumptionSourceType] = None,
        validation_status: Optional[ValidationStatus] = None,
    ) -> List[SimulationAssumption]:
        items = self._register.assumptions
        if component_name is not None:
            items = [a for a in items if a.component_name == component_name]
        if source_type is not None:
            items = [a for a in items if a.source_type == source_type]
        if validation_status is not None:
            items = [a for a in items if a.validation_status == validation_status]
        return items

    def get_assumption(self, assumption_id: str) -> Optional[SimulationAssumption]:
        for item in self._register.assumptions:
            if item.assumption_id == assumption_id:
                return item
        return None

    def upsert_assumption(self, assumption: SimulationAssumption) -> None:
        """Adds or updates an assumption and recomputes summary counts."""
        existing_idx = next(
            (i for i, a in enumerate(self._register.assumptions) if a.assumption_id == assumption.assumption_id),
            None,
        )
        if existing_idx is not None:
            self._register.assumptions[existing_idx] = assumption
        else:
            self._register.assumptions.append(assumption)
        self._recompute_counts()

    def _recompute_counts(self) -> None:
        self._register.counts_by_source_type = dict(
            Counter(a.source_type.value for a in self._register.assumptions)
        )
        self._register.counts_by_validation_status = dict(
            Counter(a.validation_status.value for a in self._register.assumptions)
        )

    def validate_register(self) -> Tuple[bool, List[str]]:
        """
        Audits the register for completeness, duplicate IDs, required modeled subsystems,
        and strict evidence integrity (no ungrounded experimental validation claims).
        """
        issues: List[str] = []
        seen_ids: set[str] = set()
        for a in self._register.assumptions:
            if a.assumption_id in seen_ids:
                issues.append(f"Duplicate assumption_id '{a.assumption_id}'.")
            seen_ids.add(a.assumption_id)

            # Re-run model validation explicitly in case items were mutated
            try:
                SimulationAssumption.model_validate(a.model_dump())
            except Exception as exc:
                issues.append(f"Validation error in '{a.assumption_id}': {exc}")

        required_subsystems = {"request_arrivals", "processing", "database", "cache", "network", "scaling"}
        present_subsystems = {a.component_name for a in self._register.assumptions}
        missing_subsystems = sorted(required_subsystems - present_subsystems)
        if missing_subsystems:
            issues.append(f"Missing required modeled subsystems in register: {missing_subsystems}")

        return len(issues) == 0, issues

    def to_json(self) -> str:
        return self._register.model_dump_json(indent=2)

    def save(
        self,
        output_dir: str = "ml/data/validation/assumptions",
        filename: str = "assumptions_register.json",
    ) -> Tuple[Path, Path]:
        """Persists assumptions register as JSON and Markdown summary."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / filename
        md_path = out / f"{Path(filename).stem}.md"

        json_path.write_text(self.to_json(), encoding="utf-8")
        md_path.write_text(self.render_markdown(), encoding="utf-8")
        logger.info("Saved assumptions register to %s and %s", json_path, md_path)
        return json_path, md_path

    @classmethod
    def load(cls, path: str | Path) -> "AssumptionsRegistry":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        reg = AssumptionsRegister.model_validate(data)
        return cls(register=reg)

    def render_markdown(self) -> str:
        r = self._register
        lines = [
            "# ADIP Phase 7 — Simulation Assumptions Register",
            "",
            f"- **Register Version:** `{r.register_version}`",
            f"- **Simulation Engine Version:** `{r.engine_version}`",
            f"- **Generated At:** `{r.generated_at}`",
            f"- **Total Assumptions:** `{len(r.assumptions)}`",
            "",
            "## Summary by Source Type",
            "",
            "| Source Type | Count |",
            "| :--- | :---: |",
        ]
        for k, v in sorted(r.counts_by_source_type.items()):
            lines.append(f"| `{k}` | {v} |")

        lines.extend(
            [
                "",
                "## Summary by Validation Status",
                "",
                "| Validation Status | Count |",
                "| :--- | :---: |",
            ]
        )
        for k, v in sorted(r.counts_by_validation_status.items()):
            lines.append(f"| `{k}` | {v} |")

        lines.extend(
            [
                "",
                "## Registered Modeling Assumptions",
                "",
                "| ID | Component | Parameter | Value / Distribution | Unit | Source Type | Evidence Status | Validation Status |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for a in r.assumptions:
            lines.append(
                f"| `{a.assumption_id}` | `{a.component_name}` | `{a.parameter_name}` | "
                f"{a.assumed_value_or_distribution} | {a.unit} | `{a.source_type.value}` | "
                f"`{a.confidence_or_evidence_status.value}` | `{a.validation_status.value}` |"
            )

        lines.extend(["", "## Documented Engine Limitations", ""])
        for lim in r.engine_limitations:
            lines.append(f"- {lim}")
        lines.append("")
        return "\n".join(lines)
