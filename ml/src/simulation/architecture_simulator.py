import json
import uuid
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import simpy
import numpy as np
import pandas as pd
import networkx as nx

from ml.src.architecture.schemas import ArchitectureGraph, ComponentCategory
from ml.src.architecture.graph_extractor import ArchitectureGraphExtractor
from ml.src.requirements.schemas import NormalizedRequirement
from ml.src.simulation.schemas import (
    ScenarioType,
    ComponentParamConfig,
    SimulationRunConfig,
    ComponentUtilization,
    BottleneckSummary,
    ReplicationOutput,
    SimulationResult,
    MetricUncertainty,
)
from ml.src.simulation.workload import WorkloadGenerator, compute_uncertainty_summary
from ml.src.simulation.scenarios import build_scenario_profile

logger = logging.getLogger("ADIP_ArchitectureSimulator")


# Default calibrated component parameters (Phase 3/7 baseline)
DEFAULT_COMPONENT_PARAMS: Dict[str, ComponentParamConfig] = {
    "api_gateway": ComponentParamConfig(base_service_time_ms=2.5, concurrency_per_cpu=30, failure_rate=0.0001, network_hop_ms=1.0),
    "load_balancer": ComponentParamConfig(base_service_time_ms=1.5, concurrency_per_cpu=40, failure_rate=0.0001, network_hop_ms=0.8),
    "client": ComponentParamConfig(base_service_time_ms=0.5, concurrency_per_cpu=100, failure_rate=0.0, network_hop_ms=1.0),
    "service": ComponentParamConfig(base_service_time_ms=12.0, concurrency_per_cpu=12, failure_rate=0.0005, network_hop_ms=1.5),
    "monolith": ComponentParamConfig(base_service_time_ms=18.0, concurrency_per_cpu=10, failure_rate=0.0005, network_hop_ms=1.0),
    "worker": ComponentParamConfig(base_service_time_ms=20.0, concurrency_per_cpu=8, failure_rate=0.0008, network_hop_ms=1.5),
    "cache": ComponentParamConfig(base_service_time_ms=1.5, concurrency_per_cpu=50, failure_rate=0.0001, cache_hit_rate=0.80, network_hop_ms=0.8),
    "database": ComponentParamConfig(base_service_time_ms=15.0, concurrency_per_cpu=8, failure_rate=0.0003, network_hop_ms=1.5),
    "message_broker": ComponentParamConfig(base_service_time_ms=3.0, concurrency_per_cpu=35, failure_rate=0.0002, network_hop_ms=1.2),
    "queue": ComponentParamConfig(base_service_time_ms=3.0, concurrency_per_cpu=35, failure_rate=0.0002, network_hop_ms=1.2),
}


class _ComponentRuntime:
    """Internal SimPy runtime state for a single architecture component."""

    def __init__(
        self,
        comp_id: str,
        comp_type: str,
        category: str,
        replicas: int,
        cpu_limit: float,
        memory_limit: float,
        params: ComponentParamConfig,
        capacity_scale: float,
    ):
        self.comp_id = comp_id
        self.comp_type = comp_type
        self.category = category
        self.replicas_initial = replicas
        self.current_replicas = replicas
        self.cpu_limit = cpu_limit
        self.memory_limit = memory_limit
        self.params = params
        self.capacity_scale = capacity_scale

        # Effective concurrent request capacity (scaled if RPS was capped)
        raw_cap = replicas * cpu_limit * params.concurrency_per_cpu * capacity_scale
        self.initial_capacity = max(1, int(round(raw_cap)))
        self.max_capacity = max(self.initial_capacity, int(round(params.max_replicas * cpu_limit * params.concurrency_per_cpu * capacity_scale)))

        self.env: Optional[simpy.Environment] = None
        self.resource: Optional[simpy.Resource] = None

        # Telemetry accumulators
        self.busy_time_sec: float = 0.0
        self.wait_times_ms: List[float] = []
        self.queue_samples: List[int] = []
        self.requests_handled: int = 0
        self.errors: int = 0
        self.first_saturated_at_sec: Optional[float] = None
        self.active_in_flight: int = 0
        self.peak_in_flight: int = 0

    def bind_env(self, env: simpy.Environment) -> None:
        self.env = env
        self.resource = simpy.Resource(env, capacity=self.initial_capacity)


class ArchitectureSimulator:
   
    ENGINE_VERSION = "1.0.0"

    def __init__(self):
        logger.info(f"Initialized ArchitectureSimulator (v{self.ENGINE_VERSION}).")

    def run(
        self,
        architecture: Union[ArchitectureGraph, Dict[str, Any]],
        requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]] = None,
        config: Optional[SimulationRunConfig] = None,
    ) -> SimulationResult:
        """
        Executes multi-replication SimPy simulations for the given architecture and workload.
        Returns Dataset D metrics, SciPy 95% confidence intervals, and bottleneck summary.
        """
        cfg = config or SimulationRunConfig()
        G, arch_model = ArchitectureGraphExtractor.to_networkx(architecture)

        # Extract workload parameters from Phase 5 requirements or defaults
        req_dict = self._extract_req_dict(requirements)
        base_rps = float(req_dict.get("rps") or req_dict.get("peak_rps") or 200.0)
        read_write_ratio = float(req_dict.get("read_write_ratio") if req_dict.get("read_write_ratio") is not None else 0.80)

        # Build scenario profile
        rps_fn, burstiness, scenario_note = build_scenario_profile(
            scenario_type=cfg.scenario_type,
            base_rps=base_rps,
            duration_sec=cfg.duration_sec,
            spike_multiplier=cfg.spike_multiplier,
            growth_rate=cfg.growth_rate,
        )

        # Rate scaling for fast interactive execution when target RPS is very high
        peak_expected_rps = max(base_rps, base_rps * cfg.spike_multiplier if cfg.scenario_type in [ScenarioType.TRAFFIC_SPIKE, ScenarioType.PEAK_HOUR, ScenarioType.DIURNAL] else base_rps)
        scale_factor = 1.0
        if peak_expected_rps > cfg.max_arrival_rate_cap:
            scale_factor = peak_expected_rps / cfg.max_arrival_rate_cap

        assumptions = [
            scenario_note,
            f"Service times modeled with Lognormal distribution; arrivals with {'Poisson' if abs(burstiness - 1.0) < 1e-6 else 'Gamma-burst'} process.",
            f"Replications={cfg.replications}, BaseSeed={cfg.random_seed}, Duration={cfg.duration_sec}s.",
        ]
        if scale_factor > 1.0:
            assumptions.append(
                f"High traffic ({peak_expected_rps:.1f} peak RPS) scaled by factor {scale_factor:.2f}x with proportional capacity scaling for interactive discrete-event speed."
            )

        # Run independent replications
        rep_outputs: List[ReplicationOutput] = []
        last_comp_metrics: List[ComponentUtilization] = []
        first_sat_time: Optional[float] = None

        for i in range(cfg.replications):
            rep_seed = cfg.random_seed + i
            rep_out, comp_metrics, sat_t = self._run_single_replication(
                arch_model=arch_model,
                G=G,
                rps_fn=rps_fn,
                burstiness=burstiness,
                read_write_ratio=read_write_ratio,
                duration_sec=cfg.duration_sec,
                seed=rep_seed,
                rep_index=i,
                scale_factor=scale_factor,
                cfg=cfg,
            )
            rep_outputs.append(rep_out)
            last_comp_metrics = comp_metrics
            if sat_t is not None and (first_sat_time is None or sat_t < first_sat_time):
                first_sat_time = sat_t

        # Compute SciPy uncertainty summaries across replications
        metric_keys = [
            "p50", "p90", "p95", "p99",
            "throughput", "error_rate",
            "cpu", "memory",
            "db_latency", "cache_hit_rate", "network_latency",
        ]
        uncertainty: Dict[str, MetricUncertainty] = {}
        point_metrics: Dict[str, float] = {}

        for k in metric_keys:
            vals = [getattr(r, k) for r in rep_outputs]
            summary = compute_uncertainty_summary(vals)
            uncertainty[k] = summary
            point_metrics[k] = summary.mean

        # Identify primary bottleneck from component utilizations
        bottleneck = self._build_bottleneck_summary(last_comp_metrics, first_sat_time)

        run_id = f"sim_{arch_model.architecture_id}_{uuid.uuid4().hex[:8]}"

        return SimulationResult(
            run_id=run_id,
            architecture_id=arch_model.architecture_id,
            scenario=cfg.scenario_type.value,
            engine_version=self.ENGINE_VERSION,
            data_origin="simulated",
            is_simulated=True,
            seed=cfg.random_seed,
            replications=cfg.replications,
            duration_sec=cfg.duration_sec,
            target_rps=base_rps,
            scale_factor=round(scale_factor, 4),
            metrics=point_metrics,
            uncertainty=uncertainty,
            bottleneck=bottleneck,
            replication_runs=rep_outputs,
            assumptions=assumptions,
        )

    def _run_single_replication(
        self,
        arch_model: ArchitectureGraph,
        G: nx.DiGraph,
        rps_fn: Any,
        burstiness: float,
        read_write_ratio: float,
        duration_sec: float,
        seed: int,
        rep_index: int,
        scale_factor: float,
        cfg: SimulationRunConfig,
    ) -> Tuple[ReplicationOutput, List[ComponentUtilization], Optional[float]]:
        env = simpy.Environment()
        workload = WorkloadGenerator(seed=seed, read_write_ratio=read_write_ratio, burstiness=burstiness)
        capacity_scale = 1.0 / scale_factor

        # Build runtime component objects
        runtimes: Dict[str, _ComponentRuntime] = {}
        for comp in arch_model.components:
            params = self._resolve_component_params(comp.id, comp.type, cfg)
            rt = _ComponentRuntime(
                comp_id=comp.id,
                comp_type=comp.type,
                category=comp.category or ComponentCategory.APPLICATION.value,
                replicas=comp.replicas,
                cpu_limit=comp.cpu_limit,
                memory_limit=comp.memory_limit,
                params=params,
                capacity_scale=capacity_scale,
            )
            rt.bind_env(env)
            runtimes[comp.id] = rt

        # Derive graph-based routing groups
        entry_nodes, app_nodes, cache_nodes, db_nodes, broker_nodes = self._classify_nodes(arch_model, G)

        # Telemetry collectors for this replication
        latencies_ms: List[float] = []
        db_latencies_ms: List[float] = []
        net_latencies_ms: List[float] = []
        cache_hits = 0
        cache_lookups = 0
        total_requests = 0
        completed_requests = 0
        failed_requests = 0

        def process_component(rt: _ComponentRuntime, is_write: bool = False) -> simpy.events.Process:
            """Simulates queueing, capacity processing, and failure at one component."""
            arrive_t = env.now
            rt.queue_samples.append(len(rt.resource.queue))
            with rt.resource.request() as req:
                yield req
                wait_sec = env.now - arrive_t
                rt.wait_times_ms.append(wait_sec * 1000.0)

                # Track saturation timestamp if queue builds up or all slots busy
                if rt.resource.count >= rt.resource.capacity and rt.first_saturated_at_sec is None:
                    rt.first_saturated_at_sec = env.now

                rt.active_in_flight += 1
                if rt.active_in_flight > rt.peak_in_flight:
                    rt.peak_in_flight = rt.active_in_flight

                # Write operations on DB take slightly longer (1.4x)
                mean_ms = rt.params.base_service_time_ms * (1.4 if (is_write and rt.category == ComponentCategory.DATA.value) else 1.0)
                svc_ms = workload.sample_service_time_ms(mean_ms, cv=rt.params.service_time_cv)
                svc_sec = svc_ms / 1000.0

                yield env.timeout(svc_sec)
                rt.busy_time_sec += svc_sec
                rt.requests_handled += 1
                rt.active_in_flight -= 1

                if workload.sample_failure(rt.params.failure_rate):
                    rt.errors += 1
                    return False, svc_ms
                return True, svc_ms

        def handle_request(req_idx: int):
            nonlocal cache_hits, cache_lookups, completed_requests, failed_requests
            req_start = env.now
            hops = 0
            req_net_ms = 0.0
            is_read = workload.is_read_operation()

            # 1. Entry node (API Gateway / Load Balancer)
            if entry_nodes:
                gw_id = entry_nodes[req_idx % len(entry_nodes)]
                gw_rt = runtimes[gw_id]
                ok, _ = yield env.process(process_component(gw_rt))
                hops += 1
                if not ok:
                    failed_requests += 1
                    return

            # 2. Application Service node(s)
            if app_nodes:
                app_id = app_nodes[req_idx % len(app_nodes)]
                app_rt = runtimes[app_id]
                ok, _ = yield env.process(process_component(app_rt))
                hops += 1
                if not ok:
                    failed_requests += 1
                    return

            # 3. Cache check (only if cache present and operation is a read)
            db_needed = True
            if cache_nodes and is_read:
                cache_id = cache_nodes[0]
                cache_rt = runtimes[cache_id]
                ok, _ = yield env.process(process_component(cache_rt))
                hops += 1
                if not ok:
                    failed_requests += 1
                    return

                cache_lookups += 1
                if workload.sample_cache_hit(cache_rt.params.cache_hit_rate):
                    cache_hits += 1
                    db_needed = False

            # 4. Message Broker (async path for writes if broker exists)
            if not is_read and broker_nodes:
                brk_id = broker_nodes[0]
                brk_rt = runtimes[brk_id]
                ok, _ = yield env.process(process_component(brk_rt))
                hops += 1
                if not ok:
                    failed_requests += 1
                    return

            # 5. Database access (on cache miss or write operation)
            if db_needed and db_nodes:
                db_id = db_nodes[req_idx % len(db_nodes)]
                db_rt = runtimes[db_id]
                db_start = env.now
                ok, _ = yield env.process(process_component(db_rt, is_write=not is_read))
                db_elapsed_ms = (env.now - db_start) * 1000.0
                db_latencies_ms.append(db_elapsed_ms)
                hops += 1
                if not ok:
                    failed_requests += 1
                    return

            # 6. Network hop overhead across edges
            hop_ms = 1.5
            req_net_ms = workload.sample_network_delay_ms(max(hops, 1), hop_ms=hop_ms)
            if req_net_ms > 0:
                yield env.timeout(req_net_ms / 1000.0)
            net_latencies_ms.append(req_net_ms)

            total_ms = (env.now - req_start) * 1000.0
            latencies_ms.append(total_ms)
            completed_requests += 1

        def arrival_generator():
            nonlocal total_requests
            while env.now < duration_sec:
                instant_rps = rps_fn(env.now) / scale_factor
                ia = workload.sample_interarrival_sec(instant_rps)
                yield env.timeout(ia)
                if env.now >= duration_sec:
                    break
                total_requests += 1
                env.process(handle_request(total_requests))

        def autoscaler_monitor():
            """Checks utilization every 2 seconds and scales out if enabled (Table 7 - Scaling)."""
            check_interval = 2.0
            while env.now < duration_sec:
                yield env.timeout(check_interval)
                for rt in runtimes.values():
                    if not rt.params.scaling_enabled:
                        continue
                    if rt.current_replicas >= rt.params.max_replicas:
                        continue
                    elapsed = max(env.now, 0.1)
                    est_util = rt.busy_time_sec / (rt.resource.capacity * elapsed)
                    if est_util >= rt.params.scale_up_threshold_util:
                        # Schedule delayed scale-out
                        env.process(perform_scale_out(rt))

        def perform_scale_out(rt: _ComponentRuntime):
            yield env.timeout(rt.params.scale_out_delay_sec)
            if rt.current_replicas < rt.params.max_replicas:
                rt.current_replicas += 1
                added_slots = max(1, int(round(rt.cpu_limit * rt.params.concurrency_per_cpu * rt.capacity_scale)))
                new_cap = min(rt.max_capacity, rt.resource.capacity + added_slots)
                if new_cap > rt.resource.capacity:
                    # SimPy Resource capacity cannot be raised directly on active Resource safely without replacing,
                    # so we adjust _capacity attribute which SimPy checks on release/request.
                    rt.resource._capacity = new_cap

        env.process(arrival_generator())
        env.process(autoscaler_monitor())
        env.run(until=duration_sec)

        # Summarize percentiles & resource metrics
        if latencies_ms:
            arr_lat = np.asarray(latencies_ms, dtype=np.float64)
            p50, p90, p95, p99 = [float(np.percentile(arr_lat, q)) for q in (50, 90, 95, 99)]
        else:
            p50 = p90 = p95 = p99 = 0.0

        throughput = (completed_requests * scale_factor) / max(duration_sec, 1.0)
        error_rate = float(failed_requests) / float(max(total_requests, 1))
        db_lat = float(np.mean(db_latencies_ms)) if db_latencies_ms else 0.0
        net_lat = float(np.mean(net_latencies_ms)) if net_latencies_ms else 0.0
        hit_rate = float(cache_hits) / float(cache_lookups) if cache_lookups > 0 else 0.0

        comp_metrics: List[ComponentUtilization] = []
        cpu_utils: List[float] = []
        mem_utils: List[float] = []
        earliest_sat: Optional[float] = None

        for rt in runtimes.values():
            cap_sec = max(rt.resource.capacity * duration_sec, 1e-6)
            cpu_pct = min(100.0, (rt.busy_time_sec / cap_sec) * 100.0)
            # Memory model: 20% baseline OS/runtime + proportional active load
            mem_pct = min(100.0, 20.0 + (rt.peak_in_flight / max(rt.resource.capacity, 1)) * 65.0)
            avg_q = float(np.mean(rt.queue_samples)) if rt.queue_samples else 0.0
            avg_w = float(np.mean(rt.wait_times_ms)) if rt.wait_times_ms else 0.0
            is_sat = cpu_pct >= 85.0 or avg_q >= 2.0

            if is_sat and rt.first_saturated_at_sec is not None:
                if earliest_sat is None or rt.first_saturated_at_sec < earliest_sat:
                    earliest_sat = rt.first_saturated_at_sec

            cpu_utils.append(cpu_pct)
            mem_utils.append(mem_pct)
            comp_metrics.append(
                ComponentUtilization(
                    component_id=rt.comp_id,
                    component_type=rt.comp_type,
                    replicas_initial=rt.replicas_initial,
                    replicas_final=rt.current_replicas,
                    cpu_utilization_pct=round(cpu_pct, 2),
                    memory_utilization_pct=round(mem_pct, 2),
                    avg_queue_length=round(avg_q, 3),
                    avg_wait_ms=round(avg_w, 3),
                    requests_handled=int(round(rt.requests_handled * scale_factor)),
                    errors=int(round(rt.errors * scale_factor)),
                    saturated=is_sat,
                )
            )

        rep_out = ReplicationOutput(
            replication_index=rep_index,
            seed=seed,
            p50=round(p50, 3),
            p90=round(p90, 3),
            p95=round(p95, 3),
            p99=round(p99, 3),
            throughput=round(throughput, 2),
            error_rate=round(error_rate, 5),
            cpu=round(float(np.mean(cpu_utils)) if cpu_utils else 0.0, 2),
            memory=round(float(np.mean(mem_utils)) if mem_utils else 0.0, 2),
            db_latency=round(db_lat, 3),
            cache_hit_rate=round(hit_rate, 4),
            network_latency=round(net_lat, 3),
            total_requests=int(round(total_requests * scale_factor)),
            failed_requests=int(round(failed_requests * scale_factor)),
        )

        return rep_out, comp_metrics, earliest_sat


    @staticmethod
    def _extract_req_dict(requirements: Optional[Union[NormalizedRequirement, Dict[str, Any]]]) -> Dict[str, Any]:
        if requirements is None:
            return {}
        if isinstance(requirements, NormalizedRequirement):
            return requirements.model_dump()
        if isinstance(requirements, dict):
            return dict(requirements)
        return {}

    @staticmethod
    def _resolve_component_params(comp_id: str, comp_type: str, cfg: SimulationRunConfig) -> ComponentParamConfig:
        if comp_id in cfg.component_overrides:
            return cfg.component_overrides[comp_id]
        t_key = comp_type.lower()
        if t_key in cfg.component_overrides:
            return cfg.component_overrides[t_key]
        if t_key in DEFAULT_COMPONENT_PARAMS:
            return DEFAULT_COMPONENT_PARAMS[t_key]
        return ComponentParamConfig()

    @staticmethod
    def _classify_nodes(
        arch_model: ArchitectureGraph,
        G: nx.DiGraph,
    ) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
        entry_nodes, app_nodes, cache_nodes, db_nodes, broker_nodes = [], [], [], [], []
        for comp in arch_model.components:
            cat = (comp.category or "").lower()
            ctype = comp.type.lower()
            if cat == ComponentCategory.ENTRY.value or ctype in ["api_gateway", "load_balancer", "client"]:
                entry_nodes.append(comp.id)
            elif cat == ComponentCategory.PERFORMANCE.value or ctype in ["cache", "redis", "memcached"]:
                cache_nodes.append(comp.id)
            elif cat == ComponentCategory.DATA.value or ctype in ["database", "db", "storage"]:
                db_nodes.append(comp.id)
            elif cat == ComponentCategory.COMMUNICATION.value or ctype in ["message_broker", "broker", "queue"]:
                broker_nodes.append(comp.id)
            else:
                app_nodes.append(comp.id)
        return entry_nodes, app_nodes, cache_nodes, db_nodes, broker_nodes

    @staticmethod
    def _build_bottleneck_summary(
        comp_metrics: List[ComponentUtilization],
        first_sat_time: Optional[float],
    ) -> BottleneckSummary:
        if not comp_metrics:
            return BottleneckSummary()

        top = max(comp_metrics, key=lambda c: (c.cpu_utilization_pct, c.avg_queue_length))
        saturated_comps = [c for c in comp_metrics if c.saturated]

        if saturated_comps:
            reason = (
                f"Component '{top.component_id}' ({top.component_type}) saturated at "
                f"{top.cpu_utilization_pct:.1f}% CPU with avg queue length {top.avg_queue_length:.2f}."
            )
        else:
            reason = (
                f"No component reached critical saturation; highest utilization was "
                f"'{top.component_id}' ({top.component_type}) at {top.cpu_utilization_pct:.1f}% CPU."
            )

        return BottleneckSummary(
            primary_bottleneck_id=top.component_id,
            primary_bottleneck_type=top.component_type,
            saturation_reason=reason,
            max_utilization_pct=top.cpu_utilization_pct,
            first_saturated_at_sec=round(first_sat_time, 3) if first_sat_time is not None else None,
            component_metrics=comp_metrics,
        )

    @staticmethod
    def export_to_type_e_dataframe(result: SimulationResult) -> pd.DataFrame:
        """
        Converts replication outputs into a Dataset D / Type E labeled DataFrame
        ready for storage in data/simulation/ (strictly separated from real experiments).
        """
        rows = []
        for rep in result.replication_runs:
            row = rep.model_dump()
            row["run_id"] = result.run_id
            row["architecture_id"] = result.architecture_id
            row["scenario"] = result.scenario
            row["engine_version"] = result.engine_version
            row["data_origin"] = "simulated"
            row["is_simulated"] = True
            rows.append(row)
        return pd.DataFrame(rows)

    @classmethod
    def save_simulation_output(
        cls,
        result: SimulationResult,
        output_dir: str = "ml/data/simulation",
    ) -> Tuple[Path, Path]:
        """
        Saves structured JSON summary and Type E CSV rows under data/simulation/.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        json_file = out_path / f"{result.run_id}.json"
        csv_file = out_path / f"{result.run_id}_replications.csv"

        json_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        df = cls.export_to_type_e_dataframe(result)
        df.to_csv(csv_file, index=False)
        return json_file, csv_file
