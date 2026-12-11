from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class ScenarioType(str, Enum):
    """Predefined workload scenarios (Phase 7 Table 7)."""
    STEADY = "steady"
    GRADUAL_GROWTH = "gradual_growth"
    TRAFFIC_SPIKE = "traffic_spike"
    PEAK_HOUR = "peak_hour"
    DIURNAL = "diurnal"


class ComponentParamConfig(BaseModel):
    """
    Calibrated performance & reliability parameters for a component type or ID
    (Phase 7 Table 8: Benchmark data & controlled experiment calibration).
    """
    base_service_time_ms: float = Field(default=12.0, gt=0.0, description="Mean processing time per request (ms)")
    service_time_cv: float = Field(default=0.35, ge=0.0, le=2.0, description="Coefficient of variation for lognormal service time")
    concurrency_per_cpu: int = Field(default=8, ge=1, description="Effective concurrent request slots per vCPU")
    failure_rate: float = Field(default=0.0005, ge=0.0, le=1.0, description="Probability of component failure per request")
    cache_hit_rate: float = Field(default=0.80, ge=0.0, le=1.0, description="Cache hit ratio for cache components")
    network_hop_ms: float = Field(default=1.5, ge=0.0, description="Network latency per hop between components (ms)")
    scaling_enabled: bool = Field(default=False, description="Whether auto-scaling is enabled on this component")
    max_replicas: int = Field(default=10, ge=1, description="Maximum replicas allowed during auto-scaling")
    scale_up_threshold_util: float = Field(default=0.75, gt=0.1, le=1.0, description="Utilization threshold triggering scale-out")
    scale_out_delay_sec: float = Field(default=5.0, ge=0.0, description="Warmup delay before new replica handles traffic (sec)")


class SimulationRunConfig(BaseModel):
    """User or default configuration for a simulation run (Phase 7 Table 8 & 9)."""
    duration_sec: float = Field(default=30.0, ge=1.0, le=3600.0, description="Simulated time window in seconds")
    replications: int = Field(default=5, ge=1, le=50, description="Number of independent random seed replications")
    random_seed: int = Field(default=42, ge=0, description="Base random seed for reproducibility")
    scenario_type: ScenarioType = Field(default=ScenarioType.STEADY, description="Traffic pattern scenario")
    spike_multiplier: float = Field(default=2.5, ge=1.0, le=20.0, description="Peak RPS multiplier for spike/peak scenarios")
    growth_rate: float = Field(default=0.5, ge=0.0, le=5.0, description="Fractional traffic growth over duration")
    max_arrival_rate_cap: float = Field(default=2500.0, ge=10.0, description="Simulation event-rate scaling cap for fast interactive runs")
    component_overrides: Dict[str, ComponentParamConfig] = Field(
        default_factory=dict,
        description="Optional per-component-id or per-type parameter overrides",
    )


class MetricUncertainty(BaseModel):
    """Statistical uncertainty summary across replications (SciPy t-interval)."""
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    min_val: float
    max_val: float


class ComponentUtilization(BaseModel):
    """Per-component resource utilization and queueing telemetry."""
    component_id: str
    component_type: str
    replicas_initial: int
    replicas_final: int
    cpu_utilization_pct: float
    memory_utilization_pct: float
    avg_queue_length: float
    avg_wait_ms: float
    requests_handled: int
    errors: int
    saturated: bool = False


class BottleneckSummary(BaseModel):
    """Identifies which component saturated first and why (Section 6.2)."""
    primary_bottleneck_id: Optional[str] = None
    primary_bottleneck_type: Optional[str] = None
    saturation_reason: str = "No component reached saturation."
    max_utilization_pct: float = 0.0
    first_saturated_at_sec: Optional[float] = None
    component_metrics: List[ComponentUtilization] = Field(default_factory=list)


class ReplicationOutput(BaseModel):
    """
    Single simulation replication output aligned with Dataset D — Performance (Section 6.2).
    """
    replication_index: int
    seed: int
    p50: float = Field(description="Median end-to-end latency (ms)")
    p90: float = Field(description="90th percentile latency (ms)")
    p95: float = Field(description="95th percentile latency (ms)")
    p99: float = Field(description="99th percentile latency (ms)")
    throughput: float = Field(description="Completed requests per second (RPS)")
    error_rate: float = Field(description="Fraction of failed requests [0.0, 1.0]")
    cpu: float = Field(description="Mean system CPU utilization (%)")
    memory: float = Field(description="Mean system memory utilization (%)")
    db_latency: float = Field(description="Mean database operation latency (ms)")
    cache_hit_rate: float = Field(description="Observed simulated cache hit rate [0.0, 1.0]")
    network_latency: float = Field(description="Mean network hop overhead per request (ms)")
    total_requests: int
    failed_requests: int


class SimulationResult(BaseModel):
    """
    Complete Phase 7 Simulation Engine output contract (Table 9 & Section 10).
    Explicitly tagged as simulated (Type E) with uncertainty ranges and seed lineage.
    """
    run_id: str
    architecture_id: str
    scenario: str
    engine_version: str = "1.0.0"
    data_origin: str = Field(default="simulated", description="Phase 3/4 Type E origin tag — never mixed silently with real data")
    is_simulated: bool = True
    seed: int
    replications: int
    duration_sec: float
    target_rps: float
    scale_factor: float = Field(default=1.0, description="Scaling factor if high RPS was downscaled for discrete-event speed")

    # Point estimates (mean across replications) matching Dataset D
    metrics: Dict[str, float]
    # Uncertainty ranges across replications (mean, std, 95% CI, min, max)
    uncertainty: Dict[str, MetricUncertainty]
    # Bottleneck diagnostics
    bottleneck: BottleneckSummary
    # Per-replication trace
    replication_runs: List[ReplicationOutput] = Field(default_factory=list)
    # Documented modeling assumptions
    assumptions: List[str] = Field(default_factory=list)
