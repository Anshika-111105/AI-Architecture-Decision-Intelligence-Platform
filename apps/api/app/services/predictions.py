"""Analytical baseline predictor for saved architectures and project requirements.

Produces schema-compatible performance, resource, cost, SLA, and feature-contribution
estimates from the architecture's configuration, graph topology, and latest workload
requirements until trained ML inference models are integrated in ml/src/models/predict.py.
"""
from typing import Any

from app.db.models import Architecture
from app.schemas.predictions import (
    CostPrediction,
    ExplainabilitySummary,
    FeatureContribution,
    LatencyPrediction,
    PredictionMetrics,
    PredictionOut,
    ReliabilityPrediction,
    ResourcesPrediction,
    ScalabilityPrediction,
    SlaCompliance,
    ThroughputPrediction,
)

# Fallback workload used when a project has saved architectures before saving requirements.
_DEFAULT_REQUIREMENTS: dict[str, float] = {
    "rps": 500.0,
    "peak_rps": 1500.0,
    "concurrency": 500.0,
    "data_size": 50.0,
    "read_write_ratio": 0.8,
    "latency_sla": 200.0,
    "availability_sla": 99.9,
    "budget": 5000.0,
}

# Pattern modifiers: (base_latency_ms, rps_capacity_per_vcpu, base_cost_usd, tail_spread, base_avail)
_PATTERN_PROFILES: dict[str, tuple[float, float, float, float, float]] = {
    "monolith": (22.0, 220.0, 140.0, 1.85, 99.85),
    "modular_monolith": (20.0, 260.0, 175.0, 1.75, 99.90),
    "microservices": (28.0, 340.0, 320.0, 1.65, 99.95),
    "event_driven": (26.0, 380.0, 360.0, 1.70, 99.94),
    "serverless": (34.0, 420.0, 210.0, 2.30, 99.93),
}

_API_LATENCY_MS: dict[str, float] = {
    "grpc": -4.0,
    "rest": 0.0,
    "websocket": 2.0,
    "graphql": 6.0,
}

_DB_PROFILES: dict[str, tuple[float, float]] = {
    # (latency_ms, monthly_cost_usd)
    "none": (0.0, 0.0),
    "redis_only": (3.0, 140.0),
    "dynamodb": (8.0, 260.0),
    "mongodb": (12.0, 220.0),
    "postgres": (14.0, 240.0),
    "mysql": (14.0, 230.0),
    "cassandra": (11.0, 380.0),
}

_CACHE_PROFILES: dict[str, tuple[float, float, float]] = {
    # (read_hit_reduction, capacity_boost, monthly_cost_usd)
    "none": (0.0, 1.0, 0.0),
    "redis": (0.38, 1.35, 130.0),
    "memcached": (0.34, 1.30, 110.0),
    "hazelcast": (0.32, 1.28, 160.0),
}

_MESSAGING_PROFILES: dict[str, tuple[float, float, float]] = {
    # (async_latency_delta_ms, burst_capacity_boost, monthly_cost_usd)
    "none": (0.0, 1.0, 0.0),
    "nats": (3.0, 1.20, 90.0),
    "aws_sqs": (6.0, 1.22, 85.0),
    "rabbitmq": (5.0, 1.25, 130.0),
    "kafka": (7.0, 1.35, 240.0),
}

_DEPLOYMENT_COST_MULT: dict[str, float] = {
    "bare_metal_vm": 0.85,
    "docker_compose": 0.90,
    "aws_ecs": 1.10,
    "kubernetes": 1.22,
    "aws_lambda": 1.05,
}

_CLOUD_COST_MULT: dict[str, float] = {
    "on_premise": 0.80,
    "gcp": 0.98,
    "azure": 1.02,
    "aws": 1.05,
}


def _graph_stats(arch: Architecture) -> tuple[int, float]:
    """Return (async_edge_count, average_degree) from persisted graph edges/nodes."""
    node_count = max(len(arch.nodes) or int(arch.config.get("node_count", 1)), 1)
    edge_count = len(arch.edges) if arch.edges else int(arch.config.get("edge_count", 0))
    async_edges = sum(
        1 for e in arch.edges if str(e.communication).lower() in {"async", "kafka", "sqs", "event"}
    )
    return async_edges, edge_count / node_count


def predict_architecture(arch: Architecture, req_data: dict[str, Any] | None) -> PredictionOut:
    """Compute deterministic baseline predictions for one saved architecture."""
    cfg = arch.config or {}
    req = {**_DEFAULT_REQUIREMENTS, **(req_data or {})}

    pattern = str(cfg.get("architecture_pattern", "microservices"))
    service_count = max(int(cfg.get("service_count", 1)), 1)
    replica_count = max(int(cfg.get("replica_count", 1)), 1)
    cpu_limit = float(cfg.get("cpu_limit") or 2.0)
    memory_limit_gb = float(cfg.get("memory_limit") or 4.0)
    database = str(cfg.get("database", "postgres"))
    cache = str(cfg.get("cache", "none"))
    messaging = str(cfg.get("messaging", "none"))
    api_style = str(cfg.get("api_style", "rest"))
    deployment = str(cfg.get("deployment", "kubernetes"))
    cloud = str(cfg.get("cloud") or "aws")
    edge_count = int(cfg.get("edge_count", len(arch.edges)))

    target_rps = float(req["rps"])
    peak_rps = float(req["peak_rps"])
    concurrency = float(req["concurrency"])
    data_size_gb = float(req["data_size"])
    read_ratio = float(req["read_write_ratio"])
    latency_sla = float(req["latency_sla"])
    budget = float(req["budget"])

    base_lat, rps_per_vcpu, base_cost, tail_spread, base_avail = _PATTERN_PROFILES.get(
        pattern, _PATTERN_PROFILES["microservices"]
    )
    db_lat, db_cost = _DB_PROFILES.get(database, (14.0, 220.0))
    cache_hit_reduction, cache_boost, cache_cost = _CACHE_PROFILES.get(cache, (0.0, 1.0, 0.0))
    msg_lat, msg_boost, msg_cost = _MESSAGING_PROFILES.get(messaging, (0.0, 1.0, 0.0))
    api_lat = _API_LATENCY_MS.get(api_style, 0.0)
    async_edges, avg_degree = _graph_stats(arch)

    # Capacity scales with replicas, vCPU per replica, service distribution, and caching/messaging.
    effective_vcpus = replica_count * cpu_limit * (1.0 + 0.35 * min(service_count - 1, 12))
    max_supported_rps = round(
        effective_vcpus * rps_per_vcpu * cache_boost * msg_boost * (1.0 / (1.0 + 0.02 * max(avg_degree - 2.0, 0.0))),
        1,
    )
    max_supported_rps = max(max_supported_rps, 10.0)

    load_ratio = target_rps / max_supported_rps
    predicted_rps = round(min(target_rps, max_supported_rps * 0.98) if load_ratio > 0.98 else target_rps, 1)
    headroom = round(max_supported_rps / max(target_rps, 1.0), 2)

    # Latency: base + network hops + DB (reduced on reads by cache) + queueing pressure near saturation.
    hop_penalty = max(service_count - 1, 0) * 3.5 + max(edge_count - async_edges, 0) * 1.4
    effective_db_lat = db_lat * (1.0 - cache_hit_reduction * read_ratio) + (data_size_gb ** 0.15) * 1.2
    queue_penalty_ms = (load_ratio ** 2) * 85.0 + (max(load_ratio - 0.8, 0.0) * 260.0)
    concurrency_penalty_ms = (concurrency / max(replica_count * 250.0, 1.0)) * 2.5

    p50_ms = round(max(4.0, base_lat + api_lat + hop_penalty + effective_db_lat + msg_lat + queue_penalty_ms + concurrency_penalty_ms), 1)
    p90_ms = round(p50_ms * (1.42 + 0.25 * min(load_ratio, 1.5)), 1)
    p95_ms = round(max(p90_ms, p50_ms * (tail_spread + 0.35 * min(load_ratio, 1.5))), 1)
    p99_ms = round(max(p95_ms, p95_ms * (1.35 + 0.2 * min(load_ratio, 1.5))), 1)

    # Resource utilization bounded to valid schema ranges.
    cpu_pct = round(min(99.5, max(5.0, (load_ratio * 78.0) + (concurrency / max(effective_vcpus * 120.0, 1.0)) * 12.0)), 1)
    allocated_mem_mb = replica_count * memory_limit_gb * 1024.0
    working_mem_mb = (
        service_count * replica_count * 260.0
        + concurrency * 0.35
        + (380.0 if cache != "none" else 0.0)
        + min(data_size_gb * 3.0, 2048.0)
    )
    memory_mb = round(min(max(working_mem_mb, 128.0), max(allocated_mem_mb * 0.95, working_mem_mb)), 1)

    # Monthly infrastructure cost estimate (compute + managed data/cache/broker + traffic).
    deploy_mult = _DEPLOYMENT_COST_MULT.get(deployment, 1.0)
    cloud_mult = _CLOUD_COST_MULT.get(cloud, 1.0)
    compute_unit_cost = replica_count * (cpu_limit * 38.0 + memory_limit_gb * 9.0) * (1.0 + 0.22 * (service_count - 1))
    traffic_cost = (target_rps * 0.08) + (peak_rps * 0.02)
    monthly_cost = round((base_cost + compute_unit_cost + db_cost + cache_cost + msg_cost + traffic_cost) * deploy_mult * cloud_mult, 2)

    # Reliability degrades if saturated or lacking redundancy.
    saturation_err = max(0.0, (load_ratio - 0.65) * 4.5)
    redundancy_bonus = 0.08 if replica_count >= 2 else -0.35
    error_rate = round(min(100.0, max(0.02, 0.18 + saturation_err - (0.04 if replica_count >= 3 else 0.0))), 2)
    availability = round(min(99.99, max(90.0, base_avail + redundancy_bonus - saturation_err * 0.6)), 2)

    meets_latency = p95_ms <= latency_sla
    meets_budget = monthly_cost <= budget
    latency_margin = round(latency_sla - p95_ms, 2)
    budget_margin = round(budget - monthly_cost, 2)

    # Feature contributions explaining what pushed latency and cost relative to a simple baseline.
    contributions: list[FeatureContribution] = []
    if cache != "none":
        saved_ms = round(db_lat * cache_hit_reduction * read_ratio * tail_spread, 1)
        contributions.append(FeatureContribution(feature=f"cache={cache}", shap_value=-saved_ms, impact="decreases_latency"))
    else:
        contributions.append(FeatureContribution(feature="cache=none", shap_value=round(db_lat * 0.35, 1), impact="increases_latency"))

    if service_count > 1:
        hop_ms = round(hop_penalty * tail_spread, 1)
        contributions.append(FeatureContribution(feature=f"service_count={service_count}", shap_value=hop_ms, impact="increases_latency"))

    replica_cost = round(compute_unit_cost * deploy_mult * cloud_mult, 1)
    contributions.append(
        FeatureContribution(
            feature=f"replica_count={replica_count}",
            shap_value=replica_cost,
            impact="increases_cost" if replica_count > 1 else "decreases_cost",
        )
    )
    contributions.append(
        FeatureContribution(
            feature=f"rps={int(target_rps)}",
            shap_value=round(queue_penalty_ms * tail_spread, 1),
            impact="increases_latency",
        )
    )

    summary = (
        f"Analytical baseline estimate for {arch.name} ({pattern}, {replica_count} replicas, "
        f"{cache} cache) at {int(target_rps)} req/s — model-derived estimate, not measured production data."
    )

    return PredictionOut(
        architecture_id=arch.name,
        predictions=PredictionMetrics(
            latency=LatencyPrediction(p50_ms=p50_ms, p90_ms=p90_ms, p95_ms=p95_ms, p99_ms=p99_ms),
            throughput=ThroughputPrediction(predicted_rps=predicted_rps),
            resources=ResourcesPrediction(cpu_utilization_pct=cpu_pct, memory_utilization_mb=memory_mb),
            cost=CostPrediction(estimated_monthly_usd=monthly_cost),
            reliability=ReliabilityPrediction(estimated_error_rate_pct=error_rate, availability_score=availability),
            scalability=ScalabilityPrediction(max_supported_rps=max_supported_rps, scalability_headroom_multiplier=headroom),
        ),
        sla_compliance=SlaCompliance(
            meets_latency_sla=meets_latency,
            meets_budget_sla=meets_budget,
            latency_margin_ms=latency_margin,
            budget_margin_usd=budget_margin,
        ),
        explainability=ExplainabilitySummary(
            top_contributing_features=contributions[:4],
            summary=summary,
        ),
    )
