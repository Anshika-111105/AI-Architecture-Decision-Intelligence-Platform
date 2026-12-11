"""Seeded queueing approximation used for exploratory simulation."""
import random


def run_workload(*, rps: float, concurrency: int, replicas: int, cpu_limit: float,
                 memory_limit: float, service_time_ms: float, duration_seconds: int,
                 seed: int, database: str = "postgres", cache: str = "none",
                 messaging: str = "none", network_overhead_ms: float = 2,
                 failure_rate_pct: float = 0, autoscaling: bool = False,
                 max_replicas: int = 10) -> dict:
    rng = random.Random(seed)
    db_latency = {"postgres": 8, "mysql": 8, "mongodb": 7, "dynamodb": 5,
                  "cassandra": 6, "redis_only": 2, "none": 0}[database]
    cache_hit = {"none": 0, "redis": .35, "memcached": .32, "hazelcast": .3}[cache]
    broker_latency = {"none": 0, "kafka": 5, "rabbitmq": 4, "aws_sqs": 7, "nats": 3}[messaging]
    service_time_ms = service_time_ms + network_overhead_ms + broker_latency + db_latency * (1-cache_hit)
    initial_capacity = (1000.0 / service_time_ms) * cpu_limit * replicas
    if autoscaling and rps > initial_capacity:
        replicas = min(max_replicas, max(replicas, int((rps / initial_capacity * replicas) + .999)))
    capacity = (1000.0 / service_time_ms) * cpu_limit * replicas
    utilization = min(rps / capacity, 0.999)
    mean_ms = service_time_ms / max(1 - utilization, 0.01) + network_overhead_ms + broker_latency
    samples = sorted(rng.expovariate(1 / mean_ms) for _ in range(5000))
    offered = round(rps * duration_seconds)
    return {
        "capacity_rps": capacity,
        "scaled_replica_count": replicas,
        "completed_requests": min(offered, round(capacity * duration_seconds)),
        "dropped_requests": max(offered - round(capacity * duration_seconds), 0),
        "p50_latency_ms": samples[2499], "p95_latency_ms": samples[4749],
        "p99_latency_ms": samples[4949],
        "cpu_utilization_pct": min(utilization * 100, 100),
        "memory_utilization_pct": min(100, 35 + concurrency / max(replicas * memory_limit * 1000, 1) * 65),
        "estimated_cost_per_hour_usd": replicas * (cpu_limit * 0.05 + memory_limit * 0.006) + (0.06 if cache != "none" else 0),
        "queue_wait_p95_ms": max(samples[4749] - service_time_ms, 0),
        "effective_failure_rate_pct": min(100, failure_rate_pct + (max(utilization-.85, 0) * 40)),
    }
