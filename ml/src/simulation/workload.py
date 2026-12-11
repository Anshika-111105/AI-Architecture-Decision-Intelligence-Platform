"""Reproducible queueing approximation for architecture workload exploration."""
import math
import random


def run_workload(*, rps: float, concurrency: int, replicas: int, cpu_limit: float,
                 memory_limit: float, service_time_ms: float, duration_seconds: int,
                 seed: int) -> dict:
    rng = random.Random(seed)
    per_replica_capacity = 1000.0 / service_time_ms * cpu_limit
    capacity = per_replica_capacity * replicas
    utilization = min(rps / capacity, 0.999)
    # M/M/1 approximation per effective parallel worker; capped near saturation.
    mean_ms = service_time_ms / max(1 - utilization, 0.01)
    samples = [rng.expovariate(1 / mean_ms) for _ in range(5000)]
    samples.sort()
    completed = min(round(rps * duration_seconds), round(capacity * duration_seconds))
    offered = round(rps * duration_seconds)
    return {
        "capacity_rps": capacity,
        "completed_requests": completed,
        "dropped_requests": max(offered - completed, 0),
        "p50_latency_ms": samples[round(.50 * (len(samples)-1))],
        "p95_latency_ms": samples[round(.95 * (len(samples)-1))],
        "p99_latency_ms": samples[round(.99 * (len(samples)-1))],
        "cpu_utilization_pct": min(utilization * 100, 100),
        "memory_utilization_pct": min(100, 35 + concurrency / max(replicas * memory_limit * 1000, 1) * 65),
    }
