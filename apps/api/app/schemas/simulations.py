from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SimulationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rps: float = Field(gt=0, le=1_000_000)
    concurrency: int = Field(gt=0, le=1_000_000)
    replica_count: int = Field(ge=1, le=256)
    cpu_limit: float = Field(gt=0, le=128)
    memory_limit: float = Field(gt=0, le=1024)
    service_time_ms: float = Field(default=20, gt=0, le=60_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    duration_seconds: int = Field(default=60, ge=1, le=3600)
    database: Literal["postgres", "mysql", "mongodb", "dynamodb", "cassandra", "redis_only", "none"] = "postgres"
    cache: Literal["none", "redis", "memcached", "hazelcast"] = "none"
    messaging: Literal["none", "kafka", "rabbitmq", "aws_sqs", "nats"] = "none"
    network_overhead_ms: float = Field(default=2, ge=0, le=1000)
    failure_rate_pct: float = Field(default=0, ge=0, le=50)
    autoscaling: bool = False
    max_replicas: int = Field(default=10, ge=1, le=256)


class SimulationOut(BaseModel):
    data_origin: Literal["simulated"] = "simulated"
    seed: int
    duration_seconds: int
    offered_rps: float
    capacity_rps: float
    completed_requests: int
    dropped_requests: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    cpu_utilization_pct: float
    memory_utilization_pct: float
    estimated_cost_per_hour_usd: float
    scaled_replica_count: int
    queue_wait_p95_ms: float
    effective_failure_rate_pct: float
    assumptions: list[str]
