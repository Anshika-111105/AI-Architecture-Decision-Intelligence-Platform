from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from app.schemas.predictions import PredictionMetrics


class ScenarioIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rps: float = Field(gt=0, le=100_000_000)
    concurrency: int = Field(gt=0, le=10_000_000_000)
    data_size: float = Field(gt=0, le=1_000_000_000)
    read_write_ratio: float = Field(ge=0, le=1)
    replica_count: int = Field(ge=1, le=256)
    cpu_limit: float = Field(gt=0, le=128)
    memory_limit: float = Field(gt=0, le=1024)
    database: Literal["postgres", "mysql", "mongodb", "dynamodb", "cassandra", "redis_only", "none"]
    cache: Literal["none", "redis", "memcached", "hazelcast"]
    messaging: Literal["none", "kafka", "rabbitmq", "aws_sqs", "nats"]
    cloud: Literal["aws", "gcp", "azure", "on_premise"]


class WhatIfIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: ScenarioIn


class WhatIfOut(BaseModel):
    scenario: ScenarioIn
    predictions: PredictionMetrics
    data_origin: Literal["simulated"] = "simulated"
