from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NODE_KINDS = ("client", "api_gateway", "service", "cache", "database", "message_broker")


class ArchitectureConfig(BaseModel):
    """Mirrors packages/shared-schemas/architecture.schema.json."""
    model_config = ConfigDict(extra="forbid")
    architecture_id: str = Field(min_length=1, max_length=120)
    architecture_pattern: Literal["monolith", "modular_monolith", "microservices", "event_driven", "serverless"]
    architecture_style: Literal["layered", "hexagonal", "cqrs", "event_sourcing", "pipeline", "service_oriented"] | None = None
    service_count: int = Field(ge=1, le=200)
    database: Literal["postgres", "mysql", "mongodb", "dynamodb", "cassandra", "redis_only", "none"]
    cache: Literal["none", "redis", "memcached", "hazelcast"]
    messaging: Literal["none", "kafka", "rabbitmq", "aws_sqs", "nats"]
    api_style: Literal["rest", "graphql", "grpc", "websocket"]
    deployment: Literal["docker_compose", "kubernetes", "aws_ecs", "aws_lambda", "bare_metal_vm"]
    cloud: Literal["aws", "gcp", "azure", "on_premise"] | None = None
    replica_count: int = Field(ge=1, le=128)
    cpu_limit: float | None = Field(default=None, ge=0.25, le=4096)
    memory_limit: float | None = Field(default=None, ge=0.5, le=65536)
    node_count: int = Field(ge=1, le=1000)
    edge_count: int = Field(ge=0, le=10_000)


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80)
    type: Literal["client", "api_gateway", "service", "cache", "database", "message_broker"]
    name: str = Field(min_length=1, max_length=120)
    tech: str | None = Field(default=None, max_length=80)


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1, max_length=80)
    target: str = Field(min_length=1, max_length=80)
    communication: str = Field(default="HTTP", max_length=40)


class Graph(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nodes: list[GraphNode] = Field(min_length=1, max_length=1000)
    edges: list[GraphEdge] = Field(default_factory=list, max_length=10_000)


class ArchitectureIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(min_length=1, max_length=36)
    architecture: ArchitectureConfig
    graph: Graph

    @model_validator(mode="after")
    def _graph_matches_config(self) -> "ArchitectureIn":
        """The numbers in the config must agree with the drawn graph, so ML never sees contradictions."""
        ids = [n.id for n in self.graph.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("graph has duplicate node ids")
        known = set(ids)
        for e in self.graph.edges:
            if e.source not in known or e.target not in known:
                raise ValueError(f"edge {e.source} -> {e.target} refers to a node that does not exist")
            if e.source == e.target:
                raise ValueError(f"edge {e.source} -> {e.target} points to itself")
        a = self.architecture
        if a.node_count != len(self.graph.nodes):
            raise ValueError(f"node_count is {a.node_count} but the graph has {len(self.graph.nodes)} nodes")
        if a.edge_count != len(self.graph.edges):
            raise ValueError(f"edge_count is {a.edge_count} but the graph has {len(self.graph.edges)} edges")
        services = sum(1 for n in self.graph.nodes if n.type == "service")
        if a.service_count != services:
            raise ValueError(f"service_count is {a.service_count} but the graph has {services} service nodes")
        return self


class ArchitectureOut(BaseModel):
    id: str
    project_id: str
    architecture: dict
    graph: dict
    created_at: datetime
