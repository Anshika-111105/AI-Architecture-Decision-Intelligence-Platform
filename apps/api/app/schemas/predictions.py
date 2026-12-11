from typing import Literal

from pydantic import BaseModel, Field

ImpactKind = Literal[
    "increases_latency",
    "decreases_latency",
    "increases_cost",
    "decreases_cost",
]


class LatencyPrediction(BaseModel):
    p50_ms: float = Field(ge=0)
    p90_ms: float = Field(ge=0)
    p95_ms: float = Field(ge=0)
    p99_ms: float = Field(ge=0)


class ThroughputPrediction(BaseModel):
    predicted_rps: float = Field(ge=0)


class ResourcesPrediction(BaseModel):
    cpu_utilization_pct: float = Field(ge=0, le=100)
    memory_utilization_mb: float = Field(ge=0)


class CostPrediction(BaseModel):
    estimated_monthly_usd: float = Field(ge=0)


class ReliabilityPrediction(BaseModel):
    estimated_error_rate_pct: float = Field(ge=0, le=100)
    availability_score: float = Field(ge=0, le=100)


class ScalabilityPrediction(BaseModel):
    max_supported_rps: float = Field(ge=0)
    scalability_headroom_multiplier: float = Field(ge=0)


class PredictionMetrics(BaseModel):
    latency: LatencyPrediction
    throughput: ThroughputPrediction
    resources: ResourcesPrediction
    cost: CostPrediction
    reliability: ReliabilityPrediction
    scalability: ScalabilityPrediction


class SlaCompliance(BaseModel):
    meets_latency_sla: bool
    meets_budget_sla: bool
    latency_margin_ms: float
    budget_margin_usd: float


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    impact: ImpactKind


class ExplainabilitySummary(BaseModel):
    top_contributing_features: list[FeatureContribution]
    summary: str


class PredictionOut(BaseModel):
    """Mirrors packages/shared-schemas/prediction.schema.json."""

    architecture_id: str
    predictions: PredictionMetrics
    sla_compliance: SlaCompliance
    explainability: ExplainabilitySummary
