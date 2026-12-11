from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Criterion = Literal["latency", "cost", "scalability", "reliability"]

class WeightsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    latency: float = Field(ge=0, le=1_000_000)
    cost: float = Field(ge=0, le=1_000_000)
    scalability: float = Field(ge=0, le=1_000_000)
    reliability: float = Field(ge=0, le=1_000_000)
    @model_validator(mode="after")
    def positive_total(self):
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("At least one weight must be above 0")
        return self

class RecommendationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weights: WeightsIn

class RankedArchitecture(BaseModel):
    architecture_id: str
    rank: int
    closeness: float
    values: dict[Criterion, float | None]
    feasible: bool
    violations: list[str]

class RecommendationOut(BaseModel):
    method: Literal["topsis"] = "topsis"
    weights_used: WeightsIn
    excluded_criteria: list[Criterion]
    ranking: list[RankedArchitecture]
    recommended_id: str | None
    data_origin: Literal["simulated"] = "simulated"
