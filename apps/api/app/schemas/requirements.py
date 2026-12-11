from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Domain = Literal["e-commerce", "fintech", "social_network", "streaming", "iot", "healthcare", "saas"]


class RequirementsIn(BaseModel):
    """Mirrors packages/shared-schemas/requirements.schema.json and the frontend zod schema."""
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(min_length=1, max_length=36)
    domain: Domain
    users: int = Field(ge=1, le=10**10)
    concurrency: int = Field(ge=1, le=10**10)
    rps: float = Field(ge=0.1, le=10**8)
    peak_rps: float = Field(ge=0.1, le=10**8)
    data_size: float = Field(ge=0.01, le=10**9, description="GB")
    read_write_ratio: float = Field(ge=0, le=1)
    latency_sla: float = Field(ge=1, le=10**6, description="ms")
    availability_sla: float = Field(ge=90, le=100, description="percent")
    budget: float = Field(ge=10, le=10**9, description="USD per month")
    traffic_growth: float | None = Field(default=None, ge=0, le=10**6)
    team_size: int | None = Field(default=None, ge=1, le=10**6)

    @model_validator(mode="after")
    def _consistency(self) -> "RequirementsIn":
        if self.peak_rps < self.rps:
            raise ValueError("peak_rps cannot be lower than rps")
        if self.concurrency > self.users:
            raise ValueError("concurrency cannot exceed users")
        return self


class RequirementsOut(RequirementsIn):
    id: str
    created_at: datetime


class AnalyzeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=3, max_length=4000)
