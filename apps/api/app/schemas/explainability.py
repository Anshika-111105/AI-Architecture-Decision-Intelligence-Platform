from typing import Literal
from pydantic import BaseModel, Field

ExplainTarget = Literal["latency_p95_ms", "monthly_cost_usd"]

class ContributionOut(BaseModel):
    feature: str
    feature_value: str | float | int | bool | None = None
    shap_value: float

class ExplanationOut(BaseModel):
    architecture_id: str
    target: ExplainTarget
    base_value: float
    prediction: float
    contributions: list[ContributionOut]
    data_origin: Literal["simulated"] = "simulated"
    model_version: str = "analytical-baseline"
