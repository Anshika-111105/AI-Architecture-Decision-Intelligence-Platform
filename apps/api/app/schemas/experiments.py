from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class ExperimentRunOut(BaseModel):
    run_id: str
    name: str
    kind: Literal["training", "simulation", "benchmark"]
    status: Literal["finished", "running", "failed"]
    started_at: datetime
    params: dict[str, str | int | float | bool]
    metrics: dict[str, float]
    data_origin: Literal["observed", "benchmark", "experimental", "simulated", "synthetic"]
