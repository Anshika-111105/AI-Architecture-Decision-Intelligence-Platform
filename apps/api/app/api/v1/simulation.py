from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.core.audit import audit
from app.core.ml_bridge import get_simulator, load_ml_inputs
from app.db.models import ExperimentRun, User
from app.db.session import get_db
from ml.src.simulation.schemas import ScenarioType, SimulationRunConfig

router = APIRouter(prefix="/simulation", tags=["simulation"])


class SimulationRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(min_length=1, max_length=36)
    architecture_id: str = Field(min_length=1, max_length=36)
    scenario_type: ScenarioType = ScenarioType.STEADY
    duration_sec: float = Field(default=10.0, ge=1.0, le=300.0)
    replications: int = Field(default=3, ge=1, le=20)
    random_seed: int = Field(default=42, ge=0)
    spike_multiplier: float = Field(default=2.0, ge=1.0, le=20.0)
    growth_rate: float = Field(default=0.5, ge=0.0, le=10.0)


@router.post("/run")
def run_simulation(
    body: SimulationRunRequest,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    ml_arch, ml_reqs = load_ml_inputs(db, user, body.project_id, body.architecture_id)
    cfg = SimulationRunConfig(
        scenario_type=body.scenario_type,
        duration_sec=body.duration_sec,
        replications=body.replications,
        random_seed=body.random_seed,
        spike_multiplier=body.spike_multiplier,
        growth_rate=body.growth_rate,
    )
    result = get_simulator().run(architecture=ml_arch, requirements=ml_reqs, config=cfg)
    db.add(ExperimentRun(
        id=result.run_id,
        project_id=body.project_id,
        name=f"{result.scenario} — {result.architecture_id}",
        kind="simulation",
        status="finished",
        params={
            "project_id": body.project_id,
            "architecture_id": body.architecture_id,
            "scenario": body.scenario_type.value,
            "duration_sec": body.duration_sec,
            "replications": body.replications,
            "random_seed": body.random_seed,
            "spike_multiplier": body.spike_multiplier,
            "growth_rate": body.growth_rate,
        },
        metrics=result.metrics,
        data_origin="simulated",
    ))
    audit(db, request, "simulation.run", user_id=user.id, resource_type="architecture", resource_id=body.architecture_id)
    return result.model_dump()
