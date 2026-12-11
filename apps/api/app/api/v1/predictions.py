from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.core.audit import audit
from app.core.ml_bridge import get_predictor, load_ml_inputs
from app.db.models import User
from app.db.session import get_db

router = APIRouter(prefix="/predictions", tags=["predictions"])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(min_length=1, max_length=36)
    architecture_id: str = Field(min_length=1, max_length=36)


@router.post("")
def predict_architecture(
    body: PredictionRequest,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    ml_arch, ml_reqs = load_ml_inputs(db, user, body.project_id, body.architecture_id)
    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc

    result = predictor.predict_architecture(architecture=ml_arch, requirements=ml_reqs)
    audit(db, request, "prediction.run", user_id=user.id, resource_type="architecture", resource_id=body.architecture_id)
    return {
        "project_id": body.project_id,
        "architecture_id": body.architecture_id,
        **result,
    }
