from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from app.api.deps import current_user
from app.api.v1.predictions import _resolve_project
from app.db.models import Architecture, Requirement, User
from app.db.session import get_db
from app.schemas.explainability import ExplainTarget, ExplanationOut, ContributionOut
from app.services.predictions import predict_architecture

router = APIRouter(prefix="/explanations", tags=["explanations"])

@router.get("", response_model=ExplanationOut)
def explain(
    architecture_id: str = Query(min_length=1, max_length=120),
    target: ExplainTarget = Query(),
    project_id: str | None = Query(default=None, min_length=1, max_length=36),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    # Keep the lookup scoped to the same project as the prediction list. Without
    # project_id, the latest project remains the fallback for older clients.
    project = _resolve_project(db, user, project_id)
    if project is None:
        raise HTTPException(404, "Architecture not found")
    arch = db.scalars(select(Architecture).where(Architecture.project_id == project.id, Architecture.name == architecture_id).options(selectinload(Architecture.nodes), selectinload(Architecture.edges))).first()
    if arch is None:
        raise HTTPException(404, "Architecture not found")
    req = db.scalars(select(Requirement).where(Requirement.project_id == project.id).order_by(Requirement.created_at.desc()).limit(1)).first()
    prediction = predict_architecture(arch, req.data if req else None)
    metrics = prediction.predictions
    value = metrics.latency.p95_ms if target == "latency_p95_ms" else metrics.cost.estimated_monthly_usd
    contributions = []
    for item in prediction.explainability.top_contributing_features:
        feature, _, raw = item.feature.partition("=")
        if target == "monthly_cost_usd" and feature != "replica_count":
            continue
        if target == "latency_p95_ms" and item.impact == "increases_cost":
            continue
        contributions.append(ContributionOut(feature=feature, feature_value=raw or None, shap_value=item.shap_value))
    return ExplanationOut(architecture_id=arch.name, target=target, base_value=value-sum(c.shap_value for c in contributions), prediction=value, contributions=contributions)
