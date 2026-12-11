import math
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from app.api.deps import current_user
from app.db.models import Architecture, Project, Requirement, User
from app.db.session import get_db
from app.schemas.recommendations import RecommendationIn, RecommendationOut, RankedArchitecture
from app.services.predictions import predict_architecture

router = APIRouter(prefix="/recommendations", tags=["recommendations"])
KEYS = ("latency", "cost", "scalability", "reliability")
LOWER = {"latency", "cost", "reliability"}

@router.post("", response_model=RecommendationOut)
def recommend(body: RecommendationIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    weights = body.weights.model_dump()
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    q = select(Project).order_by(Project.created_at.desc())
    if user.role != "admin": q = q.where(Project.owner_id == user.id)
    projects = db.scalars(q).all()
    project = next((p for p in projects if db.scalar(select(Architecture.id).where(Architecture.project_id == p.id).limit(1))), None)
    if project is None:
        return RecommendationOut(weights_used=weights, excluded_criteria=[], ranking=[], recommended_id=None)
    architectures = db.scalars(select(Architecture).where(Architecture.project_id == project.id).options(selectinload(Architecture.nodes), selectinload(Architecture.edges)).order_by(Architecture.created_at)).all()
    reqrow = db.scalars(select(Requirement).where(Requirement.project_id == project.id).order_by(Requirement.created_at.desc()).limit(1)).first()
    candidates = []
    for arch in architectures:
        pred = predict_architecture(arch, reqrow.data if reqrow else None)
        p = pred.predictions
        values = {"latency": p.latency.p95_ms, "cost": p.cost.estimated_monthly_usd, "scalability": p.scalability.scalability_headroom_multiplier, "reliability": p.reliability.estimated_error_rate_pct}
        violations = ([] if pred.sla_compliance.meets_latency_sla else ["Misses the latency SLA"]) + ([] if pred.sla_compliance.meets_budget_sla else ["Over budget"])
        candidates.append((arch.name, values, not violations, violations))
    excluded = []
    used = [k for k in KEYS if weights[k] > 0 and k not in excluded]
    matrix = [{k: 0.0 for k in used} for _ in candidates]
    for k in used:
        norm = math.sqrt(sum(c[1][k] ** 2 for c in candidates))
        for i,c in enumerate(candidates): matrix[i][k] = weights[k] * c[1][k] / norm if norm else 0.0
    ideal, anti = {}, {}
    for k in used:
        col = [row[k] for row in matrix]
        ideal[k] = min(col) if k in LOWER else max(col)
        anti[k] = max(col) if k in LOWER else min(col)
    result = []
    for i,c in enumerate(candidates):
        dp = math.sqrt(sum((matrix[i][k]-ideal[k])**2 for k in used))
        dm = math.sqrt(sum((matrix[i][k]-anti[k])**2 for k in used))
        result.append(RankedArchitecture(architecture_id=c[0], rank=0, closeness=dm/(dp+dm) if dp+dm else .5, values=c[1], feasible=c[2], violations=c[3]))
    result.sort(key=lambda r: (-r.closeness, r.architecture_id))
    for i,row in enumerate(result, 1): row.rank = i
    recommended = next((r.architecture_id for r in result if r.feasible), None)
    return RecommendationOut(weights_used=weights, excluded_criteria=[], ranking=result, recommended_id=recommended)
