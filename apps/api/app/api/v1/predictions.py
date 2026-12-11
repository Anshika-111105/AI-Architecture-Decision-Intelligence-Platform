from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import current_user, project_for
from app.db.models import Architecture, Project, Requirement, User
from app.db.session import get_db
from app.schemas.predictions import PredictionOut
from app.services.predictions import predict_architecture

router = APIRouter(prefix="/predictions", tags=["predictions"])


def _resolve_project(db: Session, user: User, project_id: str | None) -> Project | None:
    if project_id is not None:
        return project_for(db, user, project_id)

    # When project_id is omitted, pick the newest visible project that has saved architectures.
    q = select(Project).order_by(Project.created_at.desc())
    if user.role != "admin":
        q = q.where(Project.owner_id == user.id)
    projects = db.scalars(q).all()
    if not projects:
        return None
    for p in projects:
        has_arch = db.scalar(select(Architecture.id).where(Architecture.project_id == p.id).limit(1))
        if has_arch is not None:
            return p
    return projects[0]


@router.get("", response_model=list[PredictionOut])
def list_predictions(
    project_id: str | None = Query(default=None, min_length=1, max_length=36),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Return performance, cost, SLA, and explainability estimates for a project's architectures."""
    project = _resolve_project(db, user, project_id)
    if project is None:
        return []

    architectures = db.scalars(
        select(Architecture)
        .where(Architecture.project_id == project.id)
        .options(selectinload(Architecture.nodes), selectinload(Architecture.edges))
        .order_by(Architecture.created_at)
    ).all()
    if not architectures:
        return []

    latest_req = db.scalars(
        select(Requirement)
        .where(Requirement.project_id == project.id)
        .order_by(Requirement.created_at.desc())
        .limit(1)
    ).first()
    req_data = latest_req.data if latest_req else None

    return [predict_architecture(arch, req_data) for arch in architectures]
