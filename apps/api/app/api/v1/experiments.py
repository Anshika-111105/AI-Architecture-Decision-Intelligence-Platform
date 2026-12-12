from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for
from app.db.models import ExperimentRun, Project, User
from app.db.session import get_db
from app.schemas.experiments import ExperimentRunOut

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentRunOut])
def list_experiment_runs(
    project_id: str | None = Query(default=None, min_length=1, max_length=36),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    query = select(ExperimentRun).join(Project, Project.id == ExperimentRun.project_id)
    if project_id is not None:
        project_for(db, user, project_id)
        query = query.where(ExperimentRun.project_id == project_id)
    elif user.role != "admin":
        query = query.where(Project.owner_id == user.id)
    rows = db.scalars(query.order_by(ExperimentRun.started_at.desc())).all()
    return [
        ExperimentRunOut(
            run_id=row.id,
            name=row.name,
            kind=row.kind,
            status=row.status,
            started_at=row.started_at,
            params=row.params,
            metrics=row.metrics,
            data_origin=row.data_origin,
        )
        for row in rows
    ]
