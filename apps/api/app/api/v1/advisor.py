from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for
from app.core.audit import audit
from app.db.models import Architecture, Requirement, User
from app.db.session import get_db
from app.schemas.advisor import AdvisorIn, AdvisorOut
from app.services.advisor import AdvisorUnavailable, AdvisorUpstreamError, advise_question

router = APIRouter(prefix="/advisor", tags=["advisor"])


def _load_project_context(db: Session, user: User, project_id: str) -> dict[str, Any]:
    project = project_for(db, user, project_id)
    latest_req = db.scalars(
        select(Requirement)
        .where(Requirement.project_id == project.id)
        .order_by(Requirement.created_at.desc())
        .limit(1)
    ).first()
    architectures = db.scalars(
        select(Architecture)
        .where(Architecture.project_id == project.id)
        .order_by(Architecture.created_at)
    ).all()
    return {
        "project_name": project.name,
        "latest_requirements": latest_req.data if latest_req else None,
        "saved_architectures": [a.config for a in architectures],
    }


@router.post("", response_model=AdvisorOut)
def ask_advisor(
    body: AdvisorIn,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Answer an architecture question grounded in ADIP evidence and optional project context."""
    project_context = _load_project_context(db, user, body.project_id) if body.project_id else None
    try:
        result = advise_question(body.question, project_context=project_context)
    except AdvisorUnavailable as e:
        raise HTTPException(503, str(e)) from None
    except AdvisorUpstreamError as e:
        raise HTTPException(502, str(e)) from None

    # Only log question length and outcome metadata, never the question text itself.
    audit(
        db,
        request,
        "advisor.ask",
        user_id=user.id,
        resource_type="project" if body.project_id else None,
        resource_id=body.project_id,
        detail={
            "chars": len(body.question),
            "grounded": result.grounded,
            "citations": len(result.citations),
            "model": result.model_version,
        },
    )
    return result
