from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for, writer
from app.core.audit import audit
from app.db.models import Requirement, User
from app.db.session import get_db
from app.schemas.requirements import AnalyzeIn, RequirementsIn, RequirementsOut
from app.services.analyzer import AnalyzerUnavailable, analyze_text

router = APIRouter(prefix="/requirements", tags=["requirements"])


def _out(row: Requirement) -> RequirementsOut:
    return RequirementsOut(**row.data, id=row.id, created_at=row.created_at)


@router.post("", response_model=RequirementsOut, status_code=201)
def save_requirements(body: RequirementsIn, request: Request, user: User = Depends(writer), db: Session = Depends(get_db)):
    project_for(db, user, body.project_id)
    row = Requirement(project_id=body.project_id, data=body.model_dump())
    db.add(row)
    db.commit()
    audit(db, request, "requirements.save", user_id=user.id, resource_type="requirement", resource_id=row.id)
    return _out(row)


@router.post("/analyze")
def analyze(body: AnalyzeIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Turns free text into a requirement draft. Nothing is saved; the user reviews it first.
    Fields the text did not mention come back null and are listed in `missing_fields`."""
    try:
        result = analyze_text(body.text)
    except AnalyzerUnavailable as e:
        raise HTTPException(503, str(e)) from None
    # Only the length is logged, not the text itself.
    audit(db, request, "requirements.analyze", user_id=user.id, detail={"chars": len(body.text)})
    return result


@router.get("", response_model=RequirementsOut)
def latest_requirements(project_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    project_for(db, user, project_id)
    row = db.scalars(
        select(Requirement).where(Requirement.project_id == project_id).order_by(Requirement.created_at.desc()).limit(1)
    ).first()
    if row is None:
        raise HTTPException(404, "No requirements saved for this project yet")
    return _out(row)
