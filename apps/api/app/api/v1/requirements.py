from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for, writer
from app.core.audit import audit
from app.core.ml_bridge import get_requirement_extractor
from app.db.models import Requirement, User
from app.db.session import get_db
from app.schemas.requirements import RequirementsIn, RequirementsOut

router = APIRouter(prefix="/requirements", tags=["requirements"])


class RequirementAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["text", "form"] = "text"
    text: str | None = None
    form_data: dict[str, Any] | None = None
    project_id: str | None = None


def _out(row: Requirement) -> RequirementsOut:
    return RequirementsOut(**row.data, id=row.id, created_at=row.created_at)


@router.post("/analyze")
def analyze_requirements(
    body: RequirementAnalyzeRequest,
    request: Request,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    if body.project_id:
        project_for(db, user, body.project_id)

    extractor = get_requirement_extractor()
    if body.mode == "form":
        if not body.form_data:
            raise HTTPException(422, "form_data is required when mode is 'form'")
        result = extractor.extract_from_form(body.form_data, project_id=body.project_id)
    else:
        if not body.text or not body.text.strip():
            raise HTTPException(422, "text is required when mode is 'text'")
        result = extractor.extract_from_text(body.text, project_id=body.project_id)

    audit(db, request, "requirements.analyze", user_id=user.id, resource_type="project", resource_id=body.project_id)
    return result.model_dump()


@router.post("", response_model=RequirementsOut, status_code=201)
def save_requirements(body: RequirementsIn, request: Request, user: User = Depends(writer), db: Session = Depends(get_db)):
    project_for(db, user, body.project_id)
    row = Requirement(project_id=body.project_id, data=body.model_dump())
    db.add(row)
    db.commit()
    audit(db, request, "requirements.save", user_id=user.id, resource_type="requirement", resource_id=row.id)
    return _out(row)


@router.get("", response_model=RequirementsOut)
def latest_requirements(project_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    project_for(db, user, project_id)
    row = db.scalars(
        select(Requirement).where(Requirement.project_id == project_id).order_by(Requirement.created_at.desc()).limit(1)
    ).first()
    if row is None:
        raise HTTPException(404, "No requirements saved for this project yet")
    return _out(row)
