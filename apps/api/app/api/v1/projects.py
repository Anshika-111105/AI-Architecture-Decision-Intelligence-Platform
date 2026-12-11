from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for, writer
from app.core.audit import audit
from app.db.models import Project, User
from app.db.session import get_db
from app.schemas.projects import ProjectIn, ProjectOut

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectIn, request: Request, user: User = Depends(writer), db: Session = Depends(get_db)):
    p = Project(owner_id=user.id, name=body.name, description=body.description)
    db.add(p)
    db.commit()
    audit(db, request, "project.create", user_id=user.id, resource_type="project", resource_id=p.id)
    return p


@router.get("", response_model=list[ProjectOut])
def list_projects(user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(Project).order_by(Project.created_at.desc())
    if user.role != "admin":
        q = q.where(Project.owner_id == user.id)
    return db.scalars(q).all()


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return project_for(db, user, project_id)


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str, request: Request, user: User = Depends(writer), db: Session = Depends(get_db)):
    p = project_for(db, user, project_id)
    db.delete(p)
    db.commit()
    audit(db, request, "project.delete", user_id=user.id, resource_type="project", resource_id=project_id)
