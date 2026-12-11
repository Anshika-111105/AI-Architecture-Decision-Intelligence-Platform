from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, project_for, writer
from app.core.audit import audit
from app.core.ml_bridge import validate_architecture_graph
from app.db.models import Architecture, ArchitectureEdge, ArchitectureNode, User
from app.db.session import get_db
from app.schemas.architectures import ArchitectureIn, ArchitectureOut

router = APIRouter(prefix="/architectures", tags=["architectures"])


def _out(a: Architecture) -> ArchitectureOut:
    graph = {
        "nodes": [{"id": n.node_key, "type": n.kind, "name": n.name, **({"tech": n.tech} if n.tech else {})} for n in a.nodes],
        "edges": [{"source": e.source, "target": e.target, "communication": e.communication} for e in a.edges],
    }
    return ArchitectureOut(id=a.id, project_id=a.project_id, architecture=a.config, graph=graph, created_at=a.created_at)


@router.post("/validate")
def validate_architecture(body: ArchitectureIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    project_for(db, user, body.project_id)
    return validate_architecture_graph(
        body.architecture.model_dump(exclude_none=True),
        [n.model_dump() for n in body.graph.nodes],
        [e.model_dump() for e in body.graph.edges],
        project_id=body.project_id,
    )


@router.post("", response_model=ArchitectureOut, status_code=201)
def save_architecture(body: ArchitectureIn, request: Request, user: User = Depends(writer), db: Session = Depends(get_db)):
    project_for(db, user, body.project_id)
    name = body.architecture.architecture_id
    if db.scalar(select(Architecture.id).where(Architecture.project_id == body.project_id, Architecture.name == name)):
        raise HTTPException(409, f"This project already has an architecture named '{name}'")

    validation = validate_architecture_graph(
        body.architecture.model_dump(exclude_none=True),
        [n.model_dump() for n in body.graph.nodes],
        [e.model_dump() for e in body.graph.edges],
        project_id=body.project_id,
    )
    if not validation["is_valid"]:
        raise HTTPException(422, {"detail": "Architecture graph validation failed", "errors": validation["errors"]})

    arch = Architecture(project_id=body.project_id, name=name, config=body.architecture.model_dump(exclude_none=True))
    arch.nodes = [ArchitectureNode(node_key=n.id, kind=n.type, name=n.name, tech=n.tech) for n in body.graph.nodes]
    arch.edges = [ArchitectureEdge(source=e.source, target=e.target, communication=e.communication) for e in body.graph.edges]
    db.add(arch)
    db.commit()
    audit(db, request, "architecture.save", user_id=user.id, resource_type="architecture", resource_id=arch.id)
    return _out(arch)


@router.get("", response_model=list[ArchitectureOut])
def list_architectures(project_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    project_for(db, user, project_id)
    rows = db.scalars(select(Architecture).where(Architecture.project_id == project_id).order_by(Architecture.created_at)).all()
    return [_out(a) for a in rows]


@router.get("/{architecture_id}", response_model=ArchitectureOut)
def get_architecture(architecture_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = db.get(Architecture, architecture_id)
    if a is None:
        raise HTTPException(404, "Architecture not found")
    project_for(db, user, a.project_id)  # same 404 if it belongs to someone else's project
    return _out(a)
