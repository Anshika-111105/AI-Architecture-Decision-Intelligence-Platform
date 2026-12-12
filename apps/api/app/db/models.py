"""Database tables (README section 26). Slice 1 covers users, projects, requirements,
architectures (+ nodes and edges) and the audit log. Later slices add workloads,
experiments, predictions, recommendations, explanations, datasets, model versions,
evaluation results, documents and document chunks."""
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="engineer")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    requirements: Mapped[list["Requirement"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    architectures: Mapped[list["Architecture"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class Requirement(Base):
    """Every submission is kept; the newest one is the current requirement set."""
    __tablename__ = "requirements"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Architecture(Base):
    __tablename__ = "architectures"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_architecture_project_name"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))  # the schema's architecture_id
    config: Mapped[dict] = mapped_column(JSON)  # the validated architecture.schema.json object
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    nodes: Mapped[list["ArchitectureNode"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    edges: Mapped[list["ArchitectureEdge"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class ArchitectureNode(Base):
    __tablename__ = "architecture_nodes"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    architecture_id: Mapped[str] = mapped_column(ForeignKey("architectures.id", ondelete="CASCADE"), index=True)
    node_key: Mapped[str] = mapped_column(String(80))  # the id used inside the drawn graph
    kind: Mapped[str] = mapped_column(String(30))
    name: Mapped[str] = mapped_column(String(120))
    tech: Mapped[str | None] = mapped_column(String(80), nullable=True)


class ArchitectureEdge(Base):
    __tablename__ = "architecture_edges"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    architecture_id: Mapped[str] = mapped_column(ForeignKey("architectures.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(80))
    target: Mapped[str] = mapped_column(String(80))
    communication: Mapped[str] = mapped_column(String(40), default="HTTP")


class ExperimentRun(Base):
    """Persist completed simulation runs for the Experiment History view."""
    __tablename__ = "experiment_runs"
    __table_args__ = (Index("ix_experiment_runs_project_started", "project_id", "started_at"),)
    id: Mapped[str] = mapped_column(String(160), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20), default="simulation")
    status: Mapped[str] = mapped_column(String(20), default="finished")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    params: Mapped[dict] = mapped_column(JSON)
    metrics: Mapped[dict] = mapped_column(JSON)
    data_origin: Mapped[str] = mapped_column(String(20), default="simulated")


class AuditLog(Base):
    """Append-only record of who did what. The API never updates or deletes rows here."""
    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_created", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(60))
    resource_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    outcome: Mapped[str] = mapped_column(String(20), default="success")
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
