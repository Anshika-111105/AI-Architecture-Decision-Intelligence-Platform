"""persist simulation runs for experiment history

Revision ID: 0002
Revises: 0001
"""
from alembic import op
import sqlalchemy as sa


revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.String(length=160), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("params", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("data_origin", sa.String(length=20), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_experiment_runs_project_id"), "experiment_runs", ["project_id"], unique=False)
    op.create_index("ix_experiment_runs_project_started", "experiment_runs", ["project_id", "started_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_experiment_runs_project_started", table_name="experiment_runs")
    op.drop_index(op.f("ix_experiment_runs_project_id"), table_name="experiment_runs")
    op.drop_table("experiment_runs")
