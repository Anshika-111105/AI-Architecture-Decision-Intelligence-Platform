"""Audit logging: one row per security-relevant action. Never put passwords, tokens or
full request bodies in `detail`."""
import logging

from fastapi import Request
from sqlalchemy.orm import Session

from app.db.models import AuditLog

log = logging.getLogger("adip.audit")


def audit(
    db: Session, request: Request, action: str, *, user_id: str | None = None,
    resource_type: str | None = None, resource_id: str | None = None,
    outcome: str = "success", detail: dict | None = None,
) -> None:
    row = AuditLog(
        user_id=user_id, action=action, resource_type=resource_type, resource_id=resource_id, outcome=outcome,
        ip=request.client.host if request.client else None,
        request_id=getattr(request.state, "request_id", None), detail=detail,
    )
    db.add(row)
    db.commit()
    log.info("audit action=%s outcome=%s user=%s resource=%s/%s", action, outcome, user_id, resource_type, resource_id)
