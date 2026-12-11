import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.security import decode_access_token
from app.db.models import Project, User
from app.db.session import get_db

bearer = HTTPBearer(auto_error=False)
UNAUTHORIZED = HTTPException(401, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db),
) -> User:
    if creds is None:
        raise UNAUTHORIZED
    try:
        claims = decode_access_token(creds.credentials)
    except jwt.PyJWTError:
        raise UNAUTHORIZED from None
    user = db.get(User, claims["sub"])
    # Role comes from the database, not the token, so a demotion takes effect immediately.
    if user is None or not user.is_active:
        raise UNAUTHORIZED
    return user


def require_roles(*roles: str):
    def dep(request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)) -> User:
        if user.role not in roles:
            audit(db, request, "access.denied", user_id=user.id, outcome="denied",
                  detail={"path": request.url.path, "needs": list(roles)})
            raise HTTPException(403, "Your role is not allowed to do this")
        return user
    return dep


# Viewers can read; engineers and admins can change things.
writer = require_roles("admin", "engineer")


def project_for(db: Session, user: User, project_id: str) -> Project:
    """Returns the project if this user may see it. Others get 404, not 403, so ids cannot be probed."""
    project = db.get(Project, project_id)
    if project is None or (user.role != "admin" and project.owner_id != user.id):
        raise HTTPException(404, "Project not found")
    return project
