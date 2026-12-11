from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.core.audit import audit
from app.core.config import get_settings
from app.core.ratelimit import limit_auth
from app.core.security import DUMMY_HASH, create_access_token, hash_password, verify_password
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import Credentials, RegisterIn, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201, dependencies=[Depends(limit_auth)])
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    if not get_settings().allow_registration:
        raise HTTPException(403, "Registration is closed")
    if db.scalar(select(User).where(User.email == body.email)):
        audit(db, request, "auth.register", outcome="failure", detail={"reason": "email taken"})
        raise HTTPException(409, "That email is already registered")
    user = User(email=body.email, password_hash=hash_password(body.password), role="engineer")  # never self-assign admin
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two requests raced for the same email
        db.rollback()
        raise HTTPException(409, "That email is already registered") from None
    audit(db, request, "auth.register", user_id=user.id, resource_type="user", resource_id=user.id)
    return user


@router.post("/login", response_model=TokenOut, dependencies=[Depends(limit_auth)])
def login(body: Credentials, request: Request, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email))
    ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if not (user and ok and user.is_active):
        audit(db, request, "auth.login", user_id=user.id if user else None, outcome="failure")
        # Same message whether the email exists or not.
        raise HTTPException(401, "Invalid email or password")
    audit(db, request, "auth.login", user_id=user.id)
    return TokenOut(access_token=create_access_token(user.id, user.role))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user
