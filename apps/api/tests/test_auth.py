import jwt
import pytest

from app.core.config import Settings
from app.core.ratelimit import SlidingWindow
from app.core.security import create_access_token, hash_password, verify_password
from tests.conftest import PASSWORD, login, make_user


def test_register_login_me(client):
    r = client.post("/api/v1/auth/register", json={"email": "New@Example.com", "password": PASSWORD})
    assert r.status_code == 201
    body = r.json()
    assert body["email"] == "new@example.com" and body["role"] == "engineer"
    assert "password" not in body and "password_hash" not in body
    headers = login(client, "new@example.com")
    assert client.get("/api/v1/auth/me", headers=headers).json()["email"] == "new@example.com"


def test_cannot_self_assign_admin(client):
    r = client.post("/api/v1/auth/register", json={"email": "x@example.com", "password": PASSWORD, "role": "admin"})
    assert r.status_code == 201 and r.json()["role"] == "engineer"


def test_weak_and_duplicate_registrations_rejected(client):
    assert client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": "short"}).status_code == 422
    assert client.post("/api/v1/auth/register", json={"email": "not-an-email", "password": PASSWORD}).status_code == 422
    client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD})
    assert client.post("/api/v1/auth/register", json={"email": "A@example.com", "password": PASSWORD}).status_code == 409


def test_wrong_password_and_unknown_email_look_identical(client):
    make_user("real@example.com")
    wrong = client.post("/api/v1/auth/login", json={"email": "real@example.com", "password": "nope-nope-nope"})
    unknown = client.post("/api/v1/auth/login", json={"email": "ghost@example.com", "password": "nope-nope-nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_protected_routes_need_a_valid_token(client):
    assert client.get("/api/v1/projects").status_code == 401
    assert client.get("/api/v1/projects", headers={"Authorization": "Bearer garbage"}).status_code == 401
    assert client.get("/api/v1/auth/me").status_code == 401


def test_tampered_and_expired_tokens_rejected(client):
    make_user("t@example.com")
    good = create_access_token("whatever", "admin")
    tampered = good[:-3] + ("aaa" if not good.endswith("aaa") else "bbb")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401
    unsigned = jwt.encode({"sub": "x", "exp": 9999999999}, "", algorithm="none")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {unsigned}"}).status_code == 401
    expired = jwt.encode({"sub": "x", "exp": 1}, "k" * 40, algorithm="HS256")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_token_for_deleted_or_deactivated_user_is_rejected(client):
    from sqlalchemy.orm import Session
    from app.db.models import User
    from app.db.session import get_engine
    make_user("gone@example.com")
    headers = login(client, "gone@example.com")
    with Session(get_engine()) as db:
        u = db.query(User).filter_by(email="gone@example.com").one()
        u.is_active = False
        db.commit()
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 401


def test_password_hashing():
    h = hash_password("hunter2hunter2")
    assert "hunter2" not in h
    assert verify_password("hunter2hunter2", h) and not verify_password("other", h)
    assert hash_password("hunter2hunter2") != h  # random salt
    assert not verify_password("x", "not-a-hash")


def test_rate_limiter_window():
    w = SlidingWindow()
    assert all(w.check("k", 3) is None for _ in range(3))
    assert w.check("k", 3) is not None  # 4th within the window is refused
    assert w.check("other", 3) is None  # other keys are independent


def test_login_endpoint_is_rate_limited(client, monkeypatch):
    class S:
        rate_limit_auth_per_minute = 3
    monkeypatch.setattr("app.core.ratelimit.get_settings", lambda: S())
    codes = [client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "x"}).status_code for _ in range(5)]
    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]


def test_settings_refuse_unsafe_production_config():
    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(env="prod", secret_key=None)
    with pytest.raises(ValueError, match="at least"):
        Settings(env="prod", secret_key="short")
    with pytest.raises(ValueError, match="CORS"):
        Settings(env="prod", secret_key="k" * 40, cors_origins=["*"])
    assert Settings(env="prod", secret_key="k" * 40).auto_create_tables is False
