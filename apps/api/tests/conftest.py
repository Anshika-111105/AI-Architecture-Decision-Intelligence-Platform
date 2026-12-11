import os

# Must be set before the app is imported. ADIP_TEST_DATABASE_URL lets the same tests run on PostgreSQL.
os.environ["ADIP_ENV"] = "test"
os.environ["ADIP_DATABASE_URL"] = os.environ.get("ADIP_TEST_DATABASE_URL", "sqlite:///./test_adip.db")
os.environ["ADIP_RATE_LIMIT_AUTH_PER_MINUTE"] = "1000"
os.environ.pop("ADIP_SECRET_KEY", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.ratelimit import auth_limiter  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import User  # noqa: E402
from app.db.session import get_engine  # noqa: E402
from app.main import app  # noqa: E402

PASSWORD = "a-long-test-passphrase"


@pytest.fixture
def client():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    auth_limiter.reset()
    with TestClient(app) as c:
        yield c


def make_user(email: str, role: str = "engineer") -> None:
    with Session(get_engine()) as db:
        db.add(User(email=email, password_hash=hash_password(PASSWORD), role=role))
        db.commit()


def login(client: TestClient, email: str) -> dict:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def alice(client):
    make_user("alice@example.com")
    return login(client, "alice@example.com")


@pytest.fixture
def bob(client):
    make_user("bob@example.com")
    return login(client, "bob@example.com")


@pytest.fixture
def admin(client):
    make_user("admin@example.com", "admin")
    return login(client, "admin@example.com")


@pytest.fixture
def viewer(client):
    make_user("viewer@example.com", "viewer")
    return login(client, "viewer@example.com")


REQUIREMENTS = {
    "domain": "e-commerce", "users": 100000, "concurrency": 5000, "rps": 500, "peak_rps": 2000,
    "data_size": 200, "read_write_ratio": 0.8, "latency_sla": 200, "availability_sla": 99.9, "budget": 5000,
}


def graph_payload(project_id: str, name: str = "shop-v1") -> dict:
    nodes = [
        {"id": "c", "type": "client", "name": "Web"},
        {"id": "s1", "type": "service", "name": "Orders"},
        {"id": "s2", "type": "service", "name": "Catalog"},
        {"id": "db", "type": "database", "name": "DB", "tech": "postgres"},
    ]
    edges = [
        {"source": "c", "target": "s1", "communication": "HTTP"},
        {"source": "s1", "target": "db", "communication": "SQL"},
        {"source": "s2", "target": "db", "communication": "SQL"},
    ]
    return {
        "project_id": project_id,
        "architecture": {
            "architecture_id": name, "architecture_pattern": "microservices", "service_count": 2, "database": "postgres",
            "cache": "none", "messaging": "none", "api_style": "rest", "deployment": "kubernetes", "replica_count": 3,
            "node_count": len(nodes), "edge_count": len(edges),
        },
        "graph": {"nodes": nodes, "edges": edges},
    }


def new_project(client, headers, name="Demo Shop") -> str:
    r = client.post("/api/v1/projects", json={"name": name}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()["id"]
