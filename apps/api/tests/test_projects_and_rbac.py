from tests.conftest import new_project


def test_create_list_get_delete_project(client, alice):
    pid = new_project(client, alice)
    assert [p["id"] for p in client.get("/api/v1/projects", headers=alice).json()] == [pid]
    assert client.get(f"/api/v1/projects/{pid}", headers=alice).json()["name"] == "Demo Shop"
    assert client.delete(f"/api/v1/projects/{pid}", headers=alice).status_code == 204
    assert client.get(f"/api/v1/projects/{pid}", headers=alice).status_code == 404


def test_project_validation(client, alice):
    assert client.post("/api/v1/projects", json={"name": "   "}, headers=alice).status_code == 422
    assert client.post("/api/v1/projects", json={"name": "x" * 500}, headers=alice).status_code == 422
    assert client.post("/api/v1/projects", json={}, headers=alice).status_code == 422


def test_users_cannot_see_or_touch_each_others_projects(client, alice, bob):
    pid = new_project(client, alice)
    assert client.get("/api/v1/projects", headers=bob).json() == []
    # 404 rather than 403, so project ids cannot be probed
    assert client.get(f"/api/v1/projects/{pid}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/projects/{pid}", headers=bob).status_code == 404
    assert client.get(f"/api/v1/projects/{pid}", headers=alice).status_code == 200


def test_admin_can_see_everything(client, alice, admin):
    pid = new_project(client, alice)
    assert [p["id"] for p in client.get("/api/v1/projects", headers=admin).json()] == [pid]
    assert client.get(f"/api/v1/projects/{pid}", headers=admin).status_code == 200


def test_viewer_is_read_only(client, viewer):
    assert client.post("/api/v1/projects", json={"name": "nope"}, headers=viewer).status_code == 403
    assert client.get("/api/v1/projects", headers=viewer).status_code == 200


def test_denied_attempts_are_audited(client, viewer):
    from sqlalchemy.orm import Session
    from app.db.models import AuditLog
    from app.db.session import get_engine
    client.post("/api/v1/projects", json={"name": "nope"}, headers=viewer)
    with Session(get_engine()) as db:
        rows = db.query(AuditLog).filter_by(action="access.denied").all()
    assert len(rows) == 1 and rows[0].outcome == "denied" and rows[0].user_id is not None


def test_audit_trail_records_actions_without_secrets(client, alice):
    from sqlalchemy.orm import Session
    from app.db.models import AuditLog
    from app.db.session import get_engine
    pid = new_project(client, alice)
    client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "wrong-wrong-wrong"})
    with Session(get_engine()) as db:
        rows = db.query(AuditLog).order_by(AuditLog.id).all()
    actions = [(r.action, r.outcome) for r in rows]
    assert ("auth.login", "success") in actions and ("auth.login", "failure") in actions
    assert ("project.create", "success") in actions
    assert any(r.resource_id == pid for r in rows)
    assert all(r.request_id for r in rows)
    assert "wrong-wrong-wrong" not in str([r.detail for r in rows])


def test_security_headers_and_request_id(client):
    r = client.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-request-id"]
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"


def test_oversized_body_rejected(client, alice):
    r = client.post("/api/v1/projects", content=b"x" * 2_000_000, headers={**alice, "Content-Type": "application/json"})
    assert r.status_code == 413
