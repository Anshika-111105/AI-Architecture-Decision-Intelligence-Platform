import copy

from tests.conftest import REQUIREMENTS, graph_payload, new_project


def test_save_and_read_latest_requirements(client, alice):
    pid = new_project(client, alice)
    assert client.get(f"/api/v1/requirements?project_id={pid}", headers=alice).status_code == 404
    r = client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid}, headers=alice)
    assert r.status_code == 201 and r.json()["users"] == 100000
    client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid, "users": 200000}, headers=alice)
    assert client.get(f"/api/v1/requirements?project_id={pid}", headers=alice).json()["users"] == 200000


def test_requirement_rules_match_the_frontend(client, alice):
    pid = new_project(client, alice)
    def post(**over):
        return client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid, **over}, headers=alice)
    assert post(peak_rps=100).status_code == 422          # peak below baseline
    assert post(concurrency=200000).status_code == 422    # concurrency above users
    assert post(availability_sla=85).status_code == 422
    assert post(read_write_ratio=1.5).status_code == 422
    assert post(domain="space_travel").status_code == 422
    assert post(users="many").status_code == 422
    assert post(surprise_field=1).status_code == 422      # unknown fields are refused
    assert post(traffic_growth=30, team_size=8).status_code == 201


def test_requirements_are_private_to_the_project_owner(client, alice, bob, viewer):
    pid = new_project(client, alice)
    body = {**REQUIREMENTS, "project_id": pid}
    assert client.post("/api/v1/requirements", json=body, headers=bob).status_code == 404
    assert client.post("/api/v1/requirements", json=body, headers=viewer).status_code == 403
    assert client.get(f"/api/v1/requirements?project_id={pid}", headers=bob).status_code == 404
    assert client.post("/api/v1/requirements", json=body).status_code == 401


def test_save_and_read_architecture_with_graph(client, alice):
    pid = new_project(client, alice)
    r = client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice)
    assert r.status_code == 201, r.text
    saved = r.json()
    assert len(saved["graph"]["nodes"]) == 4 and len(saved["graph"]["edges"]) == 3
    assert {n["id"] for n in saved["graph"]["nodes"]} == {"c", "s1", "s2", "db"}
    assert saved["architecture"]["architecture_pattern"] == "microservices"
    assert client.get(f"/api/v1/architectures/{saved['id']}", headers=alice).json()["id"] == saved["id"]
    assert len(client.get(f"/api/v1/architectures?project_id={pid}", headers=alice).json()) == 1


def test_architecture_graph_must_match_its_config(client, alice):
    pid = new_project(client, alice)
    def post(mutate):
        p = copy.deepcopy(graph_payload(pid))
        mutate(p)
        return client.post("/api/v1/architectures", json=p, headers=alice)
    assert post(lambda p: p["architecture"].update(node_count=9)).status_code == 422
    assert post(lambda p: p["architecture"].update(edge_count=0)).status_code == 422
    assert post(lambda p: p["architecture"].update(service_count=5)).status_code == 422
    assert post(lambda p: p["graph"]["edges"].append({"source": "c", "target": "nowhere"})).status_code == 422
    assert post(lambda p: p["graph"]["nodes"].append({"id": "c", "type": "client", "name": "dup"})).status_code == 422
    assert post(lambda p: p["graph"]["edges"].append({"source": "c", "target": "c"})).status_code == 422
    assert post(lambda p: p["architecture"].update(database="oracle")).status_code == 422
    assert post(lambda p: p["graph"]["nodes"][0].update(type="spaceship")).status_code == 422


def test_duplicate_architecture_name_in_one_project(client, alice):
    pid = new_project(client, alice)
    assert client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice).status_code == 201
    assert client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice).status_code == 409
    other = new_project(client, alice, "Second")
    assert client.post("/api/v1/architectures", json=graph_payload(other), headers=alice).status_code == 201


def test_architectures_are_private_and_cascade_on_project_delete(client, alice, bob):
    pid = new_project(client, alice)
    aid = client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice).json()["id"]
    assert client.get(f"/api/v1/architectures/{aid}", headers=bob).status_code == 404
    assert client.post("/api/v1/architectures", json=graph_payload(pid, "x"), headers=bob).status_code == 404
    client.delete(f"/api/v1/projects/{pid}", headers=alice)
    assert client.get(f"/api/v1/architectures/{aid}", headers=alice).status_code == 404
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session
    from app.db.models import ArchitectureEdge, ArchitectureNode
    from app.db.session import get_engine
    with Session(get_engine()) as db:
        assert db.scalar(select(func.count()).select_from(ArchitectureNode)) == 0
        assert db.scalar(select(func.count()).select_from(ArchitectureEdge)) == 0
