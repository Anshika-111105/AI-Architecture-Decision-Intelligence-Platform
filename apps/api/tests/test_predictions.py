import copy

from tests.conftest import REQUIREMENTS, graph_payload, new_project


def test_predictions_requires_auth(client):
    assert client.get("/api/v1/predictions").status_code == 401


def test_predictions_empty_when_no_projects_or_architectures(client, alice):
    assert client.get("/api/v1/predictions", headers=alice).json() == []
    pid = new_project(client, alice)
    assert client.get(f"/api/v1/predictions?project_id={pid}", headers=alice).json() == []


def test_predictions_respects_project_privacy_and_roles(client, alice, bob, admin, viewer):
    pid = new_project(client, alice)
    assert client.post("/api/v1/architectures", json=graph_payload(pid, "mono-v1"), headers=alice).status_code == 201

    # Bob cannot read Alice's project predictions.
    assert client.get(f"/api/v1/predictions?project_id={pid}", headers=bob).status_code == 404
    assert client.get("/api/v1/predictions", headers=bob).json() == []

    # Admin can inspect any project explicitly.
    r_admin = client.get(f"/api/v1/predictions?project_id={pid}", headers=admin)
    assert r_admin.status_code == 200
    assert len(r_admin.json()) == 1

    # Viewer without their own projects sees nothing when project_id is omitted.
    assert client.get("/api/v1/predictions", headers=viewer).json() == []


def test_predictions_reflect_requirements_and_architecture_tradeoffs(client, alice):
    pid = new_project(client, alice)
    assert client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid, "latency_sla": 120, "budget": 4000}, headers=alice).status_code == 201

    # 1. Monolith without cache, 1 replica.
    mono = copy.deepcopy(graph_payload(pid, "monolith-v1"))
    mono["architecture"].update(
        architecture_pattern="monolith",
        service_count=1,
        replica_count=1,
        cache="none",
        deployment="docker_compose",
    )
    mono["graph"]["nodes"] = [
        {"id": "c", "type": "client", "name": "Web"},
        {"id": "s1", "type": "service", "name": "App"},
        {"id": "db", "type": "database", "name": "DB", "tech": "postgres"},
    ]
    mono["graph"]["edges"] = [
        {"source": "c", "target": "s1", "communication": "HTTP"},
        {"source": "s1", "target": "db", "communication": "SQL"},
    ]
    mono["architecture"]["node_count"] = 3
    mono["architecture"]["edge_count"] = 2

    # 2. Microservices with Redis cache and more replicas.
    micro = copy.deepcopy(graph_payload(pid, "microservices-cached"))
    micro["architecture"].update(
        architecture_pattern="microservices",
        service_count=2,
        replica_count=4,
        cache="redis",
        deployment="kubernetes",
    )
    micro["graph"]["nodes"].append({"id": "cache", "type": "cache", "name": "Redis", "tech": "redis"})
    micro["graph"]["edges"].append({"source": "s1", "target": "cache", "communication": "TCP"})
    micro["architecture"]["node_count"] = len(micro["graph"]["nodes"])
    micro["architecture"]["edge_count"] = len(micro["graph"]["edges"])

    assert client.post("/api/v1/architectures", json=mono, headers=alice).status_code == 201
    assert client.post("/api/v1/architectures", json=micro, headers=alice).status_code == 201

    # Works both with explicit project_id and without it.
    res = client.get(f"/api/v1/predictions?project_id={pid}", headers=alice)
    assert res.status_code == 200, res.text
    items = res.json()
    assert [i["architecture_id"] for i in items] == ["monolith-v1", "microservices-cached"]
    assert client.get("/api/v1/predictions", headers=alice).json() == items

    by_id = {i["architecture_id"]: i for i in items}
    for item in items:
        lat = item["predictions"]["latency"]
        assert 0 <= lat["p50_ms"] <= lat["p90_ms"] <= lat["p95_ms"] <= lat["p99_ms"]
        assert 0 <= item["predictions"]["resources"]["cpu_utilization_pct"] <= 100
        assert item["predictions"]["cost"]["estimated_monthly_usd"] >= 0
        assert item["sla_compliance"]["meets_latency_sla"] == (lat["p95_ms"] <= 120)
        assert item["sla_compliance"]["meets_budget_sla"] == (item["predictions"]["cost"]["estimated_monthly_usd"] <= 4000)
        assert len(item["explainability"]["top_contributing_features"]) >= 1
        assert "not measured production data" in item["explainability"]["summary"]

    # Cached 4-replica microservices should support higher RPS and cost more than 1-replica monolith.
    assert (
        by_id["microservices-cached"]["predictions"]["scalability"]["max_supported_rps"]
        > by_id["monolith-v1"]["predictions"]["scalability"]["max_supported_rps"]
    )
    assert (
        by_id["microservices-cached"]["predictions"]["cost"]["estimated_monthly_usd"]
        > by_id["monolith-v1"]["predictions"]["cost"]["estimated_monthly_usd"]
    )
