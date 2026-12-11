import copy

from tests.conftest import REQUIREMENTS, graph_payload, new_project


def test_phase5_analyze_requirements_text_and_form(client, alice, bob):
    pid = new_project(client, alice)

    r_text = client.post(
        "/api/v1/requirements/analyze",
        json={
            "text": "An e-commerce app with 100k users, 500 RPS, 200 ms latency SLA and $5000/month budget",
            "project_id": pid,
        },
        headers=alice,
    )
    assert r_text.status_code == 200, r_text.text
    body = r_text.json()
    assert body["requirements"]["users"] == 100000
    assert body["requirements"]["rps"] == 500.0
    assert isinstance(body["missing_fields"], list)

    r_form = client.post(
        "/api/v1/requirements/analyze",
        json={"mode": "form", "form_data": {"domain": "fintech", "users": 50000, "rps": 250}},
        headers=alice,
    )
    assert r_form.status_code == 200, r_form.text
    assert r_form.json()["requirements"]["domain"] == "fintech"

    # Project isolation check
    assert (
        client.post(
            "/api/v1/requirements/analyze",
            json={"text": "100k users", "project_id": pid},
            headers=bob,
        ).status_code
        == 404
    )


def test_phase6_architecture_graph_validation(client, alice):
    pid = new_project(client, alice)
    valid = graph_payload(pid)

    r_ok = client.post("/api/v1/architectures/validate", json=valid, headers=alice)
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["is_valid"] is True

    # Isolated node should be rejected on validate and on save
    isolated = copy.deepcopy(valid)
    isolated["graph"]["nodes"].append({"id": "orphan", "type": "cache", "name": "Orphan Cache", "tech": "redis"})
    isolated["architecture"]["node_count"] = len(isolated["graph"]["nodes"])

    r_bad_val = client.post("/api/v1/architectures/validate", json=isolated, headers=alice)
    assert r_bad_val.status_code == 200
    assert r_bad_val.json()["is_valid"] is False
    assert r_bad_val.json()["isolated_nodes"] == ["orphan"]

    r_bad_save = client.post("/api/v1/architectures", json=isolated, headers=alice)
    assert r_bad_save.status_code == 422


def test_phase7_run_simulation(client, alice, bob):
    pid = new_project(client, alice)
    client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid}, headers=alice)
    arch_id = client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice).json()["id"]

    r = client.post(
        "/api/v1/simulation/run",
        json={
            "project_id": pid,
            "architecture_id": arch_id,
            "scenario_type": "steady",
            "duration_sec": 2.0,
            "replications": 2,
            "random_seed": 42,
        },
        headers=alice,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["is_simulated"] is True
    assert data["data_origin"] == "simulated"
    assert "p99" in data["metrics"]
    assert "bottleneck" in data

    # Another user cannot simulate Alice's project
    assert (
        client.post(
            "/api/v1/simulation/run",
            json={"project_id": pid, "architecture_id": arch_id, "duration_sec": 2.0, "replications": 1},
            headers=bob,
        ).status_code
        == 404
    )


def test_phase8_predictions(client, alice, bob):
    pid = new_project(client, alice)
    client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid}, headers=alice)
    arch_id = client.post("/api/v1/architectures", json=graph_payload(pid), headers=alice).json()["id"]

    r = client.post(
        "/api/v1/predictions",
        json={"project_id": pid, "architecture_id": arch_id},
        headers=alice,
    )
    if r.status_code == 503:
        # The API reports a clear unavailable state until Phase 8 champion artifacts are installed.
        assert "manifest.json" in r.json()["detail"]
    else:
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["architecture_id"] == arch_id
        assert data["feature_count"] == 31
        assert set(data["predictions"].keys()) == {
            "latency", "throughput", "cost", "cpu", "memory", "scalability", "reliability",
        }

    assert (
        client.post(
            "/api/v1/predictions",
            json={"project_id": pid, "architecture_id": arch_id},
            headers=bob,
        ).status_code
        == 404
    )
