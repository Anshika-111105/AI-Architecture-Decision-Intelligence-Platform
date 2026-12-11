from tests.conftest import login, make_user, new_project, graph_payload


def test_simulation_requires_auth_and_is_reproducible(client):
    payload = {"rps": 100, "concurrency": 100, "replica_count": 3,
               "cpu_limit": 2, "memory_limit": 4, "seed": 7, "duration_seconds": 10}
    assert client.post("/api/v1/simulations/run", json=payload).status_code == 401
    make_user("simulator@example.com")
    headers = login(client, "simulator@example.com")
    first = client.post("/api/v1/simulations/run", json=payload, headers=headers)
    second = client.post("/api/v1/simulations/run", json=payload, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json() == second.json()
    assert first.json()["data_origin"] == "simulated"
    assert first.json()["dropped_requests"] == 0
    invalid = client.post("/api/v1/simulations/run", json={**payload, "replica_count": 0}, headers=headers)
    assert invalid.status_code == 422


def test_what_if_requires_auth_and_returns_scenario_estimates(client):
    payload = {"scenario": {"rps": 5000, "concurrency": 5000, "data_size": 200,
        "read_write_ratio": 0.8, "replica_count": 3, "cpu_limit": 2,
        "memory_limit": 4, "database": "postgres", "cache": "redis",
        "messaging": "kafka", "cloud": "aws"}}
    assert client.post("/api/v1/what-if", json=payload).status_code == 401
    make_user("whatif@example.com")
    headers = login(client, "whatif@example.com")
    response = client.post("/api/v1/what-if", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["scenario"] == payload["scenario"]
    assert body["data_origin"] == "simulated"
    assert body["predictions"]["latency"]["p95_ms"] > 0
    invalid = {"scenario": {**payload["scenario"], "read_write_ratio": 1.5}}
    assert client.post("/api/v1/what-if", json=invalid, headers=headers).status_code == 422


def test_recommendations_rank_saved_architectures(client):
    weights = {"weights": {"latency": 35, "cost": 25, "scalability": 20, "reliability": 20}}
    assert client.post("/api/v1/recommendations", json=weights).status_code == 401
    make_user("recommend@example.com")
    headers = login(client, "recommend@example.com")
    pid = new_project(client, headers)
    first = graph_payload(pid, "candidate-a")
    second = graph_payload(pid, "candidate-b")
    second["architecture"].update({"architecture_pattern": "monolith", "replica_count": 1, "cache": "none"})
    assert client.post("/api/v1/architectures", json=first, headers=headers).status_code == 201
    assert client.post("/api/v1/architectures", json=second, headers=headers).status_code == 201
    response = client.post("/api/v1/recommendations", json=weights, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["rank"] for row in body["ranking"]] == [1, 2]
    assert abs(sum(body["weights_used"].values()) - 1) < 1e-9
    assert body["data_origin"] == "simulated"
    assert client.post("/api/v1/recommendations", json={"weights": {"latency": 0, "cost": 0, "scalability": 0, "reliability": 0}}, headers=headers).status_code == 422


def test_explanations_are_additive_and_project_scoped(client):
    make_user("explain@example.com")
    headers = login(client, "explain@example.com")
    pid = new_project(client, headers)
    assert client.post("/api/v1/architectures", json=graph_payload(pid, "explain-me"), headers=headers).status_code == 201
    url = "/api/v1/explanations?architecture_id=explain-me&target=latency_p95_ms"
    assert client.get(url).status_code == 401
    response = client.get(url, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data_origin"] == "simulated"
    assert abs(body["prediction"] - body["base_value"] - sum(x["shap_value"] for x in body["contributions"])) < 1e-6
    assert client.get(url.replace("latency_p95_ms", "other"), headers=headers).status_code == 422
