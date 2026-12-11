import json
from types import SimpleNamespace

from tests.conftest import REQUIREMENTS, graph_payload, new_project


def test_advisor_requires_auth_and_validates_input(client, alice, viewer):
    q = "Why might a monolith have lower latency than microservices?"
    assert client.post("/api/v1/advisor", json={"question": q}).status_code == 401
    assert client.post("/api/v1/advisor", json={"question": "hi"}, headers=alice).status_code == 422
    assert client.post("/api/v1/advisor", json={"question": "   "}, headers=alice).status_code == 422
    assert client.post("/api/v1/advisor", json={"question": q, "extra": 1}, headers=alice).status_code == 422
    assert client.post("/api/v1/advisor", json={"question": q}, headers=viewer).status_code == 200


def test_advisor_offline_mode_grounds_known_topics_and_refuses_unknown(client, alice):
    hit = client.post(
        "/api/v1/advisor",
        json={"question": "Does adding a Redis cache help with read-heavy latency?"},
        headers=alice,
    )
    assert hit.status_code == 200, hit.text
    body = hit.json()
    assert body["grounded"] is True
    assert body["model_version"] == "offline-rag"
    assert any(c["id"] == "adip-kb-2" for c in body["citations"])
    assert any("adip-kb-2" in s["citation_ids"] for s in body["segments"])

    miss = client.post(
        "/api/v1/advisor",
        json={"question": "Explain quantum chromodynamics lattice calculations."},
        headers=alice,
    )
    assert miss.status_code == 200
    miss_body = miss.json()
    assert miss_body["grounded"] is False
    assert miss_body["citations"] == []


def test_gemini_never_called_unless_explicitly_enabled(client, alice, monkeypatch):
    """Generic GEMINI_API_KEY / GOOGLE_API_KEY env vars must NOT enable external calls."""
    from app.core.config import Settings
    from app.services import advisor as advisor_svc

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-should-be-ignored")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-also-ignored")
    fresh_settings = Settings(env="test")
    assert fresh_settings.enable_gemini is False
    assert fresh_settings.gemini_api_key is None
    monkeypatch.setattr(advisor_svc, "get_settings", lambda: fresh_settings)

    def boom(*_args, **_kwargs):
        raise AssertionError("external Gemini client was constructed")

    monkeypatch.setattr(advisor_svc, "_make_genai_client", boom)
    r = client.post("/api/v1/advisor", json={"question": "Does Redis help read traffic?"}, headers=alice)
    assert r.status_code == 200
    assert r.json()["model_version"] == "offline-rag"


def test_enabled_gemini_without_key_returns_503(client, alice, monkeypatch):
    from app.core.config import Settings
    from app.services import advisor as advisor_svc

    monkeypatch.setattr(
        advisor_svc,
        "get_settings",
        lambda: Settings(env="test", enable_gemini=True, gemini_api_key=None),
    )
    r = client.post("/api/v1/advisor", json={"question": "Does Redis help read traffic?"}, headers=alice)
    assert r.status_code == 503
    assert "ADIP_GEMINI_API_KEY" in r.json()["detail"]


def test_advisor_with_gemini_embeddings_interactions_and_project_context(client, alice, bob, monkeypatch):
    from app.core.config import Settings
    from app.services import advisor as advisor_svc

    pid = new_project(client, alice, "Shop Project")
    assert client.post("/api/v1/requirements", json={**REQUIREMENTS, "project_id": pid}, headers=alice).status_code == 201
    assert client.post("/api/v1/architectures", json=graph_payload(pid, "shop-micro"), headers=alice).status_code == 201

    # Bob must not be able to query Alice's project context.
    assert client.post(
        "/api/v1/advisor",
        json={"question": "Does Redis help?", "project_id": pid},
        headers=bob,
    ).status_code == 404

    captured = {}

    class FakeModels:
        def embed_content(self, *, model, contents):
            captured.setdefault("embed_calls", []).append((model, len(contents)))
            # Give chunk index 1 (adip-kb-2: Redis cache) and query matching high-similarity vectors.
            if len(contents) > 1:
                vecs = [
                    SimpleNamespace(values=[1.0, 0.0] if i == 1 else [0.0, 1.0])
                    for i in range(len(contents))
                ]
                return SimpleNamespace(embeddings=vecs)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

    class FakeInteractions:
        def create(self, **kwargs):
            captured["interaction_kwargs"] = kwargs
            return SimpleNamespace(
                output_text=json.dumps({
                    "grounded": True,
                    "segments": [
                        {
                            "text": "Redis absorbs repeated reads for your e-commerce workload.",
                            "citation_ids": ["adip-kb-2", "invented-id-999"],
                        },
                        {
                            "text": "Measure tail latency before committing to the change.",
                            "citation_ids": [],
                        },
                    ],
                })
            )

    fake_client = SimpleNamespace(models=FakeModels(), interactions=FakeInteractions())
    advisor_svc._embed_knowledge_base.cache_clear()
    monkeypatch.setattr(advisor_svc, "_make_genai_client", lambda _key: fake_client)
    monkeypatch.setattr(
        advisor_svc,
        "get_settings",
        lambda: Settings(env="test", enable_gemini=True, gemini_api_key="test-key"),
    )

    r = client.post(
        "/api/v1/advisor",
        json={"question": "Should we add Redis for read-heavy traffic?", "project_id": pid},
        headers=alice,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is True
    assert body["model_version"] == "gemini-4-hydrogen"
    assert [c["id"] for c in body["citations"]] == ["adip-kb-2"]
    # Hallucinated citation IDs must be stripped out.
    assert body["segments"][0]["citation_ids"] == ["adip-kb-2"]

    ik = captured["interaction_kwargs"]
    assert ik["model"] == "gemini-4-hydrogen"
    assert ik["store"] is False
    assert ik["response_format"]["mime_type"] == "application/json"
    assert "Shop Project" in ik["input"]
    assert "shop-micro" in ik["input"]
    assert captured["embed_calls"][0][0] == "gemini-embedding-2"
    advisor_svc._embed_knowledge_base.cache_clear()


def test_advisor_is_audited_without_raw_question_text(client, alice):
    from sqlalchemy.orm import Session
    from app.db.models import AuditLog
    from app.db.session import get_engine

    question = "Should our payment service use Kafka?"
    r = client.post("/api/v1/advisor", json={"question": question}, headers=alice)
    assert r.status_code == 200
    with Session(get_engine()) as db:
        rows = db.query(AuditLog).filter_by(action="advisor.ask").all()
    assert len(rows) == 1
    assert rows[0].detail["chars"] == len(question)
    assert "Kafka" not in str(rows[0].detail)
