import pytest

from tests.conftest import new_project

TEXT = "An online shop with 100k users, about 500 requests per second and a $5000 monthly budget"


def test_analyze_returns_a_draft_with_missing_fields(client, alice):
    r = client.post("/api/v1/requirements/analyze", json={"text": TEXT}, headers=alice)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["requirements"]["users"] == 100000 and body["requirements"]["budget"] == 5000
    assert "data_size" in body["missing_fields"] and body["requirements"]["data_size"] is None
    assert "raw_input" not in body
    assert any("offline" in a.lower() for a in body["assumptions"])


def test_analyze_needs_login_and_sane_input(client, alice):
    assert client.post("/api/v1/requirements/analyze", json={"text": TEXT}).status_code == 401
    assert client.post("/api/v1/requirements/analyze", json={"text": "x" * 5000}, headers=alice).status_code == 422
    assert client.post("/api/v1/requirements/analyze", json={"text": ""}, headers=alice).status_code == 422
    assert client.post("/api/v1/requirements/analyze", json={"text": TEXT, "extra": 1}, headers=alice).status_code == 422


def test_viewers_may_analyze_since_nothing_is_saved(client, viewer):
    assert client.post("/api/v1/requirements/analyze", json={"text": TEXT}, headers=viewer).status_code == 200


def test_user_text_never_goes_to_an_llm_unless_enabled(client, alice, monkeypatch):
    """OPENAI_API_KEY in the environment must NOT switch on external calls."""
    from app.services import analyzer
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-ignored")
    analyzer._extractor.cache_clear()
    from ml.src.requirements.extractor import RequirementExtractor

    def boom(*a, **k):
        raise AssertionError("external LLM was called")

    monkeypatch.setattr(RequirementExtractor, "_call_openai_with_retry", boom)
    assert client.post("/api/v1/requirements/analyze", json={"text": TEXT}, headers=alice).status_code == 200
    assert analyzer._extractor().api_key is None
    analyzer._extractor.cache_clear()


def test_analysis_is_audited_without_the_text(client, alice):
    from sqlalchemy.orm import Session
    from app.db.models import AuditLog
    from app.db.session import get_engine
    client.post("/api/v1/requirements/analyze", json={"text": TEXT}, headers=alice)
    with Session(get_engine()) as db:
        rows = db.query(AuditLog).filter_by(action="requirements.analyze").all()
    assert len(rows) == 1 and rows[0].detail == {"chars": len(TEXT)}
    assert "shop" not in str(rows[0].detail)


def test_missing_analyzer_gives_503_not_a_crash(client, alice, monkeypatch):
    from app.services import analyzer

    def gone():
        raise analyzer.AnalyzerUnavailable("The requirement analyzer is not installed on this server")

    monkeypatch.setattr(analyzer, "_extractor", gone)
    r = client.post("/api/v1/requirements/analyze", json={"text": TEXT}, headers=alice)
    assert r.status_code == 503 and "not installed" in r.json()["detail"]
