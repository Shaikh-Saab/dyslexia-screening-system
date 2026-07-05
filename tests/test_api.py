"""Basic API tests: run with `pytest`."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_screen_requires_input():
    r = client.post("/api/screen")
    assert r.status_code == 422


def test_screen_text_only():
    r = client.post("/api/screen", data={"text_sample": "The bog ran to the qark becos it was fun."})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("Dyslexic Risk", "Non-Dyslexic")
    assert "disclaimer" in body
    assert body["text_analysis"]["word_count"] > 0
