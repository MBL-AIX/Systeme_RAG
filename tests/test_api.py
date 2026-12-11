"""Tests de l'API FastAPI : l'assistant et la reconstruction sont simules."""

import threading

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.rag.chain import InvalidQuestionError


class FakeAssistant:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def ask(self, question, top_k=None):
        self.calls.append((question, top_k))
        if self.error:
            raise self.error
        return {
            "question": question,
            "answer": "Le concert Jazz au parc a lieu le 20 décembre.",
            "sources": [
                {
                    "uid": "1",
                    "title": "Jazz au parc",
                    "date_range": "20 décembre",
                    "location": "Parc floral",
                    "city": "Paris",
                    "url": "https://openagenda.com/e/1",
                    "distance": 0.42,
                }
            ],
            "contexts": ["Titre : Jazz au parc"],
            "model": "fake-model",
            "latency_ms": 12,
        }


def _client(assistant=None, loader_error=None, rebuild_fn=None, metadata=None):
    def loader():
        if loader_error:
            raise loader_error
        return assistant or FakeAssistant()

    app = create_app(
        assistant_loader=loader,
        rebuild_fn=rebuild_fn or (lambda refresh: {"n_events": 2, "refresh": refresh}),
        metadata_reader=lambda: metadata or {"n_events": 2557, "n_chunks": 7000},
    )
    return TestClient(app)


def test_health_ok():
    with _client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "index_loaded": True, "detail": None}


def test_health_degraded_when_index_missing():
    with _client(loader_error=FileNotFoundError("Index FAISS introuvable")) as client:
        body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["index_loaded"] is False
    assert "introuvable" in body["detail"]


def test_metadata():
    with _client() as client:
        body = client.get("/metadata").json()
    assert body["index"]["n_events"] == 2557
    assert body["index_loaded"] is True
    assert {"llm_model", "embedding_model", "retriever_top_k", "city"} <= body.keys()


def test_ask_success():
    assistant = FakeAssistant()
    with _client(assistant=assistant) as client:
        response = client.post("/ask", json={"question": "  Du jazz ce week-end ?  ", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Le concert")
    assert body["sources"][0]["title"] == "Jazz au parc"
    assert body["model"] == "fake-model"
    assert "contexts" not in body
    assert assistant.calls == [("Du jazz ce week-end ?", 3)]


def test_ask_default_top_k():
    assistant = FakeAssistant()
    with _client(assistant=assistant) as client:
        client.post("/ask", json={"question": "Une expo photo ?"})
    assert assistant.calls[0][1] == 5


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "ab"},
        {"question": "x" * 501},
        {"question": "Concert ?", "top_k": 0},
        {"question": "Concert ?", "top_k": 11},
        {"question": 42},
    ],
)
def test_ask_validation_errors(payload):
    with _client() as client:
        response = client.post("/ask", json=payload)
    assert response.status_code == 422


def test_ask_returns_503_without_index():
    with _client(loader_error=FileNotFoundError("pas d'index")) as client:
        response = client.post("/ask", json={"question": "Un concert ?"})
    assert response.status_code == 503
    assert "pas d'index" in response.json()["detail"]


def test_ask_returns_502_on_llm_failure():
    with _client(assistant=FakeAssistant(error=RuntimeError("quota depasse"))) as client:
        response = client.post("/ask", json={"question": "Un concert ?"})
    assert response.status_code == 502
    assert "quota" in response.json()["detail"]


def test_ask_returns_422_on_invalid_question_from_assistant():
    with _client(assistant=FakeAssistant(error=InvalidQuestionError("trop court"))) as client:
        response = client.post("/ask", json={"question": "???"})
    assert response.status_code == 422


def test_rebuild_reloads_assistant():
    loads = []

    def loader():
        loads.append(1)
        return FakeAssistant()

    app = create_app(assistant_loader=loader, rebuild_fn=lambda refresh: {"n_events": 3, "refresh": refresh},
                     metadata_reader=dict)
    with TestClient(app) as client:
        response = client.post("/rebuild", json={"refresh_data": True})
    assert response.status_code == 200
    assert response.json() == {"status": "rebuilt", "index": {"n_events": 3, "refresh": True}}
    assert len(loads) == 2


def test_rebuild_without_body_defaults_to_no_refresh():
    with _client() as client:
        response = client.post("/rebuild")
    assert response.json()["index"]["refresh"] is False


def test_rebuild_failure_returns_500():
    def broken(_refresh):
        raise RuntimeError("embeddings indisponibles")

    with _client(rebuild_fn=broken) as client:
        response = client.post("/rebuild")
    assert response.status_code == 500
    assert "embeddings indisponibles" in response.json()["detail"]


def test_rebuild_requires_token_when_configured(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    with _client() as client:
        assert client.post("/rebuild").status_code == 401
        assert client.post("/rebuild", headers={"X-Admin-Token": "bad"}).status_code == 401
        assert client.post("/rebuild", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_concurrent_rebuild_returns_409():
    started = threading.Event()
    release = threading.Event()

    def slow(_refresh):
        started.set()
        release.wait(5)
        return {"n_events": 1}

    with _client(rebuild_fn=slow) as client:
        results = {}
        worker = threading.Thread(target=lambda: results.setdefault("first", client.post("/rebuild")))
        worker.start()
        started.wait(5)
        second = client.post("/rebuild")
        release.set()
        worker.join(5)
    assert second.status_code == 409
    assert results["first"].status_code == 200


def test_root_redirects_to_docs():
    with _client() as client:
        response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


def test_openapi_documents_endpoints():
    with _client() as client:
        paths = client.get("/openapi.json").json()["paths"]
    assert {"/ask", "/rebuild", "/health", "/metadata"} <= paths.keys()
