from fastapi.testclient import TestClient

from api.main import create_app


class FakeAssistant:
    def __init__(self, error=None):
        self.error = error

    def ask(self, question, top_k=None):
        if self.error:
            raise self.error
        return {
            "question": question,
            "answer": "Le concert Jazz au parc a lieu le 20 décembre.",
            "sources": [{"uid": "1", "title": "Jazz au parc", "distance": 0.42}],
            "contexts": ["Titre : Jazz au parc"],
            "model": "fake-model",
            "latency_ms": 12,
        }


def make_client(assistant=None, load_error=None, rebuild_fn=None):
    def loader():
        if load_error:
            raise load_error
        return assistant or FakeAssistant()

    app = create_app(
        assistant_loader=loader,
        rebuild_fn=rebuild_fn or (lambda refresh: {"n_events": 2}),
        metadata_reader=lambda: {"n_events": 2557},
    )
    return TestClient(app)


def test_health():
    with make_client() as client:
        assert client.get("/health").json()["status"] == "ok"


def test_metadata():
    with make_client() as client:
        assert client.get("/metadata").json()["index"]["n_events"] == 2557


def test_ask():
    with make_client() as client:
        response = client.post("/ask", json={"question": "Du jazz ce week-end ?"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["title"] == "Jazz au parc"


def test_ask_rejects_invalid_question():
    with make_client() as client:
        assert client.post("/ask", json={"question": "  "}).status_code == 422
        assert client.post("/ask", json={"question": "Concert ?", "top_k": 50}).status_code == 422


def test_ask_without_index_returns_503():
    with make_client(load_error=FileNotFoundError("pas d'index")) as client:
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 503


def test_ask_when_mistral_fails_returns_502():
    with make_client(assistant=FakeAssistant(error=RuntimeError("quota"))) as client:
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 502


def test_rebuild():
    with make_client() as client:
        response = client.post("/rebuild")
    assert response.status_code == 200
    assert response.json()["status"] == "rebuilt"
