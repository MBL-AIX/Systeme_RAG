"""Tests de bout en bout sur l'index reel et l'API Mistral.

Ignores automatiquement si la cle Mistral ou l'index FAISS sont absents,
pour que la CI puisse tourner sans secret : `pytest -m "not integration"`.
"""

import pytest

from src import config
from src.rag.chain import NO_ANSWER, OFF_TOPIC

pytestmark = pytest.mark.integration

settings = config.get_settings()
INDEX_READY = (config.INDEX_DIR / f"{config.INDEX_NAME}.faiss").exists()

requires_stack = pytest.mark.skipif(
    not (settings.has_mistral_key and INDEX_READY),
    reason="Cle Mistral ou index FAISS absent",
)


@pytest.fixture(scope="module")
def assistant():
    from src.rag.chain import build_assistant

    return build_assistant(settings, config.INDEX_DIR, config.INDEX_NAME)


@requires_stack
def test_index_metadata_is_consistent(assistant):
    import json

    metadata = json.loads(config.INDEX_METADATA_PATH.read_text(encoding="utf-8"))
    assert assistant.vectorstore.index.ntotal == metadata["n_chunks"]
    assert metadata["embedding_dim"] == assistant.vectorstore.index.d


@requires_stack
def test_relevant_question_returns_sources_from_paris(assistant):
    result = assistant.ask("Quels concerts de musique classique sont prévus à Paris ?")
    assert result["sources"], "le retriever doit renvoyer des événements"
    assert result["answer"]
    assert NO_ANSWER not in result["answer"]
    assert any(s["city"] == "Paris" for s in result["sources"])


@requires_stack
def test_off_topic_question_is_declined(assistant):
    result = assistant.ask("Quelle est la recette de la pâte à crêpes ?")
    answer = result["answer"].lower()
    assert OFF_TOPIC.lower()[:40] in answer or "uniquement" in answer or NO_ANSWER.lower()[:30] in answer


@requires_stack
def test_api_end_to_end():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["index_loaded"] is True
        response = client.post("/ask", json={"question": "Une exposition de photographie à voir ?", "top_k": 3})
    assert response.status_code == 200
    assert len(response.json()["sources"]) <= 3
