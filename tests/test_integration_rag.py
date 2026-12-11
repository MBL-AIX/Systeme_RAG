"""Tests sur l'index reel et l'API Mistral, ignores sans cle ou sans index.
En CI : pytest -m "not integration"."""

import pytest
from fastapi.testclient import TestClient

from src import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (config.get_settings().has_mistral_key and (config.INDEX_DIR / "events.faiss").exists()),
        reason="cle Mistral ou index FAISS absent",
    ),
]


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_real_question(client):
    response = client.post("/ask", json={"question": "Quels concerts de musique classique à Paris ?"})
    assert response.status_code == 200
    assert response.json()["sources"]


def test_off_topic_question(client):
    answer = client.post("/ask", json={"question": "Quelle est la recette des crêpes ?"}).json()["answer"]
    assert "uniquement" in answer.lower() or "pas trouvé" in answer.lower()
