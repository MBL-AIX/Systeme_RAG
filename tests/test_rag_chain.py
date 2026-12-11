"""Tests de la chaine RAG avec retriever et LLM simules."""

from datetime import datetime, timezone

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.rag import chain as rag
from src.rag.chain import InvalidQuestionError, RAGAssistant

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


def _doc(uid, title="Concert", last_date="2026-12-20T23:00:00+01:00", content=None):
    return Document(
        page_content=content or f"Titre : {title}",
        metadata={
            "uid": uid,
            "title": title,
            "last_date": last_date,
            "date_range": "20 decembre",
            "location_name": "Philharmonie",
            "city": "Paris",
            "url": f"https://openagenda.com/e/{uid}",
        },
    )


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def similarity_search_with_score(self, query, k):
        self.calls.append((query, k))
        return self.results[:k]


class RecordingLLM(FakeListChatModel):
    """LLM factice qui memorise les messages recus pour inspecter le prompt."""

    received: list = []

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(messages)
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


def _assistant(results, answer="Voici un concert.", top_k=3):
    llm = RecordingLLM(responses=[answer])
    llm.received = []
    return RAGAssistant(FakeStore(results), llm, top_k=top_k, model_name="fake", now_fn=lambda: NOW), llm


def test_ask_returns_answer_sources_and_contexts():
    assistant, _ = _assistant([(_doc("1", "Jazz au parc"), 0.31), (_doc("2", "Rock"), 0.45)])
    result = assistant.ask("Un concert de jazz ?")
    assert result["answer"] == "Voici un concert."
    assert [s["uid"] for s in result["sources"]] == ["1", "2"]
    assert result["sources"][0]["distance"] == 0.31
    assert result["contexts"][0] == "Titre : Jazz au parc"
    assert result["model"] == "fake"
    assert result["latency_ms"] >= 0


def test_prompt_contains_context_question_and_guardrails():
    assistant, llm = _assistant([(_doc("1", "Jazz au parc"), 0.3)])
    assistant.ask("Un concert de jazz ?")
    system, human = llm.received[0]
    assert "N'invente jamais" in system.content
    assert rag.NO_ANSWER in system.content
    assert "vendredi 11 décembre 2026" in system.content
    assert "Jazz au parc" in human.content
    assert "https://openagenda.com/e/1" in human.content
    assert "QUESTION : Un concert de jazz ?" in human.content


def test_retrieve_keeps_one_chunk_per_event():
    results = [(_doc("1"), 0.1), (_doc("1"), 0.2), (_doc("2"), 0.3), (_doc("3"), 0.4)]
    assistant, _ = _assistant(results, top_k=2)
    hits = assistant.retrieve("concert")
    assert [d.metadata["uid"] for d, _ in hits] == ["1", "2"]
    # Sur-echantillonnage pour compenser les doublons de chunks.
    assert assistant.vectorstore.calls[0][1] == 8


def test_retrieve_skips_finished_events():
    results = [(_doc("old", last_date="2026-12-01T10:00:00+01:00"), 0.1), (_doc("new"), 0.2)]
    assistant, _ = _assistant(results)
    assert [d.metadata["uid"] for d, _ in assistant.retrieve("expo")] == ["new"]


def test_top_k_override():
    results = [(_doc(str(i)), 0.1 * i) for i in range(10)]
    assistant, _ = _assistant(results, top_k=5)
    assert len(assistant.ask("des concerts", top_k=2)["sources"]) == 2


def test_empty_retrieval_still_answers_with_empty_context():
    assistant, llm = _assistant([], answer=rag.NO_ANSWER)
    result = assistant.ask("Un match de curling sous-marin ?")
    assert result["answer"] == rag.NO_ANSWER
    assert result["sources"] == []
    assert "(aucun événement trouvé)" in llm.received[0][1].content


@pytest.mark.parametrize("question", ["", "  ", "a", None])
def test_invalid_questions_are_rejected_before_llm_call(question):
    assistant, llm = _assistant([(_doc("1"), 0.1)])
    with pytest.raises(InvalidQuestionError):
        assistant.ask(question)
    assert llm.received == []


def test_format_context_numbering():
    text = rag.format_context([_doc("1", content="A"), _doc("2", content="B")])
    assert text.startswith("[Événement 1]\nA")
    assert "[Événement 2]\nB" in text


def test_format_date_fr():
    assert rag.format_date_fr(datetime(2026, 8, 15)) == "samedi 15 août 2026"


def test_build_llm_requires_key():
    with pytest.raises(ValueError):
        rag.build_llm("", "open-mistral-nemo")
