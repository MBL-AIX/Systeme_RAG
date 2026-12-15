from datetime import datetime, timezone

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.rag.chain import NO_ANSWER, OFF_TOPIC, InvalidQuestionError, RAGAssistant, is_refusal

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


def doc(uid, last_date="2026-12-20T23:00:00+01:00"):
    return Document(page_content=f"Titre : Evenement {uid}", metadata={"uid": uid, "title": f"Evenement {uid}", "last_date": last_date})


class FakeStore:
    def __init__(self, results):
        self.results = results

    def similarity_search_with_score(self, query, k):
        return self.results[:k]


def make_assistant(results, top_k=3):
    llm = FakeListChatModel(responses=["Voici un concert."])
    return RAGAssistant(FakeStore(results), llm, top_k=top_k, now_fn=lambda: NOW)


def test_ask_returns_answer_and_sources():
    result = make_assistant([(doc("1"), 0.3), (doc("2"), 0.5)]).ask("Un concert de jazz ?")
    assert result["answer"] == "Voici un concert."
    assert [s["uid"] for s in result["sources"]] == ["1", "2"]


@pytest.mark.parametrize("refusal", [OFF_TOPIC, NO_ANSWER + " La base ne couvre que Paris."])
def test_refusal_returns_no_sources_but_keeps_contexts(refusal):
    llm = FakeListChatModel(responses=[refusal])
    assistant = RAGAssistant(FakeStore([(doc("1"), 0.3), (doc("2"), 0.5)]), llm, top_k=3, now_fn=lambda: NOW)
    result = assistant.ask("Quelle est la capitale de l'Australie ?")
    assert result["sources"] == []
    assert len(result["contexts"]) == 2


def test_refusal_detection_tolerates_typographic_apostrophe():
    assert is_refusal(NO_ANSWER.replace("'", "’"))
    assert not is_refusal("Voici deux expositions photo à Paris.")


def test_one_chunk_per_event():
    results = [(doc("1"), 0.1), (doc("1"), 0.2), (doc("2"), 0.3), (doc("3"), 0.4)]
    hits = make_assistant(results, top_k=2).retrieve("concert")
    assert [d.metadata["uid"] for d, _ in hits] == ["1", "2"]


def test_finished_events_are_skipped():
    results = [(doc("ancien", last_date="2026-12-01T10:00:00+01:00"), 0.1), (doc("2"), 0.2)]
    hits = make_assistant(results).retrieve("expo")
    assert [d.metadata["uid"] for d, _ in hits] == ["2"]


def test_empty_question_is_rejected():
    with pytest.raises(InvalidQuestionError):
        make_assistant([]).ask("  ")


def test_keyword_search_finds_proper_names():
    class StoreWithDocstore(FakeStore):
        def __init__(self, results, docs):
            super().__init__(results)
            self.docstore = type("D", (), {"_dict": {str(i): d for i, d in enumerate(docs)}})()

    jazz = Document(page_content="Titre : Naïssam Jalal en concert", metadata={"uid": "jazz", "chunk_id": 0})
    other = Document(page_content="Titre : Atelier poterie", metadata={"uid": "poterie", "chunk_id": 0})
    # La recherche vectorielle ne renvoie que l'atelier, BM25 doit rattraper le concert.
    # Quelques documents de remplissage : avec deux documents seulement, l'IDF de BM25 vaut zero.
    fillers = [Document(page_content=f"Titre : Exposition {i}", metadata={"uid": f"expo{i}"}) for i in range(3)]
    store = StoreWithDocstore([(other, 0.1)], [jazz, other, *fillers])
    assistant = RAGAssistant(store, FakeListChatModel(responses=["ok"]), top_k=2, now_fn=lambda: NOW)

    uids = [d.metadata["uid"] for d, _ in assistant.retrieve("concert de Naissam Jalal")]
    assert "jazz" in uids
