"""Tests de la vectorisation : chunking, lots et persistance FAISS sans appel reseau.

Les embeddings Mistral sont remplaces par DeterministicFakeEmbedding,
ce qui permet de verifier la construction et le rechargement de l'index.
"""

import json

import pytest
from langchain_community.embeddings import DeterministicFakeEmbedding

from src.vectorstore import build_index as bi


def _event(uid="1", text_len=100, **extra):
    event = {
        "uid": uid,
        "title": f"Evenement {uid}",
        "city": "Paris",
        "location_name": "Salle Pleyel",
        "first_date": "2026-12-10T20:00:00+01:00",
        "last_date": "2026-12-10T23:00:00+01:00",
        "date_range": "10 decembre",
        "keywords": ["Concert", "Jazz"],
        "url": f"https://openagenda.com/e/{uid}",
        "text": "Titre : Evenement " + uid + "\n" + ("mot " * (text_len // 4)),
    }
    event.update(extra)
    return event


def test_splitter_rejects_overlap_bigger_than_chunk():
    with pytest.raises(ValueError):
        bi.make_splitter(chunk_size=100, chunk_overlap=100)


def test_short_event_gives_single_chunk_with_metadata():
    docs = bi.build_documents([_event()], chunk_size=800, chunk_overlap=100)
    assert len(docs) == 1
    meta = docs[0].metadata
    assert meta["uid"] == "1"
    assert meta["keywords"] == "Concert, Jazz"
    assert meta["chunk_id"] == 0 and meta["n_chunks"] == 1
    assert meta["url"].endswith("/1")


def test_long_event_is_split_and_continuations_keep_header():
    docs = bi.build_documents([_event(text_len=3000)], chunk_size=500, chunk_overlap=50)
    assert len(docs) > 1
    assert all(len(d.page_content) <= 500 + 120 for d in docs)
    for doc in docs[1:]:
        assert doc.page_content.startswith("Titre : Evenement 1 | 10 decembre | Salle Pleyel (suite)")
    assert [d.metadata["chunk_id"] for d in docs] == list(range(len(docs)))


def test_events_without_text_are_skipped():
    docs = bi.build_documents([_event(), _event(uid="2", text="")])
    assert {d.metadata["uid"] for d in docs} == {"1"}


def test_batched():
    assert list(bi.batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError):
        list(bi.batched([1], 0))


def test_embed_documents_uses_batches():
    class CountingEmbeddings(DeterministicFakeEmbedding):
        calls: int = 0

        def embed_documents(self, texts):
            self.calls += 1
            return super().embed_documents(texts)

    embeddings = CountingEmbeddings(size=8)
    docs = bi.build_documents([_event(uid=str(i)) for i in range(5)])
    vectors = bi.embed_documents(embeddings, docs, batch_size=2, pause_seconds=0)
    assert len(vectors) == 5
    assert embeddings.calls == 3


def test_get_embeddings_requires_key():
    with pytest.raises(ValueError):
        bi.get_embeddings("")


def test_build_vectorstore_checks_inputs():
    embeddings = DeterministicFakeEmbedding(size=8)
    with pytest.raises(ValueError):
        bi.build_vectorstore([], embeddings)
    docs = bi.build_documents([_event()])
    with pytest.raises(ValueError):
        bi.build_vectorstore(docs, embeddings, vectors=[])


def test_index_roundtrip(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=16)
    docs = bi.build_documents([_event(uid=str(i)) for i in range(4)])
    store = bi.build_vectorstore(docs, embeddings, vectors=embeddings.embed_documents([d.page_content for d in docs]))

    bi.save_vectorstore(store, tmp_path / "index", "events")
    assert (tmp_path / "index" / "events.faiss").exists()
    assert (tmp_path / "index" / "events.pkl").exists()

    loaded = bi.load_vectorstore(tmp_path / "index", embeddings, "events")
    assert loaded.index.ntotal == 4
    hit = loaded.similarity_search(docs[2].page_content, k=1)[0]
    assert hit.metadata["uid"] == "2"


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        bi.load_vectorstore(tmp_path, DeterministicFakeEmbedding(size=8))


def test_save_restores_working_directory(tmp_path):
    import os

    before = os.getcwd()
    embeddings = DeterministicFakeEmbedding(size=8)
    docs = bi.build_documents([_event()])
    store = bi.build_vectorstore(docs, embeddings, vectors=embeddings.embed_documents([docs[0].page_content]))
    bi.save_vectorstore(store, tmp_path / "idx")
    assert os.getcwd() == before


def test_rebuild_index_writes_metadata(tmp_path, monkeypatch):
    events_path = tmp_path / "events.json"
    events_path.write_text(json.dumps([_event(uid="1"), _event(uid="2")]), encoding="utf-8")
    monkeypatch.setattr(bi, "get_embeddings", lambda key, model: DeterministicFakeEmbedding(size=8))
    monkeypatch.setattr(bi.time, "sleep", lambda _s: None)

    class S:
        mistral_api_key = "k"
        embed_model = "mistral-embed"
        chunk_size = 800
        chunk_overlap = 100
        city = "Paris"
        agenda_uid = "648405"

    meta = bi.rebuild_index(S(), events_path, tmp_path / "index", tmp_path / "index" / "metadata.json")
    assert meta["n_events"] == 2 and meta["n_chunks"] == 2 and meta["embedding_dim"] == 8
    saved = json.loads((tmp_path / "index" / "metadata.json").read_text(encoding="utf-8"))
    assert saved["embedding_model"] == "mistral-embed"
