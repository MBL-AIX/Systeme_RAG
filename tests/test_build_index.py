from langchain_community.embeddings import DeterministicFakeEmbedding

from src.vectorstore import build_index as bi


def make_event(uid="1", words=20):
    return {
        "uid": uid,
        "title": f"Evenement {uid}",
        "location_name": "Salle Pleyel",
        "date_range": "10 decembre",
        "keywords": ["Concert", "Jazz"],
        "text": f"Titre : Evenement {uid}\n" + "mot " * words,
    }


def test_short_event_gives_one_chunk():
    docs = bi.build_documents([make_event()])
    assert len(docs) == 1
    assert docs[0].metadata["uid"] == "1"
    assert docs[0].metadata["keywords"] == "Concert, Jazz"


def test_long_event_chunks_keep_the_title():
    docs = bi.build_documents([make_event(words=800)], chunk_size=500, chunk_overlap=50)
    assert len(docs) > 1
    for doc in docs[1:]:
        assert doc.page_content.startswith("Titre : Evenement 1 | 10 decembre | Salle Pleyel (suite)")


def test_embeddings_are_sent_in_batches():
    class CountingEmbeddings(DeterministicFakeEmbedding):
        calls: int = 0

        def embed_documents(self, texts):
            self.calls += 1
            return super().embed_documents(texts)

    embeddings = CountingEmbeddings(size=8)
    docs = bi.build_documents([make_event(str(i)) for i in range(5)])
    bi.embed_documents(embeddings, docs, batch_size=2, pause_seconds=0)
    assert embeddings.calls == 3


def test_save_and_load_index(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=16)
    docs = bi.build_documents([make_event(str(i)) for i in range(3)])
    store = bi.build_vectorstore(docs, embeddings)

    bi.save_vectorstore(store, tmp_path, "events")
    loaded = bi.load_vectorstore(tmp_path, embeddings, "events")

    assert loaded.index.ntotal == 3
    assert loaded.similarity_search(docs[2].page_content, k=1)[0].metadata["uid"] == "2"
