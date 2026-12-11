"""Construction de l'index vectoriel FAISS a partir des evenements nettoyes.

Etapes : decoupage en chunks -> embeddings Mistral (par lots, avec retry) ->
index FAISS persiste sur disque avec un fichier de metadonnees.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


def make_splitter(chunk_size: int = 800, chunk_overlap: int = 120) -> RecursiveCharacterTextSplitter:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit etre strictement inferieur a chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _chunk_header(event: dict[str, Any]) -> str:
    """Rappel compact de l'evenement ajoute aux chunks de suite, pour qu'un
    fragment de description reste rattachable a son titre, ses dates et son lieu."""
    bits = [event["title"]]
    if event.get("date_range"):
        bits.append(event["date_range"])
    if event.get("location_name"):
        bits.append(event["location_name"])
    return "Titre : " + " | ".join(bits) + " (suite)\n"


def event_to_documents(event: dict[str, Any], splitter: RecursiveCharacterTextSplitter) -> list[Document]:
    chunks = splitter.split_text(event["text"])
    metadata_base = {
        "uid": event["uid"],
        "title": event["title"],
        "city": event.get("city", ""),
        "location_name": event.get("location_name", ""),
        "address": event.get("address", ""),
        "first_date": event.get("first_date", ""),
        "last_date": event.get("last_date", ""),
        "date_range": event.get("date_range", ""),
        "keywords": ", ".join(event.get("keywords", [])),
        "url": event.get("url", ""),
    }
    documents = []
    for index, chunk in enumerate(chunks):
        content = chunk if index == 0 else _chunk_header(event) + chunk
        documents.append(
            Document(page_content=content, metadata={**metadata_base, "chunk_id": index, "n_chunks": len(chunks)})
        )
    return documents


def build_documents(events: list[dict[str, Any]], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    documents: list[Document] = []
    for event in events:
        if event.get("text"):
            documents.extend(event_to_documents(event, splitter))
    return documents


def batched(items: list[Any], size: int) -> Iterator[list[Any]]:
    if size <= 0:
        raise ValueError("La taille de lot doit etre positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def get_embeddings(settings):
    """Modele d'embedding selon le fournisseur configure (EMBED_PROVIDER)."""
    if settings.embed_provider == "mistral":
        from langchain_mistralai import MistralAIEmbeddings

        if not settings.mistral_api_key:
            raise ValueError("Cle API Mistral manquante (MISTRAL_API_KEY).")
        return MistralAIEmbeddings(model=settings.embed_model, api_key=settings.mistral_api_key)

    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

    from src.config import MODELS_DIR

    return FastEmbedEmbeddings(model_name=settings.embed_model, cache_dir=str(MODELS_DIR), batch_size=64)


@retry(reraise=True, stop=stop_after_attempt(6), wait=wait_exponential(multiplier=2, min=2, max=60))
def _embed_batch(embeddings, texts: list[str]) -> list[list[float]]:
    return embeddings.embed_documents(texts)


def embed_documents(
    embeddings,
    documents: list[Document],
    batch_size: int = EMBED_BATCH_SIZE,
    pause_seconds: float = 1.1,
) -> list[list[float]]:
    """Embeddings par lots ; avec l'API Mistral, la pause entre lots respecte
    la limite de debit (environ une requete par seconde)."""
    vectors: list[list[float]] = []
    batches = list(batched([d.page_content for d in documents], batch_size))
    for number, texts in enumerate(batches, start=1):
        vectors.extend(_embed_batch(embeddings, texts))
        if number % 10 == 0 or number == len(batches):
            logger.info("Embeddings : lot %d/%d", number, len(batches))
        if pause_seconds and number < len(batches):
            time.sleep(pause_seconds)
    return vectors


def build_vectorstore(documents: list[Document], embeddings, vectors: list[list[float]] | None = None):
    from langchain_community.vectorstores import FAISS

    if not documents:
        raise ValueError("Aucun document a indexer")
    if vectors is None:
        vectors = embed_documents(embeddings, documents)
    if len(vectors) != len(documents):
        raise ValueError("Nombre de vecteurs different du nombre de documents")
    pairs = [(doc.page_content, vector) for doc, vector in zip(documents, vectors)]
    return FAISS.from_embeddings(pairs, embeddings, metadatas=[doc.metadata for doc in documents])


@contextmanager
def _inside(directory: Path) -> Iterator[None]:
    """FAISS (code C++) ne gere pas les chemins Windows contenant des caracteres
    accentues : on se place dans le dossier et on lui passe un chemin relatif."""
    previous = os.getcwd()
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def save_vectorstore(store, index_dir: Path, index_name: str = "events") -> None:
    with _inside(index_dir):
        store.save_local(".", index_name=index_name)


def load_vectorstore(index_dir: Path, embeddings, index_name: str = "events"):
    from langchain_community.vectorstores import FAISS

    if not (index_dir / f"{index_name}.faiss").exists():
        raise FileNotFoundError(f"Index FAISS introuvable dans {index_dir}")
    with _inside(index_dir):
        # Le fichier .pkl est produit par ce projet : sa deserialisation est sure.
        return FAISS.load_local(".", embeddings, index_name=index_name, allow_dangerous_deserialization=True)


def write_metadata(path: Path, **info: Any) -> dict[str, Any]:
    metadata = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **info}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def rebuild_index(settings, events_path: Path, index_dir: Path, metadata_path: Path, index_name: str = "events") -> dict[str, Any]:
    """Reconstruit l'index complet depuis le fichier d'evenements nettoyes."""
    with events_path.open(encoding="utf-8") as handle:
        events = json.load(handle)
    documents = build_documents(events, settings.chunk_size, settings.chunk_overlap)
    logger.info("%d evenements -> %d chunks", len(events), len(documents))

    embeddings = get_embeddings(settings)
    started = time.perf_counter()
    remote = settings.embed_provider == "mistral"
    vectors = embed_documents(
        embeddings,
        documents,
        batch_size=EMBED_BATCH_SIZE if remote else 256,
        pause_seconds=1.1 if remote else 0,
    )
    store = build_vectorstore(documents, embeddings, vectors)
    save_vectorstore(store, index_dir, index_name)

    return write_metadata(
        metadata_path,
        n_events=len(events),
        n_chunks=len(documents),
        embedding_provider=settings.embed_provider,
        embedding_model=settings.embed_model,
        embedding_dim=len(vectors[0]),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        index_type=type(store.index).__name__,
        build_seconds=round(time.perf_counter() - started, 1),
        city=settings.city,
        agenda_uid=settings.agenda_uid,
        first_event_date=min((e["first_date"] for e in events if e.get("first_date")), default=""),
        last_event_date=max((e["last_date"] for e in events if e.get("last_date")), default=""),
    )


if __name__ == "__main__":
    from src.config import CLEAN_EVENTS_PATH, INDEX_DIR, INDEX_METADATA_PATH, INDEX_NAME, get_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(rebuild_index(get_settings(), CLEAN_EVENTS_PATH, INDEX_DIR, INDEX_METADATA_PATH, INDEX_NAME))
