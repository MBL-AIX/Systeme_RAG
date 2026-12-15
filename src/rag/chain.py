"""Chaine RAG : recherche hybride (FAISS + BM25) -> prompt contraint -> LLM Mistral.

Le prompt limite le modele au contexte recupere pour reduire les
hallucinations, et prevoit des reponses types pour les questions sans
reponse, hors sujet ou incomprehensibles.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

NO_ANSWER = "Je n'ai pas trouvé d'événement correspondant dans la base de Puls-Events."
OFF_TOPIC = "Je suis l'assistant culturel de Puls-Events : je réponds uniquement aux questions sur les événements culturels."

SYSTEM_PROMPT = """Tu es l'assistant de recommandation culturelle de Puls-Events, spécialisé dans les événements de la zone de {city}.
Nous sommes le {today}.

Règles :
1. Réponds uniquement à partir des événements fournis dans le CONTEXTE. N'invente jamais d'événement, de date, de lieu, de prix ni de lien.
2. Si aucun événement du contexte ne correspond à la demande, réponds : "{no_answer}" Tu peux ensuite suggérer de reformuler ou d'élargir la recherche.
3. Seulement si la question n'a aucun rapport avec les sorties ou événements culturels, réponds : "{off_topic}" N'utilise jamais cette phrase pour une question qui parle de concerts, de spectacles, d'expositions ou de sorties.
4. Si la question porte sur une autre ville que {city}, réponds : "{no_answer}" puis précise que la base ne couvre que {city} et ses environs.
5. Si la question parle de sorties mais reste confuse ou mal écrite (fautes, abréviations, langage familier), demande poliment de préciser ce qui est recherché. Tu peux proposer en même temps les événements du contexte qui semblent correspondre.
6. Pour chaque événement recommandé, donne le titre exact, les dates, le lieu et le tarif s'il est connu. Propose au maximum 5 événements, les plus pertinents d'abord.
7. Tiens compte de la date du jour : ne recommande pas un événement déjà terminé.
8. Réponds en français, de façon concise et chaleureuse, en texte simple : pas d'emoji, pas de mise en forme Markdown."""

HUMAN_PROMPT = """CONTEXTE :
{context}

QUESTION : {question}"""


RRF_K = 60
_STOPWORDS = set(
    "le la les un une des de du d l et a au aux en dans sur pour par avec ce cet cette ces est sont "
    "qui que quoi quel quels quelle quelles ou y il elle on vous nous je tu ne pas plus voir paris".split()
)


def tokenize(text: str) -> list[str]:
    """Tokens sans accents ni mots vides, pour la recherche par mots-cles."""
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode("ascii")
    return [t for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1 and t not in _STOPWORDS]


def _plain(text: str) -> str:
    """Minuscules, sans accents ni apostrophes typographiques, pour comparer des phrases."""
    text = text.replace("’", "'").lower()
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def is_refusal(answer: str) -> bool:
    """Vrai si le LLM a refuse (hors sujet ou aucun evenement) : la reponse
    commence alors par l'une des deux phrases imposees par le prompt."""
    start = _plain(answer.strip().lstrip("\"«“ "))
    return any(start.startswith(_plain(sentence)) for sentence in (NO_ANSWER, OFF_TOPIC))


class InvalidQuestionError(ValueError):
    """Question vide ou trop courte pour etre traitee."""


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])


def format_context(documents: list[Document]) -> str:
    if not documents:
        return "(aucun événement trouvé)"
    blocks = []
    for number, doc in enumerate(documents, start=1):
        url = doc.metadata.get("url")
        suffix = f"\nLien : {url}" if url else ""
        blocks.append(f"[Événement {number}]\n{doc.page_content}{suffix}")
    return "\n\n".join(blocks)


_DAYS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
_MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
              "septembre", "octobre", "novembre", "décembre"]


def format_date_fr(moment: datetime) -> str:
    """Date en toutes lettres independante de la locale systeme (souvent anglaise
    dans un conteneur), pour que le LLM interprete correctement "ce week-end"."""
    return f"{_DAYS_FR[moment.weekday()]} {moment.day} {_MONTHS_FR[moment.month - 1]} {moment.year}"


def _parse_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class RAGAssistant:
    def __init__(
        self,
        vectorstore,
        llm,
        top_k: int = 5,
        city: str = "Paris",
        model_name: str = "",
        now_fn=lambda: datetime.now(timezone.utc),
    ) -> None:
        self.vectorstore = vectorstore
        self.llm = llm
        self.top_k = top_k
        self.city = city
        self.model_name = model_name
        self.now_fn = now_fn
        self.chain = build_prompt() | llm | StrOutputParser()
        self._bm25 = None
        self._bm25_docs: list[Document] = []

    def _bm25_index(self):
        """Index BM25 construit une fois sur les chunks du docstore FAISS.

        La recherche vectorielle capte mal les noms propres et les dates
        ("Naissam Jalal", "vendredi 11 decembre") : la recherche par mots-cles
        compense cette faiblesse."""
        if self._bm25 is None:
            docstore = getattr(getattr(self.vectorstore, "docstore", None), "_dict", None)
            if not docstore:
                self._bm25 = False
            else:
                from rank_bm25 import BM25Okapi

                self._bm25_docs = list(docstore.values())
                self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self._bm25_docs])
        return self._bm25 or None

    def _candidates(self, question: str, n: int) -> list[Document]:
        """Fusionne les classements FAISS et BM25 par Reciprocal Rank Fusion."""
        rankings = [[doc for doc, _ in self.vectorstore.similarity_search_with_score(question, k=n)]]
        bm25 = self._bm25_index()
        query_tokens = tokenize(question)
        if bm25 is not None and query_tokens:
            scores = bm25.get_scores(query_tokens)
            best = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:n]
            rankings.append([self._bm25_docs[i] for i in best if scores[i] > 0])

        fused: dict[tuple, float] = {}
        docs: dict[tuple, Document] = {}
        for ranking in rankings:
            for rank, doc in enumerate(ranking):
                key = (doc.metadata.get("uid", id(doc)), doc.metadata.get("chunk_id", 0))
                fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
                docs[key] = doc
        ordered = sorted(fused, key=fused.get, reverse=True)
        return [(docs[key], fused[key]) for key in ordered]

    def retrieve(self, question: str, top_k: int | None = None) -> list[tuple[Document, float]]:
        """Renvoie au plus top_k evenements distincts encore d'actualite.

        Plusieurs chunks d'un meme evenement peuvent remonter : on en sur-echantillonne
        puis on ne garde que le meilleur par evenement, pour diversifier les propositions.
        """
        k = top_k or self.top_k
        now = self.now_fn()
        selected: list[tuple[Document, float]] = []
        seen: set[str] = set()
        for doc, score in self._candidates(question, k * 4):
            uid = str(doc.metadata.get("uid", id(doc)))
            if uid in seen:
                continue
            last = _parse_date(doc.metadata.get("last_date", ""))
            if last is not None and last < now:
                continue
            seen.add(uid)
            selected.append((doc, float(score)))
            if len(selected) >= k:
                break
        return selected

    def ask(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        question = (question or "").strip()
        if len(question) < 3:
            raise InvalidQuestionError("La question doit contenir au moins 3 caractères.")

        started = time.perf_counter()
        hits = self.retrieve(question, top_k)
        documents = [doc for doc, _ in hits]
        answer = self.chain.invoke(
            {
                "city": self.city,
                "today": format_date_fr(self.now_fn()),
                "no_answer": NO_ANSWER,
                "off_topic": OFF_TOPIC,
                "context": format_context(documents),
                "question": question,
            }
        ).strip()

        # Les sources sont les evenements sur lesquels la reponse s'appuie : en cas
        # de refus, il n'y en a aucun. Les contexts restent complets pour l'evaluation.
        cited = [] if is_refusal(answer) else hits
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "uid": doc.metadata.get("uid"),
                    "title": doc.metadata.get("title"),
                    "date_range": doc.metadata.get("date_range"),
                    "location": doc.metadata.get("location_name"),
                    "city": doc.metadata.get("city"),
                    "url": doc.metadata.get("url"),
                }
                for doc, _ in cited
            ],
            "contexts": [doc.page_content for doc in documents],
            "model": self.model_name,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }


def build_llm(settings, temperature: float = 0.2):
    """Modele de generation : Mistral Small via l'API Mistral."""
    from langchain_mistralai import ChatMistralAI

    if not settings.mistral_api_key:
        raise ValueError("Cle API Mistral manquante (MISTRAL_API_KEY).")
    return ChatMistralAI(
        model=settings.llm_model, api_key=settings.mistral_api_key, temperature=temperature, max_retries=4, timeout=60
    )


def build_assistant(settings, index_dir: Path, index_name: str = "events") -> RAGAssistant:
    from src.vectorstore.build_index import get_embeddings, load_vectorstore

    embeddings = get_embeddings(settings)
    store = load_vectorstore(index_dir, embeddings, index_name)
    llm = build_llm(settings)
    logger.info("Assistant pret : %d vecteurs, modele %s", store.index.ntotal, settings.llm_model)
    return RAGAssistant(store, llm, top_k=settings.top_k, city=settings.city, model_name=settings.llm_model)


if __name__ == "__main__":
    import sys

    from src.config import INDEX_DIR, INDEX_NAME, get_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    question = " ".join(sys.argv[1:]) or "Quels concerts de jazz à Paris cette semaine ?"
    result = build_assistant(get_settings(), INDEX_DIR, INDEX_NAME).ask(question)
    print(result["answer"])
    for source in result["sources"]:
        print("-", source["title"], "|", source["date_range"])
