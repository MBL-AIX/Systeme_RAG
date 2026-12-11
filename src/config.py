"""Configuration centralisee : variables d'environnement et chemins de donnees.

Toutes les valeurs sensibles (cles API) proviennent du fichier .env ou de
l'environnement du conteneur, jamais du code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent

# override=False : une variable deja definie (Docker, CI) reste prioritaire sur le .env.
load_dotenv(ROOT_DIR / ".env", override=False)

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"

RAW_EVENTS_PATH = RAW_DIR / "events_raw.json"
CLEAN_EVENTS_PATH = PROCESSED_DIR / "events_clean.json"
INDEX_NAME = "events"
INDEX_METADATA_PATH = INDEX_DIR / "metadata.json"
# Cache des modeles d'embedding locaux (telecharges une seule fois).
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"La variable {name} doit etre un entier (recu : {value!r})") from exc


@dataclass(frozen=True)
class Settings:
    mistral_api_key: str
    openagenda_api_key: str
    agenda_uid: str
    city: str
    llm_provider: str
    llm_model: str
    ollama_base_url: str
    embed_provider: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_events: int
    lookback_days: int

    @property
    def has_mistral_key(self) -> bool:
        return bool(self.mistral_api_key)


def get_settings() -> Settings:
    """Relit l'environnement a chaque appel, ce qui simplifie les tests.

    Deux fournisseurs possibles pour chaque brique :
    - generation : "ollama" (modele Mistral open source execute en local, gratuit)
      ou "mistral" (API payante de Mistral) ;
    - embeddings : "local" (fastembed, modele multilingue sur CPU, gratuit)
      ou "mistral" (mistral-embed via l'API).
    """
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    embed_provider = os.getenv("EMBED_PROVIDER", "local").lower()
    if llm_provider == "mistral":
        llm_model = os.getenv("MISTRAL_LLM_MODEL", "mistral-small-latest")
    else:
        llm_model = os.getenv("OLLAMA_MODEL", "ministral-3:3b")
    if embed_provider == "mistral":
        embed_model = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")
    else:
        embed_model = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    # Le modele local tronque au-dela de 128 tokens : des chunks plus courts evitent
    # de perdre la fin des passages.
    default_chunk, default_overlap = (800, 120) if embed_provider == "mistral" else (450, 80)
    return Settings(
        mistral_api_key=os.getenv("MISTRAL_API_KEY", ""),
        openagenda_api_key=os.getenv("OPENAGENDA_API_KEY", ""),
        agenda_uid=os.getenv("OPENAGENDA_AGENDA_UID", ""),
        city=os.getenv("OPENAGENDA_CITY", "Paris"),
        llm_provider=llm_provider,
        llm_model=llm_model,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        embed_provider=embed_provider,
        embed_model=embed_model,
        chunk_size=_int_env("CHUNK_SIZE", default_chunk),
        chunk_overlap=_int_env("CHUNK_OVERLAP", default_overlap),
        top_k=_int_env("RETRIEVER_TOP_K", 5),
        # 0 signifie "pas de limite" : tout l'agenda est recupere.
        max_events=_int_env("MAX_EVENTS", 0),
        lookback_days=_int_env("LOOKBACK_DAYS", 365),
    )


def ensure_data_dirs() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
