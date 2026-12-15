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
    llm_model: str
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

    Tout passe par l'API Mistral : mistral-embed pour les vecteurs, Mistral
    Small pour la generation.
    """
    return Settings(
        mistral_api_key=os.getenv("MISTRAL_API_KEY", ""),
        openagenda_api_key=os.getenv("OPENAGENDA_API_KEY", ""),
        agenda_uid=os.getenv("OPENAGENDA_AGENDA_UID", ""),
        city=os.getenv("OPENAGENDA_CITY", "Paris"),
        llm_model=os.getenv("MISTRAL_LLM_MODEL", "mistral-small-latest"),
        embed_model=os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed"),
        chunk_size=_int_env("CHUNK_SIZE", 800),
        chunk_overlap=_int_env("CHUNK_OVERLAP", 120),
        top_k=_int_env("RETRIEVER_TOP_K", 5),
        # 0 signifie "pas de limite" : tout l'agenda est recupere.
        max_events=_int_env("MAX_EVENTS", 0),
        lookback_days=_int_env("LOOKBACK_DAYS", 365),
    )


def ensure_data_dirs() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
