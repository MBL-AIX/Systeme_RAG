"""Pipeline complet en une commande : ingestion Open Agenda -> nettoyage -> index FAISS.

Usage :
    python -m scripts.run_pipeline              # tout reconstruire
    python -m scripts.run_pipeline --skip-fetch # reutiliser les donnees brutes deja telechargees
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any

from src import config
from src.ingestion.clean import run as run_clean
from src.ingestion.openagenda_client import fetch_and_save
from src.vectorstore.build_index import rebuild_index

logger = logging.getLogger("pipeline")


def run_pipeline(skip_fetch: bool = False) -> dict[str, Any]:
    settings = config.get_settings()
    config.ensure_data_dirs()
    started = time.perf_counter()

    if skip_fetch and config.RAW_EVENTS_PATH.exists():
        logger.info("Etape 1/3 ignoree : donnees brutes existantes (%s)", config.RAW_EVENTS_PATH)
    else:
        logger.info("Etape 1/3 : recuperation des evenements Open Agenda (agenda %s)", settings.agenda_uid)
        fetch_and_save(settings.openagenda_api_key, settings.agenda_uid, config.RAW_EVENTS_PATH, settings.max_events)

    logger.info("Etape 2/3 : nettoyage")
    clean_stats = run_clean(config.RAW_EVENTS_PATH, config.CLEAN_EVENTS_PATH, settings.lookback_days)

    logger.info("Etape 3/3 : vectorisation et index FAISS")
    metadata = rebuild_index(
        settings, config.CLEAN_EVENTS_PATH, config.INDEX_DIR, config.INDEX_METADATA_PATH, config.INDEX_NAME
    )
    metadata["cleaning"] = clean_stats
    metadata["pipeline_seconds"] = round(time.perf_counter() - started, 1)
    logger.info("Pipeline termine en %.1f s", metadata["pipeline_seconds"])
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-fetch", action="store_true", help="Ne pas rappeler l'API Open Agenda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    print(run_pipeline(skip_fetch=args.skip_fetch))


if __name__ == "__main__":
    main()
