"""Client minimal pour l'API Open Agenda v2.

Points notables :
- la pagination repose sur un curseur `after` renvoye par l'API ; il doit etre
  renvoye sous forme de liste (`after[]=a&after[]=b`), une chaine JSON
  provoquant une erreur 400 "invalid after value" ;
- les erreurs transitoires (timeout, 429, 5xx) sont rejouees avec un backoff
  exponentiel, les erreurs client (4xx) remontent immediatement.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openagenda.com/v2"
MAX_PAGE_SIZE = 100


class OpenAgendaError(RuntimeError):
    """Erreur non recuperable renvoyee par l'API Open Agenda."""


class _TransientHTTPError(RuntimeError):
    """Erreur HTTP qui merite une nouvelle tentative (429, 5xx)."""


class OpenAgendaClient:
    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        page_size: int = MAX_PAGE_SIZE,
        timeout: float = 30.0,
        base_url: str = BASE_URL,
    ) -> None:
        if not api_key:
            raise ValueError("Cle API Open Agenda manquante (OPENAGENDA_API_KEY).")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.page_size = max(1, min(page_size, MAX_PAGE_SIZE))
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(
            (requests.ConnectionError, requests.Timeout, _TransientHTTPError)
        ),
    )
    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        query = {"key": self.api_key, **params}
        response = self.session.get(url, params=query, timeout=self.timeout)
        status = response.status_code
        if status == 429 or status >= 500:
            raise _TransientHTTPError(f"HTTP {status} sur {path}")
        if status >= 400:
            raise OpenAgendaError(f"HTTP {status} sur {path} : {response.text[:300]}")
        try:
            return response.json()
        except ValueError as exc:
            raise OpenAgendaError(f"Reponse non JSON sur {path}") from exc

    def search_agendas(self, query: str, size: int = 10) -> list[dict[str, Any]]:
        data = self._get("/agendas", {"search": query, "size": size})
        return data.get("agendas", [])

    def iter_events(
        self,
        agenda_uid: str | int,
        max_events: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Parcourt toutes les pages d'evenements d'un agenda.

        Par defaut seuls les evenements en cours ou a venir sont demandes :
        ce sont ceux qu'un assistant de recommandation peut proposer.
        """
        params: dict[str, Any] = {
            "size": self.page_size,
            "detailed": 1,
            "monolingual": "fr",
            "relative[]": ["current", "upcoming"],
        }
        if extra_params:
            params.update(extra_params)

        yielded = 0
        page = 0
        while True:
            page += 1
            data = self._get(f"/agendas/{agenda_uid}/events", params)
            events = data.get("events") or []
            logger.info("Page %d : %d evenements (total annonce : %s)", page, len(events), data.get("total"))
            for event in events:
                yield event
                yielded += 1
                if max_events and yielded >= max_events:
                    return
            after = data.get("after")
            if not events or not after:
                return
            params["after[]"] = [str(value) for value in after]

    def fetch_events(self, agenda_uid: str | int, max_events: int | None = None) -> list[dict[str, Any]]:
        return list(self.iter_events(agenda_uid, max_events=max_events))


def save_events(events: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(events, handle, ensure_ascii=False, indent=1)


def fetch_and_save(api_key: str, agenda_uid: str, output_path: Path, max_events: int = 0) -> int:
    if not agenda_uid:
        raise ValueError("UID d'agenda manquant (OPENAGENDA_AGENDA_UID).")
    client = OpenAgendaClient(api_key)
    events = client.fetch_events(agenda_uid, max_events=max_events or None)
    save_events(events, output_path)
    logger.info("%d evenements bruts sauvegardes dans %s", len(events), output_path)
    return len(events)


if __name__ == "__main__":
    from src.config import RAW_EVENTS_PATH, get_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    fetch_and_save(settings.openagenda_api_key, settings.agenda_uid, RAW_EVENTS_PATH, settings.max_events)
