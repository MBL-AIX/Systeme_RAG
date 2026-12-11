"""Recherche d'agendas Open Agenda par mot-cle (ville, nom d'agenda).

Sert a trouver l'UID a placer dans OPENAGENDA_AGENDA_UID.

Usage :
    python -m scripts.find_agenda "Que faire a Paris"
"""

from __future__ import annotations

import argparse

from src.config import get_settings
from src.ingestion.openagenda_client import OpenAgendaClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Recherche d'agendas Open Agenda")
    parser.add_argument("query", nargs="?", default="Que faire à Paris")
    parser.add_argument("--size", type=int, default=10)
    args = parser.parse_args()

    client = OpenAgendaClient(get_settings().openagenda_api_key)
    agendas = client.search_agendas(args.query, size=args.size)
    if not agendas:
        print("Aucun agenda trouve.")
        return
    for agenda in agendas:
        official = "officiel" if agenda.get("official") else ""
        print(f"{agenda.get('uid'):>10}  {agenda.get('title')}  {official}  {agenda.get('url') or ''}")


if __name__ == "__main__":
    main()
