"""Trois scenarios de demonstration envoyes a l'API en cours d'execution.

Usage :
    python -m scripts.demo_queries                       # http://localhost:8000
    python -m scripts.demo_queries --url http://hote:8000
"""

from __future__ import annotations

import argparse
import json
import sys

import requests

DEMO_QUESTIONS = [
    "Quels concerts de jazz à Paris cette semaine ?",
    "Je cherche une sortie gratuite en famille ce week-end, une idée ?",
    "Quelle est la capitale de l'Australie ?",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo de l'API Puls-Events")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    try:
        health = requests.get(f"{base}/health", timeout=10).json()
    except requests.RequestException as exc:
        print(f"API injoignable sur {base} : {exc}")
        return 1
    print("Etat du service :", json.dumps(health, ensure_ascii=False))

    for question in DEMO_QUESTIONS:
        print("\n" + "=" * 80)
        print("Question :", question)
        response = requests.post(f"{base}/ask", json={"question": question, "top_k": 5}, timeout=120)
        if response.status_code != 200:
            print(f"Erreur HTTP {response.status_code} : {response.text}")
            continue
        body = response.json()
        print("\nReponse :\n" + body["answer"])
        print(f"\nSources ({body['latency_ms']} ms, modele {body['model']}) :")
        for source in body["sources"]:
            print(f"  - {source['title']} | {source['date_range']} | {source['location']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
