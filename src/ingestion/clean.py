"""Nettoyage et normalisation des evenements bruts Open Agenda.

Anomalies traitees :
- champs multilingues (dict {"fr": ..., "en": ...}) ou deja monolingues (str) ;
- HTML et Markdown residuels dans les descriptions, entites HTML, espaces insecables ;
- champs manquants (description longue absente, mots-cles vides, lieu incomplet) ;
- doublons (meme uid, ou meme titre au meme lieu a la meme date) ;
- villes ecrites de facon heterogene ("Paris 05" -> "Paris") ;
- evenements trop anciens (fin anterieure a la fenetre de recence).
"""

from __future__ import annotations

import html
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PREFERRED_LANGS = ("fr", "en")

_TAG_RE = re.compile(r"<[^>]+>")
_BR_RE = re.compile(r"<\s*(br|/p|/li|/h\d)\s*/?>", re.IGNORECASE)
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*)(.+?)\1")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_SPACES_RE = re.compile(r"[ \t  ]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_PARIS_DISTRICT_RE = re.compile(
    r"^paris([\s-]*(\(75\)|\d{1,2}(e|er|eme)?([\s-]*arrondissement)?))?$", re.IGNORECASE
)


def pick_lang(value: Any) -> str:
    """Renvoie le texte dans la langue preferee, quel que soit le format recu."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for lang in PREFERRED_LANGS:
            if value.get(lang):
                return pick_lang(value[lang])
        for item in value.values():
            if item:
                return pick_lang(item)
        return ""
    if isinstance(value, list):
        return ", ".join(pick_lang(v) for v in value if v)
    return str(value)


def clean_text(text: str) -> str:
    """Retire HTML et Markdown, normalise les espaces en gardant les paragraphes."""
    if not text:
        return ""
    text = _BR_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_EMPHASIS_RE.sub(r"\2", text)
    text = _MD_BULLET_RE.sub("- ", text)
    text = _SPACES_RE.sub(" ", text)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def normalize_keywords(value: Any) -> list[str]:
    if isinstance(value, dict):
        for lang in PREFERRED_LANGS:
            if value.get(lang):
                value = value[lang]
                break
        else:
            value = next((v for v in value.values() if v), [])
    if isinstance(value, str):
        value = [part for part in value.split(",")]
    if not isinstance(value, list):
        return []
    seen: dict[str, str] = {}
    for keyword in value:
        cleaned = clean_text(pick_lang(keyword))
        if cleaned and cleaned.lower() not in seen:
            seen[cleaned.lower()] = cleaned
    return list(seen.values())


def normalize_city(city: str) -> str:
    city = clean_text(city or "")
    if _PARIS_DISTRICT_RE.match(city):
        return "Paris"
    return city


def parse_datetime(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _timing_bounds(raw: dict[str, Any]) -> tuple[datetime | None, datetime | None]:
    first = parse_datetime((raw.get("firstTiming") or {}).get("begin"))
    last = parse_datetime((raw.get("lastTiming") or {}).get("end"))
    timings = raw.get("timings") or []
    if (first is None or last is None) and timings:
        begins = [d for d in (parse_datetime(t.get("begin")) for t in timings) if d]
        ends = [d for d in (parse_datetime(t.get("end")) for t in timings) if d]
        first = first or (min(begins) if begins else None)
        last = last or (max(ends) if ends else None)
    return first, last


def build_document_text(event: dict[str, Any]) -> str:
    """Texte indexe : les champs utiles a la recherche sont regroupes et etiquetes,
    ce qui aide autant l'embedding que le LLM a relier une question a un evenement."""
    parts = [f"Titre : {event['title']}"]
    if event.get("date_range") or event.get("first_date"):
        dates = event.get("date_range") or ""
        bounds = f"du {event.get('first_date', '')[:10]} au {event.get('last_date', '')[:10]}"
        parts.append(f"Dates : {dates} ({bounds})".replace(" ()", ""))
    location = ", ".join(
        p for p in (event.get("location_name"), event.get("address"), event.get("city")) if p
    )
    if location:
        parts.append(f"Lieu : {location}")
    if event.get("keywords"):
        parts.append(f"Categories : {', '.join(event['keywords'])}")
    if event.get("conditions"):
        parts.append(f"Conditions / tarif : {event['conditions']}")
    if event.get("description"):
        parts.append(f"Resume : {event['description']}")
    if event.get("long_description"):
        parts.append(f"Description : {event['long_description']}")
    return "\n".join(parts)


def clean_event(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Renvoie un evenement normalise, ou None si les champs essentiels manquent."""
    uid = raw.get("uid")
    title = clean_text(pick_lang(raw.get("title")))
    if not uid or not title:
        return None

    description = clean_text(pick_lang(raw.get("description")))
    long_description = clean_text(pick_lang(raw.get("longDescription")))
    # Une description longue identique au resume n'apporte rien a l'index.
    if long_description == description:
        long_description = ""
    if not description and long_description:
        description = long_description[:300]
        if len(long_description) <= 300:
            long_description = ""

    location = raw.get("location") or {}
    first, last = _timing_bounds(raw)

    event = {
        "uid": str(uid),
        "title": title,
        "description": description,
        "long_description": long_description,
        "keywords": normalize_keywords(raw.get("keywords")),
        "location_name": clean_text(location.get("name") or ""),
        "address": clean_text(location.get("address") or ""),
        "city": normalize_city(location.get("city") or ""),
        "postal_code": str(location.get("postalCode") or ""),
        "latitude": location.get("latitude"),
        "longitude": location.get("longitude"),
        "first_date": first.isoformat() if first else "",
        "last_date": last.isoformat() if last else "",
        "date_range": clean_text(pick_lang(raw.get("dateRange"))),
        "conditions": clean_text(pick_lang(raw.get("conditions"))),
        "url": raw.get("canonicalUrl") or "",
    }
    event["text"] = build_document_text(event)
    return event


def is_recent(event: dict[str, Any], now: datetime, lookback_days: int) -> bool:
    last = parse_datetime(event.get("last_date"))
    if last is None:
        # Sans date, l'evenement ne peut pas etre situe dans le temps : on l'ecarte.
        return False
    return last >= now - timedelta(days=lookback_days)


def deduplicate(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_uids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique = []
    for event in events:
        key = (event["title"].lower(), event["location_name"].lower(), event["first_date"][:10])
        if event["uid"] in seen_uids or key in seen_keys:
            continue
        seen_uids.add(event["uid"])
        seen_keys.add(key)
        unique.append(event)
    return unique


def clean_events(
    raw_events: list[dict[str, Any]],
    now: datetime | None = None,
    lookback_days: int = 365,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    now = now or datetime.now(timezone.utc)
    stats = {"raw": len(raw_events), "invalid": 0, "too_old": 0, "duplicates": 0}
    cleaned = []
    for raw in raw_events:
        event = clean_event(raw)
        if event is None:
            stats["invalid"] += 1
            continue
        if not is_recent(event, now, lookback_days):
            stats["too_old"] += 1
            continue
        cleaned.append(event)
    unique = deduplicate(cleaned)
    stats["duplicates"] = len(cleaned) - len(unique)
    stats["clean"] = len(unique)
    return unique, stats


def run(input_path: Path, output_path: Path, lookback_days: int = 365) -> dict[str, int]:
    with input_path.open(encoding="utf-8") as handle:
        raw_events = json.load(handle)
    events, stats = clean_events(raw_events, lookback_days=lookback_days)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(events, handle, ensure_ascii=False, indent=1)
    logger.info("Nettoyage : %s", stats)
    return stats


if __name__ == "__main__":
    from src.config import CLEAN_EVENTS_PATH, RAW_EVENTS_PATH, get_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(RAW_EVENTS_PATH, CLEAN_EVENTS_PATH, get_settings().lookback_days))
