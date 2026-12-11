"""Tests du nettoyage des evenements."""

import json
from datetime import datetime, timezone

import pytest

from src.ingestion import clean

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _raw(**overrides):
    base = {
        "uid": 1,
        "title": {"fr": "Concert de jazz", "en": "Jazz concert"},
        "description": {"fr": "Un <b>super</b> concert &amp; plus"},
        "longDescription": {"fr": "<p>Premier paragraphe</p><p>**Tarif :** 10 euros</p>"},
        "keywords": {"fr": ["Concert", "concert", "Jazz"]},
        "location": {"name": "New Morning", "address": "7 rue des Petites Ecuries", "city": "Paris 10e", "postalCode": "75010"},
        "firstTiming": {"begin": "2026-12-10T20:00:00+01:00", "end": "2026-12-10T23:00:00+01:00"},
        "lastTiming": {"begin": "2026-12-12T20:00:00+01:00", "end": "2026-12-12T23:00:00+01:00"},
        "dateRange": {"fr": "10 - 12 decembre"},
        "conditions": "Payant",
        "canonicalUrl": "https://openagenda.com/e/1",
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, ""),
        ("deja monolingue", "deja monolingue"),
        ({"fr": "bonjour", "en": "hello"}, "bonjour"),
        ({"fr": "", "en": "hello"}, "hello"),
        ({"de": "hallo"}, "hallo"),
        ({}, ""),
        (["a", "b"], "a, b"),
    ],
)
def test_pick_lang(value, expected):
    assert clean.pick_lang(value) == expected


def test_clean_text_removes_html_markdown_and_entities():
    text = "<p>Hello&nbsp;<b>world</b></p><br/>**Gras** et [lien](http://x.y)\n-   item un"
    result = clean.clean_text(text)
    assert "<" not in result and "**" not in result and "&nbsp;" not in result
    assert "Gras et lien" in result
    assert "- item un" in result


def test_clean_text_collapses_blank_lines():
    assert clean.clean_text("a\n\n\n\n\nb") == "a\n\nb"


def test_normalize_keywords_dedupes_case_insensitively():
    assert clean.normalize_keywords({"fr": ["Jazz", "jazz", " Concert "]}) == ["Jazz", "Concert"]
    assert clean.normalize_keywords(None) == []
    assert clean.normalize_keywords("Expo, Photo") == ["Expo", "Photo"]


@pytest.mark.parametrize("city", ["Paris", "Paris 05", "paris 10e", "Paris 1er"])
def test_normalize_city_merges_paris_districts(city):
    assert clean.normalize_city(city) == "Paris"


def test_normalize_city_keeps_other_cities():
    assert clean.normalize_city("Montreuil") == "Montreuil"


def test_clean_event_builds_expected_fields():
    event = clean.clean_event(_raw())
    assert event["uid"] == "1"
    assert event["title"] == "Concert de jazz"
    assert event["description"] == "Un super concert & plus"
    assert "Tarif : 10 euros" in event["long_description"]
    assert event["keywords"] == ["Concert", "Jazz"]
    assert event["city"] == "Paris"
    assert event["first_date"].startswith("2026-12-10")
    assert event["last_date"].startswith("2026-12-12")
    assert "Lieu : New Morning" in event["text"]
    assert "Categories : Concert, Jazz" in event["text"]


def test_clean_event_rejects_missing_title_or_uid():
    assert clean.clean_event(_raw(title=None)) is None
    assert clean.clean_event(_raw(title={"fr": "  "})) is None
    assert clean.clean_event(_raw(uid=None)) is None


def test_clean_event_handles_missing_optional_fields():
    raw = _raw(longDescription=None, keywords=None, location=None, conditions=None, dateRange=None)
    event = clean.clean_event(raw)
    assert event["long_description"] == ""
    assert event["keywords"] == []
    assert event["city"] == ""
    assert "Titre : Concert de jazz" in event["text"]


def test_short_description_falls_back_to_long_description():
    event = clean.clean_event(_raw(description=None, longDescription={"fr": "Texte long"}))
    assert event["description"] == "Texte long"
    # Le meme texte n'est pas duplique dans les deux champs.
    assert event["long_description"] == ""


def test_dates_fall_back_to_timings():
    raw = _raw(firstTiming=None, lastTiming=None, timings=[
        {"begin": "2026-12-05T10:00:00+01:00", "end": "2026-12-05T12:00:00+01:00"},
        {"begin": "2026-12-20T10:00:00+01:00", "end": "2026-12-20T12:00:00+01:00"},
    ])
    event = clean.clean_event(raw)
    assert event["first_date"].startswith("2026-12-05")
    assert event["last_date"].startswith("2026-12-20")


def test_old_and_undated_events_are_filtered():
    old = _raw(uid=2, lastTiming={"end": "2025-01-01T10:00:00+01:00"})
    undated = _raw(uid=3, firstTiming=None, lastTiming=None, timings=[])
    events, stats = clean.clean_events([_raw(), old, undated], now=NOW, lookback_days=365)
    assert [e["uid"] for e in events] == ["1"]
    assert stats["too_old"] == 2


def test_duplicates_are_removed():
    same_uid = _raw()
    same_content = _raw(uid=99)
    other_date = _raw(uid=100, firstTiming={"begin": "2026-12-11T20:00:00+01:00"})
    events, stats = clean.clean_events([_raw(), same_uid, same_content, other_date], now=NOW)
    assert [e["uid"] for e in events] == ["1", "100"]
    assert stats["duplicates"] == 2


def test_run_writes_clean_file(tmp_path):
    raw_path = tmp_path / "raw.json"
    out_path = tmp_path / "out" / "clean.json"
    raw_path.write_text(json.dumps([_raw(), _raw(uid=None)]), encoding="utf-8")

    stats = clean.run(raw_path, out_path, lookback_days=100000)

    assert stats["clean"] == 1 and stats["invalid"] == 1
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved[0]["title"] == "Concert de jazz"
