from datetime import datetime, timezone

from src.ingestion import clean

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def raw_event(**changes):
    event = {
        "uid": 1,
        "title": {"fr": "Concert de jazz", "en": "Jazz concert"},
        "description": {"fr": "Un <b>super</b> concert &amp; plus"},
        "longDescription": {"fr": "<p>**Tarif :** 10 euros</p>"},
        "keywords": {"fr": ["Concert", "concert", "Jazz"]},
        "location": {"name": "New Morning", "city": "Paris 10e"},
        "firstTiming": {"begin": "2026-12-10T20:00:00+01:00"},
        "lastTiming": {"end": "2026-12-12T23:00:00+01:00"},
        "canonicalUrl": "https://openagenda.com/e/1",
    }
    event.update(changes)
    return event


def test_pick_lang():
    assert clean.pick_lang({"fr": "bonjour", "en": "hello"}) == "bonjour"
    assert clean.pick_lang({"en": "hello"}) == "hello"
    assert clean.pick_lang("deja en francais") == "deja en francais"
    assert clean.pick_lang(None) == ""


def test_clean_event():
    event = clean.clean_event(raw_event())
    assert event["title"] == "Concert de jazz"
    assert event["description"] == "Un super concert & plus"
    assert event["long_description"] == "Tarif : 10 euros"
    assert event["keywords"] == ["Concert", "Jazz"]
    assert event["city"] == "Paris"
    assert "Lieu : New Morning" in event["text"]


def test_missing_fields():
    assert clean.clean_event(raw_event(title=None)) is None
    event = clean.clean_event(raw_event(longDescription=None, keywords=None, location=None))
    assert event["keywords"] == [] and event["city"] == ""


def test_old_events_are_removed():
    old = raw_event(uid=2, lastTiming={"end": "2025-01-01T10:00:00+01:00"})
    events, stats = clean.clean_events([raw_event(), old], now=NOW)
    assert [e["uid"] for e in events] == ["1"]
    assert stats["too_old"] == 1


def test_duplicates_are_removed():
    same_event_other_uid = raw_event(uid=99)
    events, stats = clean.clean_events([raw_event(), raw_event(), same_event_other_uid], now=NOW)
    assert len(events) == 1
    assert stats["duplicates"] == 2
