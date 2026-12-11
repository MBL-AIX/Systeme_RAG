"""Tests du client Open Agenda : le reseau est entierement simule."""

from unittest.mock import MagicMock

import pytest
import requests

from src.ingestion import openagenda_client as oa
from src.ingestion.openagenda_client import OpenAgendaClient, OpenAgendaError


def _response(status=200, payload=None, text=""):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload if payload is not None else {}
    resp.text = text
    return resp


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    # Supprime l'attente du backoff pour garder des tests rapides.
    monkeypatch.setattr(OpenAgendaClient._get.retry, "wait", lambda *_args, **_kw: 0)


def test_api_key_is_required():
    with pytest.raises(ValueError):
        OpenAgendaClient(api_key="")


def test_page_size_is_capped():
    client = OpenAgendaClient("k", session=MagicMock(), page_size=500)
    assert client.page_size == 100


def test_pagination_sends_after_as_list():
    session = MagicMock()
    session.get.side_effect = [
        _response(payload={"events": [{"uid": 1}, {"uid": 2}], "after": [10, "abc"], "total": 3}),
        _response(payload={"events": [{"uid": 3}], "after": None, "total": 3}),
    ]
    client = OpenAgendaClient("secret", session=session, page_size=2)

    events = client.fetch_events("648405")

    assert [e["uid"] for e in events] == [1, 2, 3]
    assert session.get.call_count == 2
    first_params = session.get.call_args_list[0].kwargs["params"]
    second_params = session.get.call_args_list[1].kwargs["params"]
    assert "after[]" not in first_params
    assert second_params["after[]"] == ["10", "abc"]
    assert second_params["key"] == "secret"
    assert session.get.call_args_list[0].args[0].endswith("/agendas/648405/events")


def test_max_events_stops_early():
    session = MagicMock()
    session.get.return_value = _response(payload={"events": [{"uid": i} for i in range(5)], "after": [1]})
    client = OpenAgendaClient("k", session=session)

    events = client.fetch_events("1", max_events=3)

    assert len(events) == 3
    assert session.get.call_count == 1


def test_empty_page_stops_pagination():
    session = MagicMock()
    session.get.return_value = _response(payload={"events": [], "after": [1, 2]})
    client = OpenAgendaClient("k", session=session)
    assert client.fetch_events("1") == []
    assert session.get.call_count == 1


def test_transient_errors_are_retried():
    session = MagicMock()
    session.get.side_effect = [
        _response(status=503),
        requests.ConnectionError("coupure"),
        _response(payload={"events": [{"uid": 7}], "after": None}),
    ]
    client = OpenAgendaClient("k", session=session)

    assert client.fetch_events("1") == [{"uid": 7}]
    assert session.get.call_count == 3


def test_client_errors_are_not_retried():
    session = MagicMock()
    session.get.return_value = _response(status=400, text="invalid after value")
    client = OpenAgendaClient("k", session=session)

    with pytest.raises(OpenAgendaError, match="400"):
        client.fetch_events("1")
    assert session.get.call_count == 1


def test_retries_are_bounded():
    session = MagicMock()
    session.get.return_value = _response(status=429)
    client = OpenAgendaClient("k", session=session)

    with pytest.raises(oa._TransientHTTPError):
        client.fetch_events("1")
    assert session.get.call_count == 4


def test_search_agendas_returns_list():
    session = MagicMock()
    session.get.return_value = _response(payload={"agendas": [{"uid": 648405, "title": "Que faire a Paris"}]})
    client = OpenAgendaClient("k", session=session)

    agendas = client.search_agendas("Que faire a Paris")

    assert agendas[0]["uid"] == 648405
    assert session.get.call_args.kwargs["params"]["search"] == "Que faire a Paris"


def test_fetch_and_save_writes_json(tmp_path, monkeypatch):
    fake_client = MagicMock()
    fake_client.fetch_events.return_value = [{"uid": 1, "title": "Concert"}]
    monkeypatch.setattr(oa, "OpenAgendaClient", lambda key: fake_client)
    output = tmp_path / "raw" / "events.json"

    count = oa.fetch_and_save("k", "648405", output)

    assert count == 1
    assert "Concert" in output.read_text(encoding="utf-8")


def test_fetch_and_save_requires_uid(tmp_path):
    with pytest.raises(ValueError):
        oa.fetch_and_save("k", "", tmp_path / "x.json")
