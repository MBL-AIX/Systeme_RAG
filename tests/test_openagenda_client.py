from unittest.mock import MagicMock

import pytest

from src.ingestion.openagenda_client import OpenAgendaClient, OpenAgendaError


def fake_response(status=200, payload=None):
    resp = MagicMock(status_code=status, text="erreur")
    resp.json.return_value = payload or {}
    return resp


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(OpenAgendaClient._get.retry, "wait", lambda *a, **k: 0)


def test_pagination_with_after_cursor():
    session = MagicMock()
    session.get.side_effect = [
        fake_response(payload={"events": [{"uid": 1}, {"uid": 2}], "after": [10, "abc"]}),
        fake_response(payload={"events": [{"uid": 3}], "after": None}),
    ]
    events = OpenAgendaClient("key", session=session).fetch_events("648405")

    assert [e["uid"] for e in events] == [1, 2, 3]
    # le curseur doit partir sous forme de liste, sinon l'API repond 400
    assert session.get.call_args_list[1].kwargs["params"]["after[]"] == ["10", "abc"]


def test_max_events():
    session = MagicMock()
    session.get.return_value = fake_response(payload={"events": [{"uid": i} for i in range(5)], "after": [1]})
    assert len(OpenAgendaClient("key", session=session).fetch_events("1", max_events=3)) == 3


def test_retry_on_server_error():
    session = MagicMock()
    session.get.side_effect = [fake_response(503), fake_response(payload={"events": [{"uid": 7}]})]
    assert OpenAgendaClient("key", session=session).fetch_events("1") == [{"uid": 7}]


def test_no_retry_on_client_error():
    session = MagicMock()
    session.get.return_value = fake_response(400)
    with pytest.raises(OpenAgendaError):
        OpenAgendaClient("key", session=session).fetch_events("1")
    assert session.get.call_count == 1
