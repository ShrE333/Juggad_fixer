"""Regressions from a real local run: WAHA unreachable must not crash, and the live-call
AI's tool arguments are checked before they reach the triage engine."""

import asyncio

import httpx
from fastapi.testclient import TestClient

from app.channels import waha as w
from app.live.session import _clean_attrs, _kb_matches


def _unreachable_client():
    def boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 11001] getaddrinfo failed", request=req)
    return httpx.AsyncClient(transport=httpx.MockTransport(boom))


def test_connect_returns_503_not_500_when_waha_is_down(monkeypatch):
    monkeypatch.setattr(w, "_http", _unreachable_client())
    from app.main import app

    r = TestClient(app).post("/api/connect")
    assert r.status_code == 503
    assert "unreachable" in r.json()["detail"]


def test_sync_survives_waha_down(monkeypatch):
    monkeypatch.setattr(w, "_http", _unreachable_client())
    assert asyncio.run(w.sync_sessions()) == {"sessions": [], "webhook_added": []}
    assert w.waha.unreachable


def test_wrong_playbook_is_rejected():
    # What the live model actually sent for a wireless mouse:
    assert not _kb_matches("table_fan", "wireless mouse wireless mouse not working despite battery check")
    assert _kb_matches("table_fan", "table fan not spinning")
    assert _kb_matches("mixer_grinder", "Mixer jar not turning")
    assert not _kb_matches("no_such_device", "anything")


def test_invalid_enum_values_are_dropped():
    attrs = _clean_attrs({"access": "inside", "skill": "basic", "energy_sources": ["mains_electricity", "magic"],
                          "safety_critical": False})
    assert attrs == {"skill": "basic", "energy_sources": ["mains_electricity"], "safety_critical": False}
