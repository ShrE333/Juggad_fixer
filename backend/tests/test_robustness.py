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


def test_bot_endpoint_reports_unreachable_when_waha_is_down(monkeypatch):
    monkeypatch.setattr(w, "_http", _unreachable_client())
    from app.config import get_settings
    from app.main import app

    monkeypatch.setattr(get_settings(), "bot_number", "919812345678")
    r = TestClient(app).get("/api/bot")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "UNREACHABLE"
    assert body["wa_link"] == "https://wa.me/919812345678?text=jugaad"


def test_sync_survives_waha_down(monkeypatch):
    monkeypatch.setattr(w, "_http", _unreachable_client())
    out = asyncio.run(w.sync_sessions())
    assert out["webhook_added"] is False and out["status"] is None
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
