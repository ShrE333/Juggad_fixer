"""The configured WAHA session must get our webhook automatically (and only that session)."""

import asyncio
import json

import httpx

from app.channels import waha as w
from app.config import get_settings


def _fake_waha(sessions: dict, calls: list):
    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        name = req.url.path.rsplit("/", 1)[1]
        if req.method == "PUT" and req.url.path.startswith("/api/sessions/"):
            body = json.loads(req.content)
            sessions[body["name"]]["config"] = body["config"]
            return httpx.Response(200, json=sessions[body["name"]])
        if req.method == "GET" and req.url.path.startswith("/api/sessions/"):
            if name in sessions:
                return httpx.Response(200, json=sessions[name])
            return httpx.Response(404, json={})
        return httpx.Response(200, json={})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _use(monkeypatch, sessions, calls, session="default"):
    monkeypatch.setattr(get_settings(), "waha_session", session)
    monkeypatch.setattr(w, "_http", _fake_waha(sessions, calls))


def test_session_gets_webhook_once_and_keeps_others(monkeypatch):
    other = {"url": "https://n8n.example.com/hook", "events": ["message"]}
    sessions = {
        "default": {"name": "default", "status": "WORKING", "config": {"webhooks": [other]}},
        "other_session": {"name": "other_session", "status": "WORKING", "config": {}},
    }
    calls: list = []
    _use(monkeypatch, sessions, calls)

    first = asyncio.run(w.sync_sessions())
    assert first["webhook_added"] is True and first["status"] == "WORKING"
    hooks = sessions["default"]["config"]["webhooks"]
    assert other in hooks and w.our_webhook() in hooks
    assert sessions["other_session"]["config"] == {}              # only the configured session is touched

    calls.clear()
    assert asyncio.run(w.sync_sessions())["webhook_added"] is False   # idempotent
    assert not [c for c in calls if c[0] == "PUT"]


def test_stale_webhook_is_replaced(monkeypatch):
    stale = {"url": "https://old.example.com/webhook/waha?secret=old", "events": ["message.any"]}
    sessions = {"default": {"name": "default", "status": "STOPPED", "config": {"webhooks": [stale]}}}
    _use(monkeypatch, sessions, [])
    asyncio.run(w.sync_sessions())
    assert sessions["default"]["config"]["webhooks"] == [w.our_webhook()]


def test_same_url_with_old_events_is_updated(monkeypatch):
    old = {**w.our_webhook(), "events": ["message.any", "session.status"]}
    sessions = {"default": {"name": "default", "status": "WORKING", "config": {"webhooks": [old]}}}
    _use(monkeypatch, sessions, [])
    assert asyncio.run(w.sync_sessions())["webhook_added"] is True
    assert sessions["default"]["config"]["webhooks"][0]["events"] == ["message", "session.status"]


def test_missing_session_is_not_an_error(monkeypatch):
    _use(monkeypatch, {}, [], session="nope")
    assert asyncio.run(w.sync_sessions())["status"] is None
