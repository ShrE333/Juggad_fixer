"""Sessions linked by hand in the WAHA dashboard must get our webhook automatically."""

import asyncio
import json

import httpx

from app.channels import waha as w


def _fake_waha(sessions: dict, calls: list):
    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if req.method == "GET" and req.url.path == "/api/sessions":
            return httpx.Response(200, json=list(sessions.values()))
        if req.method == "PUT" and req.url.path.startswith("/api/sessions/"):
            body = json.loads(req.content)
            sessions[body["name"]]["config"] = body["config"]
            return httpx.Response(200, json=sessions[body["name"]])
        if req.method == "GET" and req.url.path.startswith("/api/sessions/"):
            return httpx.Response(200, json=sessions[req.url.path.rsplit("/", 1)[1]])
        return httpx.Response(200, json={})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_dashboard_session_gets_webhook_once(monkeypatch):
    other = {"url": "https://n8n.example.com/hook", "events": ["message"]}
    sessions = {
        "default": {"name": "default", "status": "SCAN_QR_CODE", "config": {"webhooks": [other]}},
        "jf_abc": {"name": "jf_abc", "status": "STARTING", "config": {"webhooks": [w.our_webhook()]}},
    }
    calls: list = []
    monkeypatch.setattr(w, "_http", _fake_waha(sessions, calls))

    first = asyncio.run(w.sync_sessions())
    assert first["webhook_added"] == ["default"]
    hooks = sessions["default"]["config"]["webhooks"]
    assert other in hooks and w.our_webhook() in hooks           # kept the team's own webhook

    calls.clear()
    second = asyncio.run(w.sync_sessions())
    assert second["webhook_added"] == []                          # idempotent: no restart loop
    assert not [c for c in calls if c[0] == "PUT"]


def test_stale_webhook_is_replaced(monkeypatch):
    stale = {"url": "https://old.example.com/webhook/waha?secret=old", "events": ["message.any"]}
    sessions = {"s1": {"name": "s1", "status": "STOPPED", "config": {"webhooks": [stale]}}}
    monkeypatch.setattr(w, "_http", _fake_waha(sessions, []))
    asyncio.run(w.sync_sessions())
    assert sessions["s1"]["config"]["webhooks"] == [w.our_webhook()]
