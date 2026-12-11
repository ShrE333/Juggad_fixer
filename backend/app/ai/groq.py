"""Groq (OpenAI-compatible) - lowest-latency text LLM for text-only turns."""

from __future__ import annotations

import httpx

from app.ai.jsonutil import parse_json
from app.config import get_settings

_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))


async def _chat(model: str, messages: list[dict], json_mode: bool, temperature: float) -> str:
    s = get_settings()
    body: dict = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = await _http.post(
        f"{s.groq_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {s.groq_api_key}"},
        json=body,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


async def generate_json(system: str, prompt: str, temperature: float = 0.2) -> dict:
    text = await _chat(
        get_settings().groq_model,
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        json_mode=True,
        temperature=temperature,
    )
    return parse_json(text)


async def generate_text(system: str, prompt: str, temperature: float = 0.3) -> str:
    return await _chat(
        get_settings().groq_model,
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        json_mode=False,
        temperature=temperature,
    )


async def web_answer(prompt: str) -> str:
    """Groq compound model has built-in web search - used as a warranty-lookup fallback."""
    return await _chat(
        get_settings().groq_search_model, [{"role": "user", "content": prompt}], json_mode=False, temperature=0.1
    )
