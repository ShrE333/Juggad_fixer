"""Sarvam: speech-to-text for WhatsApp voice notes and text-to-speech replies."""

from __future__ import annotations

import asyncio
import base64

import httpx

from app.config import get_settings

API = "https://api.sarvam.ai"
TTS_LANGS = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}

_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))


def _headers() -> dict:
    return {"api-subscription-key": get_settings().sarvam_api_key}


async def speech_to_text(audio: bytes, mime: str = "audio/ogg") -> tuple[str, str | None]:
    """Returns (transcript, detected BCP-47 language). WhatsApp OGG/Opus is accepted directly."""
    r = await _http.post(
        f"{API}/speech-to-text",
        headers=_headers(),
        files={"file": ("voice.ogg", audio, mime.split(";")[0])},
        data={"model": get_settings().sarvam_stt_model, "language_code": "unknown", "mode": "transcribe"},
    )
    r.raise_for_status()
    j = r.json()
    return j.get("transcript", ""), j.get("language_code")


async def text_to_speech(text: str, language: str) -> bytes | None:
    """Returns an OGG/Opus voice note for WhatsApp, or None if the language is unsupported."""
    if language not in TTS_LANGS:
        return None
    s = get_settings()
    body = {
        "text": text[:2500],
        "language_code": language,
        "model": s.sarvam_tts_model,
        "output_audio_codec": "opus",
        "speech_sample_rate": 16000,  # opus is rejected at the default 22050 Hz
    }
    if s.sarvam_tts_speaker:
        body["speaker"] = s.sarvam_tts_speaker
    r = await _http.post(f"{API}/text-to-speech", headers=_headers(), json=body)
    r.raise_for_status()
    audio = b"".join(base64.b64decode(a) for a in r.json()["audios"])
    return audio if audio[:4] == b"OggS" else await _to_ogg_opus(audio)


async def _to_ogg_opus(audio: bytes) -> bytes:
    """WhatsApp only renders OGG/Opus as a voice note - re-wrap anything else with ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "24k", "-f", "ogg", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(audio)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode(errors='ignore')[:200]}")
    return out
