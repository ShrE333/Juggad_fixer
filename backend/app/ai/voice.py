"""Voice notes: speech-to-text and text-to-speech. AWS (Transcribe + Polly) first, Sarvam as fallback."""

from __future__ import annotations

import logging

from app.ai import aws_voice, sarvam
from app.config import get_settings

log = logging.getLogger(__name__)


def _order(stt: bool) -> list[str]:
    """Primary provider first; the other only if it is configured."""
    s = get_settings()
    primary = "sarvam" if s.voice_provider == "sarvam" else "aws"
    other = "aws" if primary == "sarvam" else "sarvam"
    configured = {"aws": bool(s.s3_bucket) if stt else True, "sarvam": bool(s.sarvam_api_key)}
    return [primary] + ([other] if configured[other] else [])


def _mod(name: str):
    return aws_voice if name == "aws" else sarvam


async def transcribe(audio: bytes, mime: str) -> tuple[str, str | None]:
    """(transcript, BCP-47 language like 'hi-IN' or None)."""
    last: Exception | None = None
    for name in _order(stt=True):
        try:
            return await _mod(name).speech_to_text(audio, mime)
        except Exception as e:
            log.warning("%s speech-to-text failed, trying next provider: %s", name, e)
            last = e
    raise last or RuntimeError("no speech-to-text provider configured")


async def synthesize(text: str, language: str) -> bytes | None:
    """OGG/Opus voice-note bytes for WhatsApp, or None if unsupported/failed (never raises)."""
    for name in _order(stt=False):
        try:
            out = await _mod(name).text_to_speech(text, language)
            if out:
                return out
            log.info("%s has no voice for %s, trying next provider", name, language)
        except Exception as e:
            log.warning("%s text-to-speech failed, trying next provider: %s", name, e)
    return None
